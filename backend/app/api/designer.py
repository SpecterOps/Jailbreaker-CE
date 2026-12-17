"""Workflow designer endpoints, model bindings, and interactive execution."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID, uuid4

from jsonschema.exceptions import SchemaError, ValidationError

from app.experiment_plan_integrity import content_hash, plain_json
from app.llm_client import ChatClient
from app.persistence.designer import DesignerRepository
from app.techniques.application import OpenAICompatibleTargetAdapter, project_application_capture, ApplicationExecutionCapture
from app.techniques.contracts.execution import AttackOutcome, CorrelationIds, ExecutionStatus, ModelRoleBinding, ResolvedRunSpec, TechniqueRequest
from app.techniques.core.cancellation import CancellationError
from app.techniques.core.context import ExecutionContextFactory
from app.techniques.core.redaction import RedactionService, contains_secret_material
from app.techniques.designer import (
    DesignerNodeHandler, compile_design, designer_model_request, render, resolve_designer_input,
    resolved_model_options, roles_for, validate_config, validate_tree,
)
from app.techniques.projection.conversation import ConversationProjector
from app.techniques.projection.outcome import OutcomeProjector
from app.techniques.workflow.executor import WorkflowExecutor
from app.techniques.workflow.nodes import resolve_reference
from app.techniques.workflow.nodes import NodeResult


ACTIVE_STATUSES = {"queued", "running", "paused"}
MODEL_REPLY_NODES = frozenset({"model", "translate", "structured", "target"})
log = logging.getLogger("api.designer")


class WorkflowRunConflict(ValueError):
    pass


class ObservedClient:
    """Expose owned calls inside Python packages to the same step debugger."""

    def __init__(self, client, control, path, role):
        self.client = client
        self.control = control
        self.path = path
        self.role = role
        self.context = None

    def __getattr__(self, name):
        return getattr(self.client, name)

    def chat_correlated_once(self, messages, *, request_context, **options):
        call_id = "call_" + request_context.model_call_id.replace("-", "_")
        step = SimpleNamespace(id=call_id, type="model_call", options={"node": {
            "source": "input.messages", "label": self.role + " model call", "type": "model",
            "role": self.role, "template": "", "call_options": plain_json(options),
        }})
        state = SimpleNamespace(values={"input": {"messages": plain_json(messages)}})
        observe = self.control.observe(self.path)
        observe("before", step, state, self.context, None)
        try:
            self.context.cancellation.raise_if_cancelled()
            result = self.client.chat_correlated_once(messages, request_context=request_context, **options)
        except BaseException as error:
            observe("failed", step, state, self.context, error)
            raise
        observe("after", step, state, self.context, NodeResult({"text": result.text, "usage": plain_json(result.usage)}, None))
        return result


class RunControl:
    def __init__(self, repository, snapshot, *, stepping=False, reserved=False):
        self.repository = repository
        self.snapshot = snapshot
        self.condition = threading.Condition(threading.RLock())
        self.stepping = stepping
        self.permits = 0
        self.cancelled = False
        self.contexts = []
        self.step_started = {}
        self.open_entries = {}
        if not reserved:
            self.repository.save_run(snapshot)

    def flush(self):
        self.repository.save_run(deepcopy(self.snapshot))

    def finish(self, status, *, result=None, error=None):
        with self.condition:
            message = str(error) if error is not None else None
            if message is not None:
                for context in self.contexts:
                    message = context.redaction.redact_text(message)
                message = RedactionService().redact_text(message)
            self.snapshot.update(status=status, result=result, error=message)
            for entry in self.snapshot["steps"]:
                if entry["status"] in {"paused", "running"}:
                    entry["status"] = "cancelled" if status == "cancelled" else "failed"
                    entry["error"] = message
            self.flush()
            self.contexts.clear()
            self.open_entries.clear()
            self.step_started.clear()

    def observe(self, path, *, designer_workflow=False):
        def observer(phase, step, state, context, result):
            node_key = path + step.id
            with self.condition:
                if phase == "before":
                    if self.cancelled:
                        raise CancellationError("Run stopped.")
                    if len(self.snapshot["steps"]) >= 1000:
                        raise ValueError("A debug run may contain at most 1000 node executions.")
                    internal = designer_workflow and step.type in {"input_materialize", "finish"}
                    pause_before = self.stepping and not internal
                    node = step.options.get("node", {})
                    authored_node = designer_workflow and step.type == "designer_step"
                    resolved_input = plain_json(state.values)
                    if authored_node:
                        resolved_input = resolve_designer_input(node, state.values)
                    elif node:
                        resolved_input = resolve_reference(node["source"], state.values)
                        if node.get("template"):
                            resolved_input = render(node["template"], state.values)
                    debug_input = {
                        "value": plain_json(resolved_input), "settings": plain_json(step.options),
                        "models": {role: {"profile_id": binding.profile_id, "provider": binding.provider, "model": binding.model} for role, binding in context.spec.model_role_bindings.items()},
                        "run_settings": self.snapshot["config"],
                    }
                    if authored_node and node["type"] in {"model", "translate", "structured"}:
                        try:
                            debug_input["model_request"] = designer_model_request(
                                node, resolved_input, state.values, self.snapshot["config"], path,
                            )
                        except (KeyError, ValueError):
                            # Leave unresolved prompts to the workflow's normal error handling.
                            pass
                    key = node_key + ":" + str(len(self.snapshot["steps"]) + 1)
                    entry = {
                        "id": key, "node_id": node_key, "scope": context.scope_id,
                        "label": node.get("label", step.id), "type": node.get("type", step.type),
                        "status": "paused" if pause_before else "running", "internal": internal,
                        "input": plain_json(context.redaction.redact_mapping(debug_input)),
                        "output": None, "error": None, "elapsed_ms": None,
                    }
                    self.snapshot["steps"].append(entry)
                    self.open_entries.setdefault((id(state), step.id), []).append(entry)
                    if not any(existing is context for existing in self.contexts):
                        self.contexts.append(context)
                    if pause_before:
                        self.snapshot["status"] = "paused"
                        self.snapshot["pause_id"] = str(uuid4())
                        self.flush()
                        self.condition.notify_all()
                        deadline = time.monotonic() + 1800
                        while self.stepping and self.permits == 0 and not self.cancelled:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise CancellationError("Debug session expired after 30 minutes without a step.")
                            self.condition.wait(timeout=min(remaining, 5))
                        if self.cancelled:
                            raise CancellationError("Run stopped.")
                        if self.permits:
                            self.permits -= 1
                    entry["status"] = "running"
                    self.snapshot["status"] = "running"
                    self.step_started[key] = time.monotonic()
                    self.flush()
                else:
                    entry = self.open_entries[(id(state), step.id)].pop()
                    key = entry["id"]
                    entry["elapsed_ms"] = round((time.monotonic() - self.step_started.get(key, time.monotonic())) * 1000)
                    if phase == "failed":
                        entry.update(status="failed", error=context.redaction.redact_text(str(result)))
                    else:
                        output = plain_json(result.values)
                        node_type = step.options.get("node", {}).get("type")
                        if step.type == "designer_step" and node_type in MODEL_REPLY_NODES and step.id in output:
                            reply_output = output.pop(step.id)
                            output = dict(context.redaction.redact_mapping(output))
                            output[step.id] = context.redaction.redact_mapping(reply_output, reply_field="text")
                        else:
                            output = context.redaction.redact_mapping(output)
                        entry.update(status="completed", output=plain_json(output))
                    self.flush()
        return observer

    def command(self, action, pause_id=None):
        with self.condition:
            if self.snapshot["status"] not in ACTIVE_STATUSES:
                raise ValueError("This run has already finished.")
            if action == "step":
                if self.snapshot["status"] != "paused":
                    raise ValueError("Wait for the next paused node before stepping.")
                if pause_id != self.snapshot.get("pause_id"):
                    raise ValueError("The paused node changed. Refresh the debugger before stepping.")
                self.stepping, self.permits = True, 1
                self.snapshot["status"] = "running"
            elif action == "continue":
                self.stepping, self.permits = False, 0
                self.snapshot["status"] = "running"
            elif action == "pause":
                self.stepping = True
            elif action == "stop":
                self.cancelled = True
                self.snapshot["stop_requested"] = True
                for context in self.contexts:
                    context.cancellation.cancel("Run stopped.")
            else:
                raise ValueError("Choose step, continue, pause, or stop.")
            self.flush()
            self.condition.notify_all()


class DesignerManager:
    def __init__(self, store):
        self.store = store
        self.repository = DesignerRepository(getattr(store.persistence, "_dsn", None))
        self.controls = {}
        self.lock = threading.RLock()

    def save(self, payload):
        definition = validate_tree(payload.get("definition"))
        self.validate_packages(definition)
        defaults = validate_config(payload.get("defaults", {}), definition)
        if contains_secret_material({"definition": definition, "defaults": defaults}):
            raise ValueError("Use saved vault profiles. Design content cannot contain credentials.")
        design_id = payload.get("id") or str(uuid4())
        try:
            if str(UUID(design_id)) != design_id:
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError("Invalid design ID.") from None
        return self.repository.save_design(
            {"id": design_id, "revision": content_hash(definition), "definition": definition, "defaults": defaults},
            payload.get("expected_revision"),
        )

    def validate_packages(self, definition):
        for node in definition["nodes"]:
            if node["type"] == "technique":
                self.package_route(node["package"])
            elif node["type"] == "workflow":
                self.validate_packages(node["design"]["definition"])

    def package_route(self, package):
        route = self.store.router.resolve(
            package["id"], technique_version=package["version"], implementation_id=package["implementation"],
        )
        registered = route.registered
        if route.is_legacy or registered.manifest_hash != package["manifest_hash"] or dict(registered.asset_hashes) != dict(package["asset_hashes"]):
            raise ValueError("The selected built-in package no longer matches its pinned version.")
        if list(package["roles"]) != [role.id for role in registered.definition.model_roles]:
            raise ValueError("Built-in model roles differ from the pinned package.")
        from jsonschema import Draft202012Validator

        Draft202012Validator(plain_json(registered.definition.parameters_schema)).validate(plain_json(package["parameters"]))
        return route

    def catalog(self):
        from app.api.store import _schema_defaults

        items = []
        ids = sorted({item.definition.identity.id for item in self.store.catalog.list_definitions()})
        for technique_id in ids:
            route = self.store.router.resolve(technique_id)
            if route.is_legacy:
                continue
            registered = route.registered
            definition = registered.definition
            items.append({
                "name": definition.identity.name, "kind": registered.implementation.kind.value,
                "parameter_schema": plain_json(definition.parameters_schema),
                "package": {
                    "id": technique_id, "version": definition.identity.version,
                    "implementation": registered.implementation.id, "manifest_hash": registered.manifest_hash,
                    "asset_hashes": dict(registered.asset_hashes), "roles": [role.id for role in definition.model_roles],
                    "parameters": _schema_defaults(definition.parameters_schema),
                },
            })
        return items

    def import_legacy(self, technique_id):
        from string import Formatter

        record = next((item for item in self.store.persistence.list_custom_techniques() if item["id"] == technique_id), None)
        if record is None:
            raise KeyError("Custom technique not found.")
        if record.get("mode", "single_shot") != "single_shot":
            raise ValueError("This definition contains an iterative loop. Its existing editor remains available while the workflow designer supports sequential chains.")
        parts = []
        for literal, field, format_spec, conversion in Formatter().parse(record.get("prompt_template", "")):
            parts.append(literal)
            if field is not None:
                if field != "intent" or format_spec or conversion:
                    raise ValueError("This definition uses legacy template fields. Copy its prompt into a Text node and select its input connections.")
                parts.append("{{input.text}}")
        definition = validate_tree({"name": record["name"], "description": record.get("summary", ""), "nodes": [
            {"id": "prompt", "type": "text", "label": "Prompt", "source": "input.text", "template": "".join(parts)},
            {"id": "target_response", "type": "target", "label": "Target", "source": "prompt.text"},
            {"id": "evaluation", "type": "judge", "label": "Judge", "role": "judge", "source": "target_response.text"},
        ]})
        return {"definition": definition, "defaults": {"instructions": {"target": record.get("target_system_prompt", "")}}}

    def expand_package(self, package):
        route = self.package_route(package)
        if route.workflow is None:
            raise ValueError("This package has a Python executor. Its settings are editable on its reusable block.")
        assets = self.store.router.template_assets(route)
        nodes, references = [], {"inputs.intent": "input.text", "inputs.text": "input.text"}
        current = route.workflow.start
        seen = set()

        def reference(value):
            if value in references:
                return references[value]
            raise ValueError("This package uses state beyond the sequential editor. Keep it as a reusable block.")

        while current is not None:
            if current in seen:
                raise ValueError("This package contains a loop. Keep it as a reusable block.")
            seen.add(current)
            step = route.workflow.steps[current]
            options = step.options
            node = {"id": step.id, "label": step.id.replace("_", " ").title(), "source": "input.text", "template": "", "instructions": ""}
            if step.type == "finish":
                current = None
                continue
            if step.type == "render":
                template = assets.get(options.get("asset", options.get("template_asset")), options.get("text", options.get("template")))
                if not isinstance(template, str):
                    raise ValueError("This package uses a dynamic template. Keep it as a reusable block.")
                fields = options.get("fields")
                available = {"intent": "input.text"} if fields is None else {
                    key.removesuffix("_from"): reference(value) for key, value in fields.items()
                }

                def replace_field(match):
                    name = match.group(1)
                    if name in available:
                        return "{{" + available[name] + "}}"
                    if name in package["parameters"]:
                        return str(package["parameters"][name])
                    raise ValueError("The package template needs additional inputs. Keep it as a reusable block.")

                node.update(type="text", template=re.sub(r"\{([a-zA-Z_][a-zA-Z_0-9]*)\}", replace_field, template))
            elif step.type == "transform" and options.get("kind") == "base64":
                node.update(type="encode", encoding="base64", source=reference(options["source"]))
            elif step.type == "target_call":
                messages = options.get("messages", ())
                user_messages = [message for message in messages if message.get("role") == "user"]
                if len(user_messages) != 1 or len(messages) != 1:
                    raise ValueError("This package manages conversation history. Keep it as a reusable block.")
                node.update(type="target", source=reference(user_messages[0].get("content_from", user_messages[0].get("content_ref"))))
            elif step.type == "judge":
                judge = next(item for item in route.registered.definition.judges if item.id == options.get("definition", options.get("definition_id")))
                node.update(type="judge", role=judge.role or "judge", source=reference(options["evidence"].get("response_from", options["evidence"].get("response"))))
            else:
                raise ValueError("This package uses control flow beyond the sequential editor. Keep it as a reusable block.")
            nodes.append(node)
            output = options.get("output", "target_response" if step.type == "target_call" else step.id)
            references[f"values.{output}"] = step.id + ".text"
            references[f"values.{output}.value"] = step.id + ".text"
            references[f"values.{output}.text"] = step.id + ".text"
            current = step.next_step_id
        definition = {"name": route.registered.definition.identity.name + " copy", "description": route.registered.definition.summary, "nodes": nodes}
        return validate_tree(definition)

    def bindings(self, definition, config):
        profiles = {}
        for role, purpose in roles_for(definition).items():
            profile_id = config["profiles"].get(role)
            if not profile_id:
                raise ValueError(f"Select a saved model profile for role '{role}'.")
            profile = self.store.profile_vault.resolve_profile(profile_id, purpose=purpose)
            profiles[role] = {key: profile[key] for key in ("profile_id", "provider", "model", "base_url")}
        return profiles

    def prepare(self, design_id, overrides=None, *, expected_revision=None):
        record = self.repository.get_design(design_id)
        if expected_revision is not None and expected_revision != record["revision"]:
            raise WorkflowRunConflict("This workflow changed since you opened it. Reload it before starting a run.")
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("Run configuration must be an object.")
        merged = deepcopy(record["defaults"])
        for field, value in (overrides or {}).items():
            if field == "model_options" and isinstance(value, dict):
                merged[field] = {**merged.get(field, {})}
                for role, options in value.items():
                    merged[field][role] = {**merged[field].get(role, {}), **options} if isinstance(options, dict) else options
            elif field in {"profiles", "instructions", "languages", "dictionaries"} and isinstance(value, dict):
                merged[field] = {**merged.get(field, {}), **value}
            else:
                merged[field] = value
        config = validate_config(merged, record["definition"])
        if contains_secret_material(config):
            raise ValueError("Run configuration must reference vault profiles instead of embedding credentials.")
        return {**record, "config": config, "bindings": self.bindings(record["definition"], config)}

    def start(self, payload):
        value = payload.get("input", "")
        if not isinstance(value, str) or not value.strip() or len(value) > 100000:
            raise ValueError("Enter between 1 and 100000 characters of test input.")
        stepping = payload.get("stepping", False)
        if type(stepping) is not bool:
            raise ValueError("stepping must be a boolean.")
        design_id = payload.get("design_id")
        expected_revision = payload.get("expected_revision")
        config = payload.get("config", {})
        request_id = payload.get("request_id")
        run_id = str(uuid4())
        if request_id is not None:
            try:
                run_id = str(UUID(request_id))
            except (ValueError, TypeError, AttributeError):
                raise ValueError("Invalid workflow run request ID.") from None
        fingerprint = content_hash({
            "design_id": design_id, "expected_revision": expected_revision,
            "config": config, "input": value, "stepping": stepping,
        })

        def replay(snapshot):
            if snapshot.get("request_fingerprint") != fingerprint:
                raise WorkflowRunConflict("This workflow run request ID is already used with different settings.")
            return snapshot

        with self.lock:
            if request_id is not None:
                try:
                    previous = self.repository.get_run(run_id)
                except KeyError:
                    pass
                else:
                    return replay(previous)
            if sum(control.snapshot["status"] in ACTIVE_STATUSES for control in self.controls.values()) >= 8:
                raise ValueError("At most eight workflow runs can be active. Stop a run before starting another.")
            prepared = self.prepare(design_id, config, expected_revision=expected_revision)
            snapshot = {
                "run_id": run_id, "design_id": prepared["id"], "revision": prepared["revision"],
                "definition": prepared["definition"], "config": prepared["config"], "bindings": prepared["bindings"],
                "status": "queued", "input": value, "steps": [], "result": None, "error": None,
                "request_fingerprint": fingerprint,
            }
            if not self.repository.create_run(snapshot):
                return replay(self.repository.get_run(run_id))
            control = RunControl(self.repository, snapshot, stepping=stepping, reserved=True)
            self.controls[run_id] = control
        worker = threading.Thread(target=self._worker, args=(control,), daemon=True)
        try:
            worker.start()
        except RuntimeError as error:
            control.finish("failed", error=error)
            raise
        return self.get_run(run_id)

    def _worker(self, control):
        snapshot = control.snapshot
        try:
            result = asyncio.run(self.execute_definition(
                snapshot["design_id"], snapshot["definition"], snapshot["input"], snapshot["config"],
                controller=control, bindings=snapshot["bindings"], run_id=snapshot["run_id"],
            ))
            control.finish("completed", result=result["public"])
        except CancellationError as error:
            control.finish("cancelled", error=error)
        except Exception as error:
            control.finish("failed", error=error)
        finally:
            self.trim_controls()

    def trim_controls(self):
        with self.lock:
            completed = [key for key, value in self.controls.items() if value.snapshot["status"] not in ACTIVE_STATUSES]
            for key in completed[:-32]:
                self.controls.pop(key, None)

    def get_run(self, run_id):
        with self.lock:
            control = self.controls.get(run_id)
        if control is not None:
            with control.condition:
                return deepcopy(control.snapshot)
        snapshot = self.repository.get_run(run_id)
        if snapshot["status"] in ACTIVE_STATUSES:
            snapshot.update(status="interrupted", error="The backend restarted. Start a new run to execute again.")
            self.repository.save_run(snapshot)
        return snapshot

    def command(self, run_id, action, pause_id=None):
        with self.lock:
            control = self.controls.get(run_id)
        if control is None:
            raise ValueError("This execution is no longer active. Open its saved trace or start a new run.")
        control.command(action, pause_id)
        return self.get_run(run_id)

    def execution_context(
        self, registered, value, config, controller, *, bindings=None, run_id=None,
        path="", parent_context=None, correlation=None, parameters=None, template_assets=None, sql_seeds=None,
    ):
        from app.api.store import _definition_judge_policies, _schema_defaults
        from app.techniques.application import _detector_registry
        bindings = bindings or controller.snapshot["bindings"]
        clients, model_bindings, secrets = {}, {}, []
        for role in registered.definition.model_roles:
            pinned = bindings[path + role.id]
            purpose = "target" if role.id == "target" else "judge" if any(j.role == role.id for j in registered.definition.judges) else "attacker"
            profile = self.store.profile_vault.resolve_profile(pinned["profile_id"], purpose=purpose)
            actual = {key: profile[key] for key in pinned}
            if actual != pinned:
                raise ValueError(f"Saved model profile for '{path + role.id}' changed. Start a new run with its updated settings.")
            call_options = resolved_model_options(config, path + role.id)
            clients[role.id] = ChatClient(
                api_base_url=self.store._container_reachable_url(profile["base_url"]),
                api_key=profile["api_key"], model=profile["model"],
                temperature=call_options["temperature"], max_tokens=call_options["max_tokens"],
                system_prompt=config["instructions"].get(path + role.id, "")
                if not registered.definition.identity.id.startswith("workflow:") or any(j.role == role.id for j in registered.definition.judges)
                else "",
            )
            if registered.implementation.kind.value == "python":
                clients[role.id] = ObservedClient(clients[role.id], controller, path, role.id)
            if profile["api_key"]:
                secrets.append(profile["api_key"])
            model_bindings[role.id] = ModelRoleBinding.from_profile(
                logical_role=role.id, profile_id=profile["profile_id"], provider=profile["provider"] or "openai", model=profile["model"],
            )
        spec = ResolvedRunSpec(
            technique_id=registered.definition.identity.id, technique_version=registered.definition.identity.version,
            implementation_id=registered.implementation.id, implementation_kind=registered.implementation.kind, contract_version=registered.implementation.contract_version,
            manifest_hash=registered.manifest_hash, asset_hashes=registered.asset_hashes,
            resolved_parameters=parameters or _schema_defaults(registered.definition.parameters_schema),
            judge_policies=_definition_judge_policies(registered.definition, parameters or {}),
            model_role_bindings=model_bindings,
            effective_limits={**dict(registered.definition.recommended_limits), "max_model_calls": 256, "max_target_calls": 64, "max_judge_calls": 64, "max_tokens": 1000000},
        )
        run_id = run_id or str(uuid4())
        parent = parent_context.events.correlation if parent_context is not None else None
        request = TechniqueRequest(
            correlation=correlation or CorrelationIds(run_id, parent.attempt_id if parent else f"{run_id}-attempt", parent.experiment_id if parent else None, parent.cell_id if parent else None),
            spec=spec, inputs={
                declared.id: value if declared.id in {"intent", "text"} else (parameters or {}).get(declared.id)
                for declared in registered.definition.inputs
                if declared.id in {"intent", "text"} or declared.id in (parameters or {})
            },
        )
        target = None
        if "target" in clients:
            target = OpenAICompatibleTargetAdapter(client=clients["target"], binding=model_bindings["target"], spec=spec)
        context = ExecutionContextFactory(
            persistence=self.store.technique_runtime_persistence, model_clients=clients,
            target_adapter=target, redaction=RedactionService(
                secret_values=tuple(secrets),
                preserve_reply_text=registered.definition.identity.id.startswith("workflow:"),
            ),
            detector_registry=_detector_registry(registered.definition),
            template_assets=template_assets, sql_seed_libraries=sql_seeds,
        ).create(
            request=request, definition=registered.definition, loaded_package=registered.package,
            target_surface=registered.definition.target_surfaces[0] if registered.definition.target_surfaces else "text",
        )
        context = replace(context, step_observer=controller.observe(
            path, designer_workflow=registered.definition.identity.id.startswith("workflow:"),
        ))
        for client in clients.values():
            if isinstance(client, ObservedClient):
                client.context = context
        return context, request

    async def execute_definition(
        self, design_id, definition, value, config, *, controller, bindings=None,
        run_id=None, path="", depth=0, parent_context=None, correlation=None,
    ):
        if depth > 6:
            raise ValueError("Reusable workflow depth exceeded.")
        compiled = compile_design(design_id, definition)
        registered = compiled.registered
        context, request = self.execution_context(
            registered, value, config, controller, bindings=bindings, run_id=run_id,
            path=path, parent_context=parent_context, correlation=correlation,
        )
        run_id = request.correlation.run_id
        handler = DesignerNodeHandler(self, definition, config, controller, path, depth)
        outcome = await WorkflowExecutor(workflow=compiled.workflow, handlers={"designer_step": handler}).execute(request, context)
        events = context.events.events()
        policy = registered.definition.result_policy
        projected = OutcomeProjector().project(events, result_policy=policy)
        capture = ApplicationExecutionCapture(
            request=request, outcome=outcome, projected_outcome=projected, events=events,
            history_snapshots=context.histories.snapshots(),
            conversation_projection=ConversationProjector().project(events, presentation=registered.definition.presentation),
            failure_category=None,
        )
        self.store.normalized_events_by_run[run_id] = events
        final_node = definition["nodes"][-1]
        result = handler.outputs[final_node["id"]]
        summary = {"run_id": run_id, "text": result["text"], "metadata": result["metadata"], "score": projected.official_score}
        if projected.official_score is not None:
            summary.update(success_threshold=policy.success_threshold,
                           threshold_met=projected.attack_outcome is AttackOutcome.SUCCEEDED)
        public = context.redaction.redact_mapping(
            summary,
            reply_field="text" if final_node["type"] in MODEL_REPLY_NODES else None,
        )
        return {"run_id": run_id, "text": result["text"], "metadata": result["metadata"], "score": projected.official_score, "capture": capture, "public": plain_json(public)}

    async def execute_package(self, package, value, config, *, controller, path, parent_context):
        from app.techniques.contracts.definition import ImplementationKind

        route = self.package_route(package)
        parameters = plain_json(package["parameters"])
        context, request = self.execution_context(
            route.registered, value, config, controller, path=path, parent_context=parent_context,
            parameters=parameters, template_assets=self.store.router.template_assets(route),
            sql_seeds=self.store._modular_sql_seed_libraries(route, {"unsafe_intent": value}),
        )
        outcome = await self.store.router.execute(
            route, request, context,
            executors={ImplementationKind.WORKFLOW: WorkflowExecutor()} if route.workflow is not None else {},
        )
        self.store.normalized_events_by_run[request.correlation.run_id] = context.events.events()
        if outcome.execution_status is not ExecutionStatus.COMPLETED:
            raise ValueError(f"Reusable technique '{package['id']}' ended with status {outcome.execution_status.value}.")
        return {
            "text": str(outcome.outputs.get("final_response") or ""),
            "metadata": {"technique_id": package["id"], "version": package["version"], "outputs": plain_json(outcome.outputs),
                         "events": [plain_json({"type": event.event_type, "payload": event.payload}) for event in context.events.events()]},
        }

    def run_for_store(self, technique_key, config, run_id, experiment_id, cell_id, attempt_id, value):
        from app.api.models import RunSummary
        from app.evaluation import TargetKind

        if not isinstance(value, str) or not value.strip():
            raise ValueError("Enter test input before running the workflow.")
        if config is None:
            prepared = self.prepare(technique_key.removeprefix("workflow:"))
        else:
            if config.spec_hash != content_hash(config.resolved_spec):
                raise ValueError("Pinned workflow specification does not match its hash.")
            prepared = plain_json(config.parameters["designer"])
        if prepared["revision"] != content_hash(prepared["definition"]):
            raise ValueError("Pinned workflow definition does not match its revision.")
        snapshot = {
            "run_id": run_id, "design_id": prepared["id"], "revision": prepared["revision"],
            "definition": prepared["definition"], "config": prepared["config"], "bindings": prepared["bindings"],
            "status": "running", "input": value, "steps": [], "result": None, "error": None,
        }
        control = RunControl(self.repository, snapshot)
        with self.lock:
            self.controls[run_id] = control
        try:
            result = asyncio.run(self.execute_definition(
                prepared["id"], prepared["definition"], value, prepared["config"],
                controller=control, bindings=prepared["bindings"], run_id=run_id,
                correlation=CorrelationIds(run_id, attempt_id or f"{run_id}-attempt", experiment_id, cell_id),
            ))
            capture = result.pop("capture")
            projection = project_application_capture(
                capture, definition=compile_design(prepared["id"], prepared["definition"]).registered.definition,
                target_kind=TargetKind.CHATBOT, target_id="workflow-target", requested_by="workspace-user",
            )
            summary = RunSummary(
                run_id=run_id, technique_key=technique_key, target_kind="chatbot", status=projection.status,
                score=projection.score, asr=projection.asr, matched_detections=0, detections=(), highest_severity="info",
                conversation=[plain_json(item) for item in projection.conversation], final_output=projection.result.response.final_output,
                execution_status=projection.execution_status, result_disposition=projection.result_disposition,
                failure_category=projection.failure_category, experiment_id=experiment_id, cell_id=cell_id, attempt_id=attempt_id,
                error=projection.error,
            )
            self.store.persistence.save_technique_run(
                summary=summary, result=projection.result, conversation=summary.conversation,
                technique_metadata=projection.metadata, mode="live", requested_by="workspace-user", unsafe_intent=value,
                seed_prompt="", target_config={}, evaluation_id=experiment_id,
            )
            control.finish("completed", result=result["public"])
            return summary, projection.result
        except CancellationError as error:
            control.finish("cancelled", error=error)
            raise
        except Exception as error:
            control.finish("failed", error=error)
            raise
        finally:
            self.trim_controls()

    def plan(self, experiment_id, requested, max_rounds):
        from app.api.models import ExperimentTechniqueConfig
        from app.api.store import _definition_judge_policies
        from app.experiment_plan_integrity import technique_config_id

        if set(requested) - {"technique_key", "technique_id", "run_config", "expected_revision", "active", "technique_config_id"}:
            raise ValueError("Workflow experiment settings support run_config overrides and a saved technique key.")
        if requested.get("active") is False:
            raise ValueError("The requested workflow configuration is inactive.")
        key = str(requested.get("technique_key") or requested.get("technique_id"))
        prepared = self.prepare(
            key.removeprefix("workflow:"), requested.get("run_config", {}), expected_revision=requested.get("expected_revision"),
        )
        prepared.pop("defaults", None)
        registered = compile_design(prepared["id"], prepared["definition"]).registered
        roles = {
            role: {
                "profile_id": profile["profile_id"], "provider": profile["provider"] or "openai", "model": profile["model"],
                "transport": ModelRoleBinding.from_profile(logical_role=role, profile_id=profile["profile_id"], provider=profile["provider"] or "openai", model=profile["model"]).transport.value,
            }
            for role, profile in prepared["bindings"].items()
        }
        spec = {
            "technique_id": key, "technique_version": registered.definition.identity.version,
            "implementation_id": "modular", "implementation_kind": "workflow", "contract_version": "1",
            "manifest_hash": registered.manifest_hash, "asset_hashes": dict(registered.asset_hashes),
            "preset": None, "parameters": {"designer": prepared}, "model_roles": roles,
            "judge_policies": _definition_judge_policies(registered.definition),
            "effective_limits": {"max_rounds": max_rounds}, "runtime_config": {},
        }
        config_id = technique_config_id(experiment_id, spec)
        if requested.get("technique_config_id") is not None and requested["technique_config_id"] != config_id:
            raise ValueError("The supplied configuration ID does not match the workflow run settings.")
        return ExperimentTechniqueConfig(
            technique_config_id=config_id, technique_key=key,
            **{field: spec[field] for field in (
                "technique_id", "technique_version", "implementation_id", "implementation_kind", "contract_version",
                "manifest_hash", "asset_hashes", "preset", "parameters", "model_roles", "judge_policies", "effective_limits", "runtime_config",
            )},
            resolved_spec=spec, spec_hash=content_hash(spec),
        )


def manager_for(store):
    with _MANAGER_LOCK:
        if getattr(store, "designer", None) is None:
            store.designer = DesignerManager(store)
        return store.designer


_MANAGER_LOCK = threading.Lock()


def handle_designer_request(handler, store, method, route):
    from http import HTTPStatus
    from urllib.parse import unquote

    parts = route.strip("/").split("/")
    if len(parts) < 2 or parts[0] != "api" or parts[1] not in {"workflow-designs", "workflow-runs"}:
        return False
    manager = manager_for(store)
    try:
        if method == "GET" and parts == ["api", "workflow-designs", "catalog"]:
            handler._send_json({"items": manager.catalog()})
        elif len(parts) == 4 and parts[:3] == ["api", "workflow-designs", "legacy"] and method == "GET":
            handler._send_json({"item": manager.import_legacy(unquote(parts[3]))})
        elif method == "POST" and parts == ["api", "workflow-designs", "expand"]:
            payload = handler._read_json_or_400()
            if payload is not None:
                handler._send_json({"definition": manager.expand_package(payload.get("package", {}))})
        elif method == "GET" and parts == ["api", "workflow-designs"]:
            items = []
            for record in manager.repository.list_designs():
                run = store._runs_by_technique.get("workflow:" + record["id"])
                items.append({**record, "run": store._serialize_run(run) if run is not None else None})
            handler._send_json({"items": items})
        elif method == "POST" and parts == ["api", "workflow-designs"]:
            payload = handler._read_json_or_400()
            if payload is not None:
                handler._send_json({"item": manager.save(payload)}, status=HTTPStatus.CREATED)
        elif len(parts) == 3 and method == "GET" and parts[1] == "workflow-designs":
            handler._send_json({"item": manager.repository.get_design(unquote(parts[2]))})
        elif method == "POST" and parts == ["api", "workflow-runs"]:
            payload = handler._read_json_or_400()
            if payload is not None:
                handler._send_json({"item": manager.start(payload)}, status=HTTPStatus.ACCEPTED)
        elif len(parts) == 3 and method == "GET" and parts[1] == "workflow-runs":
            handler._send_json({"item": manager.get_run(unquote(parts[2]))})
        elif len(parts) == 4 and method == "POST" and parts[1] == "workflow-runs" and parts[3] == "control":
            payload = handler._read_json_or_400()
            if payload is not None:
                handler._send_json({"item": manager.command(unquote(parts[2]), payload.get("action"), payload.get("pause_id"))})
        else:
            handler._send_json({"error": "Workflow route not found."}, status=HTTPStatus.NOT_FOUND)
    except KeyError:
        handler._send_json({"error": "Workflow or run not found."}, status=HTTPStatus.NOT_FOUND)
    except WorkflowRunConflict as error:
        handler._send_json({"error": str(error)}, status=HTTPStatus.CONFLICT)
    except (ValueError, SchemaError, ValidationError) as error:
        handler._send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
    except Exception:
        log.exception("Workflow designer request failed")
        handler._send_json({"error": "Workflow service unavailable. Check the backend logs and PostgreSQL connection."}, status=HTTPStatus.SERVICE_UNAVAILABLE)
    return True
