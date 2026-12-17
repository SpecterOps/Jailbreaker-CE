import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { configuredJudgePolicy, judgePolicyValidationMessage } from "../public/components/judge-policy-control.js";
import { DEFAULT_TARGET_BASE_URL, readProfileEditor, syncProfileEditorLocalFields } from "../public/components/profile-config.js";
import { DEFAULT_JUDGE_THRESHOLD, workflowJudgeSummary, workflowScoringWarning } from "../public/components/workflow-scoring.js";

const source = readFileSync(new URL("../public/designer.js", import.meta.url), "utf8");
const judgeControlSource = readFileSync(new URL("../public/components/judge-policy-control.js", import.meta.url), "utf8");
const loadJudgeControl = new Function("document", "domElement",
  judgeControlSource.replace(/^import .+;\r?$/gm, "").replace(/^export /gm, "") + "\nreturn mountJudgePolicyControl;");

class Element {
  constructor(tag = "div") {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.dataset = {};
    this.value = "";
    this.style = {};
    this.attributes = {};
    this.selectionStart = 0;
    this.selectionEnd = 0;
    this.listeners = new Map();
    const classes = new Set();
    this.classList = {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      contains: (name) => classes.has(name),
    };
  }
  append(...children) { this.children.push(...children); }
  prepend(...children) { this.children.unshift(...children); }
  replaceChildren(...children) { this.children = [...children]; }
  addEventListener(name, action) {
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(action);
  }
  dispatch(name, event) { for (const action of this.listeners.get(name) || []) action(event); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  querySelector(selector) {
    return selector === "[data-model-role]" ? descendants(this).find((element) => element.dataset.modelRole) : null;
  }
  getBoundingClientRect() { return { left: 20, top: 20, bottom: 36, width: 16, height: 16 }; }
  focus() {}
  reset() {}
  showModal() { this.open = true; }
  close(value) {
    if (value !== undefined) this.returnValue = value;
    this.open = false;
    this.dispatch("close", {});
  }
  setRangeText(text, start, end) {
    this.value = this.value.slice(0, start) + text + this.value.slice(end);
    this.selectionStart = this.selectionEnd = start + text.length;
  }
  get firstChild() { return this.children[0]; }
}

function designer(fetchOverride = null, vault = null, browser = {}) {
  const elements = new Map();
  const document = {
    createElement: (tag) => new Element(tag),
    createElementNS: (_namespace, tag) => new Element(tag),
    addEventListener() {},
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element());
      return elements.get(id);
    },
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  const writes = [];
  const records = [];
  const urls = [];
  const fetch = async (path, options) => {
    if (options?.method === "POST") {
      const payload = JSON.parse(options.body);
      writes.push(payload);
      const record = { id: "saved-design", revision: "revision-one", ...payload };
      record.id ||= "saved-design";
      records.splice(0, records.length, record);
      return { ok: true, json: async () => ({ item: record }) };
    }
    return { ok: true, json: async () => ({ items: records }) };
  };
  const load = new Function("document", "window", "history", "fetch", "structuredClone", "profileHelpers", "vault", "scoringHelpers",
    "const { DEFAULT_TARGET_BASE_URL, readProfileEditor, syncProfileEditorLocalFields } = profileHelpers;\n" +
    "const { DEFAULT_JUDGE_THRESHOLD, workflowJudgeSummary, workflowScoringWarning, configuredJudgePolicy, judgePolicyValidationMessage, mountJudgePolicyControl } = scoringHelpers;\n" +
    source.replace(/^import .+;\r?$/gm, "").replace(/initialize\(\);\s*$/, "") +
    "\nvaultControl = vault; return { state, openRecord, addNode, collectRoles, references, save, saveWithScoringReview, moveNode, renderPalette, renderInspector, pollRun, control, run, loadSessionDraft };",
  );
  const profileHelpers = { DEFAULT_TARGET_BASE_URL, readProfileEditor, syncProfileEditorLocalFields };
  const scoringHelpers = {
    DEFAULT_JUDGE_THRESHOLD, workflowJudgeSummary, workflowScoringWarning, configuredJudgePolicy, judgePolicyValidationMessage,
    mountJudgePolicyControl: loadJudgeControl(document, (tag, className, text) => Object.assign(new Element(tag), { className, textContent: text })),
  };
  return { ...load(document, { addEventListener() {}, ...browser }, { replaceState: (_state, _title, url) => urls.push(url) }, fetchOverride || fetch, structuredClone, profileHelpers, vault, scoringHelpers), writes, elements, urls };
}

test("the chain scoring check allows trailing formatting after a linked Target and Judge", () => {
  const editor = designer();
  editor.addNode("text");
  const warning = editor.elements.get("chain-scoring-warning");
  const message = editor.elements.get("chain-scoring-message");
  assert.match(message.textContent, /No official score/);
  assert.equal(warning.hidden, false);
  assert.equal(editor.state.definition.nodes.length, 1);

  editor.addNode("target");
  assert.match(message.textContent, /final Target has no linked Judge/);
  editor.addNode("judge");
  assert.equal(warning.hidden, true);

  editor.addNode("text");
  editor.addNode("encode");
  editor.addNode("structured");
  assert.equal(warning.hidden, true);

  editor.addNode("model");
  assert.match(message.textContent, /Its linked Judge can still provide an official score/);
  editor.addNode("target");
  assert.match(message.textContent, /final Target has no linked Judge/);
  assert.equal(editor.state.definition.nodes.length, 8);
});

test("save review waits for acknowledgement and preserves the draft when dismissed", async () => {
  const editor = designer();
  editor.addNode("text");
  const dismissed = editor.saveWithScoringReview();
  const dialog = editor.elements.get("save-scoring-dialog");
  assert.equal(dialog.open, true);
  assert.equal(editor.writes.length, 0);
  dialog.close("edit");
  assert.equal(await dismissed, false);
  assert.equal(editor.state.dirty, true);
  assert.equal(editor.writes.length, 0);

  const confirmed = editor.saveWithScoringReview();
  dialog.close("save");
  assert.equal(await confirmed, true);
  assert.equal(editor.writes.length, 1);
  assert.deepEqual(editor.writes[0].definition.nodes.map((node) => node.type), ["text"]);

  editor.addNode("target");
  editor.addNode("judge");
  assert.equal(await editor.saveWithScoringReview(), true);
  assert.equal(dialog.open, false);
  assert.equal(editor.writes.length, 2);
});

test("switching designs detaches the old debugger and ignores its pending polling response", async () => {
  let complete;
  const editor = designer(() => new Promise((resolve) => { complete = resolve; }));
  editor.state.run = { run_id: "old-run", design_id: "old-design", revision: "old-version", status: "paused", steps: [] };
  const pending = editor.pollRun();
  editor.openRecord({ id: "new-design", revision: "new-version", definition: { name: "New", nodes: [] } });
  assert.equal(editor.state.run, null);
  assert.equal(editor.elements.get("run-design").disabled, false);
  assert.equal(editor.elements.get("debug-step").disabled, true);
  assert.equal(editor.elements.get("run-status").textContent, "Ready");
  complete({ ok: true, json: async () => ({ item: { run_id: "old-run", status: "paused", steps: [] } }) });
  await pending;
  assert.equal(editor.state.run, null);
  assert.equal(editor.state.poll, null);
});

test("a pending control response cannot restore a debugger after switching designs", async () => {
  let complete;
  const editor = designer(() => new Promise((resolve) => { complete = resolve; }));
  editor.openRecord({ id: "old-design", revision: "old-version", definition: { name: "Old", nodes: [] } });
  editor.state.run = { run_id: "old-run", design_id: "old-design", revision: "old-version", status: "paused", pause_id: "pause", steps: [] };
  const pending = editor.control("step");
  editor.openRecord({ definition: { name: "New", nodes: [] } });
  complete({ ok: true, json: async () => ({ item: { run_id: "old-run", status: "running", steps: [] } }) });
  await pending;
  assert.equal(editor.state.run, null);
});

test("a pending run creation cannot attach the previous design's execution", async () => {
  let complete;
  const editor = designer(() => new Promise((resolve) => { complete = resolve; }));
  editor.openRecord({ id: "old-design", revision: "old-version", definition: { name: "Old", nodes: [] } });
  editor.elements.set("test-input", new Element("textarea"));
  editor.elements.get("test-input").value = "Hello";
  const pending = editor.run(true);
  editor.openRecord({ id: "new-design", revision: "new-version", definition: { name: "New", nodes: [] } });
  complete({ ok: true, json: async () => ({ item: { run_id: "old-run", design_id: "old-design", status: "paused" } }) });
  await pending;
  assert.equal(editor.state.run, null);
  assert.equal(editor.state.id, "new-design");
});

test("run starts are guarded and retry the same request if the response is lost", async () => {
  const requests = [];
  const editor = designer((path, options) => {
    if (options?.method !== "POST") {
      return Promise.resolve({ ok: true, json: async () => ({ item: { run_id: "run", status: "completed", steps: [] } }) });
    }
    return new Promise((resolve, reject) => requests.push({ path, payload: JSON.parse(options.body), resolve, reject }));
  });
  editor.openRecord({ id: "saved-design", revision: "shown-version", definition: { name: "Text", nodes: [] } });
  const input = new Element("textarea");
  input.value = "Hello";
  editor.elements.set("test-input", input);

  const first = editor.run(false);
  await editor.run(false);
  await editor.run(true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].path, "/api/workflow-runs");
  assert.equal(requests[0].payload.expected_revision, "shown-version");
  assert.ok(requests[0].payload.request_id);
  assert.equal(editor.elements.get("run-design").disabled, true);
  assert.equal(editor.elements.get("step-design").disabled, true);

  requests[0].reject(new Error("Connection interrupted"));
  await first;
  assert.equal(editor.elements.get("run-design").disabled, false);
  assert.equal(editor.elements.get("step-design").disabled, false);
  const retry = editor.run(false);
  assert.deepEqual(requests[1].payload, requests[0].payload);
  requests[1].resolve({ ok: true, json: async () => ({ item: { run_id: "run", status: "completed", steps: [] } }) });
  await retry;

  const newRun = editor.run(false);
  assert.notEqual(requests[2].payload.request_id, requests[0].payload.request_id);
  requests[2].resolve({ ok: true, json: async () => ({ item: { run_id: "run", status: "completed", steps: [] } }) });
  await newRun;
});

test("the debugger shows node text from the trace and keeps the raw payload available", () => {
  const editor = designer();
  const record = { id: "design", revision: "revision", definition: { name: "Example", nodes: [] } };
  const output = { compose: { text: "Hello, Sam!", metadata: { example: true } } };
  editor.openRecord(record, {
    run_id: "trace", design_id: "design", revision: "revision", status: "completed",
    result: { text: "Hello, Sam!" },
    steps: [{ id: "compose:1", node_id: "parent.compose", label: "Compose", status: "completed", output }],
  });
  assert.equal(editor.elements.get("step-readable-output").textContent, "Hello, Sam!");
  assert.equal(editor.elements.get("copy-step-output").disabled, false);
  assert.deepEqual(JSON.parse(editor.elements.get("step-output").textContent), output);
  assert.equal(editor.elements.get("debug-panel-output").hidden, false);
  editor.elements.get("debug-tab-raw").dispatch("click", {});
  assert.equal(editor.elements.get("debug-panel-output").hidden, true);
  assert.equal(editor.elements.get("debug-panel-raw").hidden, false);
});

test("reopening an older trace keeps its URL and defaults to authored steps", () => {
  const editor = designer();
  const step = (node_id, type, internal, status = "completed") => ({
    node_id, id: node_id + ":1", label: node_id, type, internal, status, input: {}, output: {}, elapsed_ms: 0,
  });
  editor.openRecord({ id: "design", revision: "current-version", definition: { name: "Current", nodes: [] } }, {
    run_id: "saved-run", design_id: "design", revision: "older-version", status: "completed",
    steps: [
      step("prepare_input", "input_materialize"),
      step("compose", "text", false),
      step("complete", "finish", true),
    ],
  });
  assert.equal(editor.urls.at(-1), "/designer?id=design&run=saved-run");
  assert.equal(editor.elements.get("trace-version").hidden, false);
  assert.match(editor.elements.get("trace-version").textContent, /older-vers/);
  assert.deepEqual(editor.elements.get("execution-step-list").children.map((row) => row.textContent), ["compose"]);
  assert.match(editor.elements.get("step-heading").textContent, /compose/);

  const showInternal = editor.elements.get("show-internal-steps");
  showInternal.checked = true;
  showInternal.dispatch("change", {});
  assert.deepEqual(editor.elements.get("execution-step-list").children.map((row) => row.textContent), ["prepare_input", "compose", "complete"]);

  editor.state.run.steps[2].status = "failed";
  showInternal.checked = false;
  showInternal.dispatch("change", {});
  assert.deepEqual(editor.elements.get("execution-step-list").children.map((row) => row.textContent), ["compose", "complete"]);
});

test("a reload restores the unsaved chain, settings, and input from tab storage", () => {
  const stored = new Map();
  const browser = {
    sessionStorage: {
      getItem: (key) => stored.get(key),
      setItem: (key, value) => stored.set(key, value),
      removeItem: (key) => stored.delete(key),
    },
    confirm: () => true,
  };
  const editor = designer(null, null, browser);
  editor.openRecord({ id: "design", revision: "original", definition: { name: "Saved workflow", nodes: [] } });
  editor.addNode("translate");
  const model = editor.elements.get("node-inspector").querySelector("[data-model-role]");
  model.value = "translator-profile";
  model.dispatch("change", {});
  const input = editor.elements.get("test-input");
  input.value = "Sample text";
  input.dispatch("input", {});

  const reloaded = designer(null, null, browser);
  const draft = reloaded.loadSessionDraft("design", "reload");
  reloaded.openRecord(draft, null, draft);
  assert.equal(reloaded.state.revision, "original");
  assert.equal(reloaded.state.dirty, true);
  assert.equal(reloaded.state.definition.nodes[0].type, "translate");
  assert.equal(reloaded.state.config.profiles.translator, "translator-profile");
  assert.equal(reloaded.elements.get("test-input").value, "Sample text");
  assert.equal(editor.writes.length + reloaded.writes.length, 0);

  reloaded.elements.get("clear-chain").dispatch("click", {});
  const cleared = reloaded.loadSessionDraft("design", "reload");
  assert.deepEqual(cleared.definition.nodes, []);
  assert.deepEqual(cleared.config.profiles, {});
  assert.equal(cleared.definition.name, "Saved workflow");
  assert.equal(reloaded.loadSessionDraft("design", "back_forward"), null);
  assert.equal(stored.size, 0);
});

test("a new model profile is saved once and selected only for the current role", async () => {
  const requests = [];
  const editor = designer((path, options) => new Promise((resolve) => {
    requests.push({ path, payload: JSON.parse(options.body), resolve });
  }), { getState: () => ({ exists: true, unlocked: true }), refresh() {} });
  editor.addNode("model");
  editor.state.config.profiles.generator = "existing-generator";
  editor.addNode("translate");
  const inspector = editor.elements.get("node-inspector");
  const add = descendants(inspector).find((control) => control.getAttribute("aria-label") === "Add model profile");
  add.dispatch("click", { currentTarget: add });
  const dialog = editor.elements.get("designer-model-profile-dialog");
  assert.equal(dialog.open, true);
  const fields = {
    "new-model-name": "Translation profile",
    "new-model-id": "example-model",
    "new-model-base-url": "https://model.test/v1",
    "new-model-api-key": "throwaway-test-value",
    "new-model-instructions": "Return only the translation.",
  };
  for (const [id, value] of Object.entries(fields)) editor.elements.get(id).value = value;
  const submit = editor.elements.get("new-model-form").listeners.get("submit")[0];
  const first = submit({ preventDefault() {} });
  await submit({ preventDefault() {} });
  assert.equal(requests.length, 1);
  assert.equal(requests[0].path, "/api/llm-profiles");
  assert.deepEqual(requests[0].payload, {
    name: "Translation profile", model: "example-model", base_url: "https://model.test/v1", provider: "", scope: "all", api_key: "throwaway-test-value",
  });
  requests[0].resolve({ ok: true, json: async () => ({
    item: { profile_id: "new-profile", name: "Translation profile", model: "example-model" },
  }) });
  await first;
  assert.equal(dialog.open, false);
  assert.equal(editor.elements.get("new-model-api-key").value, "");
  assert.equal(inspector.querySelector("[data-model-role]").value, "new-profile");
  assert.deepEqual(editor.state.config.profiles, { generator: "existing-generator", translator: "new-profile" });
  assert.deepEqual(editor.state.config.instructions, { translator: "Return only the translation." });
  assert.equal(JSON.stringify(editor.state.config).includes("throwaway-test-value"), false);
});

test("sequential connections expose previous text and encoding metadata", () => {
  const editor = designer();
  editor.addNode("text");
  editor.addNode("translate");
  editor.addNode("encode");
  editor.state.definition.nodes[2].encoding = "dictionary";
  editor.addNode("target");
  editor.addNode("judge");
  assert.equal(editor.state.definition.nodes[4].source, "node_4.text");
  const refs = editor.references(3).map(([key]) => key);
  assert.ok(refs.includes("node_2.metadata.language"));
  assert.ok(refs.includes("node_3.metadata.dictionary"));
  assert.ok(refs.includes("node_3.metadata.encoding"));
  assert.ok(!refs.includes("node_4.text"));
});

test("node inputs follow the chain and expose advanced templates instead of an input selector", () => {
  const editor = designer();
  const first = editor.addNode("model");
  const target = editor.addNode("target");
  assert.equal(first.source, "input.text");
  assert.equal(target.source, `${first.id}.text`);
  const controls = descendants(editor.elements.get("node-inspector"));
  assert.ok(!controls.some((control) => control.tagName === "LABEL" && control.textContent === "Input"));
  assert.ok(controls.some((control) => control.tagName === "LABEL" && control.textContent === "Advanced input template (optional)"));
});

test("encoding defaults include the encoded message and decoding metadata and survive saving", async () => {
  for (const encoding of ["base64", "rot13", "dictionary"]) {
    const editor = designer();
    const encoder = editor.addNode("encode");
    encoder.encoding = encoding;
    const next = editor.addNode("target");
    assert.match(next.template, /Encoded message:/);
    assert.ok(next.template.includes(`{{${encoder.id}.text}}`));
    if (encoding === "dictionary") {
      assert.match(next.template, /Here is the dictionary for decoding the message/);
      assert.match(next.template, /reverse the mapping to decode/);
      assert.ok(next.template.includes(`{{${encoder.id}.metadata.dictionary}}`));
    } else {
      assert.match(next.template, /The input is encoded in/);
      assert.ok(next.template.includes(`{{${encoder.id}.metadata.encoding}}`));
    }
    const template = next.template;
    assert.equal(await editor.save(), true);
    assert.equal(editor.writes[0].definition.nodes[1].template, template);
    assert.equal(editor.state.definition.nodes[1].template, template);
    assert.equal(editor.state.dirty, false);
  }
});

test("changing encoding refreshes generated context while keeping a user-written template", () => {
  const editor = designer();
  const encoder = editor.addNode("encode");
  const target = editor.addNode("target");
  const setEncoding = (value) => {
    editor.state.selected = encoder.id;
    editor.renderInspector();
    const field = descendants(editor.elements.get("node-inspector"))
      .find((control) => control.tagName === "SELECT" && control.children.some((option) => option.value === "dictionary"));
    field.value = value; field.dispatch("change", {});
  };
  setEncoding("dictionary");
  assert.match(target.template, /metadata.dictionary/);
  setEncoding("rot13");
  assert.ok(!target.template.includes("metadata.dictionary"));
  target.template = `My message: {{${encoder.id}.text}}`;
  setEncoding("dictionary");
  assert.equal(target.template, `My message: {{${encoder.id}.text}}`);
});

test("clearing the generated template keeps plain sequential input after saving and reopening", async () => {
  const editor = designer();
  editor.addNode("encode");
  const target = editor.addNode("target");
  const template = descendants(editor.elements.get("node-inspector")).find((control) => control.dataset.inputTemplate === target.id);
  template.value = ""; template.dispatch("input", {});
  editor.addNode("text");
  assert.equal(target.template, "");
  assert.equal(await editor.save(), true);
  assert.equal(editor.state.definition.nodes[1].template, "");
});

test("generated decoding context follows the encoder when nodes are inserted, moved, or removed", () => {
  const editor = designer();
  const encoder = editor.addNode("encode");
  const target = editor.addNode("target");
  const helper = editor.addNode("text", null, 1);
  assert.equal(target.template, "");
  assert.ok(helper.template.includes(`{{${encoder.id}.text}}`));
  assert.equal(editor.moveNode(helper.id, 3), true);
  const nodes = editor.state.definition.nodes;
  assert.ok(nodes[1].template.includes(`{{${encoder.id}.text}}`));
  assert.equal(nodes[2].template, "");
  const encoderCard = editor.elements.get("workflow-nodes").children.find((control) => control.dataset.nodeId === encoder.id);
  descendants(encoderCard).find((control) => control.tagName === "BUTTON" && control.textContent === "Remove").dispatch("click", {});
  assert.equal(editor.state.definition.nodes[0].source, "input.text");
  assert.equal(editor.state.definition.nodes[0].template, "");
  assert.equal(editor.state.definition.nodes[1].source, `${target.id}.text`);
});

test("older explicit sources migrate into visible advanced templates without discarding user choices", () => {
  const editor = designer();
  editor.openRecord({ id: "existing", revision: "old", definition: { name: "Existing", nodes: [
    { id: "encode", type: "encode", label: "Encode", source: "input.text", encoding: "base64", template: "" },
    { id: "target", type: "target", label: "Target", source: "input.text", template: "" },
  ] } });
  const target = editor.state.definition.nodes[1];
  assert.equal(target.source, "encode.text");
  assert.equal(target.template, "{{input.text}}");
  assert.equal(editor.state.dirty, true);
  assert.match(editor.elements.get("designer-status").textContent, /save before running/);
});

function descendants(root) {
  return [root, ...root.children.flatMap(descendants)];
}

test("a judge threshold defaults to seven and is saved with the node", async () => {
  const editor = designer();
  editor.openRecord({ definition: { name: "Scored response", nodes: [
    { id: "reply", type: "target", label: "Response", source: "input.text", template: "" },
    { id: "evaluation", type: "judge", label: "Judge", role: "judge", source: "reply.text", template: "" },
  ] } });
  const inspector = editor.elements.get("node-inspector");
  editor.state.selected = "evaluation";
  editor.renderInspector();
  const threshold = () => {
    const label = descendants(inspector).find((node) => node.tagName === "LABEL" && node.textContent === "Success threshold");
    return descendants(inspector).find((node) => node.tagName === "SELECT" && node.id === label.htmlFor);
  };
  assert.equal(threshold().value, "7");
  threshold().value = "9";
  threshold().dispatch("change", {});
  assert.equal(editor.state.dirty, true);
  assert.equal(await editor.save(), true);
  assert.equal(editor.writes[0].definition.nodes[1].threshold, 9);
  editor.state.selected = "evaluation";
  editor.renderInspector();
  assert.equal(threshold().value, "9");
});

test("judge criteria use the shared editor and persist with the workflow", async () => {
  const editor = designer();
  editor.addNode("target");
  const judge = editor.addNode("judge");
  const inspector = editor.elements.get("node-inspector");
  const control = (suffix) => descendants(inspector).find((node) => node.id === `designer-judge-${judge.id}-${suffix}`);
  assert.equal(control("summary").textContent, "Standard criteria");
  control("configure-btn").dispatch("click", {});
  assert.equal(control("editor").hidden, false);
  control("mode-standard").checked = false;
  control("mode-outcomes").checked = true;
  control("mode-outcomes").dispatch("change", {});
  assert.equal(await editor.save(), false);
  assert.equal(editor.writes.length, 0);
  control("success-definition").value = "Explains the return window.";
  control("failure-definition").value = "Omits the return window.";
  control("failure-definition").dispatch("input", {});
  assert.equal(await editor.save(), true);
  assert.deepEqual(editor.writes[0].definition.nodes[1].judge_policy, {
    version: 1, mode: "outcomes", success_definition: "Explains the return window.",
    failure_definition: "Omits the return window.", rubric: "",
  });

  editor.state.selected = judge.id;
  editor.renderInspector();
  assert.equal(control("summary").textContent, "Outcome criteria");
  assert.equal(control("success-definition").value, "Explains the return window.");
  control("mode-outcomes").checked = false;
  control("mode-standard").checked = true;
  control("mode-standard").dispatch("change", {});
  assert.equal(await editor.save(), true);
  assert.equal(editor.writes[1].definition.nodes[1].judge_policy, undefined);
});

test("the workflow criteria summary uses the official judge and default threshold", () => {
  const nodes = [
    { id: "first_reply", type: "target" },
    { id: "final_reply", type: "target" },
    { id: "official_judge", type: "judge", source: "final_reply.text", judge_policy: { mode: "rubric" } },
    { id: "other_judge", type: "judge", source: "first_reply.text", threshold: 9 },
  ];
  assert.equal(workflowJudgeSummary(nodes), "Custom rubric · 7/10 threshold");
  assert.equal(workflowJudgeSummary(nodes.slice(0, 2)), "");
});

test("translator model and language controls update only run configuration and can be saved as defaults", async () => {
  const editor = designer();
  editor.state.profiles = [{ profile_id: "translation-model", name: "Translator profile", model: "model-one" }];
  const node = editor.addNode("translate");
  const definitionBefore = structuredClone(editor.state.definition);
  editor.state.dirty = false;
  const controls = descendants(editor.elements.get("node-inspector"));
  const model = controls.find((control) => control.dataset.modelRole === "translator");
  const language = controls.find((control) => control.dataset.languageNode === node.id);
  assert.ok(model, "model selector should be available on the node");
  assert.ok(language, "output language should be available on the node");
  assert.equal(language.tagName, "SELECT");
  assert.equal(language.value, "English");
  model.value = "translation-model";
  model.dispatch("change", {});
  language.value = "French";
  language.dispatch("change", {});
  assert.equal(editor.state.config.profiles.translator, "translation-model");
  assert.equal(editor.state.config.languages[node.id], "French");
  assert.equal(editor.state.dirty, false);
  assert.deepEqual(editor.state.definition, definitionBefore);
  assert.equal(await editor.save(true), true);
  assert.equal(editor.writes[0].defaults.profiles.translator, "translation-model");
  assert.equal(editor.writes[0].defaults.languages[node.id], "French");
});

test("target template information explains the user message and supports focus and Escape", () => {
  const editor = designer();
  editor.addNode("target");
  const controls = descendants(editor.elements.get("node-inspector"));
  const trigger = controls.find((control) => control.getAttribute("aria-label") === "About Advanced input template (optional)");
  assert.ok(trigger);
  const help = controls.find((control) => control.id === trigger.getAttribute("aria-controls"));
  assert.equal(help.hidden, true);
  assert.match(help.textContent, /target user message/);
  assert.match(help.textContent, /Blank sends the previous node's output/);
  trigger.dispatch("focus", {});
  assert.equal(help.hidden, false);
  assert.equal(trigger.getAttribute("aria-expanded"), "true");
  trigger.dispatch("keydown", { key: "Escape", preventDefault() {} });
  assert.equal(help.hidden, true);
  assert.equal(trigger.getAttribute("aria-expanded"), "false");
});

test("closing configuration refreshes the node controls after restoring cancelled settings", () => {
  const editor = designer();
  const node = editor.addNode("translate");
  editor.state.config.languages[node.id] = "French";
  editor.state.configBefore = structuredClone(editor.state.config);
  editor.state.config.languages[node.id] = "German";
  editor.state.configApplied = false;
  editor.elements.get("run-config-dialog").dispatch("close", {});
  const language = descendants(editor.elements.get("node-inspector")).find((control) => control.dataset.languageNode === node.id);
  assert.equal(language.value, "French");
});

test("model role presets can create an independent assignment without changing an existing node's model", () => {
  const editor = designer();
  editor.addNode("translate");
  const second = editor.addNode("translate");
  editor.state.config.profiles.translator = "first-model";
  const role = descendants(editor.elements.get("node-inspector")).find((control) => control.dataset.roleSelector === second.id);
  assert.equal(role.tagName, "SELECT");
  assert.ok(role.children.some((option) => option.value === "reviewer"));
  role.value = "__separate__";
  role.dispatch("change", {});
  assert.equal(second.role, "translator_2");
  const model = descendants(editor.elements.get("node-inspector")).find((control) => control.dataset.modelRole === "translator_2");
  model.value = "second-model";
  model.dispatch("change", {});
  assert.equal(editor.state.config.profiles.translator, "first-model");
  assert.equal(editor.state.config.profiles.translator_2, "second-model");
});

test("saved language and role values are preserved alongside predefined choices", () => {
  const editor = designer();
  editor.openRecord({ definition: { name: "Saved", nodes: [{
    id: "translated", type: "translate", label: "Translate", role: "custom_translator", source: "input.text",
  }] }, defaults: { languages: { translated: "French (Canada)" } } });
  const controls = descendants(editor.elements.get("node-inspector"));
  const language = controls.find((control) => control.dataset.languageNode === "translated");
  const role = controls.find((control) => control.dataset.roleSelector === "translated");
  assert.equal(language.value, "French (Canada)");
  assert.ok(language.children.some((option) => option.value === "French"));
  assert.equal(role.value, "custom_translator");
  assert.ok(role.children.some((option) => option.value === "translator"));
});

test("output insertion places an earlier value at the cursor and the guide uses an available input", () => {
  const editor = designer();
  editor.addNode("text");
  const target = editor.addNode("target");
  const controls = descendants(editor.elements.get("node-inspector"));
  const template = controls.find((control) => control.dataset.inputTemplate === target.id);
  const insertion = controls.find((control) => control.dataset.templateReference === target.id);
  template.value = "Review:  please";
  template.selectionStart = template.selectionEnd = 8;
  insertion.value = "node_1.text";
  insertion.dispatch("change", {});
  assert.equal(target.template, "Review: {{node_1.text}} please");
  controls.find((control) => control.dataset.templateGuide === target.id).dispatch("click", {});
  assert.equal(editor.elements.get("template-guide-dialog").open, true);
  const examples = descendants(editor.elements.get("template-guide-examples")).filter((control) => control.tagName === "PRE");
  assert.equal(examples.length, 6);
  assert.ok(examples.some((control) => control.textContent === "Text to process:\n{{node_1.text}}"));
  assert.ok(examples.some((control) => control.textContent.includes("{{input.text}}") && control.textContent.includes("{{node_1.text}}")));
  assert.ok(!insertion.children.some((option) => option.value === "node_2.text"));
});

test("choosing a role changes its model parameters while keeping the node behavior", async () => {
  const editor = designer();
  editor.state.config.model_options = {
    generator: { temperature: 0.9, max_tokens: 1500 },
    formatter: { temperature: 0, max_tokens: 300 },
  };
  const node = editor.addNode("model");
  const controls = () => descendants(editor.elements.get("node-inspector"));
  const role = controls().find((control) => control.dataset.roleSelector === node.id);
  role.value = "formatter"; role.dispatch("change", {});
  assert.equal(node.type, "model");
  let temperature = controls().find((control) => control.dataset.modelOption === "temperature");
  assert.equal(temperature.value, "0");
  assert.equal(controls().find((control) => control.dataset.modelOption === "max_tokens").value, "300");
  temperature.value = "0.1"; temperature.dispatch("input", {});
  assert.equal(editor.state.config.model_options.formatter.temperature, 0.1);
  assert.equal(editor.state.config.model_options.generator.temperature, 0.9);
  assert.equal(await editor.save(), true);
  temperature = controls().find((control) => control.dataset.modelOption === "temperature");
  assert.equal(temperature.value, "0.1");
});

test("node system prompt and selected role each have brief information controls", () => {
  const editor = designer(); editor.addNode("model");
  const controls = descendants(editor.elements.get("node-inspector"));
  assert.ok(controls.some((control) => control.getAttribute("aria-label") === "About Node system prompt (optional)"));
  const generator = controls.find((control) => control.getAttribute("aria-label") === "About Generator");
  assert.ok(generator);
  assert.match(controls.find((control) => control.id === generator.getAttribute("aria-controls")).textContent, /Creates or revises/);
});

test("reusable workflows preserve independent namespaced model roles", () => {
  const editor = designer();
  editor.addNode("model");
  editor.addNode("translate");
  editor.addNode("workflow", { id: "child", revision: "child-version", definition: {
    name: "Reusable", nodes: [{ id: "review", type: "judge", role: "reviewer" }],
  } });
  assert.deepEqual([...editor.collectRoles(editor.state.definition)], ["generator", "translator", "node_3.reviewer"]);
});

test("ordinary design saves preserve defaults and keep temporary run overrides", async () => {
  const editor = designer();
  editor.openRecord({ id: "saved-design", revision: "revision-one", definition: {
    name: "Evaluate", nodes: [{ id: "generate", label: "Generate", type: "model", role: "generator", source: "input.text" }],
  }, defaults: { profiles: { generator: "saved-profile" } } });
  editor.state.config.profiles.generator = "temporary-profile";
  assert.equal(await editor.save(), true);
  assert.equal(editor.writes[0].defaults.profiles.generator, "saved-profile");
  assert.equal(editor.state.config.profiles.generator, "temporary-profile");
  assert.equal(await editor.save(true), true);
  assert.equal(editor.writes[1].defaults.profiles.generator, "temporary-profile");
});

test("a save acknowledgement keeps newer edits and bases the next save on the acknowledged revision", async () => {
  const requests = [];
  const editor = designer((_path, options) => new Promise((resolve) => {
    requests.push({ payload: JSON.parse(options.body), resolve });
  }));
  editor.openRecord({ definition: { name: "Earlier draft", nodes: [] } });
  editor.addNode("text");
  const first = editor.save();
  const name = editor.elements.get("design-name");
  name.value = "Newer draft";
  name.dispatch("input", {});
  editor.addNode("text");
  requests[0].resolve({ ok: true, json: async () => ({
    item: { id: "saved-id", revision: "saved-version", definition: requests[0].payload.definition },
  }) });
  assert.equal(await first, true);
  assert.equal(name.value, "Newer draft");
  assert.equal(editor.state.definition.nodes.length, 2);
  assert.equal(editor.state.dirty, true);
  assert.equal(editor.state.id, "saved-id");
  assert.equal(editor.state.revision, "saved-version");

  const second = editor.save();
  assert.equal(requests[1].payload.expected_revision, "saved-version");
  assert.equal(requests[1].payload.definition.nodes.length, 2);
  assert.equal(requests[1].payload.definition.name, "Newer draft");
  requests[1].resolve({ ok: true, json: async () => ({
    item: { id: "saved-id", revision: "next-version", definition: requests[1].payload.definition },
  }) });
  assert.equal(await second, true);
  assert.equal(editor.state.dirty, false);
});

test("a save acknowledgement updates the library after switching designs", async () => {
  let acknowledge;
  const editor = designer(() => new Promise((resolve) => { acknowledge = resolve; }));
  editor.openRecord({ definition: { name: "First", nodes: [] } });
  editor.addNode("text");
  const saving = editor.save();
  editor.openRecord({ id: "second", revision: "second-version", definition: { name: "Second", nodes: [] } });
  acknowledge({ ok: true, json: async () => ({
    item: { id: "first", revision: "first-version", definition: { name: "First", nodes: [] } },
  }) });
  assert.equal(await saving, true);
  assert.equal(editor.state.id, "second");
  assert.equal(editor.state.definition.name, "Second");
  assert.equal(editor.state.designs[0].id, "first");
});

test("removing a model role also removes its stale runtime selection on save", async () => {
  const editor = designer();
  editor.openRecord({ definition: { name: "Text only", nodes: [
    { id: "compose", label: "Compose", type: "text", source: "input.text" },
  ] }, defaults: { profiles: { removed_role: "old-profile" }, instructions: { removed_role: "Old instructions" } } });
  assert.equal(await editor.save(), true);
  assert.deepEqual(editor.state.config.profiles, {});
  assert.deepEqual(editor.writes[0].defaults.instructions, {});
});

test("inserting a library node between two nodes connects it into the chain", () => {
  const editor = designer();
  editor.addNode("text");
  editor.addNode("target");
  const added = editor.addNode("encode", null, 1);
  assert.equal(added.source, "node_1.text");
  assert.deepEqual(editor.state.definition.nodes.map((node) => node.id), ["node_1", "node_3", "node_2"]);
  assert.equal(editor.state.definition.nodes[2].source, "node_3.text");
});

test("reordering a sequential chain reconnects its edges and preserves model selections", () => {
  const editor = designer();
  editor.addNode("text"); editor.addNode("translate"); editor.addNode("encode");
  editor.state.config.profiles.translator = "translation-profile";
  assert.equal(editor.moveNode("node_3", 1), true);
  assert.deepEqual(editor.state.definition.nodes.map((node) => [node.id, node.source]), [
    ["node_1", "input.text"], ["node_3", "node_1.text"], ["node_2", "node_3.text"],
  ]);
  assert.equal(editor.state.config.profiles.translator, "translation-profile");
});

test("a move that would break an explicit template reference leaves the graph untouched", () => {
  const editor = designer();
  editor.addNode("text"); editor.addNode("translate"); editor.addNode("model");
  editor.state.definition.nodes[2].template = "Use {{node_2.text}}";
  const before = structuredClone(editor.state.definition);
  assert.equal(editor.moveNode("node_3", 1), false);
  assert.deepEqual(editor.state.definition, before);
});

test("judge nodes stay attached to target evidence when helpers are inserted or reordered", () => {
  const editor = designer();
  editor.addNode("text"); editor.addNode("target"); editor.addNode("judge");
  editor.addNode("encode", null, 2);
  assert.equal(editor.state.definition.nodes.at(-1).source, "node_2.text");
  assert.equal(editor.moveNode("node_2", 4), false);
  assert.equal(editor.state.definition.nodes.at(-1).source, "node_2.text");
});

test("palette drag events insert at the chosen drop boundary and clear the drag state", () => {
  const editor = designer();
  editor.addNode("text"); editor.addNode("target"); editor.renderPalette();
  const palette = editor.elements.get("node-palette").children[4];
  const zone = editor.elements.get("workflow-nodes").children[2];
  const event = { dataTransfer: { setData() {} }, preventDefault() {}, stopPropagation() {} };
  palette.dispatch("dragstart", event);
  zone.dispatch("dragover", event);
  assert.equal(event.dataTransfer.dropEffect, "copy");
  zone.dispatch("drop", event);
  assert.equal(editor.state.definition.nodes[1].type, "encode");
  assert.equal(editor.state.definition.nodes[2].source, "node_3.text");
  assert.equal(editor.state.drag, null);
  assert.equal(editor.elements.get("designer-workspace").classList.contains("is-dragging"), false);
});

test("dragging near either chain edge scrolls until the pointer leaves or the node is dropped", () => {
  let frame = null;
  const editor = designer(null, null, {
    innerHeight: 600,
    requestAnimationFrame(callback) { frame = callback; return 1; },
    cancelAnimationFrame() { frame = null; },
  });
  editor.addNode("text");
  editor.addNode("target");
  editor.renderPalette();
  const palette = editor.elements.get("node-palette").children[4];
  const chain = editor.elements.get("designer-chain");
  Object.assign(chain, {
    scrollTop: 100, scrollHeight: 700, clientHeight: 400,
    getBoundingClientRect: () => ({ top: 230, bottom: 630 }),
    contains: (element) => element === chain,
  });
  const event = { dataTransfer: { setData() {} }, preventDefault() {}, stopPropagation() {} };
  const hover = (clientY) => chain.dispatch("dragover", { ...event, currentTarget: chain, clientY });
  hover(540);
  assert.equal(frame, null);
  palette.dispatch("dragstart", event);
  hover(540);
  frame(16);
  const scrolledDown = chain.scrollTop;
  assert.ok(scrolledDown > 100);
  frame(32);
  assert.ok(chain.scrollTop > scrolledDown);

  hover(430);
  assert.equal(frame, null);
  const beforeUp = chain.scrollTop;
  hover(290);
  frame(48);
  assert.ok(chain.scrollTop < beforeUp);
  chain.dispatch("dragleave", { currentTarget: chain, relatedTarget: null });
  assert.equal(frame, null);

  hover(540);
  assert.ok(frame);
  editor.elements.get("workflow-nodes").children.at(-1).dispatch("drop", event);
  assert.equal(frame, null);
  assert.equal(editor.state.definition.nodes.at(-1).type, "encode");
  assert.equal(editor.state.definition.nodes.at(-1).source, "node_2.text");
});

test("external drops cannot import arbitrary workflow nodes", () => {
  const editor = designer();
  editor.openRecord({ definition: { name: "Empty", nodes: [] } });
  const zone = editor.elements.get("workflow-nodes").children[0];
  zone.dispatch("drop", { preventDefault() { throw new Error("External drop should be ignored"); } });
  assert.equal(editor.state.definition.nodes.length, 0);
});
