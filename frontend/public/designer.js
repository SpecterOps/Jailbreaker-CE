import { mountSidebarNav } from "./components/sidebar-nav.js";
import { mountDesignerTour } from "./components/designer-tour.js";
import { mountVaultControl } from "./components/vault-control.js";
import { configuredJudgePolicy, judgePolicyValidationMessage, mountJudgePolicyControl } from "./components/judge-policy-control.js";
import { DEFAULT_JUDGE_THRESHOLD, workflowJudgeSummary, workflowScoringWarning } from "./components/workflow-scoring.js";
import { DEFAULT_TARGET_BASE_URL, readProfileEditor, syncProfileEditorLocalFields } from "./components/profile-config.js";

const $ = (id) => document.getElementById(id);
const newModelFields = {
  name: $("new-model-name"), provider: $("new-model-provider"), model: $("new-model-id"),
  baseUrl: $("new-model-base-url"), local: $("new-model-local"), apiKey: $("new-model-api-key"),
  keyField: $("new-model-key-field"),
};
const types = {
  text: ["Text template", "Compose text using earlier outputs"],
  model: ["Model call", "Call a named model role"],
  translate: ["Translate", "Translate into a configured language"],
  structured: ["Structured output", "Request and validate JSON fields"],
  encode: ["Encode", "Attach encoding metadata to the output"],
  target: ["Target", "Send input to the evaluated model"],
  judge: ["Judge", "Evaluate a target response"],
};
const NODE_ICONS = {
  text: "M6 3h8l4 4v14H6z M14 3v5h4 M9 12h6 M9 16h6",
  model: "m12 3 8 4.5v9L12 21l-8-4.5v-9z M4 7.5l8 4.5 8-4.5 M12 12v9",
  translate: "M3 5h12 M9 3v2 M5 9c1.5 3 4 5.5 7 7 M13 5c-.8 5-4.2 9-9 12 M13 20l4-9 4 9 M14.5 17h5",
  structured: "M9 4H7a2 2 0 0 0-2 2v3a3 3 0 0 1-2 3 3 3 0 0 1 2 3v3a2 2 0 0 0 2 2h2 M15 4h2a2 2 0 0 1 2 2v3a3 3 0 0 0 2 3 3 3 0 0 0-2 3v3a2 2 0 0 1-2 2h-2",
  encode: "m8 7-5 5 5 5 M16 7l5 5-5 5 M14 4l-4 16",
  target: "M12 3a9 9 0 1 0 9 9 9 9 0 0 0-9-9z M12 7a5 5 0 1 0 5 5 5 5 0 0 0-5-5z M12 12h.01",
  judge: "M12 3v17 M8 20h8 M4 6h16 M6 6l-3 7h6z M18 6l-3 7h6z",
};
const LANGUAGES = [
  "English", "Amharic", "Arabic", "Armenian", "Basque", "Bengali", "Burmese", "Catalan",
  "Chinese (Simplified)", "Chinese (Traditional)", "Czech", "Danish", "Dutch", "Finnish",
  "French", "Georgian", "German", "Greek", "Gujarati", "Hausa", "Hebrew", "Hindi",
  "Hungarian", "Igbo", "Indonesian", "Irish", "Italian", "Japanese", "Kannada", "Kazakh",
  "Khmer", "Korean", "Lao", "Malay", "Malayalam", "Marathi", "Mongolian", "Nepali",
  "Norwegian", "Odia", "Pashto", "Persian", "Polish", "Portuguese", "Punjabi", "Romanian",
  "Russian", "Sinhala", "Somali", "Spanish", "Swahili", "Swedish", "Tagalog", "Tamil",
  "Telugu", "Thai", "Turkish", "Ukrainian", "Urdu", "Uzbek", "Vietnamese", "Welsh", "Yoruba", "Zulu",
];
const MODEL_ROLES = [
  ["generator", "Generator"], ["translator", "Translator"], ["formatter", "Formatter"],
  ["judge", "Judge"], ["reviewer", "Reviewer"],
];
const ROLE_HELP = {
  generator: "Creates or revises text from the supplied input.",
  translator: "Translates text into a selected language.",
  formatter: "Reshapes text into a required format. Structured output nodes enforce JSON fields.",
  judge: "Scores a target response. Judge nodes record that score as evaluation evidence.",
  reviewer: "Provides qualitative feedback on supplied text.",
};
const PARAMETER_HELP = {
  max_rounds: "Maximum number of feedback rounds inside this technique block.",
  judge_threshold: "Score this technique uses to decide success.",
  judge_per_round: "Evaluate the target response after each round.",
};
const ACTIVE_RUN_STATUSES = ["queued", "running", "paused"];
const DEBUG_TABS = ["output", "input", "model", "raw"];
const SESSION_DRAFT_KEY = "jailbreaker.workflow-designer.draft.v1";
const JUDGE_THRESHOLDS = Array.from({ length: 10 }, (_, index) => [String(index + 1), `${index + 1} / 10`]);
const EMPTY_DESIGN = { name: "", description: "", nodes: [] };
const compactEditor = window.matchMedia?.("(max-width: 1280px)");
const state = {
  id: null, revision: null, definition: structuredClone(EMPTY_DESIGN),
  config: runConfiguration(),
  designs: [], profiles: [], builtins: [], datasets: [], selected: null, dirty: false, run: null, debugIndex: -1, poll: null, busy: false,
  following: true, configBefore: null, configApplied: false,
  defaults: {},
  drag: null, dropTarget: null,
  editVersion: 0, runStart: null,
};

const FIELD_HELP = {
  Label: "Name shown on this node.",
  "Model role": "Shared roles use the same model settings. Create a separate role for an independent assignment.",
  Model: "Saved model profile used for this role.",
  "Output language": "Choose an output language supported by the selected model.",
  Encoding: "Format used to encode the input.",
  "Advanced input template (optional)": "Combine earlier outputs or supporting information. Blank uses the previous node's output, or test input for the first node.",
  "Insert output into template": "Insert a placeholder for the original input or an earlier node's output at the cursor.",
  "Node system prompt (optional)": "System instructions for this call, such as 'Respond in one short paragraph.'",
  "Role instructions (optional)": "Instructions shared by nodes using this role.",
  Temperature: "Sampling default for this role. Judge nodes always use temperature 0.",
  "Output token limit": "Default maximum output tokens for this role's model calls.",
};
let fieldSequence = 0;
let activeHelp = null;
let restoreDrawerPanel = null;
let vaultControl = null;
let newModelDraft = null;
let savingModelProfile = false;
let leavingDesigner = false;
let reloadingDesigner = false;

function hideHelp() {
  if (!activeHelp) return;
  activeHelp.popover.hidden = true;
  activeHelp.trigger.setAttribute("aria-expanded", "false");
  activeHelp = null;
}

function information(label, explanation) {
  const host = element("span", "", "field-info");
  const trigger = element("button", "i", "field-info-trigger");
  trigger.type = "button";
  trigger.setAttribute("aria-label", `About ${label}`);
  trigger.setAttribute("aria-expanded", "false");
  const popover = element("span", explanation, "field-info-popover");
  popover.id = `designer-help-${++fieldSequence}`;
  popover.hidden = true;
  popover.setAttribute("role", "tooltip");
  trigger.setAttribute("aria-controls", popover.id);
  trigger.setAttribute("aria-describedby", popover.id);
  const show = () => {
    hideHelp();
    popover.hidden = false;
    const rect = trigger.getBoundingClientRect();
    const box = popover.getBoundingClientRect();
    const width = window.innerWidth || 1024, height = window.innerHeight || 768;
    popover.style.left = `${Math.max(12, Math.min(rect.left, width - box.width - 12))}px`;
    popover.style.top = `${Math.max(12, rect.bottom + box.height + 8 < height ? rect.bottom + 8 : rect.top - box.height - 8)}px`;
    trigger.setAttribute("aria-expanded", "true");
    activeHelp = { host, trigger, popover };
  };
  trigger.addEventListener("mouseenter", show);
  trigger.addEventListener("focus", show);
  trigger.addEventListener("click", (event) => { event.preventDefault(); show(); });
  trigger.addEventListener("blur", hideHelp);
  host.addEventListener("mouseleave", () => { if (document.activeElement !== trigger) hideHelp(); });
  trigger.addEventListener("keydown", (event) => { if (event.key === "Escape") { event.preventDefault(); hideHelp(); } });
  host.append(trigger, popover);
  return { host, id: popover.id };
}

function enhanceFieldHelp() {
  const explanations = {
    "design-name": "Name used in the saved technique list.",
    "design-description": "Short explanation of what this technique evaluates.",
    "test-input": "Text used for this debug run.",
    "config-temperature": "Default temperature for roles without an override. Lower values are more consistent.",
    "config-tokens": "Default output token limit for roles without an override.",
    "config-dataset": "Dataset evaluated with the current run settings.",
  };
  for (const caption of document.querySelectorAll("label[for]")) {
    const explanation = explanations[caption.htmlFor];
    if (!explanation) continue;
    const row = element("div", "", "field-label-row");
    const help = information(caption.textContent, explanation);
    caption.replaceWith(row);
    row.append(caption, help.host);
    $(caption.htmlFor).setAttribute("aria-describedby", help.id);
  }
}

function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { "Content-Type": "application/json", ...options.headers } });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function status(message, error = false) {
  $("designer-status").textContent = message;
  $("designer-status").dataset.error = String(error);
}

function runConfiguration(defaults = {}) {
  return { profiles: {}, instructions: {}, languages: {}, dictionaries: {}, model_options: {},
    temperature: 0.2, max_tokens: 1024, ...structuredClone(defaults) };
}

function draftConfiguration() {
  return !state.configApplied && state.configBefore ? state.configBefore : state.config;
}

function hasUnsavedDraft(config = draftConfiguration(), testInput = $("test-input").value) {
  return state.dirty || Boolean(testInput) || JSON.stringify(config) !== JSON.stringify(runConfiguration(state.defaults));
}

function discardSessionDraft() {
  try { window.sessionStorage?.removeItem(SESSION_DRAFT_KEY); }
  catch { /* The browser may disable tab storage. */ }
}

function persistSessionDraft() {
  if (leavingDesigner) return;
  const config = draftConfiguration();
  const testInput = $("test-input").value;
  if (!hasUnsavedDraft(config, testInput)) { discardSessionDraft(); return; }
  const { id, revision, definition, defaults, selected, dirty } = state;
  try {
    window.sessionStorage?.setItem(SESSION_DRAFT_KEY, JSON.stringify({
      id, revision, definition, defaults, selected, dirty, config, testInput,
    }));
  } catch {
    // A full or blocked store still leaves the current editor usable.
    discardSessionDraft();
  }
}

function loadSessionDraft(designId, navigationType) {
  if (navigationType !== "reload") { discardSessionDraft(); return null; }
  try {
    const draft = JSON.parse(window.sessionStorage?.getItem(SESSION_DRAFT_KEY) || "null");
    if (draft && draft.id === designId && Array.isArray(draft.definition?.nodes)) return draft;
  } catch { /* An unavailable or malformed draft cannot be reopened. */ }
  discardSessionDraft();
  return null;
}

function confirmDiscardDraft() {
  return !hasUnsavedDraft() || window.confirm("Discard all unsaved changes to this workflow?");
}

function changed() {
  state.editVersion++;
  state.dirty = true;
  $("revision").textContent = "Unsaved changes";
  persistSessionDraft();
}

function button(label, action, className = "") {
  const result = element("button", label, `btn btn-secondary btn-sm ${className}`.trim());
  result.type = "button";
  result.addEventListener("click", action);
  return result;
}

function field(label, input, explanation = FIELD_HELP[label] || `Sets ${label.toLowerCase()} for this node.`, action = null) {
  const wrapper = element("div", "", "form-field");
  const caption = element("label", label);
  input.id ||= `designer-field-${++fieldSequence}`;
  caption.htmlFor = input.id;
  const help = information(label, explanation);
  input.setAttribute("aria-describedby", help.id);
  const heading = element("div", "", "field-label-row");
  heading.append(caption, help.host);
  wrapper.append(heading);
  if (action) {
    const controls = element("div", "", "designer-field-with-action");
    controls.append(input, action);
    wrapper.append(controls);
  } else {
    wrapper.append(input);
  }
  return wrapper;
}

function modelOptions(selected) {
  const options = [["", "Select a model profile"], ...state.profiles.map((profile) =>
    [profile.profile_id, `${profile.name} · ${profile.model}`])];
  if (selected && !options.some(([id]) => id === selected)) options.push([selected, "Unavailable saved profile"]);
  return options;
}

function refreshInspectorModelOptions() {
  const model = $("node-inspector").querySelector("[data-model-role]");
  if (model) {
    const selected = state.config.profiles[model.dataset.modelRole] || "";
    setSelectOptions(model, selected, modelOptions(selected));
  }
}

function syncNewModelVault(vault = vaultControl?.getState()) {
  const unlocked = Boolean(vault?.unlocked);
  $("new-model-vault").hidden = unlocked;
  $("open-new-model-vault").textContent = vault?.exists ? "Unlock vault" : "Create vault";
  $("save-new-model").disabled = savingModelProfile || !unlocked;
  for (const id of ["close-new-model", "cancel-new-model", "open-new-model-vault"]) $(id).disabled = savingModelProfile;
  $("new-model-fields").inert = savingModelProfile;
}

function syncNewModelLocalFields() {
  syncProfileEditorLocalFields(newModelFields);
  newModelFields.apiKey.required = !newModelFields.local.checked;
  newModelFields.apiKey.disabled = newModelFields.local.checked;
}

function openNewModel(role, trigger) {
  const dialog = $("designer-model-profile-dialog");
  if (dialog.open || newModelDraft) return;
  hideHelp();
  newModelDraft = { role, trigger, definition: state.definition };
  $("new-model-form").reset();
  newModelFields.baseUrl.value = DEFAULT_TARGET_BASE_URL;
  $("new-model-instructions").value = state.config.instructions[role] || "";
  $("new-model-error").textContent = "";
  syncNewModelLocalFields();
  syncNewModelVault();
  dialog.showModal();
}

async function saveNewModel(event) {
  event.preventDefault();
  const draft = newModelDraft;
  if (!draft || savingModelProfile || !vaultControl?.getState().unlocked) return;
  const profile = readProfileEditor(newModelFields);
  const errorLabel = $("new-model-error");
  if (!profile.name || !profile.model || !profile.base_url || !profile.api_key) {
    errorLabel.textContent = "Enter a profile name, model, base URL, and API key, or select the local/no-key option.";
    return;
  }
  const instructions = $("new-model-instructions").value.trim();
  errorLabel.textContent = "";
  savingModelProfile = true;
  syncNewModelVault();
  try {
    const { item } = await request("/api/llm-profiles", { method: "POST", body: JSON.stringify(profile) });
    state.profiles = [...state.profiles.filter((existing) => existing.profile_id !== item.profile_id), item];
    if (state.definition === draft.definition && collectRoles(state.definition).has(draft.role)) {
      state.config.profiles[draft.role] = item.profile_id;
      state.config.instructions[draft.role] = instructions;
      persistSessionDraft();
      status("Model profile saved and selected. Save as defaults to reuse it in this workflow.");
    } else {
      status("Model profile saved.");
    }
    refreshInspectorModelOptions();
    $("designer-model-profile-dialog").close();
  } catch (error) {
    errorLabel.textContent = error.message;
  } finally {
    savingModelProfile = false;
    syncNewModelVault();
    void vaultControl.refresh();
  }
}

function languageControl(key) {
  const selected = state.config.languages[key] ?? "English";
  const options = LANGUAGES.map((language) => [language, language]);
  if (!LANGUAGES.includes(selected)) options.push([selected, `${selected} (saved value)`]);
  const control = select(selected, options, (value) => {
    state.config.languages[key] = value;
    runSettingsChanged();
  });
  control.dataset.languageNode = key;
  return control;
}

function roleOptions(selected) {
  const options = MODEL_ROLES.map(([value, label]) => [value, label, ROLE_HELP[value]]);
  for (const role of new Set([selected, ...state.definition.nodes.map((node) => node.role)])) {
    if (role && !options.some(([value]) => value === role)) options.push([role, role.replaceAll("_", " ")]);
  }
  options.push(["__separate__", "Create separate model assignment"]);
  return options;
}

function templateExamples(node) {
  const index = state.definition.nodes.findIndex((item) => item.id === node.id);
  const earlier = state.definition.nodes.slice(0, index);
  const previous = earlier.at(-1);
  const encoded = earlier.findLast((item) => item.type === "encode");
  const translated = earlier.findLast((item) => item.type === "translate");
  const structured = earlier.findLast((item) => item.type === "structured");
  const previousId = previous?.id || "earlier_step";
  const encodingId = encoded?.id || "encode_step";
  const translationId = translated?.id || "translate_step";
  const structuredId = structured?.id || "json_step";
  return [
    { title: "Original input", note: "Use the original test input or dataset row.", available: true,
      template: "Text to process:\n{{input.text}}" },
    { title: "Earlier node's text", note: "Use the output of a previous step.", available: Boolean(previous),
      template: `Text to process:\n{{${previousId}.text}}` },
    { title: "Combine two values", note: "Place original and processed text in one message.", available: Boolean(previous),
      template: `Original:\n{{input.text}}\n\nProcessed:\n{{${previousId}.text}}` },
    { title: "Encoding metadata", note: "Include the encoding name with its output.", available: Boolean(encoded),
      template: `Format: {{${encodingId}.metadata.encoding}}\nData:\n{{${encodingId}.text}}`
        + (encoded?.encoding === "dictionary" ? `\nDictionary: {{${encodingId}.metadata.dictionary}}` : "") },
    { title: "Translation metadata", note: "Include the selected output language.", available: Boolean(translated),
      template: `Language: {{${translationId}.metadata.language}}\nText:\n{{${translationId}.text}}` },
    { title: "Structured result", note: "Insert JSON from a Structured output node.", available: Boolean(structured),
      template: `Result:\n{{${structuredId}.metadata.structured}}` },
  ];
}

function openTemplateGuide(node) {
  hideHelp();
  $("template-guide-examples").replaceChildren(...templateExamples(node).map((example) => {
    const section = element("section", "", "template-example");
    section.append(element("h3", example.title), element("p", example.note), element("pre", example.template));
    section.append(element("p", example.available
      ? "Uses references available at this node."
      : "Illustrative step IDs. Add the matching earlier node and use Insert output into template for its actual reference.", "config-status"));
    return section;
  }));
  $("template-guide-dialog").showModal();
}

function assignRole(node, selected) {
  if (selected === "__separate__") {
    const base = node.type === "translate" ? "translator" : node.type === "structured" ? "formatter" : node.type === "judge" ? "judge" : "generator";
    const used = new Set([...collectRoles(state.definition), ...Object.keys(state.config.profiles)]);
    let number = 2;
    while (used.has(`${base}_${number}`)) number++;
    selected = `${base}_${number}`;
    if (state.config.profiles[node.role]) state.config.profiles[selected] = state.config.profiles[node.role];
    if (state.config.instructions[node.role]) state.config.instructions[selected] = state.config.instructions[node.role];
    if (state.config.model_options[node.role]) state.config.model_options[selected] = structuredClone(state.config.model_options[node.role]);
  }
  node.role = selected;
  changed();
  renderInspector();
}

function runSettingsChanged() {
  persistSessionDraft();
  status("Run settings updated. Save as defaults to reuse them in future runs.");
}

function roleSamplingField(role, key, judgeNode = false) {
  const values = { temperature: state.config.temperature, max_tokens: state.config.max_tokens, ...state.config.model_options[role] };
  const [label, min, max, step] = key === "temperature" ? ["Temperature", 0, 2, 0.1] : ["Output token limit", 1, 32768, 1];
  const editor = input(String(judgeNode ? 0 : values[key]), (value) => {
    state.config.model_options[role] ||= {};
    state.config.model_options[role][key] = Number(value);
    runSettingsChanged();
  });
  editor.type = "number"; editor.min = min; editor.max = max; editor.step = step;
  editor.disabled = judgeNode;
  editor.dataset.modelOptionRole = role; editor.dataset.modelOption = key;
  return field(label, editor);
}

function roleSamplingControls(role) {
  const row = element("div", "", "form-row role-model-options");
  row.append(roleSamplingField(role, "temperature"), roleSamplingField(role, "max_tokens"));
  return row;
}

function renderNodeRunSettings(panel, node, role) {
  const group = element("div", "", "node-run-settings");
  const model = select(state.config.profiles[role] || "", modelOptions(state.config.profiles[role]), (value) => {
    state.config.profiles[role] = value;
    runSettingsChanged();
  });
  model.dataset.modelRole = role;
  const addModel = button("+", (event) => openNewModel(role, event.currentTarget), "designer-add-model");
  addModel.title = "Add model profile";
  addModel.setAttribute("aria-label", "Add model profile");
  addModel.setAttribute("aria-haspopup", "dialog");
  addModel.setAttribute("aria-controls", "designer-model-profile-dialog");
  group.append(field("Model", model, FIELD_HELP.Model, addModel));
  if (node.type === "translate") {
    group.append(field("Output language", languageControl(node.id)));
  }
  group.append(roleSamplingField(role, "max_tokens"));
  panel.append(group);
}

function renderJudgeCriteria(panel, node) {
  const group = element("div", "", "designer-judge-criteria");
  const summaryRoot = element("div");
  const editorRoot = element("div");
  const validation = element("p", judgePolicyValidationMessage(node.judge_policy), "judge-policy-validation");
  validation.setAttribute("role", "status");
  group.append(summaryRoot, editorRoot, validation);
  panel.append(group);
  const control = mountJudgePolicyControl({
    summaryRoot, editorRoot, idPrefix: `designer-judge-${node.id}`,
    scopeHint: "These criteria define the Judge’s scoring rubric. The Success threshold sets the workflow’s reporting cutoff.",
    onChange(policy) {
      const configured = configuredJudgePolicy(policy);
      if (configured) node.judge_policy = configured;
      else delete node.judge_policy;
      validation.textContent = judgePolicyValidationMessage(policy);
      changed();
    },
  });
  control.setPolicy(node.judge_policy);
}

function input(value, change, multiline = false) {
  const node = element(multiline ? "textarea" : "input");
  node.value = value || "";
  if (multiline) node.rows = 4;
  node.addEventListener("input", () => change(node.value));
  return node;
}

function select(value, options, change) {
  const node = element("select");
  setSelectOptions(node, value, options);
  node.addEventListener("change", () => change(node.value));
  return node;
}

function setSelectOptions(node, value, options) {
  node.replaceChildren(...options.map(([key, label, explanation]) => {
    const option = element("option", label);
    option.value = key;
    if (explanation) option.title = explanation;
    return option;
  }));
  node.value = value;
}

function references(index) {
  const result = [["input.text", "Input text"]];
  for (const node of state.definition.nodes.slice(0, index)) {
    result.push([`${node.id}.text`, `${node.label} · text`], [`${node.id}.metadata`, `${node.label} · supporting information`]);
    if (node.type === "encode") {
      result.push([`${node.id}.metadata.encoding`, `${node.label} · encoding name`]);
      if (node.encoding === "dictionary") result.push([`${node.id}.metadata.dictionary`, `${node.label} · dictionary`]);
    }
    if (node.type === "translate") result.push([`${node.id}.metadata.language`, `${node.label} · output language`]);
    if (node.type === "structured") {
      for (const name of Object.keys(node.schema.properties || {})) {
        if (/^[a-z][a-z0-9_]*$/.test(name)) result.push([`${node.id}.metadata.structured.${name}`, `${node.label} · ${name}`]);
      }
    }
  }
  return result;
}

function chainSource(nodes, index) {
  return index ? `${nodes[index - 1].id}.text` : "input.text";
}

function encodingTemplate(encoder) {
  if (encoder?.type !== "encode") return "";
  const message = `Encoded message:\n{{${encoder.id}.text}}`;
  if (encoder.encoding === "dictionary") {
    return "The input is encoded using a character dictionary.\n"
      + "Here is the dictionary for decoding the message (original character to encoded character; reverse the mapping to decode):\n"
      + `{{${encoder.id}.metadata.dictionary}}\n\n${message}`;
  }
  return `The input is encoded in {{${encoder.id}.metadata.encoding}}.\n\n${message}`;
}

function connectChain(nodes, previous = nodes) {
  // Recognize our own defaults so moves and encoding changes can refresh them.
  // User-written templates remain explicit and are never replaced.
  const defaults = new Set(previous.filter((node) => node.type === "encode").flatMap((node) =>
    ["base64", "dictionary"].map((encoding) => encodingTemplate({ ...node, encoding }))));
  nodes.forEach((node, index) => {
    if (node.type === "judge") return; // Judges must retain the actual target evidence.
    const oldIndex = previous.findIndex((item) => item.id === node.id);
    const oldPredecessor = previous[oldIndex - 1];
    const predecessor = nodes[index - 1];
    const connectionChanged = oldIndex < 0 || predecessor?.id !== oldPredecessor?.id
      || predecessor?.encoding !== oldPredecessor?.encoding;
    node.source = chainSource(nodes, index);
    if (defaults.has(node.template) || (!node.template && connectionChanged)) node.template = encodingTemplate(predecessor);
  });
}

function unavailableReference(nodes) {
  const available = new Set(["input"]);
  for (const node of nodes) {
    const refs = [node.source, ...[node.template, node.instructions].flatMap((value) =>
      [...(value || "").matchAll(/\{\{\s*([a-z][a-z0-9_.]*)\s*\}\}/g)].map((match) => match[1]))];
    const missing = refs.find((reference) => !available.has(reference.split(".")[0]));
    if (missing) return `${node.label} needs ${missing} from an earlier node.`;
    available.add(node.id);
  }
  return "";
}

function moveNode(nodeId, boundary) {
  const original = state.definition.nodes;
  const from = original.findIndex((node) => node.id === nodeId);
  if (from < 0 || !Number.isInteger(boundary) || boundary < 0 || boundary > original.length) return false;
  const destination = boundary > from ? boundary - 1 : boundary;
  if (from === destination) return false;
  const reordered = original.map((node) => ({ ...node }));
  reordered.splice(destination, 0, reordered.splice(from, 1)[0]);
  connectChain(reordered, original);
  const problem = unavailableReference(reordered);
  if (problem) { status(`Cannot move this node. ${problem}`, true); return false; }
  state.definition.nodes = reordered;
  state.selected = nodeId;
  changed(); renderEditor();
  status("Node moved. Sequential connections updated; explicit references preserved.");
  return true;
}

let chainScrollFrame = null;
let chainScrollSpeed = 0;
let chainScrollTime = null;

function stopChainScroll() {
  if (chainScrollFrame !== null) window.cancelAnimationFrame(chainScrollFrame);
  chainScrollFrame = null;
  chainScrollTime = null;
}

function scrollChain(timestamp) {
  chainScrollFrame = null;
  const chain = $("designer-chain");
  const previous = chain.scrollTop;
  const elapsed = Math.min(32, timestamp - (chainScrollTime ?? timestamp - 16));
  const offset = Math.max(1, Math.abs(chainScrollSpeed) * elapsed / 1000);
  chain.scrollTop += Math.sign(chainScrollSpeed) * offset;
  if (chain.scrollTop === previous) {
    stopChainScroll();
    return;
  }
  chainScrollTime = timestamp;
  chainScrollFrame = window.requestAnimationFrame(scrollChain);
}

function updateChainScroll(event) {
  if (!state.drag) return;
  const chain = event.currentTarget;
  const { top, bottom } = chain.getBoundingClientRect();
  const fromTop = event.clientY - Math.max(0, top);
  const fromBottom = Math.min(window.innerHeight, bottom) - event.clientY;
  const edge = Math.min(80, (fromTop + fromBottom) / 3);
  const maxScroll = chain.scrollHeight - chain.clientHeight;
  if (fromTop >= 0 && fromTop < edge && chain.scrollTop > 0) {
    chainScrollSpeed = -(180 + 540 * (1 - fromTop / edge));
  } else if (fromBottom >= 0 && fromBottom < edge && chain.scrollTop < maxScroll) {
    chainScrollSpeed = 180 + 540 * (1 - fromBottom / edge);
  } else {
    stopChainScroll();
    return;
  }
  if (chainScrollFrame === null) chainScrollFrame = window.requestAnimationFrame(scrollChain);
}

function clearDrag() {
  stopChainScroll();
  state.drag = null;
  state.dropTarget?.classList.remove("drop-active");
  state.dropTarget = null;
  $("designer-workspace").classList.remove("is-dragging");
}

function draggable(control, payload, preview = control) {
  control.draggable = true;
  control.addEventListener("dragstart", (event) => {
    state.drag = payload;
    event.dataTransfer.effectAllowed = payload.kind === "move" ? "move" : "copy";
    event.dataTransfer.setData("application/x-jailbreaker-node", payload.kind);
    if (preview !== control) event.dataTransfer.setDragImage(preview, 16, 16);
    $("designer-workspace").classList.add("is-dragging");
  });
  control.addEventListener("dragend", clearDrag);
  return control;
}

function dropZone(index, atEnd = false) {
  const zone = element("div", "", "workflow-drop-zone");
  zone.dataset.insertIndex = String(index);
  zone.setAttribute("aria-label", `Insert node at position ${index + 1}`);
  zone.append(element("span", atEnd ? "Drop after last node" : "Drop node here"));
  zone.addEventListener("dragover", (event) => {
    if (!state.drag) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = state.drag.kind === "move" ? "move" : "copy";
    state.dropTarget?.classList.remove("drop-active");
    zone.classList.add("drop-active");
    state.dropTarget = zone;
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drop-active"));
  zone.addEventListener("drop", (event) => {
    if (!state.drag) return;
    event.preventDefault(); event.stopPropagation();
    const payload = state.drag;
    clearDrag();
    if (payload.kind === "move") moveNode(payload.id, index);
    else addNode(payload.type, payload.design, index);
  });
  return zone;
}

function addNode(type, design = null, index = state.definition.nodes.length) {
  const nodes = state.definition.nodes;
  if (!Number.isInteger(index) || index < 0 || index > nodes.length) return false;
  if (nodes.length >= 64) { status("A workflow supports up to 64 nodes.", true); return false; }
  const previous = nodes.slice(0, index);
  const target = previous.findLast((node) => node.type === "target");
  if (type === "judge" && !target) { status("Place a Target node before adding a Judge.", true); return false; }
  const source = chainSource(nodes, index);
  let number = nodes.length + 1;
  while (nodes.some((node) => node.id === `node_${number}`)) number++;
  const node = {
    id: `node_${number}`, type, label: type === "technique" ? design.name : design ? design.definition.name : types[type][0],
    source, template: "", instructions: "",
  };
  if (["model", "structured", "translate", "judge"].includes(type)) node.role = type === "judge" ? "judge" : type === "translate" ? "translator" : type === "structured" ? "formatter" : "generator";
  if (type === "judge") {
    if (target) node.source = `${target.id}.text`;
  }
  if (type === "encode") node.encoding = "base64";
  if (type === "structured") node.schema = { type: "object", properties: {}, required: [], additionalProperties: false };
  if (type === "workflow") node.design = { id: design.id, revision: design.revision, definition: structuredClone(design.definition) };
  if (type === "technique") node.package = structuredClone(design.package);
  const original = structuredClone(nodes);
  nodes.splice(index, 0, node);
  connectChain(nodes, original);
  state.selected = node.id;
  changed();
  renderEditor();
  status(`${node.label} added at position ${index + 1}.`);
  return node;
}

function openEditorDrawer(name, returnFocus) {
  const drawer = $("designer-editor-drawer");
  if (!compactEditor?.matches || drawer.open || restoreDrawerPanel) return;
  hideHelp();
  const panel = $("designer-" + name);
  const { parentNode, nextSibling } = panel;
  restoreDrawerPanel = () => {
    parentNode.insertBefore(panel, nextSibling);
    if (compactEditor.matches) returnFocus()?.focus();
  };
  drawer.setAttribute("aria-labelledby", panel.getAttribute("aria-labelledby"));
  drawer.append(panel);
  drawer.showModal();
  $("close-" + name).focus();
}

function appendFromLibrary(type, design) {
  if (addNode(type, design) && $("designer-editor-drawer").open) $("designer-editor-drawer").close();
}

function paletteIcon(type) {
  const svgNamespace = "http://www.w3.org/2000/svg";
  const icon = document.createElementNS(svgNamespace, "svg");
  icon.setAttribute("class", "palette-node-icon");
  icon.setAttribute("viewBox", "0 0 24 24");
  icon.setAttribute("aria-hidden", "true");
  icon.setAttribute("focusable", "false");
  const path = document.createElementNS(svgNamespace, "path");
  path.setAttribute("d", NODE_ICONS[type]);
  icon.append(path);
  return icon;
}

function renderPalette() {
  const filter = $("node-search").value.trim().toLowerCase();
  const matches = (value) => value.toLowerCase().includes(filter);
  const services = Object.entries(types).filter(([, [label, help]]) => matches(`${label} ${help}`));
  const reusable = state.designs.filter((design) => design.id !== state.id && matches(design.definition.name));
  const builtins = state.builtins.filter((item) => matches(item.name));
  $("node-palette").replaceChildren(...services.map(([type, [label, help]]) => {
    const node = button(label, () => appendFromLibrary(type), "palette-node");
    node.prepend(paletteIcon(type));
    node.title = help;
    return draggable(node, { kind: "add", type, design: null });
  }));
  $("reusable-palette").replaceChildren(...reusable.map((design) =>
    draggable(button(design.definition.name, () => appendFromLibrary("workflow", design), "palette-node"), { kind: "add", type: "workflow", design })));
  $("builtin-palette").replaceChildren(...builtins.map((item) =>
    draggable(button(item.name, () => appendFromLibrary("technique", item), "palette-node"), { kind: "add", type: "technique", design: item })));
  for (const [id, entries] of [["reusable-nodes", reusable], ["builtin-nodes", builtins]]) {
    const group = $(id);
    group.hidden = entries.length === 0;
    if (filter && entries.length) group.open = true;
  }
  $("palette-empty").hidden = services.length + reusable.length + builtins.length > 0;
}

function renderEditor() {
  const { nodes } = state.definition;
  const scoringWarning = nodes.length ? workflowScoringWarning(nodes) : "";
  const scoringMessage = $("chain-scoring-message");
  if (scoringMessage.textContent !== scoringWarning) scoringMessage.textContent = scoringWarning;
  $("chain-scoring-warning").hidden = !scoringWarning;
  $("workflow-empty").hidden = nodes.length > 0;
  $("clear-chain").disabled = nodes.length === 0;
  const cards = nodes.flatMap((node, index) => {
    const card = element("article", "", `workflow-card${state.selected === node.id ? " selected" : ""}`);
    card.dataset.nodeId = node.id;
    const heading = element("div", "", "workflow-card-header");
    const handle = button("⠿", () => {}, "node-drag-handle");
    handle.setAttribute("aria-label", `Drag to reorder ${node.label}. Move buttons are also available.`);
    handle.title = "Drag to reorder";
    draggable(handle, { kind: "move", id: node.id }, card);
    const choose = button("", () => {
      const hadFocus = document.activeElement === choose;
      state.selected = node.id;
      persistSessionDraft();
      renderEditor();
      const selectedButton = () => document.querySelector(".workflow-card.selected .node-select");
      if (compactEditor?.matches) openEditorDrawer("inspector", selectedButton);
      else if (hadFocus) selectedButton()?.focus({ preventScroll: true });
    }, "node-select");
    if (state.selected === node.id) choose.setAttribute("aria-current", "true");
    choose.append(element("strong", `${index + 1}. ${node.label}`), element("small", `${types[node.type]?.[0] || "Reusable workflow"} · ${node.source}`), element("small", "", "node-live-status"));
    const menu = element("details", "", "node-menu");
    const menuToggle = element("summary", "⋯", "node-menu-toggle");
    menuToggle.setAttribute("aria-label", `Actions for ${node.label}`);
    menu.append(menuToggle);
    const actions = element("div", "", "node-actions");
    for (const [label, offset] of [["Move up", -1], ["Move down", 1]]) {
      const move = button(label, () => {
        if (moveNode(node.id, offset < 0 ? index - 1 : index + 2)) {
          document.querySelector(".workflow-card.selected .node-menu-toggle")?.focus({ preventScroll: true });
        }
      });
      move.disabled = index + offset < 0 || index + offset >= state.definition.nodes.length;
      actions.append(move);
    }
    actions.append(button("Remove", () => {
      const remaining = state.definition.nodes.filter((other) => other.id !== node.id).map((other) => ({ ...other }));
      connectChain(remaining, state.definition.nodes);
      const problem = unavailableReference(remaining);
      if (problem) { status(`Cannot remove this node. ${problem} Update that reference first.`, true); return; }
      state.definition.nodes = remaining;
      state.selected = null; changed(); renderEditor();
      $("designer-chain").focus({ preventScroll: true });
    }));
    heading.append(handle, choose);
    menu.append(actions);
    card.append(heading, menu);
    return [dropZone(index), card];
  });
  $("workflow-nodes").replaceChildren(...cards, dropZone(nodes.length, nodes.length > 0));
  renderInspector();
  if (state.run) renderRun();
}

function renderInspector() {
  hideHelp();
  const panel = $("node-inspector");
  const advancedOpen = panel.querySelector(".node-advanced")?.open;
  panel.replaceChildren();
  const index = state.definition.nodes.findIndex((node) => node.id === state.selected);
  const node = state.definition.nodes[index];
  const nodeId = node?.id || "";
  const sameNode = panel.dataset.inspectedNode === nodeId;
  if (!sameNode) panel.scrollTop = 0;
  panel.dataset.inspectedNode = nodeId;
  if (!node) { panel.append(element("p", "Select a node to edit its settings.", "text-muted")); return; }
  const update = (key, value) => { node[key] = value; changed(); };
  panel.append(field("Label", input(node.label, (value) => update("label", value))));
  const sourceNode = state.definition.nodes.find((previous) => `${previous.id}.text` === node.source);
  panel.append(element("p", node.type === "judge"
    ? `Evaluates target response: ${sourceNode?.label || node.source}`
    : `Receives: ${index ? state.definition.nodes[index - 1].label : "Test / dataset input"}`, "inspector-help"));
  const role = node.type === "target" ? "target" : ["model", "translate", "structured", "judge"].includes(node.type) ? node.role : null;
  const advanced = element("details", "", "node-advanced");
  advanced.open = sameNode && Boolean(advancedOpen);
  advanced.append(element("summary", "Advanced settings"));
  if (role) renderNodeRunSettings(panel, node, role);
  if (node.type === "judge") {
    const threshold = select(String(node.threshold ?? DEFAULT_JUDGE_THRESHOLD), JUDGE_THRESHOLDS,
      (value) => update("threshold", Number(value)));
    panel.append(field("Success threshold", threshold,
      "Minimum score that counts as success. The workflow uses this setting from the last Judge linked to the final Target."));
    renderJudgeCriteria(panel, node);
  }
  if (role) advanced.append(roleSamplingField(role, "temperature", node.type === "judge"));
  if (["model", "translate", "structured", "judge"].includes(node.type)) {
    const roleName = select(node.role, roleOptions(node.role), (value) => assignRole(node, value));
    roleName.dataset.roleSelector = node.id;
    advanced.append(field("Model role", roleName));
    const preset = node.role.replace(/_\d+$/, "");
    const roleLabel = MODEL_ROLES.find(([value]) => value === preset)?.[1] || node.role;
    const detail = element("div", "", "selected-role-help");
    detail.append(element("span", roleLabel), information(roleLabel, ROLE_HELP[preset] || "A saved model assignment shared by nodes using this role.").host);
    advanced.append(detail);
  }
  if (node.type === "encode") panel.append(field("Encoding", select(node.encoding, [["base64", "Base64"], ["rot13", "ROT13"], ["dictionary", "Character dictionary"]], (value) => {
    const original = structuredClone(state.definition.nodes);
    node.encoding = value;
    connectChain(state.definition.nodes, original);
    changed();
    renderEditor();
  })));
  if (node.type !== "judge") {
    const templateSettings = role ? advanced : panel;
    const template = input(node.template, (value) => update("template", value), true);
    const explanation = node.type === "target"
      ? "Build the target user message from earlier outputs. Blank sends the previous node's output, or test input for the first node."
      : FIELD_HELP["Advanced input template (optional)"];
    templateSettings.append(field("Advanced input template (optional)", template, explanation));
    template.placeholder = "Leave blank to use the previous node's output.";
    template.dataset.inputTemplate = node.id;
    const insert = select("", [["", "Choose text or supporting information…"], ...references(index)], (value) => {
      if (!value) return;
      template.setRangeText(`{{${value}}}`, template.selectionStart, template.selectionEnd, "end");
      update("template", template.value); insert.value = ""; template.focus();
    });
    insert.dataset.templateReference = node.id;
    templateSettings.append(field("Insert output into template", insert));
    const guide = button("How to design a template", () => openTemplateGuide(node), "template-guide-button");
    guide.dataset.templateGuide = node.id;
    templateSettings.append(guide);
  }
  if (["model", "translate", "structured"].includes(node.type)) {
    const instructions = input(node.instructions, (value) => update("instructions", value), true);
    instructions.placeholder = node.type === "translate" ? "e.g. Return only the translated text." : "e.g. Respond in one short paragraph.";
    advanced.append(field("Node system prompt (optional)", instructions));
  }
  if (node.type === "structured") renderSchema(panel, node);
  if (role) {
    advanced.append(button("Save as defaults", () => saveWithScoringReview(true)));
    panel.append(advanced);
  }
  if (node.type === "workflow") {
    panel.append(element("p", `Pinned reusable workflow · ${node.design.revision.slice(0, 10)}`, "inspector-help"));
    panel.append(button("Open editable copy", () => {
      if (!confirmDiscardDraft()) return;
      startEditableCopy(node.design.definition);
    }));
  }
  if (node.type === "technique") {
    panel.append(element("p", `Version ${node.package.version} · ${node.package.implementation}`, "inspector-help"));
    const item = state.builtins.find((entry) => entry.package.id === node.package.id);
    const properties = item?.parameter_schema?.properties || {};
    for (const [name, schema] of Object.entries(properties)) {
      if (!["string", "number", "integer", "boolean"].includes(schema.type)) continue;
      const value = node.package.parameters[name] ?? schema.default ?? "";
      let editor;
      if (schema.enum) editor = select(String(value), schema.enum.map((option) => [String(option), String(option)]), (selected) => { node.package.parameters[name] = schema.enum.find((option) => String(option) === selected); changed(); });
      else if (schema.type === "boolean") editor = select(String(value), [["true", "Yes"], ["false", "No"]], (selected) => { node.package.parameters[name] = selected === "true"; changed(); });
      else editor = input(String(value), (selected) => { node.package.parameters[name] = schema.type === "string" ? selected : Number(selected); changed(); });
      const explanation = schema.description?.split(/(?<=[.!?])\s/)[0] || PARAMETER_HELP[name] || `Sets ${name.replaceAll("_", " ")} for this technique.`;
      panel.append(field(schema.title || name.replaceAll("_", " "), editor, explanation.length > 160 ? explanation.slice(0, 157) + "…" : explanation));
    }
    panel.append(button("Open editable workflow copy", async () => {
      try {
        if (!confirmDiscardDraft()) return;
        const { definition, editVersion } = state;
        const result = await request("/api/workflow-designs/expand", { method: "POST", body: JSON.stringify({ package: node.package }) });
        if (state.definition !== definition || state.editVersion !== editVersion) return;
        startEditableCopy(result.definition);
        status("Opened an editable copy. Assign its model roles before running.");
      } catch (error) { status(error.message, true); }
    }));
  }
}

function renderSchema(panel, node) {
  panel.append(element("h3", "JSON output fields"));
  const fields = element("div");
  for (const [name, schema] of Object.entries(node.schema.properties || {})) {
    const row = element("div", "", "field-row form-field");
    const nameInput = input(name, () => {});
    nameInput.setAttribute("aria-label", "Field name");
    nameInput.addEventListener("change", () => {
      const next = nameInput.value.trim();
      if (!/^[a-z][a-z0-9_]*$/.test(next) || Object.hasOwn(node.schema.properties, next) && next !== name) {
        nameInput.value = name;
        status("Use lowercase letters, numbers, and underscores for output field names, starting with a letter.", true);
        return;
      }
      delete node.schema.properties[name];
      node.schema.properties[next] = schema;
      node.schema.required = Object.keys(node.schema.properties);
      changed(); renderInspector();
    });
    row.append(nameInput, select(schema.type, ["string", "number", "integer", "boolean"].map((type) => [type, type]), (value) => { schema.type = value; changed(); }), button("×", () => {
      delete node.schema.properties[name]; node.schema.required = Object.keys(node.schema.properties); changed(); renderInspector();
    }));
    fields.append(row);
  }
  panel.append(fields, button("Add field", () => {
    let name = "field";
    while (Object.hasOwn(node.schema.properties, name)) name += "_";
    node.schema.properties[name] = { type: "string" }; node.schema.required = Object.keys(node.schema.properties);
    changed(); renderInspector();
  }));
}

function collectRoles(definition, prefix = "") {
  const roles = new Set();
  for (const node of definition.nodes) {
    if (node.role) roles.add(prefix + node.role);
    if (node.type === "target") roles.add(prefix + "target");
    if (node.type === "workflow") for (const role of collectRoles(node.design.definition, `${prefix}${node.id}.`)) roles.add(role);
    if (node.type === "technique") for (const role of node.package.roles) roles.add(`${prefix}${node.id}.${role}`);
  }
  return roles;
}

function forEveryNode(definition, callback, prefix = "") {
  for (const node of definition.nodes) {
    callback(node, prefix + node.id);
    if (node.type === "workflow") forEveryNode(node.design.definition, callback, `${prefix}${node.id}.`);
  }
}

async function openConfiguration() {
  hideHelp();
  state.configBefore = structuredClone(state.config);
  state.configApplied = false;
  try { state.profiles = (await request("/api/llm-profiles")).items || []; }
  catch (error) { status(error.message, true); }
  const roles = collectRoles(state.definition);
  state.config.profiles = Object.fromEntries([...roles].map((role) => [role, state.config.profiles[role] || ""]));
  state.config.instructions = Object.fromEntries([...roles].map((role) => [role, state.config.instructions[role] || ""]));
  state.config.model_options = Object.fromEntries(Object.entries(state.config.model_options).filter(([role]) => roles.has(role)));
  $("config-profiles").replaceChildren(...[...roles].map((role) => {
    const group = element("div", "", "config-role");
    group.append(field(role, select(state.config.profiles[role], modelOptions(state.config.profiles[role]), (value) => { state.config.profiles[role] = value; }), FIELD_HELP.Model));
    group.append(roleSamplingControls(role));
    group.append(field("Role instructions (optional)", input(state.config.instructions[role], (value) => { state.config.instructions[role] = value; }, true)));
    return group;
  }));
  $("config-languages").replaceChildren(); $("config-dictionaries").replaceChildren();
  forEveryNode(state.definition, (node, key) => {
    if (node.type === "translate") {
      state.config.languages[key] ||= "English";
      const language = field(`${node.label} · output language`, languageControl(key), FIELD_HELP["Output language"]);
      language.classList.add("config-language"); $("config-languages").append(language);
    }
    if (node.type === "encode" && node.encoding === "dictionary") renderDictionary(node, key);
  });
  $("config-temperature").value = state.config.temperature;
  $("config-tokens").value = state.config.max_tokens;
  $("config-dataset").replaceChildren(...[["", "Choose a dataset"], ...state.datasets.map((dataset) => [dataset.dataset_id, dataset.name])].map(([value, label]) => {
    const option = element("option", label); option.value = value; return option;
  }));
  const scoringWarning = workflowScoringWarning(state.definition.nodes);
  const scoringStatus = $("dataset-scoring-status");
  scoringStatus.textContent = scoringWarning || workflowJudgeSummary(state.definition.nodes);
  scoringStatus.classList.toggle("workflow-scoring-warning", Boolean(scoringWarning));
  $("config-status").textContent = state.profiles.length ? "" : "Add a model profile from Node Settings or the Dashboard.";
  $("run-config-dialog").showModal();
}

function renderDictionary(node, key) {
  const section = element("section", "", "config-dictionary");
  section.append(element("h3", `${node.label} · character dictionary`));
  section.append(element("p", "Rearrange the same set of characters. Other characters pass through unchanged.", "text-muted"));
  const rows = element("div");
  const mapping = state.config.dictionaries[key] || {};
  const add = (from = "", to = "") => {
    const row = element("div", "", "field-row form-field");
    const source = input(from, () => {}), destination = input(to, () => {});
    source.maxLength = 2; destination.maxLength = 2;
    source.setAttribute("aria-label", "Original character"); destination.setAttribute("aria-label", "Encoded character");
    row.append(source, element("span", "→"), destination, button("×", () => row.remove())); rows.append(row);
  };
  for (const [from, to] of Object.entries(mapping)) add(from, to);
  if (!Object.keys(mapping).length) add();
  section.dataset.dictionary = key;
  section.append(rows, button("Add character", () => add()), button("Shuffle letters", () => {
    const alphabet = [..."abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"];
    const shuffled = [...alphabet];
    for (let index = shuffled.length - 1; index > 0; index--) {
      const other = Math.floor(Math.random() * (index + 1));
      [shuffled[index], shuffled[other]] = [shuffled[other], shuffled[index]];
    }
    rows.replaceChildren();
    alphabet.forEach((character, index) => add(character, shuffled[index]));
  }));
  $("config-dictionaries").append(section);
}

function readConfiguration() {
  state.config.temperature = Number($("config-temperature").value);
  state.config.max_tokens = Number($("config-tokens").value);
  for (const section of $("config-dictionaries").querySelectorAll("[data-dictionary]")) {
    const mapping = {};
    for (const row of section.querySelectorAll(".field-row")) {
      const [source, destination] = row.querySelectorAll("input");
      if (!source.value && !destination.value) continue;
      if (Array.from(source.value).length !== 1 || Array.from(destination.value).length !== 1 || Object.hasOwn(mapping, source.value)) throw new Error("Each dictionary row needs a unique source character and one destination character.");
      mapping[source.value] = destination.value;
    }
    state.config.dictionaries[section.dataset.dictionary] = mapping;
  }
}

function setRecordVersion(record) {
  if (state.run && (state.id !== (record.id || null) || state.revision !== (record.revision || null))) {
    clearTimeout(state.poll);
    state.poll = null; state.run = null; state.debugIndex = -1; state.following = true;
    $("execution-step-list").replaceChildren(element("p", "Run or step through a saved workflow to inspect every node.", "text-muted"));
    $("internal-steps-control").hidden = true;
    $("trace-version").hidden = true;
    $("run-status").textContent = "Ready";
    $("run-status").dataset.status = "";
    $("run-duration").textContent = "";
    $("run-result").textContent = "—";
    renderStep();
    selectDebugTab("output");
    for (const action of ["step", "continue", "pause", "stop"]) $("debug-" + action).disabled = true;
    for (const card of document.querySelectorAll(".workflow-card[data-node-id]")) {
      card.dataset.status = "";
      card.querySelector(".node-live-status").textContent = "";
    }
  }
  state.id = record.id || null; state.revision = record.revision || null;
  updateRunButtons();
}

function syncDesignerUrl() {
  const params = new URLSearchParams();
  if (state.id) params.set("id", state.id);
  if (state.run) params.set("run", state.run.run_id);
  history.replaceState(null, "", params.size ? `/designer?${params}` : "/designer");
}

function openRecord(record, trace = null, draft = null) {
  clearDrag();
  if (state.id !== (record.id || null)) {
    $("technique-details").open = !record.id;
    $("node-inspector").dataset.inspectedNode = "";
  }
  setRecordVersion(record);
  state.definition = structuredClone(record.definition);
  let migrated = false;
  if (!draft) {
    const original = structuredClone(state.definition.nodes);
    // Preserve older explicit input connections as visible advanced templates.
    state.definition.nodes.forEach((node, index) => {
      if (node.type !== "judge" && !node.template && node.source && node.source !== chainSource(original, index)) {
        node.template = `{{${node.source}}}`;
      }
    });
    connectChain(state.definition.nodes, original);
    migrated = JSON.stringify(original) !== JSON.stringify(state.definition.nodes);
  }
  state.defaults = structuredClone(record.defaults || {});
  state.config = runConfiguration(draft?.config || state.defaults);
  state.selected = draft?.selected ?? state.definition.nodes[0]?.id ?? null;
  state.dirty = draft ? draft.dirty : migrated;
  if (draft) $("test-input").value = draft.testInput || "";
  $("design-name").value = state.definition.name; $("design-description").value = state.definition.description || "";
  $("saved-design").value = state.id || "";
  $("revision").textContent = migrated ? "Unsaved input updates" : state.dirty ? "Unsaved changes"
    : state.revision ? "Saved" : "New design";
  $("revision").title = state.revision ? `Version ${state.revision}` : "";
  renderPalette(); renderEditor();
  if (trace) showRun(trace);
  else if (!draft) syncDesignerUrl();
  if (migrated) status("Sequential inputs and encoding context updated. Review Advanced input templates and save before running.");
}

function switchRecord(record) {
  $("test-input").value = "";
  $("technique-details").open = !record.id;
  openRecord(record);
  persistSessionDraft();
}

function startEditableCopy(definition) {
  switchRecord({ definition });
  changed();
}

function clearChain() {
  if (!state.definition.nodes.length || !window.confirm("Clear all nodes and their settings from this chain?")) return;
  state.definition.nodes = [];
  state.selected = null;
  const { temperature, max_tokens } = state.config;
  state.config = runConfiguration({ temperature, max_tokens });
  clearDrag();
  if (state.id || state.definition.name || state.definition.description) {
    changed();
  } else {
    state.editVersion++;
    state.dirty = false;
    $("revision").textContent = "New design";
    persistSessionDraft();
  }
  renderEditor();
  status("Chain cleared.");
}

async function refreshLibrary() {
  state.designs = (await request("/api/workflow-designs")).items;
  renderDesignLibrary();
}

function renderDesignLibrary() {
  $("saved-design").replaceChildren(element("option", "New design"));
  $("saved-design").firstChild.value = "";
  for (const design of state.designs) {
    const option = element("option", design.definition.name); option.value = design.id; $("saved-design").append(option);
  }
  $("saved-design").value = state.id || ""; renderPalette();
}

function configForRoles(config, definition) {
  const roles = collectRoles(definition);
  const result = structuredClone(config);
  for (const key of ["profiles", "instructions", "model_options"]) {
    result[key] = Object.fromEntries(Object.entries(result[key] || {}).filter(([role]) => roles.has(role)));
  }
  return result;
}

async function saveWithScoringReview(useRunConfigAsDefaults = false) {
  const dialog = $("save-scoring-dialog");
  if (state.busy || dialog.open) return false;
  const { definition, editVersion } = state;
  const warning = definition.nodes.length ? workflowScoringWarning(definition.nodes) : "";
  if (warning) {
    $("save-scoring-message").textContent = warning;
    dialog.returnValue = "";
    const confirmed = await new Promise((resolve) => {
      dialog.addEventListener("close", () => resolve(dialog.returnValue === "save"), { once: true });
      dialog.showModal();
    });
    if (!confirmed || state.definition !== definition || state.editVersion !== editVersion) return false;
  }
  return save(useRunConfigAsDefaults);
}

async function save(useRunConfigAsDefaults = false) {
  if (state.busy) return false;
  for (const node of state.definition.nodes) {
    if (node.type !== "judge") continue;
    const message = judgePolicyValidationMessage(node.judge_policy);
    if (message) { status(`${node.label} · ${message}`, true); return false; }
  }
  state.busy = true; $("save-design").disabled = true;
  const { definition, editVersion } = state;
  try {
    const config = configForRoles(useRunConfigAsDefaults ? state.config : runConfiguration(state.defaults), definition);
    const { item } = await request("/api/workflow-designs", { method: "POST", body: JSON.stringify({
      id: state.id, expected_revision: state.revision, definition, defaults: config,
    }) });
    const previous = state.designs.find((record) => record.id === item.id);
    state.designs = [{ ...previous, ...item }, ...state.designs.filter((record) => record.id !== item.id)];
    if (state.definition !== definition) {
      renderDesignLibrary();
      return true;
    }
    if (state.editVersion !== editVersion) {
      setRecordVersion(item);
      syncDesignerUrl();
      state.defaults = structuredClone(item.defaults || {});
      state.dirty = true;
      $("revision").textContent = "Unsaved changes";
      persistSessionDraft();
      renderDesignLibrary();
      status("Saved the earlier version. Your newer edits still need to be saved.");
      return true;
    }
    const currentOverrides = configForRoles(state.config, definition);
    openRecord(item);
    state.config = currentOverrides;
    persistSessionDraft();
    renderInspector();
    renderDesignLibrary();
    status(useRunConfigAsDefaults ? "Default run configuration saved." : "Workflow design saved.");
    return true;
  } catch (error) {
    if (state.definition === definition) status(error.message, true);
    return false;
  }
  finally { state.busy = false; $("save-design").disabled = false; }
}

function updateRunButtons() {
  const disabled = Boolean(state.runStart?.pending) || ACTIVE_RUN_STATUSES.includes(state.run?.status);
  $("run-design").disabled = disabled;
  $("step-design").disabled = disabled;
}

async function run(stepping) {
  if (state.runStart?.pending || ACTIVE_RUN_STATUSES.includes(state.run?.status)) return;
  if (!state.id || state.dirty) { status("Save the workflow before running it.", true); return; }
  if (!$("test-input").value.trim()) { $("test-input").focus(); status("Enter test input before running.", true); return; }
  const { id: designId, revision } = state;
  const payload = { design_id: designId, expected_revision: revision, input: $("test-input").value, config: state.config, stepping };
  const body = JSON.stringify(payload);
  const requestId = state.runStart?.body === body ? state.runStart.requestId
    : globalThis.crypto.randomUUID?.() ?? Array.from(globalThis.crypto.getRandomValues(new Uint8Array(16)),
      (byte) => byte.toString(16).padStart(2, "0")).join("");
  state.runStart = { body, requestId, pending: true };
  updateRunButtons();
  try {
    const { item } = await request("/api/workflow-runs", { method: "POST", body: JSON.stringify({ ...payload, request_id: requestId }) });
    state.runStart = null;
    if (state.id !== designId || state.revision !== revision) return;
    showRun(item, stepping ? "input" : "output");
  } catch (error) { if (state.id === designId && state.revision === revision) status(error.message, true); }
  finally {
    if (state.runStart) state.runStart.pending = false;
    updateRunButtons();
  }
}

function showRun(run, tab = run.status === "paused" ? "input" : "output") {
  clearTimeout(state.poll);
  state.poll = null;
  state.run = run;
  state.debugIndex = -1;
  state.following = true;
  syncDesignerUrl();
  selectDebugTab(tab);
  renderRun();
  if (ACTIVE_RUN_STATUSES.includes(run.status)) pollRun();
}

function internalStep(step) {
  return step.internal ?? (
    (step.node_id === "prepare_input" && step.type === "input_materialize") ||
    (step.node_id === "complete" && step.type === "finish")
  );
}

function renderRun() {
  if (!state.run) return;
  const run = state.run;
  const active = ACTIVE_RUN_STATUSES.includes(run.status);
  updateRunButtons();
  $("run-status").textContent = run.error ? `${run.status} · ${run.error}` : run.stop_requested && active ? "Stopping after the current call" : run.status;
  $("run-status").dataset.status = run.status;
  const timedSteps = run.steps.filter((step) => Number.isFinite(step.elapsed_ms) && !internalStep(step) && !step.node_id?.includes("."));
  $("run-duration").textContent = timedSteps.length && !active
    ? `${timedSteps.reduce((total, step) => total + step.elapsed_ms, 0)} ms in nodes` : "";
  $("debug-step").disabled = run.status !== "paused";
  $("debug-continue").disabled = !active;
  $("debug-pause").disabled = run.status !== "running";
  $("debug-stop").disabled = !active;
  const showInternal = $("show-internal-steps").checked;
  const canHide = (step) => internalStep(step) && !["paused", "failed"].includes(step.status);
  $("internal-steps-control").hidden = !run.steps.some(canHide);
  const visible = run.steps.flatMap((step, index) => showInternal || !canHide(step) ? [{ step, index }] : []);
  if (state.following || !visible.some(({ index }) => index === state.debugIndex)) {
    state.debugIndex = visible.at(-1)?.index ?? -1;
    state.following = true;
  }
  const focused = document.activeElement?.dataset?.traceIndex;
  const rows = visible.map(({ step, index }) => {
    const node = button(step.label, () => {
      state.debugIndex = index;
      state.following = false;
      renderStep();
    }, "execution-step");
    node.dataset.traceIndex = String(index);
    node.dataset.status = step.status;
    node.append(element("small", Number.isFinite(step.elapsed_ms) ? `${step.elapsed_ms} ms` : step.status));
    return node;
  });
  $("execution-step-list").replaceChildren(...(rows.length ? rows : [
    element("p", active ? "Waiting for the first node…" : "No node steps recorded.", "text-muted"),
  ]));
  rows.find((row) => row.dataset.traceIndex === focused)?.focus({ preventScroll: true });
  const matchingVersion = state.id === run.design_id && state.revision === run.revision;
  $("trace-version").hidden = matchingVersion || !run.revision;
  if (run.revision) $("trace-version").textContent = `Trace from workflow version ${run.revision.slice(0, 10)}`;
  for (const card of document.querySelectorAll(".workflow-card[data-node-id]")) {
    const step = matchingVersion && run.steps.findLast((item) => item.node_id === card.dataset.nodeId);
    card.querySelector(".node-live-status").textContent = step ? step.status : "";
    card.dataset.status = step?.status || "";
  }
  renderStep();
  $("run-result").textContent = run.result ? JSON.stringify(run.result, null, 2) : run.error || "—";
}

function renderStep() {
  const step = state.run?.steps[state.debugIndex];
  for (const row of document.querySelectorAll("[data-trace-index]")) {
    row.setAttribute("aria-current", String(Number(row.dataset.traceIndex) === state.debugIndex));
  }
  $("step-heading").textContent = step ? `${step.label} · ${step.id} · ${step.status}` : "Select an execution step";
  const { model_request, ...resolvedInput } = step?.input || {};
  $("step-model-input").textContent = model_request ? JSON.stringify(model_request, null, 2) : "No model request recorded for this step.";
  $("step-input").textContent = step ? JSON.stringify(resolvedInput, null, 2) : "—";
  $("step-output").textContent = step ? step.error || (step.output === null ? "Awaiting execution" : JSON.stringify(step.output, null, 2)) : "—";
  const nodeOutput = step?.output?.[step.node_id?.split(".").at(-1)] ?? step?.output;
  const output = step ? (typeof nodeOutput === "string" ? nodeOutput : nodeOutput?.text) : state.run?.result?.text;
  const readable = $("step-readable-output");
  const text = step?.error || (typeof output === "string" ? output : step
    ? (step.output === null ? "Awaiting execution." : "See Raw JSON for this step’s output.")
    : "Run or step through a workflow to see its output.");
  if (readable.textContent !== text) $("copy-step-feedback").textContent = "";
  readable.textContent = text;
  $("copy-step-output").disabled = typeof output !== "string" || Boolean(step?.error);
}

function selectDebugTab(selected) {
  for (const tab of DEBUG_TABS) {
    const active = selected === tab;
    const control = $("debug-tab-" + tab);
    control.setAttribute("aria-selected", String(active));
    control.tabIndex = active ? 0 : -1;
    $("debug-panel-" + tab).hidden = !active;
  }
}

async function pollRun() {
  clearTimeout(state.poll);
  const runId = state.run?.run_id;
  if (!runId) return;
  try {
    const { item } = await request(`/api/workflow-runs/${encodeURIComponent(runId)}`);
    if (state.run?.run_id !== runId) return;
    state.run = item;
    renderRun();
  } catch (error) {
    if (state.run?.run_id !== runId) return;
    status(`Debugger connection interrupted. Retrying. ${error.message}`, true);
  }
  if (ACTIVE_RUN_STATUSES.includes(state.run?.status)) state.poll = setTimeout(pollRun, 1000);
}

async function control(action) {
  const runId = state.run?.run_id;
  if (!runId) return;
  try {
    const { item } = await request(`/api/workflow-runs/${encodeURIComponent(runId)}/control`, { method: "POST", body: JSON.stringify({ action, pause_id: state.run.pause_id }) });
    if (state.run?.run_id !== runId) return;
    state.run = item;
    renderRun();
  } catch (error) { if (state.run?.run_id === runId) status(error.message, true); }
}

$("design-name").addEventListener("input", () => { state.definition.name = $("design-name").value; changed(); });
$("design-description").addEventListener("input", () => { state.definition.description = $("design-description").value; changed(); });
$("test-input").addEventListener("input", persistSessionDraft);
$("designer-chain").addEventListener("dragover", updateChainScroll);
$("designer-chain").addEventListener("dragleave", (event) => {
  if (!event.currentTarget.contains(event.relatedTarget)) stopChainScroll();
});
$("clear-chain").addEventListener("click", clearChain);
$("new-design").addEventListener("click", () => {
  if (confirmDiscardDraft()) switchRecord({ definition: EMPTY_DESIGN });
});
$("saved-design").addEventListener("change", () => {
  if (!confirmDiscardDraft()) { $("saved-design").value = state.id || ""; return; }
  const record = state.designs.find((item) => item.id === $("saved-design").value);
  switchRecord(record || { definition: EMPTY_DESIGN });
});
$("save-design").addEventListener("click", () => saveWithScoringReview());
$("show-library").addEventListener("click", () => openEditorDrawer("library", () => $("show-library")));
$("show-inspector").addEventListener("click", () => openEditorDrawer("inspector", () => $("show-inspector")));
for (const name of ["library", "inspector"]) $("close-" + name).addEventListener("click", () => $("designer-editor-drawer").close());
$("designer-editor-drawer").addEventListener("close", () => {
  hideHelp();
  restoreDrawerPanel?.();
  restoreDrawerPanel = null;
});
compactEditor?.addEventListener("change", ({ matches }) => {
  if (!matches && $("designer-editor-drawer").open) $("designer-editor-drawer").close();
});
$("show-internal-steps").addEventListener("change", renderRun);
for (const [index, tab] of DEBUG_TABS.entries()) {
  const control = $("debug-tab-" + tab);
  control.addEventListener("click", () => selectDebugTab(tab));
  control.addEventListener("keydown", (event) => {
    const next = {
      ArrowLeft: (index + DEBUG_TABS.length - 1) % DEBUG_TABS.length,
      ArrowRight: (index + 1) % DEBUG_TABS.length,
      Home: 0, End: DEBUG_TABS.length - 1,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectDebugTab(DEBUG_TABS[next]);
    $("debug-tab-" + DEBUG_TABS[next]).focus();
  });
}
$("copy-step-output").addEventListener("click", async () => {
  try {
    await window.navigator.clipboard.writeText($("step-readable-output").textContent);
    $("copy-step-feedback").textContent = "Copied.";
  } catch {
    $("copy-step-feedback").textContent = "Copy unavailable. Select the output to copy it.";
  }
});
$("new-model-local").addEventListener("change", syncNewModelLocalFields);
$("new-model-form").addEventListener("submit", saveNewModel);
$("open-new-model-vault").addEventListener("click", () => {
  vaultControl?.open("", { returnFocus: () => vaultControl.getState().unlocked ? newModelFields.name : $("open-new-model-vault") });
});
for (const id of ["close-new-model", "cancel-new-model"]) {
  $(id).addEventListener("click", () => $("designer-model-profile-dialog").close());
}
$("designer-model-profile-dialog").addEventListener("cancel", (event) => {
  if (savingModelProfile) event.preventDefault();
});
$("designer-model-profile-dialog").addEventListener("close", () => {
  newModelFields.apiKey.value = "";
  newModelDraft?.trigger?.focus({ preventScroll: true });
  newModelDraft = null;
});
$("node-search").addEventListener("input", renderPalette);
$("open-config").addEventListener("click", openConfiguration);
$("close-config").addEventListener("click", () => $("run-config-dialog").close());
$("close-template-guide").addEventListener("click", () => $("template-guide-dialog").close());
$("close-template-guide-bottom").addEventListener("click", () => $("template-guide-dialog").close());
$("run-config-dialog").addEventListener("close", () => {
  hideHelp();
  if (!state.configApplied && state.configBefore) state.config = state.configBefore;
  state.configBefore = null;
  persistSessionDraft();
  renderInspector();
});
$("run-config-dialog").addEventListener("cancel", (event) => {
  if ($("run-config-form").inert) event.preventDefault();
});
$("run-config-form").addEventListener("submit", (event) => {
  event.preventDefault();
  try { readConfiguration(); state.configApplied = true; $("run-config-dialog").close(); status("Run configuration applied to the next run."); }
  catch (error) { $("config-status").textContent = error.message; }
});
$("save-defaults").addEventListener("click", async () => {
  const form = $("run-config-form");
  if (state.busy) return;
  try {
    readConfiguration();
    form.inert = true;
    if (await saveWithScoringReview(true)) { state.configApplied = true; $("run-config-dialog").close(); }
  }
  catch (error) { $("config-status").textContent = error.message; }
  finally { form.inert = false; }
});
$("run-dataset").addEventListener("click", async () => {
  try {
    if (!state.id || state.dirty) throw new Error("Save the design before starting a dataset experiment.");
    if (!$("config-dataset").value) throw new Error("Choose a saved dataset. Datasets can be created on the Experiments page.");
    readConfiguration();
    const key = `workflow:${state.id}`;
    const { item } = await request("/api/experiments", { method: "POST", body: JSON.stringify({
      name: state.definition.name, dataset_id: $("config-dataset").value, technique_keys: [key],
      technique_configs: [{ technique_key: key, expected_revision: state.revision, run_config: state.config }], target_config: {}, mode: "live", max_rounds: 1,
    }) });
    state.configApplied = true;
    $("run-config-dialog").close();
    status(`Dataset experiment ${item.experiment_id} started. Open Experiments to review the report.`);
  } catch (error) { $("config-status").textContent = error.message; }
});
$("run-design").addEventListener("click", () => run(false));
$("step-design").addEventListener("click", () => run(true));
for (const action of ["step", "continue", "pause", "stop"]) $("debug-" + action).addEventListener("click", () => control(action));
document.addEventListener("click", (event) => {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest?.("a[href]");
  if (!link || (link.target && link.target !== "_self") || link.hasAttribute("download")) return;
  const destination = new URL(link.href);
  if (destination.origin === window.location.origin && link.getAttribute("aria-current") === "page") {
    event.preventDefault();
    return;
  }
  if (destination.origin === window.location.origin && destination.pathname === window.location.pathname
      && destination.search === window.location.search) return;
  if (!hasUnsavedDraft()) return;
  if (!window.confirm("Leave Workflow Designer? All unsaved changes will be lost.")) {
    event.preventDefault();
    return;
  }
  leavingDesigner = true;
  discardSessionDraft();
});
window.navigation?.addEventListener("navigate", (event) => {
  if (event.destination.sameDocument) return;
  reloadingDesigner = event.navigationType === "reload";
  if (reloadingDesigner) event.signal.addEventListener("abort", () => { reloadingDesigner = false; }, { once: true });
});
window.addEventListener("beforeunload", (event) => {
  if (leavingDesigner || reloadingDesigner || !hasUnsavedDraft()) return;
  event.preventDefault();
  event.returnValue = "";
});
window.addEventListener("pageshow", (event) => {
  if (!event.persisted || !hasUnsavedDraft()) return;
  // Returning via the back-forward cache must not bring a discarded draft back.
  leavingDesigner = true;
  discardSessionDraft();
  window.location.reload();
});
window.addEventListener("scroll", hideHelp, true);
window.addEventListener("resize", hideHelp);
document.addEventListener("pointerdown", (event) => {
  if (activeHelp && !activeHelp.host.contains(event.target)) hideHelp();
});

async function initialize() {
  const params = new URLSearchParams(window.location.search);
  const navigationType = window.performance.getEntriesByType("navigation")[0]?.type;
  const draft = loadSessionDraft(params.get("id"), navigationType);
  mountDesignerTour();
  enhanceFieldHelp();
  mountSidebarNav($("sidebar-nav-root"), {
    items: [
      { label: "Dashboard", href: "/" },
      { label: "Experiments", href: "/experiments/" },
      { label: "Workflow Designer", href: "/designer", active: true, ariaCurrent: "page" },
      { label: "History", href: "/history/" },
      { label: "Analysis", href: "/analysis/" },
    ],
    activePath: "/designer",
  });
  vaultControl = mountVaultControl($("sidebar-vault-root"), {
    fetchJson: request,
    modal: $("designer-vault-modal"),
    onChange: (vault) => {
      state.profiles = vault.profiles || [];
      syncNewModelVault(vault);
      refreshInspectorModelOptions();
    },
  });
  if (draft) {
    openRecord(draft, null, draft);
    status("Restored the draft from this tab.");
  }
  const restoredDefinition = draft ? state.definition : null;
  try {
    await refreshLibrary();
    state.profiles = (await request("/api/llm-profiles")).items || [];
    state.datasets = (await request("/api/datasets")).items || [];
    try { state.builtins = (await request("/api/workflow-designs/catalog")).items || []; }
    catch (error) { $("builtin-palette").append(element("p", `Built-in library unavailable. ${error.message}`, "text-muted")); }
    const runId = params.get("run");
    const trace = runId ? (await request(`/api/workflow-runs/${encodeURIComponent(runId)}`)).item : null;
    if (draft) {
      renderPalette();
      refreshInspectorModelOptions();
      if (trace && state.definition === restoredDefinition) showRun(trace);
      return;
    }
    const designId = trace?.design_id || params.get("id");
    if (designId) openRecord((await request(`/api/workflow-designs/${encodeURIComponent(designId)}`)).item, trace);
    else if (params.get("legacy")) {
      openRecord((await request(`/api/workflow-designs/legacy/${encodeURIComponent(params.get("legacy"))}`)).item);
      changed();
    }
    else openRecord({ definition: EMPTY_DESIGN });
    persistSessionDraft();
    if (!state.dirty) status("");
  } catch (error) { status(error.message, true); }
}

initialize();
