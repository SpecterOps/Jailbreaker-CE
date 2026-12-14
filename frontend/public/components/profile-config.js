export const CONFIGURE_NEW_VALUE = "__configure_new__";
export const DEFAULT_TARGET_BASE_URL = "https://api.openai.com/v1";
export const LOCAL_PROFILE_BASE_URL = "http://localhost:1234/v1";

const SECRET_CONFIG_KEYS = ["api_key", "attacker_api_key", "judge_api_key"];

export function fillProfileSelect(select, profiles, purpose, savedValue = "", options = {}) {
  if (!select) return;

  const {
    blankLabel = "Manual / session key",
    includeBlank = true,
    configureLabel = "",
    beforeOptions = [],
    fallbackValue = includeBlank ? "" : beforeOptions[0]?.value || "",
  } = options;

  const preferredValues = [
    ...(select.value ? [select.value] : []),
    ...(savedValue ? [savedValue] : []),
    fallbackValue,
  ];
  const optionNodes = [
    ...beforeOptions.map((option) => createSelectOption(option.value, option.label)),
    ...(includeBlank ? [createSelectOption("", blankLabel)] : []),
    ...(profiles || [])
      .map(createProfileOption),
  ];

  if (configureLabel) {
    optionNodes.push(createSelectOption(CONFIGURE_NEW_VALUE, configureLabel));
  }

  select.replaceChildren(...optionNodes);
  const values = new Set(optionNodes.map((option) => option.value));
  select.value = preferredValues.find((value) => values.has(value)) ?? fallbackValue;
}

export function selectedProfileFromList(profiles, select) {
  const profileId = select?.value || "";
  return (profiles || []).find((profile) => profile.profile_id === profileId) || null;
}

export function stripSecretConfigKeys(config) {
  config = { ...(config || {}) };
  delete config.api_key;
  delete config.attacker_api_key;
  delete config.judge_api_key;
  return config;
}

export function hasSecretConfigKeys(config) {
  return SECRET_CONFIG_KEYS.some((key) => Object.prototype.hasOwnProperty.call(config || {}, key));
}

export function providerFromBaseUrl(baseUrl) {
  const value = String(baseUrl || "").toLowerCase();
  if (value.includes("openai.com")) return "openai";
  if (value.includes("localhost") || value.includes("127.0.0.1")) return "local";
  return "";
}

export function readProfileEditor({ name, provider, baseUrl, model, local, apiKey }, fallbackName = "") {
  const url = baseUrl.value.trim();
  return {
    name: name.value.trim() || fallbackName,
    provider: provider.value.trim() || providerFromBaseUrl(url),
    base_url: url,
    model: model.value.trim(),
    scope: "all",
    api_key: local.checked ? "lm-studio" : apiKey.value.trim(),
  };
}

export function syncProfileEditorLocalFields({ local, keyField, apiKey, baseUrl, provider }) {
  if (keyField) keyField.hidden = local.checked;
  if (local.checked) {
    const url = baseUrl.value.trim();
    const providerName = provider.value.trim().toLowerCase();
    apiKey.value = "lm-studio";
    if (!url || url === DEFAULT_TARGET_BASE_URL) baseUrl.value = LOCAL_PROFILE_BASE_URL;
    if (!providerName || providerName === "openai") provider.value = "local";
  } else if (apiKey.value === "lm-studio") {
    apiKey.value = "";
  }
}

function createSelectOption(value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  return option;
}

function createProfileOption(profile) {
  const option = createSelectOption(profile.profile_id, `${profile.name} · ${profile.model}`);
  option.dataset.baseUrl = profile.base_url || "";
  option.dataset.model = profile.model || "";
  return option;
}
