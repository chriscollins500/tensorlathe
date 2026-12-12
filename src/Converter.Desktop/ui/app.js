"use strict";

const bridge = window.chrome?.webview;
const byId = id => document.getElementById(id);
const pending = new Map();
const gib = 1024 ** 3;
let nextMessage = 0;
let planRevision = 0;
let planTimer;
let activeId;
let selectedTensor;
let intentUndo;
let onlineListing;
const state = {
  source: null, destination: null, recipes: [], history: [], pendingJob: null,
  suggestion: null, mode: "exact", format: null, exactLimit: false, pins: new Set(), plan: null, running: false
};
const compatibilityLabels = {
  supported: { label: "Documented match", order: 0 },
  conditional: { label: "Check requirements", order: 1 },
  unknown: { label: "Compatibility unknown", order: 2 },
  unsupported: { label: "Unsupported by this app", order: 3 }
};

function rpc(command, data = {}) {
  if (!bridge) return Promise.reject(new Error("Open the Windows app to work with local model files."));
  const id = ++nextMessage;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    bridge.postMessage({ id, command, data });
  });
}
bridge?.addEventListener("message", ({ data }) => {
  if (data.id) {
    const handler = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) handler?.reject(new Error(data.error));
    else handler?.resolve(data.result);
  } else if (data.eventName === "workspace") {
    applyWorkspace(data.data);
  } else if (data.eventName === "notice") {
    notice(data.data);
  } else if (data.eventName === "progress") {
    renderProgress(data.data);
  } else if (data.eventName === "showResults") {
    view("results");
  } else if (data.eventName === "sourceChanged") {
    state.plan = null;
    state.sourceChanged = true;
    byId("reload-source").hidden = false;
    byId("source-comfy-load").hidden = true;
    byId("source-online").hidden = true;
    notice(data.data);
    renderControls();
  }
});

function tag(name, text = "", cls = "") {
  const element = document.createElement(name);
  if (text !== "") element.textContent = text;
  if (cls) element.className = cls;
  return element;
}
function button(text, fn, cls = "button quiet") {
  const el = tag("button", text, cls);
  el.type = "button";
  el.addEventListener("click", async () => {
    try { await fn(); } catch (err) { notice(err.message); }
  });
  return el;
}
function set(id, value = "") { byId(id).textContent = value; }
function pathName(path) { return path?.split(/[\\/]/).filter(Boolean).at(-1) ?? ""; }
function stem(path) { return pathName(path).replace(/\.safetensors\.index\.json$|\.safetensors$|\.gguf$|\.ckpt$/i, ""); }
function formatBytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n >= gib) return (n / gib).toFixed(n < gib * 10 ? 2 : 1) + " GiB";
  if (n >= 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MiB";
  if (n >= 1024) return (n / 1024).toFixed(1) + " KiB";
  return n.toLocaleString() + " B";
}
function duration(seconds) {
  return seconds >= 60 ? (seconds / 60).toFixed(1) + " min" : seconds.toFixed(1) + " s";
}
function notice(text) {
  set("notice-text", text);
  byId("notice").hidden = !text;
}
function view(id) {
  for (const el of document.querySelectorAll(".view")) el.hidden = el.id !== id;
  for (const el of document.querySelectorAll(".nav")) {
    const selected = el.dataset.view === id;
    el.classList.toggle("selected", selected);
    el.setAttribute("aria-pressed", String(selected));
  }
  if (id === "integration") loadWindowsInfo().catch(err => notice(err.message));
}
function defaultName() {
  const variant = state.mode === "fit" ? "gpu-fit" : state.mode === "budget" ? "size-limit" : String(state.format ?? "export").toLowerCase();
  return (stem(state.source?.path).slice(0, 76) + "-" + variant).replace(/[<>:"/\\|?*]/g, "_");
}
function formatName(value) {
  return state.source?.targets.find(t => t.format === value)?.label ??
    ({ Float16: "FP16", BFloat16: "BF16", ScaledFp8: "Scaled FP8", Int8ConvRot: "INT8 ConvRot", Auto: "Size limit" })[value] ?? value;
}
function applyWorkspace(snapshot) {
  const changed = state.source?.path !== snapshot.source?.path;
  state.source = snapshot.source;
  state.onlineMatch = snapshot.onlineMatch;
  state.sourceChanged = false;
  byId("reload-source").hidden = true;
  state.destination = snapshot.destination;
  state.history = snapshot.history ?? [];
  state.recipes = snapshot.recipes ?? [];
  state.pendingJob = snapshot.pending;
  state.pendingDownload = snapshot.pendingDownload;
  state.runtimeEvaluationAvailable = snapshot.runtimeEvaluationAvailable;
  state.comfyCoverageAvailable = snapshot.comfyCoverageAvailable;
  set("comfy-profile-status", state.comfyCoverageAvailable ? "Local runtime profile connected." :
    "Connect a trusted local runtime profile to check loads and run supported GPU benchmarks.");
  state.suggestion = snapshot.suggestion;
  if (changed && state.source) {
    const available = state.source.targets.filter(t => t.available);
    state.mode = "exact";
    state.exactLimit = false;
    intentUndo = null;
    state.format = available.find(t => t.format === "Int8ConvRot")?.format ?? available[0]?.format ?? null;
    state.pins = new Set();
    state.languageCalibration = null;
    selectedTensor = null;
    byId("source-comfy-load").hidden = true;
    byId("requantize").checked = false;
    byId("float-matmul").checked = false;
    byId("device").value = "Auto";
    byId("depth").value = "Deep";
    byId("cpu-threads").value = "";
    byId("gpu-devices").value = "";
    const total = Math.max(0.000001, state.source.sourceBytes / gib);
    byId("budget").min = String(total / 1000);
    byId("budget").max = String(total);
    byId("budget").step = String(total / 1000);
    byId("budget-value").value = String(+(total * 0.62).toPrecision(5));
    byId("budget").value = byId("budget-value").value;
    byId("export-name").value = defaultName();
  }
  if (snapshot.branch) restoreRequest(snapshot.branch, true);
  else if (changed && snapshot.pending?.source === state.source?.path) restoreRequest(snapshot.pending, false);
  renderWorkbench();
  renderHistory();
  renderRecipes();
  schedulePlan();
}
const samplingControls = { steps: "fit-steps", guidance: "fit-guidance", sampler: "fit-sampler",
  scheduler: "fit-scheduler", auraFlowShift: "fit-aura-shift", negativePrompt: "fit-negative" };

function fillSampling(sampling, name = "") {
  state.fitSamplingExplicit = !!sampling;
  for (const [key, id] of Object.entries(samplingControls)) byId(id).value = sampling?.[key] ?? "";
  byId("fit-sampling").open = !!sampling;
  set("fit-workflow-name", name);
  byId("fit-workflow-name").hidden = !name;
}

function samplingDraft() {
  const sampling = {};
  for (const [key, id] of Object.entries(samplingControls)) {
    const raw = String(byId(id).value ?? "");
    if (raw === "") continue;
    sampling[key] = ["steps", "guidance", "auraFlowShift"].includes(key) ? Number(raw) : raw;
  }
  return Object.keys(sampling).length || state.fitSamplingExplicit ? { sampling } : {};
}

function restoreRequest(request, branch) {
  state.mode = request.gpuFit ? "fit" : request.target === "Auto" ? "budget" : "exact";
  state.format = request.target;
  state.exactLimit = state.mode === "exact" && Number.isFinite(request.maximumBytes);
  state.pins = new Set(request.preserve ?? []);
  state.languageCalibration = request.languageCalibration ?? null;
  byId("device").value = request.device;
  byId("depth").value = request.depth;
  byId("float-matmul").checked = request.fullPrecisionMatmul?.includes("*") ?? false;
  byId("cpu-threads").value = request.resources?.cpuThreads ?? "";
  byId("gpu-devices").value = request.resources?.gpuDevices ?? "";
  byId("requantize").checked = request.allowRequantization;
  if (request.maximumBytes) {
    byId("budget-value").value = request.maximumBytes / gib;
    byId("budget").value = byId("budget-value").value;
  }
  if (request.gpuFit) {
    byId("vram-budget").value = request.gpuFit.maximumVramBytes / gib;
    byId("workload-width").value = request.gpuFit.width;
    byId("workload-height").value = request.gpuFit.height;
    byId("low-disk-fit").checked = request.gpuFit.lowDisk ?? true;
  }
  state.fitTrialRecipes = request.gpuFit?.trialRecipes ?? null;
  fillSampling(request.gpuFit?.sampling);
  byId("export-name").value = pathName(request.destination) + (branch ? "-branch" : "");
}
function renderWorkbench() {
  byId("resume-download").hidden = !state.pendingDownload;
  byId("merge-shards").hidden = (state.source?.shards ?? 0) < 2;
  const language = state.source?.kind === "LanguageModel";
  byId("probe-comfy").hidden = language || !state.comfyCoverageAvailable || state.source?.container !== "Safetensors";
  if (byId("comfy-match").dataset.path !== state.source?.path) byId("comfy-match").hidden = true;
  const s = state.source;
  byId("empty").hidden = !!s;
  byId("loaded").hidden = !s;
  if (!s) return;
  byId("verify-source-comfy").hidden = !state.comfyCoverageAvailable || s.shards !== 1 ||
    s.container !== "Safetensors" || !["Checkpoint", "DiffusionModel"].includes(s.kind);
  const match = state.onlineMatch;
  byId("source-online").hidden = !match;
  set("source-online", match ? `Online source receipt for ${match.provider} revision ${match.revision.slice(0, 12)}` : "");
  set("source-name", pathName(s.path));
  byId("source-name").title = s.path;
  let identity = ({ DiffusionModel: "Diffusion model", Checkpoint: "Checkpoint", LoRA: "LoRA", Vae: "VAE",
    TextEncoder: "Text encoder", VisionEncoder: "Vision encoder", ControlNet: "ControlNet", Upscaler: "Upscaler",
    LanguageModel: "Language model" })[s.kind] ?? "Unknown artifact";
  if (s.architecture !== "unknown") identity += " · " + s.architecture.replaceAll("_", " ");
  identity += " · " + (s.container === "Gguf" ? "GGUF" : "Safetensors");
  if (s.alreadyQuantized) identity += " · Quantized source";
  set("source-kind", identity);
  set("source-size", formatBytes(s.sourceBytes));
  set("source-tensors", s.tensorCount.toLocaleString());
  set("source-shards", s.shards);
  byId("requantize-label").hidden = !s.alreadyQuantized;
  byId("suggestion").hidden = !state.suggestion;
  if (state.suggestion) {
    set("suggestion-text", formatName(state.suggestion.target) + " used on " + state.suggestion.count + " matching exports");
  }
  set("parent-path", state.destination ?? "Choose a destination");
  byId("parent-path").title = state.destination ?? "";
  byId("exact-mode").setAttribute("aria-pressed", state.mode === "exact");
  byId("budget-mode").setAttribute("aria-pressed", state.mode === "budget");
  byId("gpu-fit-mode").setAttribute("aria-pressed", state.mode === "fit");
  byId("gpu-fit-mode").hidden = language;
  const quantizedLanguage = language && (state.mode === "budget" ||
    !["Float16", "BFloat16", "GgufF16", "GgufBF16"].includes(state.format));
  const packedGguf = quantizedLanguage && (state.mode === "budget" ||
    state.source.targets.find(t => t.format === state.format)?.runtime === "llama.cpp language GGUF");
  const calibratedInt4 = language && state.mode === "exact" &&
    ["GptqInt4", "AwqInt4", "AutoRoundInt4"].includes(state.format);
  const exl = language && state.mode === "exact" && ["Exl2", "Exl3"].includes(state.format);
  const cpuOnly = language && !exl && (state.mode === "budget" || !["Float16", "BFloat16"].includes(state.format));
  byId("preserve-precision").hidden = language;
  byId("gpu-limit-setting").hidden = cpuOnly || exl && state.format === "Exl2";
  for (const [value, unavailable] of [["Cpu", exl], ["Cuda", cpuOnly], ["Vulkan", cpuOnly || exl]]) {
    const option = byId("device").querySelector(`[value="${value}"]`);
    option.hidden = option.disabled = unavailable;
  }
  if (byId("device").selectedOptions[0]?.disabled) byId("device").value = "Auto";
  const depths = byId("depth");
  for (const [value, imageLabel, languageLabel] of [
    ["Deep", "Weight comparison", "Standard preset"],
    ["Thorough", "Adaptive weight tuning", "Importance calibration"],
    ["Fidelity", "Runtime fidelity", "Compare on held-out text"],
    ["Quick", "Direct conversion", "Direct conversion"]
  ]) {
    const option = depths.querySelector(`[value="${value}"]`);
    option.textContent = exl && value === "Thorough" ? "Deeper calibration" : exl && value === "Quick" ? "Short calibration" :
      state.format === "Exl2" && value === "Deep" ? "Fidelity tuning" :
      calibratedInt4 && value === "Thorough" ? "More calibration iterations" : language ? languageLabel : imageLabel;
    option.hidden = option.disabled = language && (value === "Quick" && !exl || value === "Fidelity" && !packedGguf ||
      value === "Thorough" && !packedGguf && !calibratedInt4 && !exl);
  }
  if (depths.selectedOptions[0]?.disabled) depths.value = "Deep";
  byId("language-calibration").hidden = !packedGguf && !calibratedInt4;
  byId("clear-language-calibration").hidden = !state.languageCalibration;
  set("language-calibration-name", state.languageCalibration ? pathName(state.languageCalibration) : "Included calibration text");
  byId("budget-controls").hidden = state.mode !== "budget" && !state.exactLimit;
  byId("fit-controls").hidden = state.mode !== "fit";
  byId("format-controls").hidden = state.mode === "fit";
  byId("destination-app-settings").hidden = language;
  renderDestinationApps(s.appCompatibility);
  byId("depth-setting").hidden = state.mode === "fit";
  byId("undo-intent").hidden = !intentUndo;
  set("target-label", state.mode === "fit" ? "Fastest measured recipe" :
    state.mode === "budget" ? "Automatic selection" : formatName(state.format) ?? "");
  renderOptions();
  renderPins();
  renderControls();
}
function renderDestinationApps(profiles) {
  if (!profiles) return;
  const picker = byId("destination-app");
  const entries = Object.entries(profiles);
  if (picker.options.length === entries.length + 1 &&
      Array.from(picker.options).slice(1).every(option =>
        profiles[option.value]?.group === option.parentElement.label)) return;

  const selection = picker.value;
  const groups = new Map();
  for (const [id, profile] of entries) {
    if (!groups.has(profile.group)) {
      const group = tag("optgroup");
      group.label = profile.group;
      groups.set(profile.group, group);
    }
    const option = tag("option", profile.name);
    option.value = id;
    groups.get(profile.group).append(option);
  }
  picker.replaceChildren(picker.options[0], ...groups.values());
  picker.value = Object.hasOwn(profiles, selection) ? selection : "";
}
function selectedDestinationApp() {
  const picker = byId("destination-app");
  if (!state.source || state.source.kind === "LanguageModel" || state.mode === "fit" || !picker.value) return null;
  const profile = state.source.appCompatibility?.[picker.value];
  return { name: profile?.name ?? picker.selectedOptions[0].textContent, formats: profile?.formats };
}
function assessFormat(app, format) {
  const entry = app.formats?.[format];
  const status = Object.hasOwn(compatibilityLabels, entry?.status) ? entry.status : "unknown";
  return { status, ...compatibilityLabels[status], reason: entry?.reason };
}
function renderOptions() {
  if (!state.source) return;
  const list = byId("options");
  const oldFocus = list.contains(document.activeElement) ? document.activeElement.dataset.format : undefined;
  list.replaceChildren();
  const bytesLimit = draft()?.maximumBytes;
  const app = selectedDestinationApp();
  const available = state.source.targets.filter(t => t.available)
    .map(target => ({ target, match: app ? assessFormat(app, target.format) : null }));
  let compatibilitySummary = "";
  if (app && available.length) {
    available.sort((a, b) => a.match.order - b.match.order);
    const documented = available.filter(item => item.match.status === "supported").length;
    const conditional = available.filter(item => item.match.status === "conditional").length;
    compatibilitySummary = documented ? `${documented} documented ${documented === 1 ? "match" : "matches"}` :
      "No documented direct match";
    if (conditional) compatibilitySummary += ` · ${conditional} with requirements`;
  }
  set("destination-app-summary", compatibilitySummary);
  for (const { target: t, match } of available) {
    const outside = state.source.kind !== "LanguageModel" && bytesLimit !== null && t.estimatedBytes > bytesLimit;
    const row = button("", () => selectFormat(t.format), "target" + (outside ? " outside" : ""));
    row.dataset.format = t.format;
    row.setAttribute("aria-pressed", String(state.mode === "exact" && state.format === t.format));
    row.title = t.runtime + (outside ? " · Outside the size limit" : "");
    const meter = tag("meter");
    meter.max = state.source.sourceBytes;
    meter.value = t.estimatedBytes;
    meter.setAttribute("aria-label", t.label + " estimated size");
    const label = tag("span", t.label);
    const detail = tag("small", match?.label ?? t.runtime, "secondary");
    if (match) detail.dataset.compatibility = match.status;
    label.append(detail);
    row.append(label, meter, tag("code", formatBytes(t.estimatedBytes)));
    if (match?.reason) row.append(tag("small", match.reason, "compatibility-reason secondary"));
    list.append(row);
    if (oldFocus === t.format) row.focus({ preventScroll: true });
  }
  if (!list.childElementCount) list.append(tag("p", "This source has no eligible lower-precision export.", "secondary"));
  const unavailable = state.source.targets.filter(t => !t.available);
  const reasons = byId("unavailable-list");
  reasons.replaceChildren();
  for (const item of unavailable) reasons.append(tag("li", item.label + " · " + item.reason));
  byId("unavailable").hidden = !unavailable.length;
  set("unavailable-count", unavailable.length || "");
}
function renderPlanCompatibility() {
  const app = selectedDestinationApp();
  const format = state.plan?.target?.format;
  const notice = byId("plan-compatibility");
  notice.hidden = !app || !format;
  if (notice.hidden) {
    notice.textContent = "";
    delete notice.dataset.compatibility;
    return;
  }
  const match = assessFormat(app, format);
  notice.dataset.compatibility = match.status;
  notice.textContent = `${app.name} · ${match.label}` + (state.mode === "budget" && match.reason ? ` · ${match.reason}` : "");
}
function renderPins() {
  const pins = byId("pin-list");
  pins.replaceChildren();
  if (!state.pins.size) pins.append(tag("small", "Pin a tensor or a layer prefix to preserve it.", "secondary"));
  for (const pin of state.pins) {
    const chip = button(pin + " ×", () => { state.pins.delete(pin); renderPins(); schedulePlan(); }, "chip");
    chip.setAttribute("aria-label", "Remove pin " + pin);
    pins.append(chip);
  }
}
function renderControls() {
  const runnable = !!state.plan && !state.sourceChanged && (!state.source?.alreadyQuantized || byId("requantize").checked);
  byId("run").disabled = state.running || !runnable;
  const isPending = state.pendingJob?.source === state.source?.path &&
    pathName(state.pendingJob?.destination) === byId("export-name").value.trim();
  set("run", isPending ? "Resume" : state.mode === "fit" ? "Benchmark & export" : "Convert");
  byId("pause").hidden = !state.running;
  byId("progress-pause").hidden = !state.running;
  byId("open").disabled = state.running;
  for (const id of ["open-online", "merge-shards", "resume-download", "probe-comfy", "choose-comfy-profile"])
    byId(id).disabled = state.running;
  byId("verify-source-comfy").disabled = state.running || state.sourceChanged;
  byId("open-folder").disabled = state.running;
  byId("choose-destination").disabled = state.running;
  byId("import-workflow").disabled = state.running;
  byId("choose-language-calibration").disabled = state.running;
  byId("clear-language-calibration").disabled = state.running;
  byId("float-matmul-label").hidden = !allowsFloatMatmul();
  byId("float-matmul").disabled = state.running;
  renderPlanCompatibility();
}
function allowsFloatMatmul() {
  return state.mode === "exact" && state.format === "Int8ConvRot" && byId("depth").value !== "Fidelity";
}
function selectFormat(format) {
  state.exactLimit = false;
  state.mode = "exact";
  state.format = format;
  byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function draft() {
  const raw = Number(byId("budget-value").value) * gib;
  const vram = Math.round(Number(byId("vram-budget").value) * gib);
  const width = Number(byId("workload-width").value);
  const height = Number(byId("workload-height").value);
  const cpuThreads = Number(byId("cpu-threads").value) || null;
  const gpuDevices = Number(byId("gpu-devices").value) || null;
  return {
    exportName: byId("export-name").value.trim(),
    target: state.mode === "exact" ? state.format : "Auto",
    depth: state.mode === "fit" ? "Fidelity" : byId("depth").value, device: byId("device").value,
    maximumBytes: (state.mode === "budget" || state.exactLimit) && Number.isSafeInteger(Math.round(raw)) && raw > 0 ? Math.round(raw) : null,
    preserve: state.source?.kind === "LanguageModel" ? [] : [...state.pins],
    requantize: byId("requantize").checked,
    fullPrecisionMatmul: allowsFloatMatmul() && byId("float-matmul").checked ? ["*"] : null,
    languageCalibration: byId("language-calibration").hidden ? null : state.languageCalibration,
    resources: cpuThreads || gpuDevices ? { cpuThreads, gpuDevices } : null,
    gpuFit: state.mode === "fit" ? { maximumVramBytes: Number.isSafeInteger(vram) ? vram : 0, width, height,
      lowDisk: byId("low-disk-fit").checked, ...samplingDraft(),
      ...(state.fitTrialRecipes ? { trialRecipes: state.fitTrialRecipes } : {}) } : null
  };
}
function schedulePlan() {
  clearTimeout(planTimer);
  const revision = ++planRevision;
  state.plan = null;
  const payload = draft();
  byId("candidate-scores").hidden = true;
  const valid = state.source && state.destination && payload.exportName && payload.target &&
    (payload.target !== "Auto" || payload.maximumBytes || payload.gpuFit);
  set("fit-recipes", "");
  set("plan-summary", valid ? "Checking the selected conversion…" : "");
  renderControls();
  if (!valid || state.running) return;
  planTimer = setTimeout(async () => {
    try {
      const plan = await rpc("plan", payload);
      if (revision !== planRevision) return;
      state.plan = plan;
      const notes = plan.gpuFit ? [formatBytes(plan.stagingBytes) + " peak staging · " + plan.gpuFit.recipes.length + " candidates",
        ...plan.limitations] : [
        plan.target.label + " · " + formatBytes(plan.outputBytes),
        plan.preservedTensors.toLocaleString() + " tensors remain at source precision",
        ...plan.limitations
      ];
      if (plan.gpuFit) set("fit-recipes", plan.gpuFit.recipes.map(recipe =>
        formatName(recipe.target) + (recipe.depth === "Deep" ? " tuned" : recipe.target === "Int8ConvRot" ? " reference" : "")).join(" · "));
      if (plan.availableBytes < (plan.stagingBytes ?? plan.outputBytes)) {
        if (!plan.gpuFit || pathName(state.pendingJob?.destination) !== payload.exportName) state.plan = null;
        if (plan.gpuFit && !state.plan) notes.push("Choose a destination with more space.");
      }
      set("plan-summary", notes.join(" · "));
      renderCandidates(plan.candidates);
    } catch (err) {
      if (revision !== planRevision) return;
      set("plan-summary", err.message);
    }
    renderControls();
  }, 200);
}
function setMode(mode) {
  if (!state.source) return;
  state.mode = mode;
  state.exactLimit = false;
  if (mode === "exact" && (!state.format || state.format === "Auto"))
    state.format = state.source.targets.find(t => t.available)?.format ?? null;
  byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function setBudget(gibValue) {
  byId("budget-value").value = String(gibValue);
  byId("budget").value = byId("budget-value").value;
}
function interpretGoal(command, targets, selected) {
  const result = {};
  const cap = command.match(/(?:under|limit|at most|fit(?: within)?|≤|<)\s*([\d.]+)\s*(gib|mib|gb|mb|bytes?)\b/i);
  if (cap) {
    const factor = { gib, mib: 1024 ** 2, gb: 10 ** 9, mb: 10 ** 6, byte: 1, bytes: 1 }[cap[2].toLowerCase()];
    const bytes = Number(cap[1]) * factor;
    if (!Number.isSafeInteger(Math.round(bytes)) || bytes < 1) throw new Error("Enter a valid file-size limit.");
    result.bytes = Math.round(bytes);
  }
  const alias = [
    [/\bbf16\b/i, "BFloat16"], [/\bfp16\b/i, "Float16"],
    [/\bfp8(?:[ -]+e[45]m[32])?\b/i, match => /e5m2/i.test(match[0]) ? "ScaledFp8E5M2" : "ScaledFp8"],
    [/\b(?:int[48][ -]+convrot|convrot|int8)\b/i, match => ({int8:"Int8"})[match[0].toLowerCase()] ??
      (/^int4/i.test(match[0]) ? "Int4ConvRot" : "Int8ConvRot")],
    [/\bw[3-6]a8\b/i, match => match[0].toUpperCase()], [/\bmxfp8\b/i, "MxFp8"],
    [/\bnvfp4\b/i, "NvFp4"], [/\bmxfp4\b/i, "MxFp4Gguf"], [/\bsvdquant\b/i, "SvdQuantInt4"],
    [/\bnf4\b/i, "Nf4"], [/\b(?:bnb|bitsandbytes)[ -]+fp4\b/i, "BnbFp4"],
    [/\biq(?:4[_-](?:nl|xs)|3[_-]s|2[_-](?:xxs|xs|s))\b/i, match => match[0].toUpperCase().replace("-", "_")],
    [/\bq([2-6])[_-]?k\b/i, match => "Q" + match[1] + "_K"], [/\bq8[_-]?0\b/i, "Q8_0"]
  ];
  for (const [pattern, option] of alias) {
    for (const match of command.matchAll(new RegExp(pattern.source, pattern.flags + "g"))) {
      const target = typeof option === "function" ? option(match) : option;
      const available = targets.find(t => t.format === target && t.available);
      if (!available) throw new Error(formatName(target) + " is unavailable for the selected source.");
      if (result.target && result.target !== target) throw new Error("Name one exact format per export.");
      result.target = target;
    }
  }
  if (/\b(?:keep|preserve|pin)\b.*\b(?:this|selected)\b/i.test(command)) {
    if (!selected) throw new Error("Select a tensor in Find tensors first.");
    result.pin = selected;
  }
  const searches = [["fidelity", "Fidelity"], ["deep", "Deep"], ["quick", "Quick"]]
    .filter(([word]) => new RegExp("\\b" + word + "\\b", "i").test(command));
  if (searches.length > 1) throw new Error("Choose one search mode.");
  if (searches.length === 1) result.depth = searches[0][1];
  if (!Object.keys(result).length) throw new Error("Name an eligible format, enter a limit such as under 12 GiB, or refer to the selected tensor.");
  return result;
}
function applyIntent() {
  const goal = interpretGoal(byId("intent").value.trim(), state.source?.targets ?? [], selectedTensor);
  const original = draft();
  const rename = original.exportName === defaultName();
  intentUndo = original;
  if (goal.bytes !== undefined) {
    setBudget(goal.bytes / gib);
    state.mode = "budget";
    state.exactLimit = false;
  }
  if (goal.target) {
    state.exactLimit = state.mode === "budget" || state.exactLimit;
    state.mode = "exact";
    state.format = goal.target;
  }
  if (goal.pin) state.pins.add(goal.pin);
  if (goal.depth) byId("depth").value = goal.depth;
  notice("");
  if (rename) byId("export-name").value = defaultName();
  renderWorkbench();
  schedulePlan();
}
function renderCandidates(items) {
  const list = byId("candidate-list");
  list.replaceChildren();
  byId("candidate-scores").hidden = !items?.length;
  if (!items?.length) return;
  list.append(tag("p", `Ranked on the same ${items[0].sharedTensors} sampled tensors.`, "secondary"));
  for (const candidate of items) {
    const action = button(formatName(candidate.format), () => selectFormat(candidate.format), "text-button");
    const row = tag("div", "", "row candidate-option");
    row.append(action, tag("span", `${formatBytes(candidate.outputBytes)} · ${(candidate.relativeRmse * 100).toFixed(3)}% RMS error`));
    list.append(row);
  }
}
function renderTensors() {
  const query = byId("tensor-filter").value.trim();
  const matches = (state.source?.tensors ?? []).filter(t => t.name.toLowerCase().includes(query.toLowerCase()));
  const list = byId("tensor-list");
  list.replaceChildren();
  set("tensor-found", matches.length.toLocaleString() + " matches" + (matches.length > 200 ? " · Showing first 200" : ""));
  byId("pin-prefix").disabled = !query || !matches.some(t => t.name.startsWith(query));
  for (const t of matches.slice(0, 200)) {
    const row = button("", () => {
      selectedTensor = t.name;
      if (state.pins.has(t.name)) state.pins.delete(t.name);
      else state.pins.add(t.name);
      row.setAttribute("aria-pressed", String(state.pins.has(t.name)));
      renderPins();
      schedulePlan();
    }, "tensor");
    row.setAttribute("aria-pressed", String(state.pins.has(t.name)));
    row.append(tag("span", t.name), tag("small", t.dtype + " · " + formatBytes(t.bytes), "secondary"));
    list.append(row);
  }
}
function renderProgress(progress) {
  byId("progress-strip").hidden = false;
  byId("progress-pause").hidden = !state.running;
  if (Number.isFinite(progress.fraction)) byId("progress").value = progress.fraction;
  else byId("progress").removeAttribute("value");
  set("progress-title", progress.phase);
  set("progress-detail", progress.tensor ? progress.message + " · " + progress.tensor : progress.message);
}
async function run() {
  if (state.running || !state.plan || byId("run").disabled) return;
  const payload = draft();
  const resume = byId("run").textContent === "Resume";
  notice("");
  state.pendingJob = { source: state.source.path, destination: state.destination + "\\" + payload.exportName };
  state.running = true;
  renderControls();
  renderProgress({ phase: "Starting", message: "Opening source files" });
  try {
    const result = await rpc(resume ? "resume" : "run", payload);
    state.history.unshift(result);
    state.pendingJob = null;
    activeId = result.id;
    renderHistory();
    view("results");
  } catch (err) {
    notice(err.message);
    set("progress-title", "Paused or stopped");
    set("progress-detail", err.message);
  } finally {
    state.running = false;
    byId("progress-pause").hidden = true;
    renderControls();
  }
}
function resultMetric(parent, noun, value) {
  const entry = tag("div");
  entry.append(tag("dt", noun), tag("dd", value));
  parent.append(entry);
}
async function loadWindowsInfo() {
  const info = await rpc("windowsInfo");
  const m = info.machine;
  const p = m.processor;
  byId("explorer-integration").checked = info.explorer;
  byId("windows-notifications").checked = info.notifications;
  set("server-path", info.server);
  const facts = byId("machine-readings");
  facts.replaceChildren();
  resultMetric(facts, "Processor", p.name);
  const topology = [`${p.availableLogicalProcessors} available threads`];
  if (p.physicalCores !== null) topology.push(`${p.physicalCores} physical cores`);
  if (p.sockets !== null) topology.push(`${p.sockets} CPU socket${p.sockets === 1 ? "" : "s"}`);
  if (p.processorGroups > 1) topology.push(`${p.processorGroups} processor groups`);
  resultMetric(facts, "Topology", topology.join(" · "));
  resultMetric(facts, "Available RAM", `${formatBytes(m.availableMemoryBytes)} / ${formatBytes(m.physicalMemoryBytes)}`);
  resultMetric(facts, "Power", [m.power, m.batteryPercent === null ? null : `${m.batteryPercent}%`].filter(Boolean).join(" · "));
  for (const volume of m.volumes) resultMetric(facts, volume.root + " available", formatBytes(volume.availableBytes));
  const devices = byId("machine-devices");
  devices.replaceChildren();
  for (const g of m.graphics) devices.append(tag("p", `${g.name} · ${formatBytes(g.dedicatedBytes)} dedicated` +
    (g.integrated ? " · Integrated GPU" : "") + (g.cudaCasts ? " · CUDA casts available" : "") +
    (g.vulkanCasts ? " · Vulkan casts available" : "")));
  if (!m.graphics.length) devices.append(tag("p", "No display adapter was identified.", "secondary"));
}
function renderHistory() {
  set("result-count", state.history.length || "");
  const list = byId("history");
  list.replaceChildren();
  if (!activeId || !state.history.some(j => j.id === activeId)) activeId = state.history[0]?.id;
  for (const item of state.history.slice(0, 100)) {
    const row = button("", () => { activeId = item.id; renderHistory(); }, "history-item");
    row.setAttribute("aria-pressed", String(activeId === item.id));
    row.append(tag("strong", pathName(item.request.destination)),
      tag("small", formatName(item.report.target) + " · " + formatBytes(item.report.outputBytes), "secondary"));
    list.append(row);
  }
  const detail = byId("result-detail");
  detail.replaceChildren();
  const item = state.history.find(j => j.id === activeId);
  if (!item) {
    detail.append(tag("h2", "No exports yet"), tag("p", "Completed conversions and their evidence appear here.", "secondary"));
    return;
  }
  const r = item.report;
  const language = r.kind === "LanguageModel";
  const actions = tag("div", "", "actions");
  actions.append(button("Show in Explorer", () => rpc("showExport", { id: item.id })),
    button("Verify SHA-256", async () => { await rpc("verify", { id: item.id }); set("audit-state", "SHA-256 matches the export report."); }),
    button("Branch recipe", async () => { applyWorkspace(await rpc("branch", { id: item.id })); view("workbench"); }));
  if (state.comfyCoverageAvailable && r.artifactFile === "model.safetensors" &&
      ["Checkpoint", "DiffusionModel"].includes(r.kind)) {
    const verifyLoad = button("Check load in ComfyUI", async () => {
      const checked = await checkComfyLoad({ id: item.id });
      const current = state.history.findIndex(entry => entry.id === item.id);
      if (checked && current >= 0) state.history[current] = { ...state.history[current], comfyLoad: checked };
      renderHistory();
    });
    verifyLoad.disabled = state.running;
    actions.append(verifyLoad);
  }
  if (item.runtimeComparable) {
    const compare = button(language ? "Check text generation" : "Compare in runtime", async () => {
      if (state.running) return;
      state.running = true;
      renderControls();
      compare.disabled = true;
      try {
        const evaluated = await rpc("verifyRuntime", { id: item.id });
        if (evaluated) state.history[state.history.indexOf(item)] = evaluated;
      } finally {
        state.running = false;
        byId("progress-pause").hidden = true;
        renderControls();
        renderHistory();
      }
    });
    actions.append(compare);
  }
  const metrics = tag("dl", "", "result-metrics");
  const saving = 100 * (1 - r.outputBytes / r.sourceBytes);
  resultMetric(metrics, "File size", formatBytes(r.outputBytes));
  resultMetric(metrics, "Smaller on disk", saving.toFixed(1) + "%");
  resultMetric(metrics, "Elapsed time", duration(r.wallSeconds));
  const proof = tag("div", "", "proof");
  const comparison = r.runtimeEvidence;
  proof.append(tag("strong", r.runtimeVerified ? (language ? "Text generation passed" : "Runtime comparison passed") : comparison ?
    "Runtime comparison exceeded a fidelity threshold" : "Format checked · Runtime comparison pending"),
    tag("p", typeof comparison?.workload === "string" ? comparison.workload :
      runtimeDimensions(comparison) ?? r.pendingChecks[0] ?? r.runtime));
  if (r.selectionEvidence) proof.append(tag("p", r.selectionEvidence.decision));
  if (item.comfyLoad) proof.append(tag("p", comfyLoadSummary(item.comfyLoad)));
  if (r.gpuFit) proof.append(tag("p", `${formatBytes(r.gpuFit.workload.maximumVramBytes)} GPU budget · ${r.gpuFit.workload.width} × ${r.gpuFit.workload.height}`));
  if (r.fullPrecisionMatmul?.length) {
    const scope = r.fullPrecisionMatmul.includes("*") ? "All packed linears" : `${r.fullPrecisionMatmul.length} packed linears`;
    proof.append(tag("p", scope + " use floating-point matrix multiplication"));
  }
  const proofLinks = tag("details");
  proofLinks.append(tag("summary", "Verification details"));
  const remaining = tag("ul");
  for (const check of r.pendingChecks) remaining.append(tag("li", check));
  remaining.append(tag("li", "Destination runtime · " + r.runtime), tag("li", "Execution · " + r.device),
    tag("li", "Peak process memory · " + formatBytes(r.peakWorkingSetBytes)), tag("li", "SHA-256 · " + r.artifactSha256));
  if (language && comparison) {
    if (Number.isFinite(comparison.sourcePerplexity)) {
      remaining.append(tag("li", `Source perplexity ${comparison.sourcePerplexity.toFixed(3)}`));
      for (const trial of comparison.trials ?? []) {
        if (Number.isFinite(trial.perplexity)) remaining.append(tag("li",
          `${trial.recipe === comparison.selected ? "Selected " : ""}${trial.recipe} · perplexity ${trial.perplexity.toFixed(3)} · ${formatBytes(trial.bytes)}`));
      }
    }
  } else if (comparison) {
    remaining.append(tag("li", `${comparison.runtime} · torch ${comparison.torch} · ${comparison.device.toUpperCase()}`));
    for (const [i, item] of (comparison.cases ?? []).entries()) {
      if (Number.isFinite(item.relative_rmse))
        remaining.append(tag("li", `Case ${i + 1} · ${(item.relative_rmse * 100).toFixed(3)}% relative RMS error`));
      const measures = [];
      for (const [key, label] of [["first_denoised", "First prediction"], ["middle_denoised", "Middle prediction"],
        ["final_latent", "Final latent"], ["image", "Decoded output"], ["frame_delta", "Frame-to-frame change"]]) {
        const error = item[key]?.relative_rmse;
        const limit = comparison.gates?.[key + "_relative_rmse"];
        if (Number.isFinite(error))
          measures.push(`${label} ${(error * 100).toFixed(1)}%${error > limit ? ` (${(limit * 100).toFixed(0)}% limit)` : ""}`);
      }
      if (measures.length) remaining.append(tag("li", `Seed ${item.seed} · RMS error · ${measures.join(" · ")}`));
    }
  }
  proofLinks.append(remaining);
  const auditState = tag("p", "", "secondary");
  auditState.id = "audit-state";
  detail.append(tag("h2", pathName(item.request.destination)), actions, metrics, proof);
  if (comparison?.performance || comparison?.isolated_arms) detail.append(runtimePerformance(comparison));
  if (r.gpuFit) detail.append(gpuFitComparison(r.gpuFit));
  if (r.nativeTimings) {
    const timings = r.nativeTimings;
    const phases = tag("details");
    phases.append(tag("summary", timings.resumedFromCheckpoint ? "Conversion timing since resume" : "Conversion timing"));
    const breakdown = tag("dl", "", "result-metrics");
    resultMetric(breakdown, "Read layout and plan", duration(timings.planningSeconds));
    if (timings.sourceHashSeconds != null) resultMetric(breakdown, "Read and hash source", duration(timings.sourceHashSeconds));
    resultMetric(breakdown, "Encode and save checkpoints", duration(timings.encodeAndCheckpointSeconds));
    resultMetric(breakdown, "Verify and copy companions", duration(timings.verifyAndCopyCompanionsSeconds));
    phases.append(breakdown);
    detail.append(phases);
  }
  detail.append(proofLinks, auditState);
  if (r.weightEvidence?.length) {
    detail.append(tag("h3", r.activationCalibrationSha256 ? "Measured recipe error" : "Measured weight error"));
    const figure = tag("div", "", "quality-rows");
    const largest = [...r.weightEvidence].sort((a, b) => b.relativeRmse - a.relativeRmse).slice(0, 8);
    const maximum = Math.max(0.00001, ...largest.map(v => Math.max(v.relativeRmse, v.baselineRelativeRmse)));
    for (const entry of largest) {
      const row = tag("div", "", "quality-row");
      const meter = tag("meter", "", "fidelity-meter");
      meter.max = maximum;
      meter.value = entry.relativeRmse;
      meter.setAttribute("aria-label", entry.tensor + " relative RMS error");
      const score = (entry.relativeRmse * 100).toFixed(3) + "%";
      const baseline = (entry.baselineRelativeRmse * 100).toFixed(3) + "%";
      row.title = entry.recipe + " · " + entry.samples.toLocaleString() + " measured values";
      row.append(tag("code", entry.tensor), meter, tag("small", score + " / " + baseline, "secondary"));
      figure.append(row);
    }
    detail.append(tag("p", "Selected / reference relative RMS error. Measurements are at the weight level.", "secondary"), figure);
  }
}
function runtimeDimensions(comparison) {
  const spec = typeof comparison?.workload === "object" ? comparison.workload : comparison;
  if (!spec?.width || !spec.height || !spec.steps) return null;
  const frames = spec.frames > 1 ? ` · ${spec.frames} frames` : "";
  return `${spec.width} × ${spec.height}${frames} · ${spec.steps} steps`;
}
function runtimePerformance(comparison) {
  const { source, export: exported } = comparison.performance ?? comparison.isolated_arms;
  const table = tag("table", "", "runtime-performance");
  const fit = comparison.gpu_fit;
  const title = fit ? "Image generation" : Number.isFinite(source.seconds) ? "Runtime comparison" : "Denoising";
  table.append(tag("caption", [title, runtimeDimensions(comparison)].filter(Boolean).join(" · ")));
  const header = tag("thead");
  const columns = tag("tr");
  for (const title of ["Measurement", "Source", "Export"]) columns.append(tag("th", title));
  header.append(columns);
  const body = tag("tbody");
  const seconds = value => `${value.toFixed(2)} s`;
  if (fit) {
    add("Time to first image", seconds(fit.source.cold.seconds), seconds(fit.export.cold.seconds));
    add("Warm image time", seconds(fit.source.median_warm_seconds), seconds(fit.export.median_warm_seconds));
    add("Peak GPU memory", formatBytes(fit.source.peak_device_bytes), formatBytes(fit.export.peak_device_bytes));
    add("Offloaded denoiser weights", formatBytes(fit.source.denoiser_offloaded_bytes), formatBytes(fit.export.denoiser_offloaded_bytes));
  } else {
    if (Number.isFinite(source.seconds) && Number.isFinite(exported.seconds))
      add("Load, denoise and decode", seconds(source.seconds), seconds(exported.seconds));
    if (Number.isFinite(source.median_denoise_seconds) && Number.isFinite(exported.median_denoise_seconds))
      add("Median denoise time", seconds(source.median_denoise_seconds), seconds(exported.median_denoise_seconds));
    addMemory("Sampled peak GPU memory", source.sampled_device_used_bytes, exported.sampled_device_used_bytes);
    addMemory("Peak GPU allocation", source.max_denoise_peak_allocated_bytes ?? source.peak_allocated_bytes,
      exported.max_denoise_peak_allocated_bytes ?? exported.peak_allocated_bytes);
    addMemory("Peak GPU allocator reservation", source.peak_reserved_bytes, exported.peak_reserved_bytes);
    addMemory("GPU headroom", source.reserve_gpu_bytes, exported.reserve_gpu_bytes);
  }
  table.append(header, body);
  return table;

  function addMemory(name, baseline, output) {
    if (baseline > 0 && output > 0) add(name, formatBytes(baseline), formatBytes(output));
  }
  function add(name, baseline, output) {
    const row = tag("tr");
    const heading = tag("th", name);
    heading.scope = "row";
    row.append(heading, tag("td", baseline), tag("td", output));
    body.append(row);
  }
}
function gpuFitComparison(fit) {
  const details = tag("details");
  details.append(tag("summary", "GPU benchmark candidates"));
  if (fit.lowestVramRecipe || fit.highestFidelityRecipe) {
    const leaders = tag("dl", "", "result-metrics");
    resultMetric(leaders, "Fastest qualifying", fit.selectedRecipe);
    if (fit.lowestVramRecipe) resultMetric(leaders, "Lowest measured VRAM", fit.lowestVramRecipe);
    if (fit.highestFidelityRecipe) resultMetric(leaders, "Closest to source", fit.highestFidelityRecipe);
    details.append(leaders);
  }
  const list = tag("ul");
  for (const candidate of fit.trials) {
    const status = candidate.recipe === fit.selectedRecipe ? "Selected" : candidate.equivalentMeasuredRecipe ?
      `Identical weights to ${candidate.equivalentMeasuredRecipe}` : candidate.detail ??
      (candidate.peakDeviceBytes > fit.workload.maximumVramBytes ? "Over GPU budget" : "Qualified");
    const measured = candidate.warmImageSeconds == null ? "" :
      ` · ${duration(candidate.warmImageSeconds)} warm · ${formatBytes(candidate.peakDeviceBytes)} peak`;
    list.append(tag("li", `${candidate.recipe} · ${status}${measured}`));
  }
  details.append(list);
  return details;
}
function renderRecipes() {
  const library = byId("recipe-library");
  library.replaceChildren();
  if (!state.recipes.length) library.append(tag("p", "Save a configured conversion to reuse it with another model.", "secondary"));
  for (const item of state.recipes) {
    const card = tag("article", "", "panel recipe-tile");
    card.append(tag("h2", item.name), tag("span", "Version " + item.version + " · " +
      (item.draft.gpuFit ? "Fit my GPU" : formatName(item.draft.target)), "secondary"));
    if (item.draft.preserve.length) card.append(tag("small", item.draft.preserve.length + " precision locks"));
    const row = tag("div", "", "actions");
    row.append(button("Use recipe", () => useRecipe(item.draft)),
      button("Remove", async () => { state.recipes = await rpc("removeRecipe", { id: item.id }); renderRecipes(); }, "text-button"));
    card.append(row);
    library.append(card);
  }
}
function useRecipe(recipe) {
  if (!state.source) { view("workbench"); throw new Error("Open a model before applying a recipe."); }
  if (recipe.target !== "Auto" && !state.source.targets.some(t => t.available && t.format === recipe.target))
    throw new Error("The saved recipe's format is unavailable for this source.");
  restoreRequest({ ...recipe, destination: defaultName(), allowRequantization: false }, false);
  byId("export-name").value = defaultName();
  view("workbench");
  renderWorkbench();
  schedulePlan();
}
function bind(id, action) {
  byId(id).addEventListener("click", async event => {
    try { await action(event); } catch (err) { notice(err.message); }
  });
}
async function openModel(action = "openModel") {
  notice("");
  applyWorkspace(await rpc(action));
  view("workbench");
}
bind("open", () => openModel());
bind("empty-open", () => openModel());
bind("open-folder", () => openModel("openModelFolder"));
bind("open-online", () => { byId("download-dialog").showModal(); byId("model-link").focus(); });
bind("close-download", () => byId("download-dialog").close());
bind("resume-download", () => acquireModel("resumeDownload"));
bind("merge-shards", () => acquireModel("mergeShards"));
bind("choose-comfy-profile", async () => { applyWorkspace(await rpc("chooseComfyProfile")); });
bind("verify-source-comfy", async () => {
  const path = state.source.path;
  const display = byId("source-comfy-load");
  display.hidden = false;
  display.textContent = "Checking the local loader.";
  try {
    const checked = await checkComfyLoad({});
    if (checked && path === state.source?.path && !state.sourceChanged) display.textContent = comfyLoadSummary(checked);
  } catch (error) {
    if (path === state.source?.path) display.textContent = error.message;
  }
});

function comfyLoadSummary(proof) {
  const result = `Loaded ${proof.model} in ComfyUI ${proof.comfyVersion}`;
  return proof.missingInputs.length ? `${result}. Workflow still needs ${proof.missingInputs.join(" and ")}.` :
    `${result} with a text encoder and VAE. Generation can be checked separately.`;
}
async function checkComfyLoad(data) {
  if (state.running) return null;
  state.running = true;
  renderControls();
  try {
    return await rpc("checkComfyLoad", data);
  } finally {
    state.running = false;
    byId("progress-strip").hidden = true;
    renderControls();
  }
}
bind("probe-comfy", async () => {
  const path = state.source.path;
  const display = byId("comfy-match");
  display.dataset.path = path;
  display.hidden = false;
  display.textContent = "Checking the installed ComfyUI registry…";
  const proof = await rpc("comfyCoverage");
  if (path !== state.source?.path) return;
  display.textContent = proof.model ? `ComfyUI ${proof.comfyVersion} identifies ${proof.model}` :
    proof.status === "RequiresWeightValues" ? "This family requires a full loader check." :
    "The native denoiser registry found no match for these tensor shapes.";
});
byId("model-link").addEventListener("input", () => {
  onlineListing = null;
  set("online-status", "");
  byId("online-options").hidden = true;
});
byId("online-file").addEventListener("change", showOnlineFile);
byId("download-form").addEventListener("submit", async e => {
  e.preventDefault();
  const link = byId("model-link").value.trim();
  byId("find-online").disabled = true;
  byId("online-options").hidden = true;
  set("online-status", "Looking up model files…");
  try {
    const listing = await rpc("inspectOnline", { url: link });
    if (byId("model-link").value.trim() !== link) return;
    onlineListing = listing;
    byId("online-file").replaceChildren(...listing.files.map(file => {
      const label = listing.provider === "Civitai" ? `${file.name} · File ${file.id}` :
        file.id === file.name || file.shards > 1 ? file.name : file.id;
      const option = tag("option", label);
      option.value = file.id;
      return option;
    }));
    set("online-status", `${listing.provider} · Revision ${listing.revision.slice(0, 12)}`);
    if (listing.recommendedFileId) byId("online-file").value = listing.recommendedFileId;
    byId("online-options").hidden = false;
    showOnlineFile();
  } catch (error) {
    set("online-status", error.message);
  } finally {
    byId("find-online").disabled = false;
  }
});
bind("start-download", async () => {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("download-dialog").close();
  await acquireModel("downloadModel", { url: onlineListing.url, fileId: file.id, name: file.name });
});
function selectedOnlineFile() {
  return onlineListing?.files.find(file => file.id === byId("online-file").value);
}
bind("reuse-download", async () => {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("download-dialog").close();
  await acquireModel("matchOnlineModel", { url: onlineListing.url, fileId: file.id });
});
function showOnlineFile() {
  const file = selectedOnlineFile();
  if (!file) return;
  byId("reuse-download").hidden = file.shards !== 1 || !file.sha256;
  const handoff = byId("online-comfy");
  handoff.replaceChildren();
  handoff.hidden = !file.comfyUi;
  if (file.comfyUi) {
    const { loader, modelFolder, requiredFiles } = file.comfyUi;
    handoff.append(tag("p", `ComfyUI loader ${loader}. Model folder models/${modelFolder}.`, "secondary"));
    if (requiredFiles.length) {
      const requirements = tag("ul");
      for (const item of requiredFiles)
        requirements.append(tag("li", `${item.role} · models/${item.modelFolder}/${item.name}`, "secondary"));
      handoff.append(requirements);
    }
  }
  const summary = file.shards > 1 ? `${file.shards} shards merge into one model` : file.name;
  set("online-details", `${summary} · ${formatBytes(file.bytes)} to download` +
      (file.sha256 ? ` · SHA-256 ${file.sha256.slice(0, 12)}…` : ""));
}
async function acquireModel(command, data) {
  if (state.running) return;
  state.running = true;
  notice("");
  try {
    applyWorkspace(await rpc(command, data));
    view("workbench");
  } catch (error) {
    applyWorkspace(await rpc("ready"));
    notice(error.message);
  } finally {
    state.running = false;
    byId("progress-strip").hidden = true;
    renderControls();
  }
}
bind("choose-destination", async () => { state.destination = await rpc("chooseDestination"); renderWorkbench(); schedulePlan(); });
bind("choose-language-calibration", async () => {
  const chosen = await rpc("chooseLanguageCalibration");
  if (!chosen) return;
  state.languageCalibration = chosen;
  renderWorkbench();
  schedulePlan();
});
bind("clear-language-calibration", () => {
  state.languageCalibration = null;
  renderWorkbench();
  schedulePlan();
});
bind("import-workflow", async () => {
  const chosen = await rpc("importSampling");
  if (!chosen) return;
  byId("workload-width").value = chosen.workload.width;
  byId("workload-height").value = chosen.workload.height;
  fillSampling(chosen.workload.sampling, chosen.name);
  schedulePlan();
});
bind("exact-mode", () => setMode("exact"));
bind("gpu-fit-mode", () => setMode("fit"));
bind("budget-mode", () => setMode("budget"));
bind("use-suggestion", () => selectFormat(state.suggestion.target));
bind("clear-notice", () => notice(""));
bind("undo-intent", () => {
  if (!intentUndo) return;
  const old = intentUndo;
  intentUndo = null;
  restoreRequest({ ...old, destination: old.exportName, allowRequantization: old.requantize }, false);
  byId("intent").focus();
  renderWorkbench();
  schedulePlan();
});
bind("reload-source", async () => { applyWorkspace(await rpc("reloadSource")); notice(""); });
bind("refresh-machine", loadWindowsInfo);
bind("copy-server-path", async () => { await rpc("copyServerPath"); set("server-path", "Executable path copied"); });
for (const [id, command] of [["explorer-integration", "setWindowsShell"], ["windows-notifications", "setWindowsNotifications"]]) {
  byId(id).addEventListener("change", async e => {
    const control = e.target;
    const next = control.checked;
    control.disabled = true;
    try { control.checked = await rpc(command, { enabled: next }); }
    catch (err) { control.checked = !next; notice(err.message); }
    finally { control.disabled = false; }
  });
}
bind("run", run);
bind("pause", () => rpc("cancel"));
bind("progress-pause", () => rpc("cancel"));
bind("show-tensors", () => { renderTensors(); byId("tensor-dialog").showModal(); byId("tensor-filter").focus(); });
bind("close-tensors", () => byId("tensor-dialog").close());
bind("pin-prefix", () => {
  state.pins.add(byId("tensor-filter").value.trim());
  renderPins();
  schedulePlan();
  byId("tensor-dialog").close();
});
bind("save-recipe", () => { byId("recipe-dialog").showModal(); byId("recipe-name").focus(); });
bind("close-recipe", () => byId("recipe-dialog").close());
byId("recipe-form").addEventListener("submit", async e => {
  e.preventDefault();
  if (!draft().target) return notice("Choose a format or size limit first.");
  try {
    state.recipes = await rpc("saveRecipe", { name: byId("recipe-name").value, recipe: draft() });
    renderRecipes();
    byId("recipe-dialog").close();
    view("recipes");
  } catch (err) { byId("recipe-dialog").close(); notice(err.message); }
});
byId("intent-form").addEventListener("submit", e => {
  e.preventDefault();
  try { applyIntent(); } catch (err) { notice(err.message); }
});
byId("tensor-filter").addEventListener("input", renderTensors);
byId("destination-app").addEventListener("change", () => { renderOptions(); renderPlanCompatibility(); });
byId("budget").addEventListener("input", e => { byId("budget-value").value = e.target.value; renderOptions(); schedulePlan(); });
byId("budget-value").addEventListener("input", e => { byId("budget").value = e.target.value; renderOptions(); schedulePlan(); });
for (const id of ["depth", "device", "export-name", "requantize", "float-matmul", "cpu-threads", "gpu-devices", "vram-budget", "workload-width", "workload-height", "low-disk-fit"])
  byId(id).addEventListener("input", schedulePlan);
for (const id of Object.values(samplingControls)) byId(id).addEventListener("input", () => {
  byId("fit-workflow-name").hidden = true;
  schedulePlan();
});
for (const el of document.querySelectorAll(".nav"))
  el.addEventListener("click", () => view(el.dataset.view));
document.addEventListener("keydown", e => {
  if (e.ctrlKey && e.key.toLowerCase() === "o" && !state.running) {
    e.preventDefault();
    openModel().catch(err => notice(err.message));
  } else if (e.ctrlKey && e.key === "Enter") {
    e.preventDefault();
    run();
  }
});
rpc("ready").then(applyWorkspace).catch(err => notice(err.message));
