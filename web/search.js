// Model Search (TASK-79): finds models on Hugging Face that this engine runs, and downloads them.
"use strict";

const PAGE = 40;
// The server takes this many models in one probe.
const PROBE_BATCH = 24;
const PROBE_LIMIT = 96;
// Most files with this architecture are dense, so one is shown only once its experts are seen.
const MOSTLY_DENSE = new Set(["llama"]);

const hub = {
  query: "", sort: "match", gguf: true, safetensors: false, runs: true, fits: false,
  rows: [], error: "", loading: false, started: false, seq: 0, shown: PAGE,
  moe: new Map(), probing: false, probeBudget: PROBE_LIMIT,
  refused: new Map(),
  selected: null, picked: false, page: null, pageError: "", pageSeq: 0, option: null, checks: new Map(),
  where: "", placed: false, skip: new Set(),
  speeds: new Map(), sig: "", listSig: "",
};

try {
  const saved = JSON.parse(localStorage.getItem("tfswarm.search") || "{}");
  for (const k of ["gguf", "safetensors", "runs", "fits"]) {
    if (typeof saved[k] === "boolean") {
      hub[k] = saved[k];
    }
  }
  if (["match", "likes", "downloads", "updated"].includes(saved.sort)) {
    hub.sort = saved.sort;
  }
} catch (e) {
  // Storage can be off; the filters then start at their defaults.
}

function saveFilters() {
  try {
    localStorage.setItem("tfswarm.search", JSON.stringify({ gguf: hub.gguf, safetensors: hub.safetensors, runs: hub.runs, fits: hub.fits, sort: hub.sort }));
  } catch (e) {
    // As above.
  }
}

function count(n) {
  for (const [unit, s] of [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]]) {
    if (n >= unit) {
      return (n / unit).toFixed(n / unit < 10 ? 1 : 0).replace(/\.0$/, "") + s;
    }
  }
  return String(n);
}

function ago(when) {
  const days = Math.floor((Date.now() - Date.parse(when)) / 86400000);
  if (!Number.isFinite(days)) {
    return "";
  }
  return days < 1 ? "today" : days === 1 ? "1 day ago" : `${days} days ago`;
}

function fileSize(bytes) {
  return bytes >= 1e9 ? (bytes / 1e9).toFixed(2) + " GB" : (bytes / 1e6).toFixed(1) + " MB";
}

// What the machines can hold, in bytes.
function capacity() {
  const none = { gpu: 0, local: 0, all: 0, machines: 1 };
  if (!last) {
    return none;
  }
  const of = (m, gpu) => {
    const t = m.tiers || {};
    const vram = t.unified || !gpu ? 0 : (t.vram_total_mb || 0);
    return ((m.mem_total_mb || 0) + vram) * 1048576 * 0.9;
  };
  const l = last.local;
  const t = l.tiers || {};
  const peers = last.nodes.filter((n) => n.approved && n.online && n.report);
  const local = of(l, last.gpu_build);
  return {
    gpu: last.gpu_build ? (t.unified ? l.mem_total_mb : t.vram_total_mb || 0) * 1048576 * 0.9 : 0,
    local,
    all: local + peers.reduce((sum, n) => sum + of(n.report, true), 0),
    machines: 1 + peers.length,
  };
}

function fit(bytes) {
  const c = capacity();
  if (bytes <= c.gpu) {
    return { kind: "ok", text: "Fits in GPU memory" };
  }
  if (bytes <= c.local) {
    return { kind: "info", text: "Fits in this machine's memory" };
  }
  if (bytes <= c.all) {
    return { kind: "info", text: `Fits across ${c.machines} machines` };
  }
  return { kind: "warn", text: "Larger than memory; experts stream from storage" };
}

// A guess at the size of the usual download, for the list.
function guess(r) {
  return r.params * (r.format === "gguf" ? 0.6 : /fp8/i.test(r.id) ? 1 : /fp4/i.test(r.id) ? 0.6 : 2);
}

const rowKey = (r) => r.format + ":" + r.id;

// "yes", "no", or "unknown" while the file's header has not been read.
function runs(r) {
  if (!r.runs || hub.refused.has(rowKey(r))) {
    return "no";
  }
  if (r.format !== "gguf") {
    return "yes";
  }
  const moe = hub.moe.get(r.id);
  if (moe === false || (r.file === "")) {
    return "no";
  }
  return moe === true || !MOSTLY_DENSE.has(r.arch) ? "yes" : "unknown";
}

function whyNot(r) {
  const why = r.why || hub.refused.get(rowKey(r));
  if (why) {
    return why;
  }
  return r.format === "gguf" && r.file === "" ? "It has no model file" : "It is not a mixture-of-experts model";
}

function listed() {
  const cap = capacity().all;
  // The one being read stays, even once its header has ruled it out.
  const on = hub.selected && hub.picked ? rowKey(hub.selected) : "";
  return hub.rows.filter((r) => (!hub.runs || runs(r) === "yes" || rowKey(r) === on) && (!hub.fits || r.params === 0 || guess(r) <= cap));
}

async function search() {
  const seq = ++hub.seq;
  hub.started = true;
  hub.loading = true;
  hub.error = "";
  hub.shown = PAGE;
  hub.probeBudget = PROBE_LIMIT;
  drawList();
  try {
    const answer = await api("/api/hub/search", { query: hub.query, sort: hub.sort, gguf: hub.gguf, safetensors: hub.safetensors });
    if (seq !== hub.seq) {
      return;
    }
    hub.rows = answer.models;
    if (hub.gguf && hub.safetensors) {
      const by = { likes: (r) => r.likes, downloads: (r) => r.downloads, updated: (r) => Date.parse(r.updated) || 0 }[hub.sort];
      if (by) {
        hub.rows.sort((a, b) => by(b) - by(a));
      } else {
        // Both lists come best first, so they alternate.
        const lists = ["gguf", "safetensors"].map((f) => hub.rows.filter((r) => r.format === f));
        hub.rows = [];
        for (let i = 0; i < Math.max(lists[0].length, lists[1].length); i++) {
          hub.rows.push(...lists.map((l) => l[i]).filter(Boolean));
        }
      }
    }
  } catch (e) {
    if (seq !== hub.seq) {
      return;
    }
    hub.rows = [];
    hub.error = e.message;
  }
  hub.loading = false;
  hub.picked = false;
  $("hublist").scrollTop = 0;
  settle();
}

// Draws the list, selects a model if none of those shown is, and reads more headers.
function settle() {
  const rows = listed().slice(0, hub.shown);
  const still = hub.selected && rows.some((r) => rowKey(r) === rowKey(hub.selected));
  if (!still && !(hub.picked && hub.selected)) {
    select(rows[0] || null, false);
  }
  drawList();
  probeMore();
}

async function probeMore() {
  if (hub.probing || hub.loading) {
    return;
  }
  const want = [];
  let good = 0;
  for (const r of hub.rows) {
    if (good >= hub.shown || want.length >= PROBE_BATCH) {
      break;
    }
    if (r.format !== "gguf" || !r.runs || !r.file) {
      good += r.format !== "gguf" && r.runs ? 1 : 0;
      continue;
    }
    if (hub.moe.has(r.id)) {
      good += hub.moe.get(r.id) !== false ? 1 : 0;
      continue;
    }
    want.push({ id: r.id, file: r.file, arch: r.arch });
  }
  want.length = Math.min(want.length, hub.probeBudget);
  if (want.length === 0) {
    return;
  }
  hub.probeBudget -= want.length;
  hub.probing = true;
  drawList();
  try {
    const answer = await api("/api/hub/probe", { models: want });
    for (const m of answer.models) {
      hub.moe.set(m.id, m.moe);
    }
  } catch (e) {
    // Left as unknown; picking a model checks its header anyway.
    for (const m of want) {
      hub.moe.set(m.id, null);
    }
  }
  hub.probing = false;
  settle();
}

function drawList() {
  const all = listed();
  const rows = all.slice(0, hub.shown);
  const busy = hub.loading || hub.probing;
  $("hubtitle").textContent = hub.loading ? "Searching..." : hub.query ? `${all.length} model${all.length === 1 ? "" : "s"}` : "Popular models";
  $("hubclear").hidden = $("hubquery").value === "";
  const kids = rows.map((r) => {
    const [owner, name] = r.id.split("/");
    const on = hub.selected && rowKey(hub.selected) === rowKey(r);
    const bad = runs(r) === "no";
    return el("div", { class: "hubrow" + (on ? " on" : "") + (bad ? " off" : ""), role: "option", id: on ? "hubon" : null, "aria-selected": on ? "true" : "false", onclick: () => openModel(r) },
      el("div", { class: "line" },
        el("b", { title: r.id }, name),
        el("span", { class: "pill", title: "Likes" }, "♥ " + count(r.likes)),
        el("span", { class: "pill", title: "Downloads" }, "↓ " + count(r.downloads))),
      el("div", { class: "line sub" },
        el("span", {}, owner),
        hub.gguf && hub.safetensors ? el("span", { class: "fixed" }, r.format === "gguf" ? "GGUF" : "Safetensors") : null,
        el("span", { class: "fixed" }, ago(r.updated))),
      bad ? el("div", { class: "why" }, whyNot(r)) : null);
  });
  if (hub.error) {
    kids.push(el("div", { class: "hubnote error" }, hub.error));
  } else if (!hub.gguf && !hub.safetensors) {
    kids.push(el("div", { class: "hubnote" }, "Choose a format."));
  } else if (rows.length === 0 && !busy) {
    const hidden = hub.rows.length;
    kids.push(el("div", { class: "hubnote" }, hidden > 0 ? `${hidden} model${hidden === 1 ? " was" : "s were"} found, but the filters hide ${hidden === 1 ? "it" : "them all"}.` : "No models found."));
  }
  if (busy) {
    kids.push(el("div", { class: "hubnote" }, hub.loading ? "Searching Hugging Face..." : "Checking compatibility..."));
  } else if (all.length > hub.shown || (hub.probeBudget === 0 && hub.rows.some((r) => runs(r) === "unknown" && !hub.moe.has(r.id)))) {
    kids.push(el("button", { type: "button", class: "more", onclick: more }, "Show more"));
  }
  $("hublist").replaceChildren(...kids);
  if (hub.selected && $("hubon")) {
    $("hublist").setAttribute("aria-activedescendant", "hubon");
  } else {
    $("hublist").removeAttribute("aria-activedescendant");
  }
  const cap = capacity().all;
  $("hubcap").textContent = cap > 0 ? `Up to ${(cap / 1e9).toFixed(0)} GB` : "";
}

function more() {
  hub.shown += PAGE;
  hub.probeBudget = PROBE_LIMIT;
  settle();
}

// Small screens show the list and the picked model one at a time, each with its own address for the back button.
// The same test as in dashboard.css.
const onePane = matchMedia("(max-width: 1000px), (max-height: 500px)");

function openModel(r) {
  select(r, true);
  if (onePane.matches) {
    hub.listTop = $("searchview").scrollTop;
    location.hash = "#hubmodel";
  }
}

let pageTimer = null;

function select(r, picked) {
  hub.picked = picked;
  if (hub.selected && r && rowKey(hub.selected) === rowKey(r) && (hub.page || pageTimer)) {
    return;
  }
  hub.selected = r;
  hub.page = null;
  hub.pageError = "";
  hub.option = null;
  const seq = ++hub.pageSeq;
  clearTimeout(pageTimer);
  pageTimer = null;
  closeOptions();
  if (picked) {
    drawList();
  }
  drawPage();
  if (r) {
    // Waits a moment, so arrowing down the list does not fetch every model.
    pageTimer = setTimeout(() => loadPage(r, seq), picked ? 200 : 50);
  }
}

async function loadPage(r, seq) {
  let page = null;
  let error = "";
  try {
    page = await api("/api/hub/model", { repo: r.id });
  } catch (e) {
    error = e.message;
  }
  if (seq !== hub.pageSeq) {
    return;
  }
  pageTimer = null;
  hub.page = page;
  hub.pageError = error;
  if (page) {
    page.options = page.options.filter((o) => o.format === r.format).sort((a, b) => a.bytes - b.bytes);
    hub.option = recommended(page.options) || page.options[0] || null;
    const c = capacity();
    if (hub.option && !hub.placed) {
      hub.where = hub.option.bytes > c.local && hub.option.bytes <= c.all && !noShare(hub.option) ? "nodes" : "";
    }
    checkOption();
  }
  drawPage();
  $("hubpage").scrollTop = 0;
}

// Q4_K_M where it fits, or else the largest that does.
function recommended(options) {
  const good = options.filter((o) => !o.why && (hub.checks.get(checkKey(o)) || {}).ok !== false);
  const cap = capacity().all;
  const fits = good.filter((o) => cap === 0 || o.bytes <= cap);
  const named = (q) => fits.find((o) => o.label === q);
  return named("Q4_K_M") || named("UD-Q4_K_M") || fits[fits.length - 1] || good[0] || null;
}

const checkKey = (o) => hub.page.id + "@" + hub.page.commit + "/" + o.file;

let checkTimer = null;

// Has the engine read the chosen file's header.
function checkOption() {
  const o = hub.option;
  clearTimeout(checkTimer);
  if (!o || o.why || (hub.page.gated && !hub.page.token)) {
    return;
  }
  const key = checkKey(o);
  if (hub.checks.has(key)) {
    return;
  }
  const seq = hub.pageSeq;
  const row = hub.selected;
  const body = { repo: hub.page.id, commit: hub.page.commit, file: o.file };
  checkTimer = setTimeout(async () => {
    hub.checks.set(key, { busy: true });
    let answer = null;
    try {
      answer = await api("/api/hub/check", body);
      hub.checks.set(key, answer);
      // A bad weight format says nothing of the repository's other files.
      if (!answer.ok && !/format/.test(answer.reason)) {
        hub.refused.set(rowKey(row), answer.reason);
      }
    } catch (e) {
      hub.checks.set(key, { failed: e.message });
    }
    if (seq === hub.pageSeq) {
      drawChoice();
    }
    if (hub.refused.has(rowKey(row))) {
      settle();
    }
    if (hub.checks.get(key).failed) {
      hub.checks.delete(key);
    }
  }, 400);
}

function drawPage() {
  const r = hub.selected;
  const p = hub.page;
  if (!r) {
    $("hubpage").replaceChildren(el("div", { class: "hubnote" }, hub.loading ? "" : "Pick a model to see its download options."));
    return;
  }
  const [owner] = r.id.split("/");
  const copy = el("button", { type: "button", class: "small", title: "Copy the name", onclick: () => copyOn(copy, r.id) }, "Copy");
  const chips = [["Params", count((p && p.params) || r.params)], ["Arch", (p && p.arch) || r.arch], ["Format", r.format === "gguf" ? "GGUF" : "Safetensors"], ["Context", p && p.context ? p.context.toLocaleString() + " tokens" : ""]];
  const kids = [
    el("div", { class: "hubhead" }, el("h1", {}, r.id), copy),
    el("div", { class: "row" },
      el("span", { class: "pill" }, "↓ " + r.downloads.toLocaleString()),
      el("span", { class: "pill" }, "♥ " + r.likes.toLocaleString()),
      el("span", { class: "muted" }, r.updated ? "Last updated: " + ago(r.updated) : ""),
      el("span", { class: "grow" }),
      el("a", { class: "button small", href: "https://huggingface.co/" + r.id, target: "_blank", rel: "noopener noreferrer" }, "Model Card ↗")),
    el("div", { class: "chips" }, ...chips.filter((c) => c[1] && c[1] !== "0").map(([k, v]) => el("div", {}, el("span", {}, k), el("b", {}, v)))),
    el("section", { id: "hubchoice", class: "card" }),
  ];
  if (hub.pageError) {
    kids.push(el("p", { class: "error" }, hub.pageError));
  } else if (!p) {
    kids.push(el("p", { class: "muted" }, "Loading..."));
  } else if (p.readme) {
    kids.push(markdown(p.readme, p.id));
  }
  kids.push(el("p", {}, el("button", { type: "button", class: "small", onclick: () => {
    hub.listTop = 0;
    if (location.hash === "#hubmodel") {
      location.hash = "#search";
    }
    setQuery(owner + "/");
  } }, "More from " + owner)));
  $("hubpage").replaceChildren(...kids);
  drawChoice();
}

const optionName = (o) => o.file ? o.file.split("/").pop() : hub.page.id.split("/")[1];

function optionTitle(o) {
  return el("span", { class: "opt" }, el("span", { class: "tag" }, o.format === "gguf" ? "GGUF" : "Safetensors"), el("span", { class: "name" }, optionName(o)), o.label ? el("span", { class: "tag strong" }, o.label) : null);
}

function drawChoice() {
  const box = $("hubchoice");
  if (!box) {
    return;
  }
  const p = hub.page;
  const o = hub.option;
  box.hidden = !p;
  if (!p) {
    return;
  }
  if (!o) {
    box.replaceChildren(el("h2", {}, "Download Options"), el("p", { class: "error" }, "This repository has no model this engine could run."));
    return;
  }
  const f = fit(o.bytes);
  const c = hub.checks.get(checkKey(o));
  const locked = p.gated && !p.token;
  let verdict = { kind: "info", text: "Checking that the engine can run it..." };
  if (o.why) {
    verdict = { kind: "bad", text: o.why };
  } else if (locked) {
    verdict = { kind: "warn", text: "Gated: accept its terms on Hugging Face, then put a token in hf.token beside the settings file and restart." };
  } else if (c && c.failed) {
    verdict = { kind: "warn", text: c.failed };
  } else if (c && c.ok === false) {
    verdict = { kind: "bad", text: c.reason };
  } else if (c && c.ok) {
    verdict = { kind: "ok", text: `Runs on TFSwarm: ${c.family}, ${c.layers} layers, ${c.experts} experts with ${c.top_k} used per token` };
  }
  const can = !o.why && !locked && !(c && c.ok === false) && !!c && !c.busy;
  const name = optionName(o);
  const online = onlineNodes();
  const across = online.length > 0 && hub.where === "nodes";
  const buttons = across ? shareButtons(name, can && !noShare(o)) : [downloadButton(name, o, can)];
  const radio = (value, text) => {
    const input = el("input", { type: "radio", name: "hubwhere", value, onchange: () => {
      hub.where = value;
      hub.placed = true;
      drawChoice();
      $("hubchoice").querySelector("input[name=hubwhere]:checked").focus();
    } });
    input.checked = (value === "nodes") === across;
    return el("label", {}, input, text);
  };
  if (across && noShare(o) && verdict.kind !== "bad") {
    verdict = { kind: "bad", text: noShare(o) };
  }
  const picks = !across ? null : el("div", { class: "field" }, "Nodes", el("div", { class: "picks" }, ...online.map((n) => {
    const input = el("input", { type: "checkbox", value: n, onchange: () => {
      if (input.checked) {
        hub.skip.delete(n);
      } else {
        hub.skip.add(n);
      }
      drawChoice();
      const again = [...$("hubchoice").querySelectorAll(".picks input")].find((x) => x.value === n);
      again.focus();
    } });
    input.checked = !hub.skip.has(n);
    return el("label", { class: "pick" }, input, n);
  })), el("span", { class: "hint" }, "This machine and each node you tick download and store only their own part."));
  box.replaceChildren(...[
    el("h2", {}, "Download Options"),
    el("button", { type: "button", id: "hubpick", "aria-expanded": "false", onclick: toggleOptions }, optionTitle(o), el("span", { class: "muted" }, fileSize(o.bytes) + " \u25be")),
    online.length ? el("div", { class: "segments", role: "radiogroup", "aria-label": "Where to store it" }, radio("here", "This machine"), radio("nodes", "Across nodes")) : null,
    picks,
    el("div", { class: "row" }, el("span", { class: "fit " + f.kind }, f.text), el("span", { class: "grow" }), ...buttons),
    el("progress", { id: "hubshare", max: "1", "aria-label": "Share progress", hidden: true }),
    el("div", { class: "verdict", id: "hubsharemsg", "aria-live": "polite" }),
    el("div", { class: "verdict " + verdict.kind, "aria-live": "polite" }, verdict.text),
    el("div", { class: "error", id: "huberror", role: "alert" }),
  ].filter(Boolean));
  drawShare();
}

function downloadButton(name, o, can) {
  const going = (last && last.downloads || []).find((d) => d.name === name && d.state !== "done");
  const indexing = last && (last.local.indexing || []).find((m) => m.name === name);
  if (last && last.local.models.some((m) => m.name === name)) {
    return el("button", { type: "button", class: "primary", onclick: () => useModel(name) }, "Load it");
  }
  if (indexing) {
    return el("button", { type: "button", disabled: true }, indexing.state === "failed" ? "Could not be indexed" : "Indexing...");
  }
  if (going) {
    return el("button", { type: "button", onclick: () => showDownloads(true) }, "In downloads");
  }
  return el("button", { type: "button", class: "primary", disabled: !can, onclick: startDownload }, "Download " + fileSize(o.bytes));
}

// Why a model the engine runs cannot be split over machines, if it cannot.
function noShare(o) {
  return o.format === "safetensors" && o.label ? `${o.label} checkpoints cannot be split across nodes yet` : "";
}

const chosenNodes = () => onlineNodes().filter((n) => !hub.skip.has(n));

function shareButtons(name, can) {
  const run = last.share;
  const nodes = chosenNodes();
  const ours = run && run.model === name;
  if (run && run.busy) {
    return [el("button", { type: "button", disabled: true }, ours || run.repo === hub.page.id ? "Sharing..." : "Another model is being shared")];
  }
  if (ours && !run.failed && run.nodes.length === nodes.length && run.nodes.every((n) => nodes.includes(n))) {
    const ready = last.local.models.some((m) => m.name === name);
    return [el("button", { type: "button", class: "primary", disabled: !ready, onclick: () => useModel(name, run.nodes) }, ready ? `Load on ${nodes.length + 1} machines` : "Getting ready...")];
  }
  return [el("button", { type: "button", class: "primary", disabled: !can || nodes.length === 0, onclick: shareModel }, nodes.length === 0 ? "Choose a node" : `${ours && run.failed ? "Try again on" : "Share across"} ${nodes.length + 1} machines`)];
}

// How the share of the model on show is going.
function drawShare() {
  const bar = $("hubshare");
  if (!bar || !hub.page || !hub.option) {
    return;
  }
  const run = last && last.share;
  const name = optionName(hub.option);
  const show = !!run && hub.where === "nodes" && (run.model ? run.model === name : run.repo === hub.page.id);
  const part = show ? shareDone(run) : null;
  bar.hidden = part === null;
  bar.value = part || 0;
  const finished = show && !run.busy && !run.failed;
  const text = finished ? `Shared and checked on this machine and ${plural(run.nodes.length, "node")}` : show ? run.message : "";
  const note = $("hubsharemsg");
  if (note.textContent !== text) {
    note.textContent = text;
  }
  note.hidden = text === "";
  note.className = "verdict" + (show && run.failed ? " bad" : finished ? " ok" : "");
}

function closeOptions() {
  const m = $("huboptions");
  if (m) {
    m.remove();
    $("hubpick").setAttribute("aria-expanded", "false");
  }
}

function toggleOptions() {
  if ($("huboptions")) {
    return closeOptions();
  }
  const best = recommended(hub.page.options);
  const menu = el("div", { id: "huboptions", role: "listbox" }, el("div", { class: "muted head" }, "Choose a download option"),
    ...hub.page.options.map((o) => {
      const f = fit(o.bytes);
      const seen = hub.checks.get(checkKey(o));
      const why = o.why || (seen && seen.ok === false ? seen.reason : "");
      return el("button", { type: "button", role: "option", "aria-selected": o === hub.option ? "true" : "false", class: why ? "off" : "", title: why || f.text, onclick: () => {
        hub.option = o;
        closeOptions();
        checkOption();
        drawChoice();
      } },
        el("span", { class: "mark" }, o === hub.option ? "✓" : ""),
        optionTitle(o),
        o === best ? el("span", { class: "tag best" }, "Recommended") : null,
        el("span", { class: "grow" }),
        why ? el("span", { class: "why" }, why) : el("span", { class: "fit dotonly " + f.kind }),
        el("span", { class: "bytes" }, fileSize(o.bytes)));
    }));
  $("hubpick").after(menu);
  $("hubpick").setAttribute("aria-expanded", "true");
}

async function startDownload() {
  const o = hub.option;
  const button = this;
  button.disabled = true;
  try {
    await api("/api/hub/download", { repo: hub.page.id, commit: hub.page.commit, file: o.file });
    await refresh();
    showDownloads(true);
  } catch (e) {
    button.disabled = false;
    $("huberror").textContent = e.message;
  }
}

async function shareModel() {
  const button = this;
  button.disabled = true;
  $("huberror").textContent = "";
  try {
    await api("/api/shares", { repo: hub.page.id, file: hub.option.file, revision: hub.page.commit, source: "auto", nodes: chosenNodes() });
    await refresh();
  } catch (e) {
    button.disabled = false;
    $("huberror").textContent = e.message;
  }
}

function showDownloads(on) {
  const panel = $("dlpanel");
  if (on !== panel.matches(":popover-open")) {
    panel.togglePopover();
  }
}
$("dlpanel").addEventListener("toggle", (ev) => {
  if (ev.newState === "open") {
    place($("dlpanel"), $("dlbtn"));
  }
});

async function controlDownload(id, action) {
  try {
    await api("/api/hub/control", { id, action });
    $("dlerror").textContent = "";
  } catch (e) {
    $("dlerror").textContent = e.message;
  }
  await refresh();
}

function downloadRow(d) {
  const act = (action, text) => el("button", { type: "button", class: "small", "data-act": action, onclick: async () => {
    if (action !== "cancel" || await ask("Cancel this download?", `What has arrived of ${d.name} is deleted.`, "Cancel download", true)) {
      controlDownload(d.id, action);
    }
  } }, text);
  const row = el("div", { class: "dl", "data-id": d.id },
    el("div", { class: "line" }, el("b", { title: d.repo }, d.name), el("span", { class: "fixed pct" })),
    el("progress", { max: "1" }),
    el("div", { class: "line sub" }, el("span", { class: "what" }), act("pause", "Pause"), act("resume", "Resume"), el("button", { type: "button", class: "small", "data-act": "use", onclick: () => {
      showDownloads(false);
      useModel(d.name);
    } }, "Use"), act("cancel", "Cancel")));
  return row;
}

// Rows are updated in place, so a click is not lost to a redraw.
function drawDownloads(s) {
  const list = s.downloads || [];
  const now = performance.now();
  const rows = [...document.querySelectorAll("#dlpanel .dl[data-id]")];
  for (const row of rows) {
    if (!list.some((d) => String(d.id) === row.dataset.id)) {
      row.remove();
    }
  }
  const filter = $("dlfilter").value.trim().toLowerCase();
  for (const d of list) {
    const row = rows.find((x) => x.dataset.id === String(d.id)) || downloadRow(d);
    const box = $(d.state === "done" ? "dldone" : "dllist");
    if (row.parentNode !== box) {
      box.prepend(row);
    }
    row.hidden = !(d.repo + " " + d.name).toLowerCase().includes(filter);
    const was = hub.speeds.get(d.id);
    let speed = was ? was.speed : 0;
    if (!was || d.state !== "downloading") {
      hub.speeds.set(d.id, { at: now, done: d.done, speed: 0 });
      speed = 0;
    } else if (now - was.at >= 900) {
      const fresh = Math.max(0, (d.done - was.done) / (now - was.at) * 1000);
      speed = was.speed ? was.speed * 0.7 + fresh * 0.3 : fresh;
      hub.speeds.set(d.id, { at: now, done: d.done, speed });
    }
    const part = d.total ? d.done / d.total : 0;
    row.querySelector("progress").value = part;
    row.querySelector(".pct").textContent = d.state === "done" ? "" : Math.floor(part * 100) + "%";
    const ready = s.local.models.some((m) => m.name === d.name);
    const left = speed > 0 ? (d.total - d.done) / speed : 0;
    const time = left > 5400 ? `, ${(left / 3600).toFixed(1)} hours left` : left > 90 ? `, ${Math.round(left / 60)} min left` : left > 0 ? `, ${Math.ceil(left)} s left` : "";
    row.querySelector(".what").textContent = {
      downloading: `${fileSize(d.done)} of ${fileSize(d.total)}` + (speed > 0 ? `, ${(speed / 1e6).toFixed(1)} MB/s${time}` : ""),
      checking: "Checking what has arrived",
      paused: `Paused at ${fileSize(d.done)} of ${fileSize(d.total)}`,
      done: ready ? `${fileSize(d.total)}, ready to load` : `${fileSize(d.total)}, indexing`,
      failed: d.why,
    }[d.state];
    row.querySelector(".what").classList.toggle("error", d.state === "failed");
    row.querySelector("progress").hidden = d.state === "done";
    const show = { pause: d.state === "downloading" || d.state === "checking", resume: d.state === "paused" || d.state === "failed", use: d.state === "done" && ready, cancel: d.state !== "done" };
    for (const b of row.querySelectorAll("button")) {
      b.hidden = !show[b.dataset.act];
    }
  }
  const busy = list.filter((d) => d.state === "downloading" || d.state === "checking").length;
  const run = s.share && s.share.busy ? s.share : null;
  const share = $("dlshare");
  share.hidden = !run;
  if (run) {
    const part = shareDone(run);
    share.querySelector("b").textContent = `${run.model || run.repo} (across nodes)`;
    share.querySelector(".pct").textContent = part === null ? "" : Math.floor(part * 100) + "%";
    share.querySelector("progress").hidden = part === null;
    share.querySelector("progress").value = part || 0;
    share.querySelector(".what").textContent = run.message;
  }
  $("dlcount").textContent = busy + (run ? 1 : 0) || "";
  $("morecount").textContent = $("dlcount").textContent;
  $("dlempty").hidden = list.length > 0 || !!run;
  $("dlfilter").hidden = list.length === 0;
  $("dlgoing").hidden = !run && !list.some((d) => d.state !== "done");
  $("dlover").hidden = !list.some((d) => d.state === "done");
}

// Called with every state the page polls.
function renderSearch(s) {
  drawDownloads(s);
  const cap = Math.round(capacity().all / 1e9);
  const listSig = String(cap);
  if (listSig !== hub.listSig) {
    hub.listSig = listSig;
    drawList();
  }
  // Only what changes the buttons redraws them.
  const sig = JSON.stringify([s.downloads.map((d) => [d.name, d.state]), s.local.models.map((m) => m.name), s.local.indexing, s.nodes.map((n) => [n.name, n.approved && n.online]), s.share && [s.share.model, s.share.busy, s.share.failed], cap]);
  if (sig !== hub.sig) {
    hub.sig = sig;
    if (!$("huboptions")) {
      drawChoice();
    }
  }
  drawShare();
}

function openSearch(reading) {
  $("searchview").classList.toggle("reading", reading);
  if (!hub.started) {
    search();
  }
  if (onePane.matches) {
    // Not focused here, as that would open the keyboard over the list.
    $("searchview").scrollTop = reading ? 0 : hub.listTop || 0;
  } else {
    $("hubquery").focus();
  }
}
$("hubfilters").addEventListener("click", () => {
  const on = $("searchview").classList.toggle("filters");
  $("hubfilters").setAttribute("aria-expanded", String(on));
});

function setQuery(text) {
  $("hubquery").value = text;
  // A model's address works as well as its name.
  hub.query = text.trim().replace(/^https?:\/\/(www\.)?huggingface\.co\//i, "").split("/").slice(0, 2).join("/").replace(/[?#].*$/, "");
  search();
}

let typing = null;
$("hubquery").addEventListener("input", () => {
  clearTimeout(typing);
  $("hubclear").hidden = $("hubquery").value === "";
  typing = setTimeout(() => setQuery($("hubquery").value), 400);
});
$("hubclear").addEventListener("click", () => {
  clearTimeout(typing);
  setQuery("");
  $("hubquery").focus();
});
$("hubrefresh").addEventListener("click", () => search());

function moveSelection(ev) {
  if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") {
    return;
  }
  ev.preventDefault();
  const rows = listed().slice(0, hub.shown);
  const at = rows.findIndex((r) => hub.selected && rowKey(r) === rowKey(hub.selected));
  const next = rows[Math.max(0, Math.min(rows.length - 1, at + (ev.key === "ArrowDown" ? 1 : -1)))];
  if (next) {
    select(next, true);
    $("hubon").scrollIntoView({ block: "nearest" });
  }
}
$("hubquery").addEventListener("keydown", moveSelection);
$("hublist").addEventListener("keydown", moveSelection);

for (const k of ["runs", "fits", "gguf", "safetensors"]) {
  const box = $("hub-" + k);
  box.checked = hub[k];
  box.addEventListener("change", () => {
    hub[k] = box.checked;
    saveFilters();
    if (k === "gguf" || k === "safetensors") {
      search();
    } else {
      hub.picked = false;
      settle();
    }
  });
}
for (const b of document.querySelectorAll("#hubsort button")) {
  const mark = () => {
    for (const x of document.querySelectorAll("#hubsort button")) {
      x.setAttribute("aria-pressed", x.dataset.sort === hub.sort ? "true" : "false");
    }
  };
  mark();
  b.addEventListener("click", () => {
    hub.sort = b.dataset.sort;
    mark();
    saveFilters();
    search();
  });
}

$("dlfilter").addEventListener("input", () => drawDownloads(last));
$("dlclear").addEventListener("click", async () => {
  for (const d of last.downloads.filter((x) => x.state === "done")) {
    await controlDownload(d.id, "cancel");
  }
});
document.addEventListener("mousedown", (ev) => {
  if (!ev.target.closest("#huboptions, #hubpick")) {
    closeOptions();
  }
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") {
    closeOptions();
  }
});

// A README as DOM nodes. It is a stranger's text, so nothing in it becomes HTML.
function markdown(source, repo) {
  const out = el("div", { class: "readme" });
  let text = source.slice(0, 120000).replace(/\r\n?/g, "\n");
  if (text.startsWith("---\n")) {
    const end = text.indexOf("\n---", 4);
    if (end > 0) {
      const line = text.indexOf("\n", end + 1);
      text = line < 0 ? "" : text.slice(line + 1);
    }
  }
  const entities = { amp: "&", lt: "<", gt: ">", quot: '"', nbsp: " ", "#39": "'" };
  // Tags outside code are dropped, and links among them kept.
  const plain = text.split(/(^```[\s\S]*?^```|`[^`\n]+`)/m).map((part, i) => i % 2 ? part : part
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<(style|script)\b[^>]{0,500}>[\s\S]*?<\/\1>/gi, "")
    .replace(/<a\b[^>]{0,500}?href="([^"\s]{1,500})"[^>]{0,500}>([\s\S]{0,2000}?)<\/a>/gi, (m, href, label) => {
      const words = label.replace(/<[^>]{0,2000}>/g, "").trim();
      return words ? `[${words}](${href})` : "";
    })
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/?[a-z][^<>]{0,2000}>/gi, "")
    .replace(/&(amp|lt|gt|quot|nbsp|#39);/g, (m, e) => entities[e])).join("");
  const lines = plain.split("\n").map((l) => l.slice(0, 5000));
  let i = 0;
  const starts = /^\s*(```|#{1,6}\s|>|[-*+]\s|\d{1,3}[.)]\s|\|)/;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (line.trim() === "") {
      i++;
    } else if (/^\s*```/.test(line)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) {
        code.push(lines[i]);
      }
      i++;
      out.append(el("pre", { class: "mono" }, code.join("\n")));
    } else if ((m = /^\s*(#{1,6})\s+(.*)$/.exec(line))) {
      out.append(inline(el("h" + Math.min(6, m[1].length + 2), {}), m[2].replace(/#+\s*$/, ""), repo));
      i++;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      out.append(el("hr"));
      i++;
    } else if (line.trim().startsWith("|") && /^\s*\|?[\s:|-]+$/.test(lines[i + 1] || "") && (lines[i + 1] || "").includes("-")) {
      const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((x) => x.trim());
      const row = (l, tag) => el("tr", {}, ...cells(l).map((x) => inline(el(tag), x, repo)));
      const table = el("table", {}, row(line, "th"));
      for (i += 2; i < lines.length && lines[i].trim().startsWith("|"); i++) {
        table.append(row(lines[i], "td"));
      }
      out.append(el("div", { class: "scroll" }, table));
    } else if (/^\s*>/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) {
        quote.push(lines[i].replace(/^\s*>\s?/, "").replace(/^\[!\w+\]\s*/, ""));
      }
      out.append(inline(el("blockquote"), quote.join("\n"), repo));
    } else if (/^\s*([-*+]|\d{1,3}[.)])\s/.test(line)) {
      const list = el(/^\s*\d/.test(line) ? "ol" : "ul");
      while (i < lines.length && (m = /^(\s*)(?:[-*+]|\d{1,3}[.)])\s+(.*)$/.exec(lines[i]))) {
        let words = m[2];
        for (i++; i < lines.length && lines[i].trim() !== "" && !starts.test(lines[i]); i++) {
          words += " " + lines[i].trim();
        }
        list.append(inline(el("li", { style: m[1].length > 1 ? "margin-left:" + Math.min(4, m[1].length >> 1) + "em" : null }), words, repo));
      }
      out.append(list);
    } else {
      const words = [line.trim()];
      for (i++; i < lines.length && lines[i].trim() !== "" && !starts.test(lines[i]); i++) {
        words.push(lines[i].trim());
      }
      const p = inline(el("p"), words.join("\n"), repo);
      if (p.textContent.trim() !== "") {
        out.append(p);
      }
    }
  }
  return out;
}

// Adds a line's code, links, bold and italics to `box`.
function inline(box, text, repo) {
  const token = /(`+)([^`]+)\1|!\[[^\]]{0,500}\]\([^)]{0,1000}\)|\[((?:[^\[\]]|!\[[^\]]{0,200}\]\([^)]{0,500}\)){1,500})\]\(([^)\s]{1,1000})[^)]{0,300}\)|\*\*([^*]{1,1000})\*\*|__([^_]{1,1000})__|\*([^*\s][^*]{0,500})\*|(https:\/\/[^\s<>()\]"'`]{1,500})/g;
  let at = 0;
  for (const m of text.matchAll(token)) {
    box.append(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[1]) {
      box.append(el("code", {}, m[2]));
    } else if (m[3]) {
      const label = m[3].replace(/!\[[^\]]*\]\([^)]*\)/g, "").trim();
      const href = safeLink(m[4], repo);
      if (label) {
        box.append(href ? inline(el("a", { href, target: "_blank", rel: "noopener noreferrer" }), label.replace(/https:\/\//g, ""), repo) : label);
      }
    } else if (m[5] || m[6]) {
      box.append(inline(el("b"), m[5] || m[6], repo));
    } else if (m[7]) {
      box.append(inline(el("i"), m[7], repo));
    } else if (m[8]) {
      box.append(el("a", { href: m[8], target: "_blank", rel: "noopener noreferrer" }, m[8]));
    }
  }
  box.append(text.slice(at));
  return box;
}

function safeLink(href, repo) {
  if (href.startsWith("#")) {
    return null;
  }
  try {
    const u = new URL(href, `https://huggingface.co/${repo}/blob/main/`);
    return u.protocol === "https:" ? u.href : null;
  } catch (e) {
    return null;
  }
}

fetch("/api/state", { cache: "no-store" }).then((res) => {
  if (res.status === 401) {
    showLogin();
  } else {
    showApp();
  }
}).catch(showLogin);
