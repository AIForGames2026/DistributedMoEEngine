// The operator dashboard's page (TASK-25): polls /api/state and sends control requests.
"use strict";

const $ = (id) => document.getElementById(id);
let last = null;
let polling = null;
let liveShown = false;
let modelId = null;

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") {
      e.className = v;
    } else if (k.startsWith("on")) {
      e.addEventListener(k.slice(2), v);
    } else if (v !== false && v != null) {
      e.setAttribute(k, v === true ? "" : v);
    }
  }
  for (const kid of kids) {
    if (kid != null) {
      e.append(kid instanceof Node ? kid : String(kid));
    }
  }
  return e;
}

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function gb(mb) {
  return (mb / 1024).toFixed(1) + " GB";
}

function size(bytes) {
  return (bytes / 1e9).toFixed(1) + " GB";
}

// Left alone while it is the same, so a selection in it survives.
function setText(box, text) {
  if (box.textContent !== text) {
    box.textContent = text;
  }
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

async function api(path, body) {
  const res = await fetch(path, body === undefined ? { cache: "no-store" } : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.status === 401) {
    showLogin();
    throw new Error("Sign in first.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = typeof data.error === "string" ? data.error : data.error && data.error.message;
    throw new Error(msg || res.statusText);
  }
  return data;
}

// A message stays until it is closed, in the one place such messages show.
function toast(text, good) {
  const box = $("toasts");
  const note = el("div", { class: "toast" + (good ? " good" : "") }, el("span", {}, text), el("button", { type: "button", class: "ghost", "aria-label": "Close", onclick: () => {
    note.remove();
    if (box.children.length === 0) {
      box.hidePopover();
    }
  } }, icon("close")));
  box.append(note);
  while (box.children.length > 4) {
    box.firstChild.remove();
  }
  if (!box.matches(":popover-open")) {
    box.showPopover();
  }
}

// Asks in a dialog; resolves to whether the answer was yes.
function ask(title, text, yes, danger) {
  const dlg = $("askdlg");
  $("asktitle").textContent = title;
  $("asktext").textContent = text;
  $("askyes").textContent = yes;
  $("askyes").className = danger ? "danger" : "primary";
  dlg.returnValue = "";
  dlg.showModal();
  return new Promise((resolve) => {
    dlg.addEventListener("close", () => resolve(dlg.returnValue === "yes"), { once: true });
  });
}
$("askno").addEventListener("click", () => $("askdlg").close(""));
$("askyes").addEventListener("click", () => $("askdlg").close("yes"));
for (const b of document.querySelectorAll("[data-close]")) {
  b.addEventListener("click", () => b.closest("dialog").close());
}

// Puts an open popover beside its button, inside the window.
function place(box, button) {
  const r = button.getBoundingClientRect();
  const w = box.offsetWidth;
  const h = box.offsetHeight;
  const below = r.bottom + 6 + h <= innerHeight || r.top < h;
  box.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.right - w < 8 ? r.left : r.right - w)) + "px";
  box.style.top = Math.max(8, Math.min(innerHeight - h - 8, below ? r.bottom + 6 : r.top - h - 6)) + "px";
}

let menuFor = null;
let menuClosed = 0;
$("menu").addEventListener("beforetoggle", (ev) => {
  if (ev.newState === "closed") {
    menuClosed = performance.now();
  }
});
addEventListener("scroll", () => {
  if ($("menu").matches(":popover-open")) {
    $("menu").hidePopover();
  }
}, true);

function openMenu(button, items) {
  // The press that closed it also lands on its button.
  if (menuFor === button && performance.now() - menuClosed < 300) {
    menuFor = null;
    return;
  }
  menuFor = button;
  const menu = $("menu");
  menu.replaceChildren(...items.filter(Boolean).map(([text, run, cls]) => el("button", { type: "button", class: cls || "", onclick: () => {
    menu.hidePopover();
    run();
  } }, text)));
  menu.showPopover();
  place(menu, button);
  menu.firstChild.focus();
}

function moreButton(label, items) {
  return el("button", { type: "button", class: "ghost", "aria-label": label, onclick: (ev) => openMenu(ev.currentTarget, items()) }, icon("more"));
}

function showLogin() {
  $("login").hidden = false;
  $("shell").hidden = true;
  for (const p of document.querySelectorAll("[popover]")) {
    if (p.matches(":popover-open")) {
      p.hidePopover();
    }
  }
  for (const d of document.querySelectorAll("dialog[open]")) {
    d.close();
  }
  if (polling) {
    clearInterval(polling);
    polling = null;
  }
  if (location.hash === "#link-expired") {
    $("loginerror").textContent = "That sign-in link was already used or has expired. Open the dashboard again from the tray icon, or paste the admin token.";
    $("loginerror").hidden = false;
    history.replaceState(null, "", "/");
  }
  $("token").focus();
}

async function showApp() {
  $("login").hidden = true;
  $("shell").hidden = false;
  if (!polling) {
    polling = setInterval(refresh, 1000);
  }
  await refresh();
  showView();
}

// Each page has its own address, so the tray can open Settings directly.
const views = { "": "app", "#models": "modelsview", "#search": "searchview", "#nodes": "nodesview", "#live": "liveview", "#logs": "logsview", "#settings": "settingsview" };

function showView() {
  const hash = views[location.hash] ? location.hash : "";
  for (const id of Object.values(views)) {
    $(id).hidden = id !== views[hash];
  }
  for (const a of document.querySelectorAll("#tabs a")) {
    if (a.hash === hash) {
      a.setAttribute("aria-current", "page");
    } else {
      a.removeAttribute("aria-current");
    }
  }
  if (hash === "#settings") {
    loadSettings();
  } else if (hash === "#logs") {
    loadLogs();
  } else if (hash === "#search") {
    openSearch();
  }
  if (last) {
    renderLive(last);
  }
}

window.addEventListener("hashchange", () => {
  if ($("login").hidden) {
    showView();
  }
});

// Opens Run with a model picked, and its nodes ticked.
function useModel(name, nodes) {
  location.hash = "";
  showView();
  $("model").value = name;
  pickNodes(nodes || sharedNodes(name));
  $("load").focus();
}

// The nodes a model was last shared with, which it must load on.
function sharedNodes(name) {
  const run = last && last.share;
  return run && run.model === name && !run.busy && !run.failed ? run.nodes : [];
}

function pickNodes(names) {
  $("picks").dataset.want = JSON.stringify(names);
  $("picks").dataset.sig = "";
  if (last) {
    renderModelForm(last);
  }
}

$("model").addEventListener("change", () => pickNodes(sharedNodes($("model").value)));

let secrets = {};

function fillSettings(s) {
  secrets = { token: s.admin_token, secret: s.node_secret, key: s.api_key };
  if (document.activeElement !== $("s-pass")) {
    $("s-pass").value = s.passphrase || "";
  }
  const d = s.dashboard;
  $("s-models").value = d.models;
  $("s-open").checked = d.open_to_network;
  $("s-key").checked = d.api_key;
  $("s-port").value = d.port;
  $("s-node-port").value = d.node_port;
  $("s-router-port").value = d.router_port;
  $("s-expert-port").value = d.expert_port;
  $("s-gpu").checked = s.gpu_build && d.gpu !== false;
  const p = d.placement || {};
  $("s-policy").value = p.policy || "tiered";
  $("s-latency").value = p.latency_weight ?? 1;
  $("s-slots").value = p.cache_slots ?? 64;
  $("s-reserve").value = p.reserve_mb ?? 2048;
  fillCaps(p.caps || []);
  $("gpurow").title = s.gpu_build ? "" : "This PC has the CPU engine; reinstall TFSwarm with the CUDA engine to use the GPU.";
  $("apikeyrow").hidden = !s.api_key;
  $("settingsfile").textContent = s.file || "";
  const managed = s.file != null;
  $("unmanaged").hidden = managed;
  for (const e of document.querySelectorAll("#settingsview .settings input, #settingsview .settings select, #savesettings")) {
    e.disabled = !managed;
  }
  $("s-gpu").disabled = !managed || !s.gpu_build;
  $("restartbar").hidden = !(managed && s.restart_needed);
}

// One row per machine the dashboard knows, plus any capped machine it no longer sees.
function fillCaps(caps) {
  const names = [""].concat(last ? last.nodes.map((n) => n.name) : []);
  for (const c of caps) {
    if (!names.includes(c.node)) {
      names.push(c.node);
    }
  }
  const field = (v, what) => el("input", { type: "number", min: "0", step: "0.5", "aria-label": what, value: v == null ? "" : String(Math.round(v / 102.4) / 10) });
  $("s-caps").replaceChildren(...names.map((name) => {
    const c = caps.find((x) => x.node === name) || {};
    return el("tr", { "data-node": name },
      el("td", {}, name === "" ? el("span", {}, (last && last.local.name) || "this machine", el("span", { class: "muted" }, " (this machine)")) : name),
      el("td", {}, field(c.vram_mb, "VRAM cap")), el("td", {}, field(c.ram_mb, "RAM cap")), el("td", {}, field(c.disk_mb, "Storage cap")));
  }));
}

function readCaps() {
  const mb = (input) => input.value.trim() === "" ? null : Math.round(Number(input.value) * 1024);
  const caps = [];
  for (const tr of $("s-caps").querySelectorAll("tr")) {
    const [v, r, d] = [...tr.querySelectorAll("input")].map(mb);
    if (v != null || r != null || d != null) {
      caps.push({ node: tr.dataset.node, vram_mb: v, ram_mb: r, disk_mb: d });
    }
  }
  return caps;
}

async function loadSettings() {
  $("settingserror").textContent = "";
  $("settingsmsg").hidden = true;
  try {
    fillSettings(await api("/api/settings"));
  } catch (e) {
    $("settingserror").textContent = e.message;
  }
}

// The clipboard API needs a secure page (localhost counts); over plain HTTP elsewhere, copy through a hidden field.
async function copyPlain(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const t = el("textarea", { readonly: true, style: "position:fixed;opacity:0" });
    t.value = text;
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}

async function copyText(text, what) {
  await copyPlain(text);
  $("copied").textContent = `Copied the ${what}. Treat it like a password.`;
}

// Copies, and says so on the button for a moment.
async function copyOn(button, text) {
  await copyPlain(text);
  button.textContent = "Copied";
  setTimeout(() => {
    button.textContent = "Copy";
  }, 1500);
}

$("copytoken").addEventListener("click", () => copyText(secrets.token, "admin token"));
$("copysecret").addEventListener("click", () => copyText(secrets.secret, "node secret"));
$("copykey").addEventListener("click", () => copyText(secrets.key, "API key"));
$("copybase").addEventListener("click", () => copyOn($("copybase"), $("baseurl").textContent));
$("savepass").addEventListener("click", async () => {
  $("passmsg").textContent = "";
  const text = $("s-pass").value.trim();
  try {
    await api("/api/passphrase", { passphrase: text });
    $("passmsg").textContent = text ? "Saved; nodes may now link with it." : "Turned off; nodes need the node secret.";
  } catch (e) {
    $("passmsg").textContent = e.message;
  }
});

$("savesettings").addEventListener("click", async () => {
  $("settingserror").textContent = "";
  $("settingsmsg").hidden = true;
  try {
    const s = await api("/api/settings", {
      models: $("s-models").value.trim(),
      open_to_network: $("s-open").checked,
      api_key: $("s-key").checked,
      port: Number($("s-port").value),
      node_port: Number($("s-node-port").value),
      router_port: Number($("s-router-port").value),
      expert_port: Number($("s-expert-port").value),
      gpu: $("s-gpu").checked,
      placement: {
        policy: $("s-policy").value,
        latency_weight: Number($("s-latency").value),
        cache_slots: Number($("s-slots").value),
        reserve_mb: Number($("s-reserve").value),
        caps: readCaps(),
      },
    });
    fillSettings(s);
    $("settingsmsg").textContent = "Saved. The models folder and the API key apply now.";
    $("settingsmsg").hidden = false;
    nodesSig = "";
    $("model").dataset.names = "";
  } catch (e) {
    $("settingserror").textContent = e.message;
  }
});

$("restart").addEventListener("click", async () => {
  $("restart").disabled = true;
  try {
    await api("/api/restart", {});
    $("restartbar").textContent = "Restarting. The tray launcher opens the dashboard again in a new tab, signed in; you can close this one.";
  } catch (e) {
    $("settingserror").textContent = e.message;
    $("restart").disabled = false;
  }
});

async function refresh() {
  let s;
  try {
    s = await api("/api/state");
  } catch (e) {
    return; // A failed poll keeps the last view; the next one retries.
  }
  render(s);
}

function render(s) {
  last = s;
  renderNodes(s);
  renderModelForm(s);
  renderRun(s);
  renderLive(s);
  renderEndpoint(s);
  renderModels(s);
  renderShare(s);
  renderRebalance(s);
  fillLogsNodes(s);
  renderHandoff(s.handoff);
  renderSearch(s);
}

function renderHandoff(h) {
  $("handoffbar").hidden = !h;
  if (!h) {
    return;
  }
  $("handoffmsg").textContent = h.message;
  $("handoffmsg").className = h.failed ? "error" : "";
  const link = $("handofflink");
  link.hidden = !h.url;
  if (h.url) {
    link.href = h.url;
    link.textContent = "Open the new operator";
  }
}

async function handOff(name) {
  const loaded = last && (last.run.state === "running" || last.run.state === "starting");
  const what = loaded ? `The loaded model stops; ${name} loads it again on the same nodes. ` : "";
  if (await ask(`Make ${name} the operator?`, `${what}This machine's settings, secrets, approvals and share records move to ${name}, every online node links there, and this machine joins it as a node. Sign in to ${name}'s page with the same admin token.`, "Make operator")) {
    await act("/api/handoff", { node: name });
    location.hash = "";
  }
}

// Checkboxes for the online nodes, kept as they are while the same nodes are online.
function onlinePicks(box, checked) {
  const online = onlineNodes();
  const sig = online.join("|");
  if (box.dataset.sig === sig && !checked) {
    return;
  }
  const on = new Set(checked || [...box.querySelectorAll("input:checked")].map((i) => i.value));
  box.dataset.sig = sig;
  const picks = online.map((name) => {
    const input = el("input", { type: "checkbox", value: name });
    input.checked = on.has(name);
    return el("label", { class: "pick" }, input, name);
  });
  if (picks.length === 0) {
    picks.push(el("span", { class: "muted" }, "No approved node is online."));
  }
  box.replaceChildren(...picks);
}

function onlineNodes() {
  return last ? last.nodes.filter((n) => n.approved && n.online).map((n) => n.name) : [];
}

const ticked = (box) => [...box.querySelectorAll("input:checked")].map((i) => i.value);

// The machines that hold a model, this one included.
function holders(s, m) {
  const names = s.nodes.filter((n) => n.report && n.report.models.some((x) => x.name === m.name && x.bytes === m.bytes)).map((n) => n.name);
  return [s.local.name, ...names];
}

let modelsSig = "";

function renderModels(s) {
  $("modelsdir").textContent = s.local.models_dir ? `Models folder: ${s.local.models_dir}` : "";
  const indexing = s.local.indexing || [];
  const sig = JSON.stringify([s.local.models.map((m) => [m, holders(s, m)]), indexing, s.run.state, s.run.model, onlineNodes()]);
  if (sig === modelsSig) {
    return;
  }
  modelsSig = sig;
  const loaded = s.run.state === "running" ? s.run.model : null;
  const rows = s.local.models.map((m) => {
    const on = holders(s, m);
    return el("tr", {},
      el("td", {}, el("div", { class: "name" }, m.name), m.name === loaded ? el("span", { class: "badge" }, el("span", { class: "dot ok" }), "Loaded") : null),
      el("td", {}, size(m.bytes)),
      el("td", { title: on.join(", ") }, on.length === 1 ? "This machine" : plural(on.length, "machine")),
      el("td", { class: "actions" },
        el("button", { type: "button", class: "small", onclick: () => useModel(m.name) }, "Load"),
        on.length > 1 ? moreButton(`More for ${m.name}`, () => [["Rebalance across nodes", () => openRebalance(m)]]) : null));
  });
  for (const f of indexing) {
    rows.push(el("tr", {}, el("td", { class: "muted", colspan: 4 }, indexNote(f))));
  }
  $("modellist").replaceChildren(rows.length ? el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...["Model", "Size", "Stored on", ""].map((h) => el("th", {}, h)))),
    el("tbody", {}, ...rows))) : el("div", { class: "empty" }, el("p", {}, "No models yet."), el("div", { class: "row" }, el("a", { class: "button", href: "#search" }, "Find a model"))));
}

// A share's progress from 0 to 1, or null when there is none to show.
function shareDone(run) {
  return run && run.busy && run.total > 0 ? run.done / run.total : null;
}

function renderShare(s) {
  if ($("sharedlg").open) {
    onlinePicks($("sharepicks"));
  }
  const run = s.share;
  const busy = !!(run && run.busy);
  $("sharego").disabled = busy;
  $("sharecard").hidden = !run;
  if (!run) {
    return;
  }
  $("sharetitle").textContent = `${busy ? "Sharing" : run.failed ? "Could not share" : "Shared"} ${run.model || run.repo}`;
  $("shareverify").hidden = busy || !run.model;
  const part = shareDone(run);
  $("shareprogress").hidden = part === null;
  $("shareprogress").value = part || 0;
  $("sharemsg").textContent = run.message;
  $("sharemsg").className = run.failed ? "error" : "muted";
}

$("shareopen").addEventListener("click", () => {
  $("shareerror").textContent = "";
  onlinePicks($("sharepicks"), onlineNodes());
  $("sharedlg").showModal();
});

$("sharego").addEventListener("click", async () => {
  $("shareerror").textContent = "";
  try {
    await api("/api/shares", { repo: $("sharerepo").value.trim(), file: $("sharefile").value.trim(), revision: $("sharerev").value.trim() || "main", source: $("sharesource").value, nodes: ticked($("sharepicks")) });
    $("sharedlg").close();
  } catch (e) {
    $("shareerror").textContent = e.message;
  }
  refresh();
});
$("shareverify").addEventListener("click", () => act("/api/shares/verify", {}));

// A rebalance of a shared model (TASK-57): what it would move, and how it is going.
function renderRebalance(s) {
  const rb = s.rebalance;
  const busy = !!(rb && rb.busy);
  $("rbplan").disabled = busy;
  $("rbgo").disabled = busy;
  $("rbcard").hidden = !rb;
  if (!rb) {
    return;
  }
  const steps = rb.steps > 1 ? ` (step ${rb.step} of ${rb.steps})` : "";
  $("rbtitle").textContent = `${busy ? "Rebalancing" : rb.failed ? "Could not rebalance" : "Rebalanced"} ${rb.model}${steps}`;
  $("rbmsg").textContent = rb.message;
  $("rbmsg").className = rb.failed ? "error" : "muted";
}

let rbName = "";
let rbBefore = "";

function openRebalance(m) {
  rbName = m.name;
  $("rbmodel").textContent = `${m.name}: only what moves is copied, mostly from node to node.`;
  $("rbplanmsg").hidden = true;
  $("rberror").textContent = "";
  onlinePicks($("rbpicks"), holders(last, m).slice(1));
  rbBefore = ticked($("rbpicks")).join("|");
  $("rbdlg").showModal();
}

function planText(p) {
  const cost = p.cost_now >= 0 ? "; expected cost per expert call " + p.cost_now.toFixed(2) + " now, " + p.cost_new.toFixed(2) + " after" : "";
  const moves = p.nodes.filter((n) => n.in > 0 || n.out > 0).map((n) => n.name + " takes " + size(n.in) + " and gives " + size(n.out) + (n.after ? "" : " (leaves)"));
  const head = p.units === 0 && p.bytes === 0 ? "Nothing would move" : "Would move " + plural(p.units, "unit") + ", " + size(p.bytes) + ", in " + plural(p.steps, "step");
  return head + cost + (moves.length ? ". " + moves.join("; ") + "." : ".");
}

async function rebalanceAct(dry) {
  $("rberror").textContent = "";
  const nodes = ticked($("rbpicks"));
  const body = { model: rbName, dry };
  if (nodes.join("|") !== rbBefore) {
    if (nodes.length === 0) {
      $("rberror").textContent = "Choose at least one node.";
      return;
    }
    body.nodes = nodes;
  }
  try {
    const p = await api("/api/shares/rebalance", body);
    $("rbplanmsg").textContent = planText(p);
    $("rbplanmsg").hidden = false;
    if (!dry) {
      $("rbdlg").close();
    }
  } catch (e) {
    $("rberror").textContent = e.message;
  }
  refresh();
}
$("rbplan").addEventListener("click", () => rebalanceAct(true));
$("rbgo").addEventListener("click", () => rebalanceAct(false));

const stateLook = {
  idle: ["", "Idle"],
  starting: ["warn", "Loading"],
  running: ["ok", "Running"],
  stopping: ["warn", "Stopping"],
  failed: ["bad", "Failed"],
};

function rankBadge(r) {
  const look = r.state === "listening" ? "ok" : r.state === "exited" ? "bad" : "warn";
  const text = `Rank ${r.rank} of ${r.ranks}, ${r.state}` + (r.exit != null ? ` (${r.exit})` : "");
  return el("span", { class: "badge" }, el("span", { class: "dot " + look }), text);
}

let nodesSig = "";

function renderNodes(s) {
  const body = $("nodes");
  // Rebuilt only when what it shows changes, so buttons stay put under the pointer;
  // free memory and indexing progress move often, so they are updated in place.
  const sig = JSON.stringify([s.local.name, s.local.models.length, indexSig(s.local.indexing), s.run.state, s.node_port,
    s.build && s.build.sha256, s.nodes.map((n) => [n.name, n.approved, n.trusted, n.passphrase, n.online, n.addr, n.updating, n.update, n.report && n.report.build && n.report.build.sha256, n.report && [n.report.mem_total_mb, n.report.gpu,
      n.report.models.length, indexSig(n.report.indexing), n.report.rdma.map((d) => d.dev).join(","), n.report.rank && [n.report.rank.rank, n.report.rank.state, n.report.rank.exit]]])]);
  if (sig === nodesSig) {
    updateMemory(body, "", s.local);
    updateIndexNotes(body, "", s.local.indexing);
    for (const n of s.nodes) {
      if (n.report) {
        updateMemory(body, n.name, n.report);
        updateIndexNotes(body, n.name, n.report.indexing);
      }
    }
    return;
  }
  nodesSig = sig;
  const local = s.local;
  const routing = s.run.state === "running" || s.run.state === "starting";
  const cards = [el("section", { class: "card node" },
    el("div", { class: "head" }, el("span", { class: "dot ok" }), el("b", {}, local.name), el("span", { class: "badge" }, "This machine")),
    el("div", { class: "meta" }, s.build ? el("span", { title: buildTitle(s.build) }, s.build.version) : "Operator"),
    ...machineBody("", local, routing ? el("span", { class: "badge" }, el("span", { class: "dot ok" }), "Router") : null))];
  let online = 0;
  let waiting = 0;
  const behind = [];
  for (const n of s.nodes) {
    const r = n.report;
    online += n.online ? 1 : 0;
    waiting += n.approved ? 0 : 1;
    const newer = canUpdate(s, n);
    if (newer) {
      behind.push(n.name);
    }
    const sameBuild = r && r.build && s.build && r.build.sha256 === s.build.sha256;
    const status = !n.online ? ["", "Offline"] : n.approved ? ["ok", "Online"] : ["warn", "Waiting for approval"];
    const buttons = [];
    if (!n.approved) {
      buttons.push(el("button", { type: "button", class: "small primary", onclick: () => act("/api/nodes/approve", { name: n.name }) }, "Approve"),
        el("button", { type: "button", class: "small", onclick: () => act("/api/nodes/forget", { name: n.name }) }, "Ignore"));
    }
    if (newer) {
      buttons.push(el("button", { type: "button", class: "small", title: `Send this dashboard's build (${s.build.version}) to ${n.name}, which restarts on it`, onclick: () => updateNodes([n.name]) }, "Update"));
    }
    const menu = () => [
      n.online && ["View logs", () => openLogs(n.name)],
      n.approved && [n.trusted ? "Stop trusting" : "Trust (skips slow checks)", () => act("/api/nodes/trust", { name: n.name, trusted: !n.trusted })],
      n.approved && n.online && ["Make it the operator", () => handOff(n.name)],
      n.approved && ["Remove", () => removeNode(n.name), "danger"],
    ];
    cards.push(el("section", { class: "card node" + (n.online ? "" : " offline") },
      el("div", { class: "head" }, el("span", { class: "dot " + status[0] }), el("b", { title: n.name }, n.name), el("span", { class: "badge" }, status[1]), el("span", { class: "grow" }),
        n.approved || n.online ? moreButton(`More for ${n.name}`, menu) : null),
      el("div", { class: "meta" }, n.addr, r ? el("span", { title: r.build ? buildTitle(r.build) + (sameBuild ? "\nthe operator's build" : "\nnot the operator's build") : "a build from before updates from the operator" }, " · " + (r.build ? r.build.version : "older build")) : null,
        r && r.rdma.length ? " · RDMA " + r.rdma.map((d) => d.dev).join(", ") : null),
      ...(r ? machineBody(n.name, r, r.rank ? rankBadge(r.rank) : null, n.trusted ? el("span", { class: "badge" }, "Trusted") : null, n.passphrase ? el("span", { class: "badge" }, "Joined by passphrase") : null) : []),
      n.update && (n.updating || !sameBuild) ? el("div", { class: "small " + (n.update.startsWith("update failed") ? "error" : "muted") }, n.update) : null,
      buttons.length ? el("div", { class: "row" }, ...buttons) : null));
  }
  if (s.nodes.length === 0) {
    cards.push(el("section", { class: "card node" }, el("div", { class: "empty" }, el("p", {}, "Add another machine to run larger models."), el("div", { class: "row" }, el("button", { type: "button", onclick: () => $("adddlg").showModal() }, "Add a node")))));
  }
  body.replaceChildren(...cards);
  $("nodecount").textContent = s.nodes.length ? `${online} of ${s.nodes.length} online` : "";
  $("waiting").textContent = waiting || "";
  $("updateall").hidden = behind.length < 2;
  $("updateall").onclick = () => updateNodes(behind);
  $("agentcmd").textContent = `tfswarm node --dashboard ${location.hostname || "DASHBOARD_IP"}:${s.node_port} --models /path/to/models --secret-file node.secret`;
}

// What every machine's card shows: its GPU, memory, models and badges.
function machineBody(machine, m, ...badges) {
  return [
    el("div", { class: "small" }, m.gpu || "No GPU"),
    el("div", { class: "meters", "data-mem": machine }, ...meters(m)),
    el("div", { class: "badges" }, el("span", { class: "badge" }, plural(m.models.length, "model")), ...badges),
    ...(m.indexing || []).map((f) => el("div", { class: "muted small", "data-index": `${machine}/${f.name}` }, indexNote(f))),
  ];
}

function meters(m) {
  const t = m.tiers;
  const out = [];
  const add = (label, free, total) => {
    const used = Math.min(1, Math.max(0, 1 - free / total));
    out.push(el("span", {}, label), el("div", { class: "bar" }, el("i", { class: used > 0.9 ? "full" : "", style: `width:${(used * 100).toFixed(0)}%` })), el("span", {}, `${gb(free)} of ${gb(total)} free`));
  };
  if (m.mem_total_mb) {
    add("RAM", m.mem_available_mb, m.mem_total_mb);
  }
  if (t && t.vram_total_mb && !t.unified) {
    add("VRAM", t.vram_free_mb, t.vram_total_mb);
  }
  if (t && t.disk_free_mb) {
    out.push(el("span", {}, t.hdd ? "HDD" : "SSD"), el("span", {}), el("span", {}, `${gb(t.disk_free_mb)} free`));
  }
  return out;
}

async function removeNode(name) {
  if (await ask(`Remove ${name}?`, "It can no longer run models here until you approve it again.", "Remove", true)) {
    act("/api/nodes/forget", { name });
  }
}

function buildTitle(b) {
  return `build ${b.version}\n${b.os} ${b.arch}, ${b.gpu ? "CUDA" : "CPU"} engine\nSHA-256 ${b.sha256}`;
}

// A node can take this dashboard's build: it takes updates, runs on the same platform and engine, runs another build, and runs no rank.
function canUpdate(s, n) {
  const b = n.report && n.report.build;
  return !!(s.build && b && b.takes && n.approved && n.online && !n.updating && !n.report.rank &&
    b.os === s.build.os && b.arch === s.build.arch && b.gpu === s.build.gpu && b.sha256 !== s.build.sha256);
}

async function updateNodes(names) {
  if (!await ask(names.length === 1 ? `Update ${names[0]}?` : `Update ${names.length} nodes?`, `Sends this dashboard's build to ${names.join(", ")}. Each node checks it, puts it in place of its own and restarts on it.`, "Update")) {
    return;
  }
  for (const name of names) {
    try {
      await api("/api/nodes/update", { name });
    } catch (e) {
      toast(`${name}: ${e.message}`);
    }
  }
  refresh();
}

function updateMemory(body, machine, m) {
  const box = body.querySelector(`div[data-mem="${CSS.escape(machine)}"]`);
  if (box) {
    box.replaceChildren(...meters(m));
  }
}

// Files a machine is still checksumming (its .tfsum index), which it cannot load yet.
// The percent is left out so the cards are not rebuilt as it climbs; it is updated in place.
function indexSig(files) {
  return (files || []).map((f) => [f.name, f.state]);
}

function indexNote(f) {
  if (f.state === "indexing") {
    return `Indexing ${f.name} (${f.percent ?? 0}%)`;
  }
  if (f.state === "failed") {
    return `Cannot index ${f.name}: ${f.why}`;
  }
  return `${f.name}: waiting to index`;
}

function updateIndexNotes(body, machine, files) {
  for (const f of files || []) {
    const div = body.querySelector(`div[data-index="${CSS.escape(`${machine}/${f.name}`)}"]`);
    if (div) {
      div.textContent = indexNote(f);
    }
  }
}

function renderModelForm(s) {
  const sel = $("model");
  const names = s.local.models.map((m) => m.name);
  const current = sel.value || s.run.model || names[0];
  const indexing = (s.local.indexing || []).some((f) => f.state !== "failed");
  const key = names.join("|");
  if (sel.dataset.names !== key) {
    sel.replaceChildren(...s.local.models.map((m) => el("option", { value: m.name }, `${m.name} (${size(m.bytes)})`)));
    sel.dataset.names = key;
  }
  $("loadcard").hidden = names.length === 0;
  $("nomodels").hidden = names.length > 0;
  $("nomodelstext").textContent = indexing ? "Indexing models. They appear here when ready." : "No models yet. Find one to download, or choose the folder yours are in.";
  if (names.includes(current)) {
    sel.value = current;
  }
  const model = s.local.models.find((m) => m.name === sel.value);
  const box = $("picks");
  let checked = new Set(ticked(box));
  if (box.dataset.init !== "1") {
    checked = new Set(s.run.nodes || sharedNodes(sel.value));
    box.dataset.init = "1";
  }
  if (box.dataset.want) {
    checked = new Set(JSON.parse(box.dataset.want));
    delete box.dataset.want;
  }
  const usable = s.nodes.filter((n) => n.approved).map((n) => {
    const has = n.report && model && n.report.models.some((m) => m.name === model.name && m.bytes === model.bytes);
    const pending = n.report && model && (n.report.indexing || []).find((f) => f.name === model.name && f.bytes === model.bytes);
    return [n.name, !n.online ? "offline" : pending ? (pending.state === "failed" ? "cannot index this model" : "still indexing this model") : !has ? "no copy of this model" : ""];
  });
  $("picksfield").hidden = usable.length === 0;
  const sig = JSON.stringify(usable);
  if (sig !== box.dataset.sig) {
    box.dataset.sig = sig;
    renderPicks(usable, checked);
  }
  const busy = s.run.state === "starting" || s.run.state === "stopping";
  $("load").disabled = busy || !model;
  $("load").textContent = s.run.state === "running" ? (model && model.name === s.run.model ? "Reload" : "Switch to this model") : "Load";
  if (!$("ctx").dataset.init && s.run.settings) {
    const st = s.run.settings;
    $("transport").value = st.transport;
    $("ctx").value = st.ctx;
    $("payload").value = st.payload;
    $("kv").value = st.kv_format;
    $("cache").value = st.cache;
    $("gpu").checked = st.gpu;
    $("reuse").checked = st.reuse;
  } else if (!$("ctx").dataset.init) {
    $("gpu").checked = s.gpu_default;
  }
  $("ctx").dataset.init = "1";
  $("gpu").disabled = !s.gpu_build;
  if (!s.gpu_build) {
    $("gpu").checked = false;
  }
  $("gpulabel").title = s.gpu_build ? "" : "This PC has the CPU engine; reinstall TFSwarm with the CUDA engine to use the GPU.";
}

function renderPicks(usable, checked) {
  $("picks").replaceChildren(...usable.map(([name, why]) => {
    const box = el("input", { type: "checkbox", value: name, disabled: why !== "" });
    box.checked = why === "" && checked.has(name);
    return el("label", { class: "pick" + (why ? " off" : "") }, box, name, why ? el("span", { class: "hint" }, why) : null);
  }));
}

function renderRun(s) {
  const run = s.run;
  const [look, label] = stateLook[run.state] || ["", run.state];
  $("statusdot").className = "dot " + look;
  $("statusstate").textContent = label;
  $("statusmsg").textContent = run.model || "No model loaded";
  const secs = Math.round(run.since_s);
  const when = run.state === "idle" ? "" : ` (${secs < 120 ? secs + " s" : Math.round(secs / 60) + " min"})`;
  $("run").className = "card " + run.state;
  $("rundot").className = "dot " + look;
  $("runtitle").textContent = run.state === "idle" || !run.model ? "No model loaded" : run.model;
  $("runmsg").textContent = (run.message || "Choose a model and press Load.") + when;
  $("runmsg").className = run.state === "failed" ? "error" : "muted";
  $("stop").hidden = !(run.state === "running" || run.state === "starting");
  $("openlive").hidden = run.state !== "running";
  setText($("command"), run.command || "(no model loaded)");
  renderPlaced(run.placed, s);
  setText($("routerlog"), run.router_log || "(no router log yet)");
}

// The diagram runs only while its page is open.
function renderLive(s) {
  const running = s.run.state === "running";
  const live = running && !$("liveview").hidden;
  $("liveempty").hidden = running;
  $("liveopen").hidden = !running;
  if (!running) {
    modelId = null;
  }
  if (live !== liveShown) {
    liveShown = live;
    $("live").hidden = !live;
    $("live").src = live ? "/live" : "about:blank";
  }
}

// Each machine's share of the experts by tier (TASK-56): how many (layer, expert) pairs, and their size.
function renderPlaced(p, s) {
  const box = $("placed");
  const sig = JSON.stringify(p || null);
  if (box.dataset.sig === sig) {
    return;
  }
  box.dataset.sig = sig;
  $("placedbox").hidden = !p;
  if (!p) {
    box.replaceChildren();
    return;
  }
  const words = { tiered: "Tiered", equal: "Equal split", equal_by_tier: "Equal by tier" };
  const cell = (t) => t[0] ? `${t[0]} (${gb(t[1])})` : el("span", { class: "muted" }, "-");
  box.replaceChildren(
    el("p", { class: "muted small" }, (words[p.policy] || p.policy) + (p.use ? ", by use counts" : p.policy === "tiered" ? ", no use counts yet (a calibration run records some for the next load)" : "")),
    el("table", {},
      el("thead", {}, el("tr", {}, ...["Machine", "VRAM", "RAM", "NVMe", "HDD"].map((h) => el("th", {}, h)))),
      el("tbody", {}, ...p.ranks.map((r, i) => el("tr", {},
        el("td", {}, r.name || s.local.name, el("div", { class: "muted" }, i ? `rank ${i}, ${r.rtt_ms.toFixed(2)} ms away` : "rank 0")),
        el("td", {}, cell(r.vram)), el("td", {}, cell(r.ram)), el("td", {}, cell(r.nvme)), el("td", {}, cell(r.hdd)))))));
}

function renderEndpoint(s) {
  const base = `${location.origin}/v1`;
  const running = s.run.state === "running";
  $("endpointsub").textContent = s.api_key ? "API key required" : "No key needed";
  if (running && modelId === null) {
    modelId = "";
    fetch("/v1/models").then((r) => r.json()).then((d) => { modelId = d.data[0].id; }).catch(() => { modelId = null; });
  }
  const id = modelId || "MODEL";
  const auth = s.api_key ? ` \\\n  -H "Authorization: Bearer $API_KEY"` : "";
  setText($("baseurl"), base);
  setText($("endpoint"), `curl ${base}/chat/completions${auth} \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${id}", "messages": [{"role": "user", "content": "Hello"}]}'`);
  $("send").disabled = !running || sending;
}

async function act(path, body, where) {
  if (where) {
    where.textContent = "";
  }
  try {
    await api(path, body);
  } catch (e) {
    if (where) {
      where.textContent = e.message;
    } else {
      toast(e.message);
    }
  }
  await refresh();
}

$("loginform").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  $("loginerror").hidden = true;
  try {
    await api("/api/login", { token: $("token").value });
    $("token").value = "";
    showApp();
  } catch (e) {
    $("loginerror").textContent = e.message;
    $("loginerror").hidden = false;
  }
});

// Logs: "" is this dashboard; any other value names a node, whose agent sends the log over its link.
let logsBusy = false;

function fillLogsNodes(s) {
  const sel = $("logsnode");
  const want = ["", ...s.nodes.filter((n) => n.online).map((n) => n.name)];
  const have = [...sel.options].map((o) => o.value);
  if (want.join("\n") === have.join("\n")) {
    return;
  }
  const keep = sel.value;
  sel.replaceChildren(...want.map((v) => el("option", { value: v }, v === "" ? "This machine" : v)));
  sel.value = want.includes(keep) ? keep : "";
}

async function loadLogs() {
  if (logsBusy || $("shell").hidden || $("logsview").hidden) {
    return;
  }
  logsBusy = true;
  const asked = $("logsnode").value + "\n" + $("logsfile").value;
  try {
    const r = await api("/api/nodes/logs", { node: $("logsnode").value, file: $("logsfile").value, bytes: 65536 });
    if (asked !== $("logsnode").value + "\n" + $("logsfile").value) {
      return;
    }
    const fsel = $("logsfile");
    const names = r.files.map((f) => f.name);
    if (names.join("\n") !== [...fsel.options].map((o) => o.value).join("\n")) {
      fsel.replaceChildren(...r.files.map((f) => el("option", { value: f.name }, `${f.name} (${(f.bytes / 1024).toFixed(0)} KB)`)));
    }
    fsel.value = r.file;
    const pre = $("logstext");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
    const text = r.text || (names.includes(r.file) ? "(empty)" : "(no such log on this machine)");
    if (pre.textContent !== text) {
      pre.textContent = text;
    }
    if (atEnd) {
      pre.scrollTop = pre.scrollHeight;
    }
    $("logsnote").textContent = "";
  } catch (e) {
    $("logsnote").textContent = e.message;
  } finally {
    logsBusy = false;
  }
}

function openLogs(node) {
  if (last) {
    fillLogsNodes(last);
  }
  $("logsnode").value = node;
  $("logsfile").replaceChildren();
  $("logstext").textContent = "";
  location.hash = "#logs";
}
$("logsnode").addEventListener("change", () => {
  $("logsfile").replaceChildren();
  loadLogs();
});
$("logsfile").addEventListener("change", loadLogs);
$("logsrefresh").addEventListener("click", loadLogs);
setInterval(() => {
  if ($("logsfollow").checked) {
    loadLogs();
  }
}, 2000);

$("addnode").addEventListener("click", () => $("adddlg").showModal());
$("nodesmore").addEventListener("click", (ev) => openMenu(ev.currentTarget, [["Refresh peer paths", async () => {
  try {
    const r = await api("/api/peers/refresh", {});
    toast(`${plural(r.nodes, "node")} will try every way to reach its peers on the next move.`, true);
  } catch (e) {
    toast(e.message);
  }
}]]));

$("logout").addEventListener("click", async () => {
  await fetch("/api/logout", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  showLogin();
});

$("load").addEventListener("click", () => act("/api/load", {
  model: $("model").value,
  nodes: ticked($("picks")),
  transport: $("transport").value,
  ctx: Number($("ctx").value),
  payload: $("payload").value,
  kv_format: $("kv").value,
  cache: Number($("cache").value),
  gpu: $("gpu").checked,
  reuse: $("reuse").checked,
}, $("loaderror")));

$("stop").addEventListener("click", () => act("/api/stop", {}));

let sending = false;

$("send").addEventListener("click", async () => {
  const text = $("prompt").value.trim();
  if (!text) {
    return;
  }
  sending = true;
  $("send").disabled = true;
  $("reply").textContent = "";
  $("sendstats").textContent = "waiting for the first token...";
  const t0 = performance.now();
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelId || "default", messages: [{ role: "user", content: text }], stream: true, max_tokens: 400, stream_options: { include_usage: true } }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error((d.error && d.error.message) || res.statusText);
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let first = null;
    let usage = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const event = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const line = event.split("\n").find((l) => l.startsWith("data: "));
        if (!line || line === "data: [DONE]") {
          continue;
        }
        const d = JSON.parse(line.slice(6));
        if (d.usage) {
          usage = d.usage;
        }
        const delta = d.choices && d.choices[0] && d.choices[0].delta;
        const piece = delta && (delta.content || delta.reasoning_content);
        if (piece) {
          if (first === null) {
            first = performance.now() - t0;
          }
          $("reply").textContent += piece;
          $("sendstats").textContent = `first token ${Math.round(first)} ms`;
        }
      }
    }
    const secs = (performance.now() - t0) / 1000;
    if (usage) {
      $("sendstats").textContent = `${usage.completion_tokens} tokens in ${secs.toFixed(1)} s, first token ${Math.round(first || 0)} ms`;
    }
  } catch (e) {
    $("sendstats").textContent = "";
    $("reply").textContent = "Request failed: " + e.message;
  }
  sending = false;
  $("send").disabled = !(last && last.run.state === "running");
});
