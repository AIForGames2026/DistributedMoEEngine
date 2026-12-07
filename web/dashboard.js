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

function gb(mb) {
  return (mb / 1024).toFixed(1) + " GB";
}

function size(bytes) {
  return (bytes / 1e9).toFixed(1) + " GB";
}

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

function showLogin() {
  $("login").hidden = false;
  $("app").hidden = true;
  $("settingsview").hidden = true;
  $("searchview").hidden = true;
  $("tabs").hidden = true;
  $("dlbtn").hidden = true;
  $("dlpanel").hidden = true;
  document.body.classList.remove("searching");
  $("status").hidden = true;
  $("logout").hidden = true;
  $("settingsbtn").hidden = true;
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

function showApp() {
  $("login").hidden = true;
  $("status").hidden = false;
  $("logout").hidden = false;
  $("settingsbtn").hidden = false;
  $("tabs").hidden = false;
  $("dlbtn").hidden = false;
  if (!polling) {
    polling = setInterval(refresh, 1000);
  }
  showView();
  refresh();
}

// The Settings view lives at #settings, so the tray can open it directly, and Model Search at #search.
function showView() {
  const settings = location.hash === "#settings";
  const searching = location.hash === "#search";
  $("app").hidden = settings || searching;
  $("settingsview").hidden = !settings;
  $("searchview").hidden = !searching;
  document.body.classList.toggle("searching", searching);
  for (const a of document.querySelectorAll("#tabs a")) {
    const on = !settings && (a.hash === "#search") === searching;
    if (on) {
      a.setAttribute("aria-current", "page");
    } else {
      a.removeAttribute("aria-current");
    }
  }
  if (searching && typeof openSearch === "function") {
    openSearch();
  }
  $("settingsbtn").textContent = settings ? "Back to the dashboard" : "Settings";
  if (settings) {
    loadSettings();
  }
}

window.addEventListener("hashchange", () => {
  if ($("login").hidden) {
    showView();
  }
});

$("settingsbtn").addEventListener("click", () => {
  location.hash = location.hash === "#settings" ? "" : "#settings";
});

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
  for (const e of document.querySelectorAll("#settingsview .form input, #settingsview .form select, #savesettings")) {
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
  const field = (v) => el("input", { type: "number", min: "0", step: "0.5", value: v == null ? "" : String(Math.round(v / 102.4) / 10) });
  $("s-caps").replaceChildren(...names.map((name) => {
    const c = caps.find((x) => x.node === name) || {};
    return el("tr", { "data-node": name },
      el("td", {}, name === "" ? el("span", {}, (last && last.local.name) || "this machine", el("span", { class: "muted" }, " (this machine)")) : name),
      el("td", {}, field(c.vram_mb)), el("td", {}, field(c.ram_mb)), el("td", {}, field(c.disk_mb)));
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

$("copytoken").addEventListener("click", () => copyText(secrets.token, "admin token"));
$("copysecret").addEventListener("click", () => copyText(secrets.secret, "node secret"));
$("copykey").addEventListener("click", () => copyText(secrets.key, "API key"));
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
  try {
    const s = await api("/api/state");
    render(s);
  } catch (e) {
    // A failed poll keeps the last view; the next one retries.
  }
}

function render(s) {
  last = s;
  renderStatus(s.run);
  renderNodes(s);
  renderModelForm(s);
  renderRun(s);
  renderEndpoint(s);
  renderShare(s);
  renderRebalance(s);
  fillLogsNodes(s);
  renderHandoff(s.handoff);
  if (typeof renderSearch === "function") {
    renderSearch(s);
  }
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

function handOff(name) {
  const loaded = last && (last.run.state === "running" || last.run.state === "starting");
  const what = loaded ? `The loaded model stops; ${name} loads it again on the same nodes. ` : "";
  if (!confirm(`Make ${name} the operator?\n\n${what}This machine's settings, secrets, approvals and share records move to ${name}, every online node links there, and this machine joins it as a node. Sign in to ${name}'s page with the same admin token.`)) {
    return;
  }
  act("/api/handoff", { node: name });
}

function renderShare(s) {
  const online = s.nodes.filter((n) => n.approved && n.online).map((n) => n.name);
  const sig = online.join("|");
  if ($("sharepicks").dataset.sig !== sig) {
    const checked = new Set([...document.querySelectorAll("#sharepicks input:checked")].map((i) => i.value));
    $("sharepicks").dataset.sig = sig;
    const picks = online.map((name) => {
      const box = el("input", { type: "checkbox", value: name });
      box.checked = checked.has(name);
      return el("label", { class: "pick" }, box, name);
    });
    if (picks.length === 0) {
      picks.push(el("span", { class: "muted" }, "No approved node is online."));
    }
    $("sharepicks").replaceChildren(...picks);
  }
  const run = s.share;
  const busy = !!(run && run.busy);
  $("sharego").disabled = busy;
  $("shareverify").disabled = busy || !run || !run.model;
  $("sharemsg").textContent = run ? (run.model ? run.model + ": " : "") + run.message : "No share made since the dashboard started.";
  $("sharemsg").className = "message" + (run && run.failed ? " error" : "");
}

// A rebalance of a shared model (TASK-57): what it would move, and how it is going.
function renderRebalance(s) {
  const rb = s.rebalance;
  const busy = !!(rb && rb.busy);
  $("rbplan").disabled = busy;
  $("rbgo").disabled = busy;
  if (!$("rbmodel").value && s.run.model) {
    $("rbmodel").placeholder = s.run.model;
  }
  if (!rb) {
    $("rbmsg").textContent = "";
    return;
  }
  const steps = rb.steps > 1 ? ", step " + rb.step + " of " + rb.steps : "";
  $("rbmsg").textContent = rb.model + steps + ": " + rb.message;
  $("rbmsg").className = "message" + (rb.failed ? " error" : "");
}

function rebalanceBody(dry) {
  const model = $("rbmodel").value.trim() || $("rbmodel").placeholder;
  const list = $("rbnodes").value.split(",").map((n) => n.trim()).filter((n) => n);
  const body = { model, dry };
  if (list.length > 0) {
    body.nodes = list;
  }
  return body;
}

function planText(p) {
  const cost = p.cost_now >= 0 ? "; expected cost per expert call " + p.cost_now.toFixed(2) + " now, " + p.cost_new.toFixed(2) + " after" : "";
  const moves = p.nodes.filter((n) => n.in > 0 || n.out > 0).map((n) => n.name + " takes " + size(n.in) + " and gives " + size(n.out) + (n.after ? "" : " (leaves)"));
  const head = p.units === 0 && p.bytes === 0 ? "Nothing would move" : "Would move " + p.units + " units, " + size(p.bytes) + ", in " + p.steps + " step" + (p.steps === 1 ? "" : "s");
  return head + cost + (moves.length ? ". " + moves.join("; ") + "." : ".");
}

async function rebalanceAct(dry) {
  $("rberror").textContent = "";
  try {
    const p = await api("/api/shares/rebalance", rebalanceBody(dry));
    $("rbplanmsg").textContent = planText(p);
  } catch (e) {
    $("rberror").textContent = e.message;
  }
  refresh();
}

async function shareAct(path, body) {
  $("shareerror").textContent = "";
  try {
    await api(path, body);
  } catch (e) {
    $("shareerror").textContent = e.message;
  }
  refresh();
}

const stateLook = {
  idle: ["", "Idle"],
  starting: ["warn", "Loading"],
  running: ["ok", "Running"],
  stopping: ["warn", "Stopping"],
  failed: ["bad", "Failed"],
};

function renderStatus(run) {
  const [cls, label] = stateLook[run.state] || ["", run.state];
  $("statusdot").className = "dot " + cls;
  $("statusstate").textContent = label;
  $("statusmsg").textContent = run.model ? run.model : "";
}

function rankCell(r) {
  if (!r) {
    return el("span", { class: "muted" }, "none");
  }
  const look = r.state === "listening" ? "ok" : r.state === "exited" ? "bad" : "warn";
  const text = `rank ${r.rank} of ${r.ranks}, ${r.state}` + (r.exit != null ? ` (${r.exit})` : "");
  return el("span", { class: "badge wrap" }, el("span", { class: "dot " + look }), text);
}

let nodesSig = "";

function renderNodes(s) {
  const body = $("nodes");
  // Rebuilt only when what it shows changes, so buttons stay put under the pointer;
  // free memory and indexing progress move often, so they are updated in place.
  const sig = JSON.stringify([s.local.name, s.local.models.length, indexSig(s.local.indexing), s.run.state, s.node_port,
    s.build && s.build.sha256, s.nodes.map((n) => [n.name, n.approved, n.trusted, n.passphrase, n.online, n.addr, n.updating, n.update, n.report && n.report.build && n.report.build.sha256, n.report && [n.report.mem_total_mb, n.report.gpu,
      n.report.models.length, indexSig(n.report.indexing), n.report.rdma.map((d) => d.dev).join(","), n.report.rank && [n.report.rank.rank, n.report.rank.state, n.report.rank.exit, !!n.report.rank.log]]])]);
  if (sig === nodesSig) {
    updateMemory(body, "", s.local);
    updateIndexNotes(body, "", s.local.indexing);
    for (const n of s.nodes) {
      const pre = body.querySelector(`pre[data-node="${CSS.escape(n.name)}"]`);
      if (pre && n.report && n.report.rank) {
        pre.textContent = n.report.rank.log;
      }
      if (n.report) {
        updateMemory(body, n.name, n.report);
        updateIndexNotes(body, n.name, n.report.indexing);
      }
    }
    return;
  }
  nodesSig = sig;
  const open = new Set([...body.querySelectorAll("details[open]")].map((d) => d.dataset.node));
  body.replaceChildren();
  const local = s.local;
  body.append(el("tr", {},
    el("td", {}, el("b", {}, local.name), el("div", { class: "muted" }, "this machine, rank 0"), s.build ? el("div", { class: "muted mono", title: buildTitle(s.build) }, s.build.version) : ""),
    el("td", {}, el("span", { class: "badge" }, el("span", { class: "dot ok" }), "dashboard")),
    el("td", { "data-mem": "" }, memText(local)),
    el("td", {}, local.gpu || el("span", { class: "muted" }, "none")),
    modelsCell("", local.models, local.indexing),
    el("td", {}, s.run.state === "running" || s.run.state === "starting" ? el("span", { class: "badge" }, "router") : el("span", { class: "muted" }, "none")),
    el("td", {}),
  ));
  let online = 0;
  const behind = [];
  for (const n of s.nodes) {
    const r = n.report;
    online += n.online ? 1 : 0;
    const status = !n.online ? ["", "offline"] : n.approved ? ["ok", "online"] : ["warn", "waiting for approval"];
    const actions = el("td", { class: "actions" });
    if (!n.approved) {
      actions.append(el("button", { class: "small primary", onclick: () => act("/api/nodes/approve", { name: n.name }) }, "Approve"));
    }
    actions.append(el("button", { class: "small", onclick: () => act("/api/nodes/forget", { name: n.name }) }, n.approved ? "Remove" : "Ignore"));
    if (n.online) {
      actions.append(el("button", { class: "small", onclick: () => openLogs(n.name) }, "Logs"));
    }
    if (n.approved) {
      actions.append(el("button", { class: "small", title: "A trusted node skips slow checks", onclick: () => act("/api/nodes/trust", { name: n.name, trusted: !n.trusted }) }, n.trusted ? "Untrust" : "Trust"));
    }
    if (n.approved && n.online) {
      actions.append(el("button", { class: "small", title: "Hand the operator role to this node", onclick: () => handOff(n.name) }, "Make operator"));
    }
    if (canUpdate(s, n)) {
      behind.push(n.name);
      actions.append(el("button", { class: "small", title: `Send this dashboard's build (${s.build.version}) to ${n.name}, which restarts on it`, onclick: () => updateNodes([n.name]) }, "Update"));
    }
    const sameBuild = r && r.build && s.build && r.build.sha256 === s.build.sha256;
    const updateNote = n.update && (n.updating || !sameBuild) ? el("div", { class: n.update.startsWith("update failed") ? "error" : "muted" }, n.update) : "";
    const rdma = r && r.rdma.length ? el("div", { class: "muted mono" }, r.rdma.map((d) => d.dev).join(", ")) : null;
    const row = el("tr", {},
      el("td", {}, el("b", {}, n.name), el("div", { class: "muted mono" }, n.addr), rdma,
        r ? el("div", { class: "muted mono", title: r.build ? buildTitle(r.build) + (sameBuild ? "\nthe operator's build" : "\nnot the operator's build") : "a build from before updates from the operator" }, r.build ? r.build.version : "older build") : ""),
      el("td", {}, el("span", { class: "badge" }, el("span", { class: "dot " + status[0] }), status[1]),
        n.trusted ? el("span", { class: "badge", style: "margin-left:6px" }, "trusted") : "",
        n.passphrase ? el("div", { class: "muted" }, "joined with the passphrase") : "", updateNote),
      el("td", { "data-mem": n.name }, r ? memText(r) : "-"),
      el("td", {}, r ? (r.gpu || el("span", { class: "muted" }, "none")) : "-"),
      r ? modelsCell(n.name, r.models, r.indexing) : el("td", {}, "-"),
      el("td", {}, r ? rankCell(r.rank) : "-"),
      actions,
    );
    body.append(row);
    if (r && r.rank && r.rank.log) {
      const logRow = el("tr", {}, el("td", { colspan: 7 },
        el("details", { "data-node": n.name, open: open.has(n.name) }, el("summary", {}, `Rank log on ${n.name}`), el("pre", { class: "mono", "data-node": n.name }, r.rank.log))));
      body.append(logRow);
    }
  }
  if (s.nodes.length === 0) {
    body.append(el("tr", {}, el("td", { colspan: 7, class: "empty" }, "No node agents have linked yet. Open \"Add a node\" below to start one.")));
    $("addnode").open = true;
  }
  $("nodecount").textContent = `${s.nodes.length} known, ${online} online`;
  $("updateall").hidden = behind.length < 2;
  $("updateall").onclick = () => updateNodes(behind);
  const host = location.hostname || "DASHBOARD_IP";
  $("agentcmd").textContent = `tfswarm node --dashboard ${host}:${s.node_port} --models /path/to/models --secret-file node.secret`;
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
  if (!confirm(`Send this dashboard's build to ${names.join(", ")}? Each node checks it, puts it in place of its own and restarts on it.`)) {
    return;
  }
  $("nodeerror").textContent = "";
  const failed = [];
  for (const name of names) {
    try {
      await api("/api/nodes/update", { name });
    } catch (e) {
      failed.push(`${name}: ${e.message}`);
    }
  }
  $("nodeerror").textContent = failed.join(" ");
  refresh();
}

function memText(m) {
  const t = m.tiers;
  let text = `${gb(m.mem_available_mb)} of ${gb(m.mem_total_mb)}`;
  if (t && t.vram_total_mb && !t.unified) {
    text += `; VRAM ${gb(t.vram_free_mb)} of ${gb(t.vram_total_mb)}`;
  }
  if (t && t.disk_free_mb) {
    text += `; ${gb(t.disk_free_mb)} free on ${t.hdd ? "HDD" : "SSD"}`;
  }
  return text;
}

function updateMemory(body, machine, m) {
  const td = body.querySelector(`td[data-mem="${CSS.escape(machine)}"]`);
  if (td) {
    td.textContent = memText(m);
  }
}

// Files a machine is still checksumming (its .tfsum index), which it cannot load yet.
// The percent is left out so the table is not rebuilt as it climbs; it is updated in place.
function indexSig(files) {
  return (files || []).map((f) => [f.name, f.state]);
}

function indexNote(f) {
  if (f.state === "indexing") {
    return `indexing ${f.name} (${f.percent ?? 0}%)`;
  }
  if (f.state === "failed") {
    return `cannot index ${f.name}: ${f.why}`;
  }
  return `${f.name}: waiting to index`;
}

function modelsCell(machine, models, indexing) {
  return el("td", {}, String(models.length), ...(indexing || []).map((f) => el("div", { class: "muted", "data-index": `${machine}/${f.name}` }, indexNote(f))));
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
  const key = names.join("|") + (indexing ? "|indexing" : "");
  if (sel.dataset.names !== key) {
    sel.replaceChildren(...s.local.models.map((m) => el("option", { value: m.name }, `${m.name} (${size(m.bytes)})`)));
    sel.dataset.names = key;
    if (names.length === 0) {
      sel.append(el("option", { value: "" }, indexing ? "Indexing models; they appear here when ready" : s.managed ? "No models found; set the models folder in Settings" : "No models found in the --models directory"));
    }
  }
  if (names.includes(current)) {
    sel.value = current;
  }
  const model = s.local.models.find((m) => m.name === sel.value);
  const checked = new Set([...document.querySelectorAll("#picks input:checked")].map((i) => i.value));
  if ($("picks").dataset.init !== "1" && s.run.nodes) {
    s.run.nodes.forEach((n) => checked.add(n));
  }
  $("picks").dataset.init = "1";
  const usable = s.nodes.filter((n) => n.approved).map((n) => {
    const has = n.report && model && n.report.models.some((m) => m.name === model.name && m.bytes === model.bytes);
    const pending = n.report && model && (n.report.indexing || []).find((f) => f.name === model.name && f.bytes === model.bytes);
    return [n.name, !n.online ? "offline" : pending ? (pending.state === "failed" ? "cannot index this model" : "still indexing this model") : !has ? "no copy of this model" : ""];
  });
  const sig = JSON.stringify(usable);
  if (sig !== $("picks").dataset.sig) {
    $("picks").dataset.sig = sig;
    renderPicks(usable, checked);
  }
  const busy = s.run.state === "starting" || s.run.state === "stopping";
  $("load").disabled = busy || !model;
  $("stop").disabled = !(s.run.state === "running" || s.run.state === "starting");
  $("load").textContent = s.run.state === "running" ? "Reload" : "Load";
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
  const picks = [];
  for (const [name, why] of usable) {
    const box = el("input", { type: "checkbox", value: name, disabled: why !== "" });
    box.checked = why === "" && checked.has(name);
    picks.push(el("label", { class: "pick" + (why ? " off" : ""), title: why }, box, name, why ? el("span", { class: "muted" }, ` (${why})`) : null));
  }
  if (picks.length === 0) {
    picks.push(el("span", { class: "muted" }, "None approved yet; the model runs on this machine alone."));
  }
  $("picks").replaceChildren(...picks);
}

function renderRun(s) {
  const run = s.run;
  const secs = Math.round(run.since_s);
  const when = run.state === "idle" ? "" : ` (${secs < 120 ? secs + " s" : Math.round(secs / 60) + " min"})`;
  $("runmsg").textContent = (run.message || "Nothing loaded yet.") + when;
  $("runmsg").className = "message" + (run.state === "failed" ? " error" : "");
  $("command").textContent = run.command || "(no model loaded)";
  renderPlaced(run.placed, s);
  $("routerlog").textContent = s.router_log || "(no router log yet)";
  const live = run.state === "running";
  if (live !== liveShown) {
    liveShown = live;
    $("live").hidden = !live;
    $("liveempty").hidden = live;
    $("live").src = live ? "/live" : "about:blank";
    modelId = null;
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
  box.hidden = !p;
  if (!p) {
    box.replaceChildren();
    return;
  }
  const words = { tiered: "tiered", equal: "equal split", equal_by_tier: "equal by tier" };
  const cell = (t) => t[0] ? `${t[0]} (${gb(t[1])})` : el("span", { class: "muted" }, "-");
  box.replaceChildren(
    el("p", { class: "muted", style: "margin:10px 0 6px" }, `Expert placement: ${words[p.policy] || p.policy}` + (p.use ? ", by use counts" : p.policy === "tiered" ? ", no use counts yet (a calibration run records some for the next load)" : "")),
    el("table", {},
      el("thead", {}, el("tr", {}, ...["Machine", "VRAM", "RAM", "NVMe", "HDD"].map((h) => el("th", {}, h)))),
      el("tbody", {}, ...p.ranks.map((r, i) => el("tr", {},
        el("td", {}, r.name || s.local.name, el("div", { class: "muted" }, i ? `rank ${i}, ${r.rtt_ms.toFixed(2)} ms away` : "rank 0")),
        el("td", {}, cell(r.vram)), el("td", {}, cell(r.ram)), el("td", {}, cell(r.nvme)), el("td", {}, cell(r.hdd)))))));
}

function renderEndpoint(s) {
  const base = `${location.origin}/v1`;
  const running = s.run.state === "running";
  $("endpointsub").textContent = s.api_key ? "API key required" : "open on this network";
  if (running && modelId === null) {
    modelId = "";
    fetch("/v1/models").then((r) => r.json()).then((d) => { modelId = d.data[0].id; }).catch(() => { modelId = null; });
  }
  const id = modelId || "MODEL";
  const auth = s.api_key ? ` \\\n  -H "Authorization: Bearer $API_KEY"` : "";
  $("endpoint").textContent = `${base}\n\ncurl ${base}/chat/completions${auth} \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${id}", "messages": [{"role": "user", "content": "Hello"}]}'`;
  $("send").disabled = !running;
}

async function act(path, body) {
  $("loaderror").textContent = "";
  try {
    await api(path, body);
  } catch (e) {
    $("loaderror").textContent = e.message;
  }
  refresh();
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
  sel.replaceChildren(...want.map((v) => el("option", { value: v }, v === "" ? "This dashboard" : v)));
  sel.value = want.includes(keep) ? keep : "";
}

async function loadLogs() {
  if (logsBusy || !$("logsview").open) {
    return;
  }
  logsBusy = true;
  try {
    const r = await api("/api/nodes/logs", { node: $("logsnode").value, file: $("logsfile").value, bytes: 65536 });
    const fsel = $("logsfile");
    const names = r.files.map((f) => f.name);
    if (names.join("\n") !== [...fsel.options].map((o) => o.value).join("\n")) {
      fsel.replaceChildren(...r.files.map((f) => el("option", { value: f.name }, `${f.name} (${(f.bytes / 1024).toFixed(0)} KB)`)));
    }
    fsel.value = r.file;
    const pre = $("logstext");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
    pre.textContent = r.text || (names.includes(r.file) ? "(empty)" : "(no such log on this machine)");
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
  $("logsview").open = true;
  if (last) {
    fillLogsNodes(last);
  }
  $("logsnode").value = node;
  $("logsfile").replaceChildren();
  $("logstext").textContent = "";
  loadLogs();
  $("logsview").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("logsnode").addEventListener("change", () => {
  $("logsfile").replaceChildren();
  loadLogs();
});
$("logsfile").addEventListener("change", loadLogs);
$("logsrefresh").addEventListener("click", loadLogs);
$("logsview").addEventListener("toggle", loadLogs);
setInterval(() => {
  if ($("logsfollow").checked) {
    loadLogs();
  }
}, 2000);

$("refreshpaths").addEventListener("click", async () => {
  $("pathsnote").textContent = "";
  try {
    const r = await api("/api/peers/refresh", {});
    $("pathsnote").textContent = `${r.nodes} node${r.nodes === 1 ? "" : "s"} will try every way on their next move.`;
  } catch (e) {
    $("pathsnote").textContent = e.message;
  }
});

$("logout").addEventListener("click", async () => {
  await fetch("/api/logout", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  showLogin();
});

$("load").addEventListener("click", () => {
  const nodes = [...document.querySelectorAll("#picks input:checked")].map((i) => i.value);
  act("/api/load", {
    model: $("model").value,
    nodes,
    transport: $("transport").value,
    ctx: Number($("ctx").value),
    payload: $("payload").value,
    kv_format: $("kv").value,
    cache: Number($("cache").value),
    gpu: $("gpu").checked,
    reuse: $("reuse").checked,
  });
});

$("stop").addEventListener("click", () => act("/api/stop", {}));

$("sharego").addEventListener("click", () => {
  const nodes = [...document.querySelectorAll("#sharepicks input:checked")].map((i) => i.value);
  shareAct("/api/shares", { repo: $("sharerepo").value.trim(), file: $("sharefile").value.trim(), revision: $("sharerev").value.trim() || "main", source: $("sharesource").value, nodes });
});
$("shareverify").addEventListener("click", () => shareAct("/api/shares/verify", {}));
$("rbplan").addEventListener("click", () => rebalanceAct(true));
$("rbgo").addEventListener("click", () => rebalanceAct(false));

$("send").addEventListener("click", async () => {
  const text = $("prompt").value.trim();
  if (!text) {
    return;
  }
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
  $("send").disabled = !(last && last.run.state === "running");
});

fetch("/api/state", { cache: "no-store" }).then((res) => {
  if (res.status === 401) {
    showLogin();
  } else {
    showApp();
  }
}).catch(showLogin);
