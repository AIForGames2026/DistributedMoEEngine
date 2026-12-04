"use strict";
// A node's read-only view: the cluster as the operator last sent it, this node's logs, and chat.

const $ = (id) => document.getElementById(id);
let view = null;
let history = [];

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") {
      e.className = v;
    } else {
      e.setAttribute(k, v);
    }
  }
  for (const k of kids) {
    e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  }
  return e;
}

function gb(bytes) {
  return (bytes / 1e9).toFixed(2) + " GB";
}

function errorText(d, fallback) {
  if (d && typeof d.error === "string") {
    return d.error;
  }
  return (d && d.error && d.error.message) || fallback;
}

function progress(label, done, total, message) {
  const box = el("div", { style: "margin-bottom:10px" });
  const pct = total > 0 ? Math.min(100, (100 * done) / total) : 0;
  box.append(el("div", {}, el("b", {}, label), " ", el("span", { class: "muted" }, total > 0 ? `${gb(done)} of ${gb(total)}` : "")));
  if (total > 0) {
    const bar = el("div", { class: "bar" }, el("div", { style: `width:${pct.toFixed(1)}%` }));
    box.append(bar);
  }
  if (message) {
    box.append(el("div", { class: "note" }, message));
  }
  return box;
}

function render() {
  const v = view;
  $("name").textContent = v.name;
  const op = $("oplink");
  op.hidden = !v.operator_port;
  if (v.operator_port) {
    op.href = `http://127.0.0.1:${v.operator_port}/`;
  }
  const st = v.cluster && v.cluster.state;
  const stale = v.age_s > 15;
  $("linkdot").className = "dot " + (v.linked && !stale ? "ok" : v.linked ? "warn" : "bad");
  $("linktext").textContent = v.linked ? (st ? (stale ? `linked; last update ${Math.round(v.age_s)} s ago` : "linked to the operator") : "linked; waiting for approval") : "not linked to the operator";
  const nodes = $("nodes");
  nodes.replaceChildren();
  if (!st) {
    $("runsub").textContent = "";
    $("runmsg").textContent = v.linked ? "The operator sends the cluster's state once it approves this node." : "This node is not linked to the operator right now.";
    $("transfers").replaceChildren(el("p", { class: "note" }, "Nothing to show yet."));
    $("send").disabled = true;
    return;
  }
  const run = st.run || {};
  $("runsub").textContent = run.model ? `${run.state}: ${run.model}` : run.state || "";
  $("runmsg").textContent = run.message || "";
  const ranks = run.nodes || [];
  for (const n of st.nodes || []) {
    if (!n.approved) {
      continue;
    }
    const r = n.report || {};
    const state = n.online ? "online" : "offline";
    const badges = el("span", {}, el("span", { class: "badge" }, el("span", { class: "dot " + (n.online ? "ok" : "bad") }), state));
    if (n.trusted) {
      badges.append(" ", el("span", { class: "badge" }, "trusted"));
    }
    const rank = ranks.indexOf(n.name);
    const tr = el("tr", { class: n.name === v.name ? "me" : "" },
      el("td", {}, n.name, n.name === v.name ? el("span", { class: "muted" }, " (this node)") : ""),
      el("td", {}, badges),
      el("td", {}, r.mem_available_mb ? (r.mem_available_mb / 1024).toFixed(1) + " GB" : ""),
      el("td", { class: "muted" }, r.gpu || "none"),
      el("td", {}, rank >= 0 ? `rank ${rank + 1}` + (r.rank ? `, ${r.rank.state}` : "") : ""));
    nodes.append(tr);
  }
  const t = $("transfers");
  t.replaceChildren();
  if (st.share) {
    t.append(progress(`Share of ${st.share.model}`, 0, 0, st.share.message));
  }
  if (st.rebalance) {
    const rb = st.rebalance;
    t.append(progress(`Rebalance of ${rb.model}, step ${rb.step} of ${rb.steps}`, 0, 0, rb.message));
  }
  for (const n of st.nodes || []) {
    const r = n.report || {};
    if (r.share_job && r.share_job.phase !== "verified") {
      t.append(progress(`${n.name}: share rank ${r.share_job.rank}, ${r.share_job.phase}`, r.share_job.done, r.share_job.total, r.share_job.message));
    }
    if (r.move_job && r.move_job.phase === "moving") {
      t.append(progress(`${n.name}: moving step ${r.move_job.step}`, r.move_job.done, r.move_job.total, r.move_job.message));
    }
  }
  const mine = (st.nodes || []).find((n) => n.name === v.name);
  const shares = (mine && mine.report && mine.report.shares) || [];
  if (shares.length) {
    t.append(el("div", { class: "note" }, "This node holds: " + shares.map((s) => `${s.model} rank ${s.rank} of ${s.ranks} (${s.state})`).join("; ")));
  }
  if (!t.childNodes.length) {
    t.append(el("p", { class: "note" }, "No transfers under way."));
  }
  $("send").disabled = !(v.chat && run.state === "running");
  $("chatnote").textContent = run.state === "running" ? "" : "Chat opens once the operator loads a model.";
}

async function poll() {
  try {
    const res = await fetch("/api/view", { cache: "no-store" });
    view = await res.json();
    render();
  } catch (e) {
    $("linkdot").className = "dot bad";
    $("linktext").textContent = "this node's agent is not answering";
  }
}

async function loadLogs() {
  const file = $("logfile").value || "agent.log";
  try {
    const res = await fetch("/api/logs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ file, bytes: 65536 }) });
    const d = await res.json();
    if (!res.ok) {
      throw new Error(errorText(d, res.statusText));
    }
    const sel = $("logfile");
    const names = d.files.map((f) => f.name);
    if (sel.options.length !== names.length || names.some((n, i) => sel.options[i].value !== n)) {
      sel.replaceChildren(...d.files.map((f) => el("option", { value: f.name }, `${f.name} (${(f.bytes / 1024).toFixed(0)} KB)`)));
      sel.value = names.includes(file) ? file : names[0] || "";
    }
    const pre = $("logtext");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
    pre.textContent = d.text;
    if (atEnd) {
      pre.scrollTop = pre.scrollHeight;
    }
    $("lognote").textContent = "";
  } catch (e) {
    $("lognote").textContent = "Could not read the logs: " + e.message;
  }
}

async function send() {
  const text = $("prompt").value.trim();
  if (!text) {
    return;
  }
  $("prompt").value = "";
  history.push({ role: "user", content: text });
  $("chatlog").append(el("div", { class: "msg user" }, text));
  const out = el("div", { class: "msg" }, "");
  $("chatlog").append(out);
  $("send").disabled = true;
  $("chatnote").textContent = "waiting for the first token...";
  const model = (view && view.cluster && view.cluster.state.run && view.cluster.state.run.model) || "default";
  let reply = "";
  try {
    const res = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, messages: history, stream: true, max_tokens: 400 }),
    });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(errorText(d, res.statusText));
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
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
        const delta = d.choices && d.choices[0] && d.choices[0].delta;
        const piece = delta && (delta.content || delta.reasoning_content);
        if (piece) {
          reply += piece;
          out.textContent = reply;
          $("chatnote").textContent = "";
        }
      }
    }
    history.push({ role: "assistant", content: reply });
  } catch (e) {
    history.pop();
    out.classList.add("error");
    out.textContent = "Request failed: " + e.message;
    $("chatnote").textContent = "";
  }
  $("chatlog").scrollTop = $("chatlog").scrollHeight;
  render();
}

$("logfile").addEventListener("change", loadLogs);
$("logrefresh").addEventListener("click", loadLogs);
$("send").addEventListener("click", send);
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    send();
  }
});
$("clear").addEventListener("click", () => {
  history = [];
  $("chatlog").replaceChildren();
});
poll();
loadLogs();
setInterval(poll, 2000);
setInterval(() => {
  if ($("follow").checked) {
    loadLogs();
  }
}, 2000);
