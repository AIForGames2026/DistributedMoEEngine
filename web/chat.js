// The dashboard's Chat page: conversations with the loaded model, kept in this browser.
"use strict";

const DEFAULTS = { system: "", think: "", effort: "", temperature: 0.7, top_p: 0.95, top_k: 40, max_tokens: "", seed: "", stop: "", files: "", code: "" };
const MAX_TEXT_FILE = 8 * 1024 * 1024;
const MAX_DOCUMENT = 64 * 1024 * 1024;
// The most times in a row a model may use its tools before it must answer.
const MAX_ROUNDS = 16;

const talk = {
  db: null, chats: new Map(), ready: null, current: null, live: null, editing: null, files: [],
  opened: new Map(), stuck: true, filter: "", ejectLook: "",
  channel: "BroadcastChannel" in window ? new BroadcastChannel("tfswarm-chats") : null,
};

// Works on plain HTTP too, where crypto.randomUUID does not exist.
const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 10);

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("tfswarm-chats", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("chats", { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error("the store is in use"));
  });
}

function store(mode, work) {
  return new Promise((resolve, reject) => {
    const tx = talk.db.transaction("chats", mode);
    const req = work(tx.objectStore("chats"));
    tx.oncomplete = () => resolve(req.result);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error("the browser refused it"));
  });
}

function loadChats() {
  talk.ready ||= (async () => {
    try {
      talk.db = await openDb();
      for (const chat of await store("readonly", (s) => s.getAll())) {
        talk.chats.set(chat.id, chat);
      }
    } catch (e) {
      toast("This browser will not store chats, so they last until the page closes.");
    }
    const id = localStorage.getItem("tfswarm-chat");
    talk.current = talk.chats.get(id) || sorted()[0] || blankChat();
  })();
  return talk.ready;
}

async function save(chat) {
  if (!talk.db || !talk.chats.has(chat.id)) {
    return;
  }
  try {
    await store("readwrite", (s) => s.put(chat));
    if (talk.channel) {
      talk.channel.postMessage(chat.id);
    }
  } catch (e) {
    toast("Could not save this chat: " + e.message);
  }
}

async function forget(chat) {
  talk.chats.delete(chat.id);
  if (talk.live && talk.live.chat === chat) {
    talk.live.abort.abort();
  }
  sessionStorage.removeItem("draft:" + chat.id);
  if (talk.db) {
    try {
      await store("readwrite", (s) => s.delete(chat.id));
    } catch (e) {
      toast("Could not delete this chat: " + e.message);
    }
    if (talk.channel) {
      talk.channel.postMessage(chat.id);
    }
  }
}

// Another tab changed a chat.
if (talk.channel) {
  talk.channel.onmessage = async (ev) => {
    if (!talk.ready || (talk.live && talk.live.chat.id === ev.data)) {
      return;
    }
    await talk.ready;
    const fresh = talk.db && await store("readonly", (s) => s.get(ev.data)).catch(() => null);
    if (fresh) {
      talk.chats.set(fresh.id, fresh);
    } else {
      talk.chats.delete(ev.data);
    }
    if (talk.current.id === ev.data && !talk.editing) {
      talk.current = fresh || sorted()[0] || blankChat();
      drawChat();
    }
    drawChats();
  };
}

const sorted = () => [...talk.chats.values()].sort((a, b) => b.updated - a.updated);

// A chat is stored once it has a message, so an untouched one leaves nothing behind.
function blankChat() {
  const from = talk.current || sorted()[0];
  const settings = { ...DEFAULTS, ...(from && from.settings), system: "" };
  return { id: newId(), title: "New chat", named: false, created: Date.now(), updated: Date.now(), settings, messages: [] };
}

function keep(chat) {
  chat.updated = Date.now();
  talk.chats.set(chat.id, chat);
  return save(chat);
}

const pickOf = (m) => m.role === "assistant" ? m.alts[m.pick] : m;

async function openChat() {
  await loadChats();
  drawChats();
  drawChat();
  if (last) {
    renderChat(last);
  }
  if (innerWidth >= 900) {
    $("chatinput").focus();
  }
}

function selectChat(chat) {
  sessionStorage.setItem("draft:" + talk.current.id, $("chatinput").value);
  talk.current = chat;
  talk.editing = null;
  talk.files = [];
  note("");
  talk.stuck = true;
  localStorage.setItem("tfswarm-chat", chat.id);
  if (innerWidth < 900) {
    $("chatview").classList.remove("list");
  }
  drawChats();
  drawChat();
  if (!phone.matches) {
    $("chatinput").focus();
  }
}

function newChat() {
  selectChat(talk.current.messages.length === 0 && !talk.chats.has(talk.current.id) ? talk.current : blankChat());
}

function dayName(when) {
  const day = new Date();
  day.setHours(0, 0, 0, 0);
  const days = Math.ceil((day - when) / 864e5);
  return days <= 0 ? "Today" : days === 1 ? "Yesterday" : days <= 7 ? "Previous 7 days" : "Older";
}

function drawChats() {
  const want = talk.filter.toLowerCase();
  const found = sorted().filter((c) => !want || c.title.toLowerCase().includes(want) || c.messages.some((m) => pickOf(m).content.toLowerCase().includes(want)));
  const kids = [];
  let group = "";
  for (const c of found) {
    const name = dayName(c.updated);
    if (name !== group) {
      group = name;
      kids.push(el("h3", {}, name));
    }
    const busy = talk.live && talk.live.chat === c;
    kids.push(el("div", { class: "chatrow" + (c === talk.current ? " on" : "") },
      el("button", { type: "button", class: "chatpick", title: c.title, "aria-current": c === talk.current ? "true" : null, onclick: () => selectChat(c) }, busy ? el("span", { class: "dot ok" }) : null, el("span", {}, c.title)),
      moreButton(`More for ${c.title}`, () => chatMenu(c))));
  }
  if (found.length === 0) {
    kids.push(el("p", { class: "muted small chatnone" }, want ? "No chats match." : "Your chats show here. They stay in this browser."));
  }
  $("chatlist").replaceChildren(...kids);
}

function chatMenu(c) {
  return [
    ["Rename", () => renameChat(c)],
    c.messages.length > 0 && ["Duplicate", () => branch(c, c.messages.length)],
    c.messages.length > 0 && ["Export", () => exportChats([c], c.title)],
    ["Delete", () => deleteChat(c), "danger"],
  ];
}

function renameChat(c) {
  $("renametext").value = c.title;
  const dlg = $("renamedlg");
  dlg.returnValue = "";
  dlg.showModal();
  $("renametext").select();
  dlg.addEventListener("close", () => {
    const title = $("renametext").value.trim().slice(0, 120);
    if (dlg.returnValue === "yes" && title) {
      c.title = title;
      c.named = true;
      save(c);
      drawChats();
      drawTop();
    }
  }, { once: true });
}

async function deleteChat(c) {
  if (!await ask("Delete this chat?", `"${c.title}" is deleted from this browser. This cannot be undone.`, "Delete", true)) {
    return;
  }
  await forget(c);
  if (c === talk.current) {
    selectChat(sorted()[0] || blankChat());
  } else {
    drawChats();
  }
}

// A copy of a chat up to a message, to take another direction.
function branch(c, count) {
  const copy = { ...structuredClone(c), id: newId(), title: c.title, created: Date.now() };
  copy.messages = copy.messages.slice(0, count);
  copy.title = c.title.replace(/ \(copy\)$/, "") + " (copy)";
  copy.named = true;
  keep(copy);
  selectChat(copy);
}

function exportChats(chats, name) {
  const url = URL.createObjectURL(new Blob([JSON.stringify({ tfswarm_chats: 1, chats }, null, 1)], { type: "application/json" }));
  const a = el("a", { href: url, download: (name.replace(/[^\w -]+/g, "").trim().slice(0, 60) || "chat") + ".json" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

// A chat from a file, with nothing in it but what this page expects.
function cleanChat(raw) {
  const str = (v, d = "") => typeof v === "string" ? v : d;
  const num = (v) => Number.isFinite(v) ? v : Date.now();
  const messages = [];
  for (const m of Array.isArray(raw.messages) ? raw.messages : []) {
    if (m.role === "user") {
      messages.push({ id: newId(), role: "user", content: str(m.content), files: (Array.isArray(m.files) ? m.files : []).map(cleanFile), found: str(m.found) });
    } else if (m.role === "assistant" && Array.isArray(m.alts) && m.alts.length > 0) {
      const alts = m.alts.map((x) => ({ content: str(x.content), reasoning: str(x.reasoning), model: str(x.model), thought: Number(x.thought) || 0, error: str(x.error), stats: cleanStats(x.stats), steps: (Array.isArray(x.steps) ? x.steps : []).map((s) => ({ content: str(s.content), reasoning: str(s.reasoning), calls: (Array.isArray(s.calls) ? s.calls : []).map((k) => ({ id: str(k.id), name: str(k.name), arguments: str(k.arguments, "{}"), result: str(k.result) })) })) }));
      messages.push({ id: newId(), role: "assistant", alts, pick: Math.min(alts.length - 1, Math.max(0, Number(m.pick) | 0)) });
    }
  }
  const settings = { ...DEFAULTS };
  for (const k of Object.keys(DEFAULTS)) {
    const v = raw.settings && raw.settings[k];
    if (typeof v === "string" || typeof v === "number") {
      settings[k] = v;
    }
  }
  return { id: newId(), title: str(raw.title, "Imported chat").slice(0, 120), named: true, created: num(raw.created), updated: num(raw.updated), settings, messages };
}

function cleanFile(f) {
  const name = typeof f.name === "string" ? f.name : "file";
  if (typeof f.image === "string" && /^data:image\/(png|jpeg);base64,[\w+/=]+$/.test(f.image)) {
    return { name, image: f.image, width: Number(f.width) || 0, height: Number(f.height) || 0 };
  }
  return { name, text: typeof f.text === "string" ? f.text : "" };
}

function cleanStats(s) {
  if (!s || typeof s !== "object") {
    return null;
  }
  const n = (v) => Number.isFinite(v) ? v : 0;
  return { tokens: n(s.tokens), total: n(s.total), rate: n(s.rate), first: n(s.first), end: typeof s.end === "string" ? s.end : "" };
}

async function importChats(file) {
  try {
    const data = JSON.parse(await file.text());
    if (data.tfswarm_chats !== 1 || !Array.isArray(data.chats)) {
      throw new Error("it is not a chat export");
    }
    const chats = data.chats.map(cleanChat).filter((c) => c.messages.length > 0);
    for (const c of chats) {
      talk.chats.set(c.id, c);
      await save(c);
    }
    toast(`Imported ${plural(chats.length, "chat")}.`, true);
    drawChats();
  } catch (e) {
    toast("Could not import that file: " + e.message);
  }
}

$("chatnew").addEventListener("click", newChat);
$("chatmore").addEventListener("click", (ev) => openMenu(ev.currentTarget, [
  ["Import chats", () => $("chatimport").click()],
  talk.chats.size > 0 && ["Export all", () => exportChats(sorted(), "TFSwarm chats")],
  talk.chats.size > 0 && ["Delete all", async () => {
    if (await ask("Delete every chat?", `${plural(talk.chats.size, "chat")} will be deleted from this browser. This cannot be undone.`, "Delete all", true)) {
      for (const c of sorted()) {
        await forget(c);
      }
      selectChat(blankChat());
    }
  }, "danger"],
]));
$("chatimport").addEventListener("change", async (ev) => {
  if (ev.target.files[0]) {
    await importChats(ev.target.files[0]);
  }
  ev.target.value = "";
});
$("chatfilter").addEventListener("input", () => {
  talk.filter = $("chatfilter").value.trim();
  drawChats();
});
$("chattitlemore").addEventListener("click", (ev) => openMenu(ev.currentTarget, chatMenu(talk.current)));
$("renameform").addEventListener("submit", (ev) => {
  ev.preventDefault();
  $("renamedlg").close("yes");
});
$("chatlisttoggle").addEventListener("click", () => $("chatview").classList.toggle("list"));
$("chatpaneltoggle").addEventListener("click", () => {
  const on = $("chatview").classList.toggle("panel");
  $("chatpaneltoggle").setAttribute("aria-expanded", String(on));
  if (innerWidth >= 900) {
    localStorage.setItem("tfswarm-chat-panel", on ? "1" : "");
  }
});
$("chatpanelclose").addEventListener("click", () => $("chatpaneltoggle").click());
$("chatsideclose").addEventListener("click", () => $("chatlisttoggle").click());
// Where the list and the settings lie over the chat, a tap beside them closes them.
$("chatmain").addEventListener("pointerdown", () => {
  if (innerWidth < 900) {
    for (const [name, toggle] of [["list", "chatlisttoggle"], ["panel", "chatpaneltoggle"]]) {
      if ($("chatview").classList.contains(name)) {
        $(toggle).click();
      }
    }
  }
});
$("chatview").classList.toggle("list", innerWidth >= 900);
if (innerWidth >= 900 && localStorage.getItem("tfswarm-chat-panel")) {
  $("chatpaneltoggle").click();
}

function drawTop() {
  setText($("chattitle"), talk.current.title);
  $("chattitlemore").hidden = !talk.chats.has(talk.current.id);
}

function drawChat() {
  drawTop();
  fillChatSettings();
  $("chatinput").value = sessionStorage.getItem("draft:" + talk.current.id) || "";
  drawFiles();
  drawThread();
}

function drawThread() {
  const c = talk.current;
  $("thread").replaceChildren(...c.messages.map((m, i) => messageNode(m, i)));
  $("chatempty").hidden = c.messages.length > 0;
  drawComposer();
  toEnd();
}

function iconButton(name, label, run) {
  return el("button", { type: "button", class: "ghost", title: label, "aria-label": label, onclick: run }, icon(name));
}

function messageNode(m, i) {
  const c = talk.current;
  const mine = m.role === "user";
  const now = pickOf(m);
  const busy = !!talk.live && talk.live.m === m;
  const end = i === c.messages.length - 1;
  const node = el("article", { class: "msg " + m.role + (busy ? " busy" : ""), "data-id": m.id, "aria-label": mine ? "You" : "Reply" });
  if (!mine) {
    node.append(el("div", { class: "who mono" }, now.model || "Model"));
  }
  if (talk.editing === m.id) {
    node.append(editor(m, i));
    return node;
  }
  if (mine) {
    if (m.files && m.files.length) {
      node.append(el("div", { class: "files" }, ...m.files.map((f) => previewButton(m.files, f, f.image ? "shot" : "filechip", ...(f.image ? [el("img", { src: f.image, alt: "", width: f.width, height: f.height })] : [icon("clip"), f.name])))));
    }
    if (m.content) {
      node.append(el("div", { class: "bubble" }, m.content));
    }
  } else {
    const think = el("details", { class: "think" }, el("summary"), el("div", { class: "prose" }));
    think.open = talk.opened.get(m.id) || false;
    think.addEventListener("toggle", () => talk.opened.set(m.id, think.open));
    node.append(el("div", { class: "steps" }), think, el("div", { class: "reading muted small" }), el("div", { class: "prose answer" }), el("div", { class: "writing" }), el("div", { class: "msgerror error" }), el("div", { class: "stats" }));
    fillReply(node, m);
  }
  const tools = el("div", { class: "tools" });
  if (!mine && m.alts.length > 1 && !busy) {
    const step = (d) => {
      m.pick += d;
      save(c);
      redraw(m);
    };
    const back = iconButton("left", "Previous reply", () => step(-1));
    const next = iconButton("right", "Next reply", () => step(1));
    back.disabled = m.pick === 0;
    next.disabled = m.pick === m.alts.length - 1;
    tools.append(back, el("span", { class: "muted small" }, `${m.pick + 1} / ${m.alts.length}`), next);
  }
  if (!busy) {
    const copy = iconButton("copy", "Copy", async () => {
      await copyPlain(now.content);
      copy.replaceChildren(icon("check"));
      setTimeout(() => copy.replaceChildren(icon("copy")), 1500);
    });
    tools.append(copy);
    if (end) {
      const again = iconButton("retry", mine ? "Reply to this" : "Regenerate", () => mine ? reply(c) : regenerate(c, m));
      again.dataset.needs = "model";
      tools.append(again);
    }
    tools.append(
      iconButton("edit", "Edit", () => {
        talk.editing = m.id;
        redraw(m);
        $("thread").querySelector(".editor textarea").focus();
      }),
      iconButton("branch", "Branch into a new chat", () => branch(c, i + 1)),
      iconButton("trash", "Delete", async () => {
        if (await ask("Delete this message?", "Only this message is removed from the chat.", "Delete", true)) {
          if (talk.live && talk.live.chat === c) {
            return toast("Wait for the reply to finish first.");
          }
          c.messages = c.messages.filter((x) => x !== m);
          keep(c);
          drawThread();
        }
      }));
  }
  node.append(tools);
  return node;
}

function redraw(m) {
  const i = talk.current.messages.indexOf(m);
  const old = $("thread").querySelector(`[data-id="${m.id}"]`);
  if (old && i >= 0) {
    old.replaceWith(messageNode(m, i));
    drawComposer();
  }
}

function editor(m, i) {
  const c = talk.current;
  const now = pickOf(m);
  const box = el("textarea", { "aria-label": "Edit message" });
  box.value = now.content;
  let files = m.files || [];
  const chips = el("div", { class: "files" });
  const drawChips = () => chips.replaceChildren(...files.map((f) => fileChip(f, files, () => {
    files = files.filter((x) => x !== f);
    drawChips();
  })));
  drawChips();
  const done = () => {
    talk.editing = null;
    redraw(m);
  };
  const apply = () => {
    now.content = box.value;
    if (m.role === "user") {
      m.files = files;
      delete m.found;
    }
    talk.editing = null;
    keep(c);
    drawChats();
  };
  const resend = m.role !== "user" ? null : el("button", { type: "button", class: "primary small", "data-needs": "model", onclick: async () => {
    const later = c.messages.length - i - 1;
    if (later > 1 && !await ask("Send the edited message?", `The ${plural(later, "message")} after it will be deleted. Branch first to keep them.`, "Send", true)) {
      return;
    }
    if (talk.live) {
      return;
    }
    apply();
    c.messages.length = i + 1;
    reply(c);
  } }, "Send");
  const form = el("div", { class: "editor" }, chips, box, el("div", { class: "row" }, el("span", { class: "grow" }),
    el("button", { type: "button", class: "small", onclick: done }, "Cancel"),
    el("button", { type: "button", class: "small" + (resend ? "" : " primary"), onclick: () => {
      apply();
      redraw(m);
    } }, "Save"), resend));
  box.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      done();
    }
  });
  return form;
}

// Fills in a reply's text, reasoning and numbers, changing only what is new.
function fillReply(node, m) {
  const r = pickOf(m);
  const busy = !!talk.live && talk.live.m === m;
  const draft = busy ? talk.live.draft : "";
  drawSteps(node.querySelector(".steps"), r.steps || [], busy);
  drawDraft(node.querySelector(".writing"), draft);
  const think = node.querySelector(":scope > .think");
  think.hidden = !r.reasoning;
  if (r.reasoning) {
    const going = busy && !r.content && !draft;
    setText(think.querySelector("summary"), going ? "Thinking..." : r.thought ? `Thought for ${(r.thought / 1000).toFixed(1)} seconds` : "Thoughts");
    think.classList.toggle("going", going);
    if (think.open) {
      thoughts(think.querySelector(".prose"), r.reasoning);
    } else {
      think.addEventListener("toggle", () => thoughts(think.querySelector(".prose"), r.reasoning), { once: true });
    }
  }
  prose(node.querySelector(".answer"), r.content);
  const read = busy && !r.content && !r.reasoning && !draft && talk.live.read;
  setText(node.querySelector(".reading"), read ? `Reading the prompt: ${Math.floor(read.done / read.total * 100)}%` : "");
  node.classList.toggle("waiting", busy && !r.content && !r.reasoning && !draft);
  setText(node.querySelector(".msgerror"), r.error || "");
  const s = !busy && r.stats;
  const parts = s ? [s.rate ? `${s.rate.toFixed(1)} tokens/s` : "", s.tokens ? plural(s.tokens, "token") : "", s.first ? `${(s.first / 1000).toFixed(2)} s to first token` : "", s.end] : [];
  node.querySelector(".stats").replaceChildren(...parts.filter(Boolean).map((t) => el("span", { class: "badge" }, t)));
}

// The tool call the model is writing.
function drawDraft(box, draft) {
  if (!draft) {
    box.replaceChildren();
    return;
  }
  const code = draftCode(draft);
  const title = el("div", { class: "muted small" }, code === null ? "Using a tool..." : "Writing Python...");
  box.replaceChildren(title, ...(code ? [codeBlock(code, "python")] : []));
}

// The Python in an unfinished tool call, in any of the formats models write; null if it is not Python.
function draftCode(draft) {
  if (!draft.slice(0, 200).includes("run_python")) {
    return null;
  }
  const json = /"code"\s*:\s*"((?:[^"\\]|\\u[0-9a-fA-F]{4}|\\[^u])*)/.exec(draft);
  if (draft.trimStart().startsWith("{")) {
    try {
      return json ? JSON.parse(`"${json[1].replace(/[\u0000-\u001f]/g, (ch) => JSON.stringify(ch).slice(1, -1))}"`) : "";
    } catch (e) {
      return json[1];
    }
  }
  const tags = /(?:<parameter=code>|<parameter name="code">|<arg_key>\s*code\s*<\/arg_key>\s*<arg_value>)\n?([\s\S]*)/.exec(draft);
  return tags ? tags[1].replace(/\n?<\/(?:parameter|arg_value)>[\s\S]*$/, "").replace(/\n?<\/[a-z_]*$/, "") : "";
}

// What the model did with its tools on the way to its answer. Code stays open until the reply ends.
function drawSteps(box, steps, busy) {
  const look = (busy ? "busy " : "") + steps.map((s) => s.calls.map((k) => k.result === undefined ? "." : "x").join("")).join(" ");
  if (box.dataset.look === look) {
    return;
  }
  box.dataset.look = look;
  const fold = (title, going, fill, open) => {
    const d = el("details", { class: "think" + (going ? " going" : "") }, el("summary", {}, title));
    if (open) {
      d.open = true;
      d.append(fill());
      return d;
    }
    d.addEventListener("toggle", () => d.append(fill()), { once: true });
    return d;
  };
  const kids = [];
  for (const s of steps) {
    if (s.reasoning) {
      kids.push(fold("Thoughts", false, () => {
        const p = el("div", { class: "prose thoughts" });
        thoughts(p, s.reasoning);
        return p;
      }));
    }
    if (s.content.trim()) {
      const p = el("div", { class: "prose" });
      prose(p, s.content);
      kids.push(p);
    }
    for (const k of s.calls) {
      kids.push(fold(callTitle(k), k.result === undefined, () => el("div", {},
        k.name === "run_python" ? codeBlock(String(callArgs(k).code ?? ""), "python") : null,
        el("pre", { class: "mono result", tabindex: "0" }, k.result === undefined ? "Not finished." : k.result)), busy && k.name === "run_python"));
    }
  }
  box.replaceChildren(...kids);
}

function callTitle(k) {
  const a = callArgs(k);
  const where = a.file ? ` in ${a.file}` : "";
  if (k.name === "grep") {
    return `Looked for ${a.pattern}${where}`;
  }
  if (k.name === "search_files") {
    return `Searched for "${a.query}"${where}`;
  }
  if (k.name === "read_file") {
    return `Read ${a.file}${a.start ? ` from line ${a.start}` : ""}`;
  }
  if (k.name === "run_python") {
    return "Ran Python";
  }
  return `Used ${k.name}`;
}

function callArgs(k) {
  try {
    const a = JSON.parse(k.arguments);
    return a && typeof a === "object" ? a : {};
  } catch (e) {
    return {};
  }
}

function toEnd(force) {
  if (force) {
    talk.stuck = true;
  }
  if (talk.stuck) {
    $("chatscroll").scrollTop = $("chatscroll").scrollHeight;
  }
  drawJump();
}

function drawJump() {
  const s = $("chatscroll");
  $("chatjump").hidden = s.scrollHeight - s.scrollTop - s.clientHeight < 120;
}

$("chatscroll").addEventListener("scroll", () => {
  const s = $("chatscroll");
  talk.stuck = s.scrollHeight - s.scrollTop - s.clientHeight < 40;
  drawJump();
});
$("chatjump").addEventListener("click", () => toEnd(true));

const canSend = () => !!last && last.run.state === "running" && !talk.live && (!last.node || last.node.chat);

function drawComposer() {
  const busy = !!talk.live;
  const send = $("chatsend");
  const label = busy ? "Stop" : "Send";
  if (send.dataset.label !== label) {
    send.dataset.label = label;
    send.setAttribute("aria-label", label);
    send.title = label;
    send.replaceChildren(icon(busy ? "stop" : "up"));
  }
  send.disabled = !busy && !(canSend() && ($("chatinput").value.trim() || talk.files.length));
  for (const b of document.querySelectorAll("#thread [data-needs=model]")) {
    b.disabled = !canSend();
  }
  // How much of the context the chat fills, as of its last reply.
  const ctx = last && last.run.settings && last.run.settings.ctx;
  const c = talk.current;
  const m = c && c.messages.findLast((x) => x.role === "assistant" && pickOf(x).stats && pickOf(x).stats.total);
  const used = m ? pickOf(m).stats.total : 0;
  $("chatmeter").hidden = !(ctx && used);
  if (ctx && used) {
    const part = Math.min(100, Math.round(used / ctx * 100));
    $("chatmeter").style.setProperty("--part", part + "%");
    $("chatmeter").title = `${used.toLocaleString()} of ${ctx.toLocaleString()} context tokens used`;
    setText($("chatmetertext"), part + "%");
  }
}

// Called with every state the page polls.
function renderChat(s) {
  if ($("chatview").hidden || !talk.current) {
    return;
  }
  const run = s.run;
  const look = stateLook[run.state] || ["", ""];
  const load = loadLook(run);
  setBar($("chatload"), load);
  setBar($("chatemptybar"), load);
  const eject = s.node ? "" : run.state === "running" ? "Unload the model" : load ? "Cancel loading" : "";
  if (talk.ejectLook !== eject) {
    talk.ejectLook = eject;
    $("chateject").hidden = !eject;
    $("chateject").title = eject;
    $("chateject").setAttribute("aria-label", eject);
    $("chateject").replaceChildren(icon(load ? "close" : "eject"));
  }
  $("chatmodeldot").className = "dot " + look[0];
  $("chatmodel").disabled = !!s.node;
  const none = s.node ? "No model loaded" : "Select a model to load";
  setText($("chatmodelname"), run.state === "running" ? run.model : load ? run.model : run.state === "stopping" ? "Stopping..." : none);
  $("chatmodel").title = run.message || "";
  const closed = s.node && run.state === "running" && !s.node.chat;
  setText($("chatemptytext"), closed ? "Chat is closed to other machines. Turn on \"Let other machines open this page\" in the operator's Settings." : run.state === "running" ? "Send a message to start." : load ? `${run.model}\n${load.text}` : run.state === "failed" ? run.message || "The model could not be loaded." : s.node ? nodeNote(s) || "You can chat once the operator loads a model." : "Load a model to start chatting.");
  $("chatemptyload").hidden = !!s.node || run.state === "running" || run.state === "starting" || run.state === "stopping";
  drawComposer();
}

function modelMenu(ev) {
  const run = last.run;
  const on = run.state === "running" || run.state === "starting" ? run.model : "";
  const items = last.local.models.map((m) => [`${m.name === on ? "✓ " : ""}${m.name} (${size(m.bytes)})`, () => chooseModel(m.name)]);
  items.push(items.length === 0 ? ["Find a model", () => {
    location.hash = "#search";
  }] : ["Load options...", () => {
    location.hash = "";
  }]);
  if (on) {
    items.push(["Unload", () => act("/api/stop", {}), "danger"]);
  }
  openMenu(ev.currentTarget, items);
}

async function chooseModel(name) {
  const run = last.run;
  const on = run.state === "running" || run.state === "starting";
  if (on && run.model === name) {
    return;
  }
  if (on && !await ask(`Switch to ${name}?`, `${run.model} is unloaded, for everyone using this dashboard.`, "Switch")) {
    return;
  }
  $("model").value = name;
  pickNodes(sharedNodes(name));
  loadModel();
}

$("chatmodel").addEventListener("click", modelMenu);
$("chatemptyload").addEventListener("click", modelMenu);
$("chateject").addEventListener("click", () => act("/api/stop", {}));

const TOOLS = [
  ["search_files", "Finds the passages of the attached files that best match some words. Good for questions about what a file says.", { query: ["string", "The words to look for"], file: ["string", "Search only this file"] }, ["query"]],
  ["grep", "Lists the lines of the attached files that match a regular expression, with their line numbers.", { pattern: ["string", "A JavaScript regular expression"], file: ["string", "Look only in this file"], ignore_case: ["boolean", "Ignore case (the default is true)"], context: ["integer", "How many lines to show around each match"] }, ["pattern"]],
  ["read_file", "Reads lines of an attached file.", { file: ["string", "The file's name"], start: ["integer", "The first line, counting from 1"], lines: ["integer", "How many lines (the default is 200)"] }, ["file"]],
  ["run_python", "Runs a Python 3 program and returns what it prints. It has the standard library only (no numpy or other packages), no network, and 20 seconds. Nothing is kept between runs. The chat's attached text files are in its current folder.", { code: ["string", "The program"] }, ["code"]],
].map(([name, description, args, required]) => ({ type: "function", function: { name, description, parameters: { type: "object", properties: Object.fromEntries(Object.entries(args).map(([k, [type, about]]) => [k, { type, description: about }])), required } } }));

const contextSize = () => (last && last.run.settings && last.run.settings.ctx) || 8192;
// About 3.5 characters a token; the server counts exactly when it is sent.
const guessTokens = (f) => f.image ? Math.ceil(f.width * f.height / 1024) : Math.ceil(f.text.length / 3.5);
const isLong = (f, c) => !f.image && c.settings.files !== "whole" && guessTokens(f) > Math.min(8000, contextSize() / 4);

// The text files of a chat's messages up to `end`, and whether any is too long to send whole.
function chatFiles(c, end) {
  const files = c.messages.slice(0, end).flatMap((m) => m.files || []).filter((f) => !f.image);
  return { files: files.map((f) => ({ name: f.name, text: f.text })), long: files.some((f) => isLong(f, c)) };
}

// Runs a job in a worker, which is stopped if it takes too long or `signal` says so.
function fileWork(job, seconds, signal) {
  return new Promise((resolve, reject) => {
    const w = new Worker("/filework.js");
    const end = (run, v) => {
      clearTimeout(timer);
      w.terminate();
      run(v);
    };
    const timer = setTimeout(() => end(reject, new Error("it took too long")), seconds * 1000);
    if (signal) {
      signal.addEventListener("abort", () => end(reject, new Error("stopped")), { once: true });
    }
    w.onmessage = (ev) => ev.data.error ? end(reject, new Error(ev.data.error)) : end(resolve, ev.data.text);
    w.onerror = (ev) => end(reject, new Error(ev.message || "the page's file reader did not load"));
    w.postMessage(job);
  });
}

// How many characters of a file one tool call may return.
const toolRoom = () => Math.max(2000, Math.min(24000, contextSize() * 3.5 / 8));

async function runTool(k, files, signal) {
  try {
    if (k.name === "run_python") {
      return await runPython(String(callArgs(k).code ?? ""), files, signal);
    }
    return await fileWork({ kind: "tool", name: k.name, args: callArgs(k), files, room: toolRoom() }, 8, signal);
  } catch (e) {
    return `The tool failed: ${e.message}.`;
  }
}

// Files past what a request may hold are left out.
async function runPython(code, files, signal) {
  let room = 6e6 - code.length;
  const fit = files.filter((f) => (room -= f.text.length * 1.2) > 0);
  const res = await fetch("/api/sandbox", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code, files: fit }), signal });
  const d = await res.json();
  if (!res.ok) {
    throw new Error(d.error && d.error.message || d.error || res.statusText);
  }
  return d.output.length > toolRoom() ? d.output.slice(0, toolRoom()) + "\n(more output was cut)" : d.output;
}

// A model without tools is given the passages of long files that match each message instead.
async function findPassages(c, end, signal) {
  const m = c.messages.slice(0, end).findLast((x) => x.role === "user");
  if (!m || m.found || modelTools || !m.content.trim()) {
    return;
  }
  const files = c.messages.slice(0, end).flatMap((x) => x.files || []).filter((f) => isLong(f, c));
  if (files.length) {
    m.found = await runTool({ name: "search_files", arguments: JSON.stringify({ query: m.content }) }, files, signal);
  }
}

function fileText(f, c) {
  if (f.image) {
    return modelInputs.includes("image") ? "" : `[Image: ${f.name}. You cannot see it.]\n\n`;
  }
  if (isLong(f, c)) {
    const lines = f.text.split("\n").length;
    return `File: ${f.name} (${lines} lines, too long to show here. ${modelTools ? "Use the search_files, grep and read_file tools to look in it." : "Passages that match the question are below."})\n\n`;
  }
  const f3 = fence(f.text);
  return `File: ${f.name}\n${f3}\n${f.text}\n${f3}\n\n`;
}

// A reply's tool calls and what they returned, as the model is sent them.
function stepMessages(r) {
  return (r.steps || []).flatMap((s) => [
    { role: "assistant", content: s.content, ...(s.reasoning ? { reasoning_content: s.reasoning } : {}), tool_calls: s.calls.map((k) => ({ id: k.id, type: "function", function: { name: k.name, arguments: k.arguments } })) },
    ...s.calls.map((k) => ({ role: "tool", tool_call_id: k.id, content: k.result || "Stopped." })),
  ]);
}

const asParts = (content) => typeof content === "string" ? [{ type: "text", text: content }] : content;

// What the model is sent: the system prompt, then the messages, with two in a row from one side joined.
function chatMessages(c, end, tools) {
  const out = [];
  if (c.settings.system.trim()) {
    out.push({ role: "system", content: c.settings.system });
  }
  for (const m of c.messages.slice(0, end)) {
    const r = pickOf(m);
    if (tools) {
      out.push(...stepMessages(r));
    }
    const images = (m.files || []).filter((f) => f.image && modelInputs.includes("image"));
    const text = (m.files || []).map((f) => fileText(f, c)).join("") + r.content + (m.found && !modelTools ? `\n\nFrom the attached files:\n\n${m.found}` : "");
    if (!text && !images.length) {
      continue;
    }
    const content = images.length ? [...images.map((f) => ({ type: "image_url", image_url: { url: f.image } })), { type: "text", text }] : text;
    const before = out[out.length - 1];
    if (before && before.role === m.role && !before.tool_calls) {
      before.content = typeof before.content === "string" && typeof content === "string" ? before.content + "\n\n" + content : [...asParts(before.content), ...asParts(content)];
    } else {
      out.push({ role: m.role, content, ...(r.reasoning ? { reasoning_content: r.reasoning } : {}) });
    }
  }
  return out;
}

// Backticks longer than any run of them in the text.
const fence = (text) => "`".repeat(Math.max(3, ...[...text.matchAll(/`{3,}/g)].map((x) => x[0].length + 1)));

function requestBody(c, end, r) {
  const s = c.settings;
  const long = chatFiles(c, end).long;
  const code = s.code !== "off";
  const tools = modelTools && (long || code);
  const body = { model: modelId || "default", messages: [...chatMessages(c, end, tools), ...(tools ? stepMessages(r) : [])], stream: true, stream_options: { include_usage: true }, temperature: Number(s.temperature), top_p: Number(s.top_p), top_k: Number(s.top_k) };
  if (tools) {
    body.tools = TOOLS.filter((t) => t.function.name === "run_python" ? code : long);
    if (r.steps && r.steps.length >= MAX_ROUNDS) {
      body.tool_choice = "none";
    }
  }
  if (s.max_tokens) {
    body.max_tokens = Number(s.max_tokens);
  }
  if (s.seed !== "") {
    body.seed = Number(s.seed);
  }
  const stop = s.stop.split("\n").filter(Boolean).slice(0, 4);
  if (stop.length) {
    body.stop = stop;
  }
  const extra = {};
  if (s.think) {
    extra.enable_thinking = s.think === "on";
  }
  if (s.effort) {
    extra.reasoning_effort = s.effort;
  }
  if (Object.keys(extra).length) {
    body.chat_template_kwargs = extra;
  }
  return body;
}

function sendMessage() {
  const c = talk.current;
  const text = $("chatinput").value.trim();
  if (!canSend() || !(text || talk.files.length)) {
    return;
  }
  c.messages.push({ id: newId(), role: "user", content: text, files: talk.files });
  if (!c.named && c.messages.filter((m) => m.role === "user").length === 1) {
    const line = (text || talk.files[0].name).split("\n")[0];
    c.title = line.length > 48 ? line.slice(0, 48).replace(/\s+\S*$/, "") + "..." : line;
  }
  const draft = { text, files: talk.files };
  talk.files = [];
  note("");
  $("chatinput").value = "";
  sessionStorage.removeItem("draft:" + c.id);
  localStorage.setItem("tfswarm-chat", c.id);
  drawFiles();
  drawTop();
  reply(c, draft);
}

// `draft` is a message just sent, put back in the box if it does not fit.
function reply(c, draft) {
  if (!canSend()) {
    return;
  }
  const m = { id: newId(), role: "assistant", alts: [{ content: "", reasoning: "" }], pick: 0 };
  c.messages.push(m);
  generate(c, m, draft);
}

// A new try at the last reply; the earlier ones stay to flip back to, unless empty.
function regenerate(c, m) {
  if (!canSend()) {
    return;
  }
  m.alts = m.alts.filter((x) => x.content || x.reasoning || (x.steps && x.steps.length));
  m.alts.push({ content: "", reasoning: "" });
  m.pick = m.alts.length - 1;
  generate(c, m);
}

// Takes back a message too long for the model, so it does not stay to fail every later one.
async function takeBack(c, draft, why) {
  c.messages.length -= 2;
  if (c.messages.length > 0) {
    await keep(c);
  } else {
    if (!c.named) {
      c.title = "New chat";
    }
    await forget(c);
  }
  if (c === talk.current) {
    $("chatinput").value = [draft.text, $("chatinput").value].filter(Boolean).join("\n");
    sessionStorage.setItem("draft:" + c.id, $("chatinput").value);
    talk.files = [...draft.files, ...talk.files];
    note(why);
    drawTop();
    drawThread();
    drawFiles();
  } else {
    sessionStorage.setItem("draft:" + c.id, draft.text);
    toast(why);
  }
  drawChats();
}

function tooLong(message) {
  const [need, room] = (message.match(/\d+/g) || []).map((n) => Number(n).toLocaleString());
  return `That is too long for the model: the chat would be ${need} tokens and its context holds ${room}. Shorten it, remove a file, or load the model again with a larger context (on the Run page).`;
}

async function generate(c, m, draft) {
  const r = pickOf(m);
  const live = { chat: c, m, abort: new AbortController() };
  talk.live = live;
  r.model = modelId || last.run.model;
  const start = performance.now();
  let pieces = 0;
  let firstAt = 0;
  let drawn = 0;
  let cost = 0;
  let timer = 0;
  let saved = start;
  keep(c);
  drawChats();
  if (c === talk.current) {
    drawThread();
    toEnd(true);
  }
  // Drawn at most about ten times a second, and less often as a long reply gets slow to draw.
  const draw = () => {
    timer = 0;
    drawn = performance.now();
    const node = c === talk.current && talk.editing !== m.id && $("thread").querySelector(`[data-id="${m.id}"]`);
    if (node && talk.live === live) {
      fillReply(node, m);
      toEnd();
    }
    cost = performance.now() - drawn;
    if (drawn - saved > 3000) {
      saved = drawn;
      save(c);
    }
  };
  const stats = { tokens: 0, total: 0, rate: 0, first: 0, end: "" };
  // One request, whose text goes into `r`. Returns the tools the model wants run.
  const round = async () => {
    const at = c.messages.indexOf(m);
    const body = requestBody(c, at, r);
    const calls = [];
    const before = stats.tokens;
    let thinkingAt = 0;
    live.read = null;
    live.draft = "";
    const res = await fetch("/v1/chat/completions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: live.abort.signal });
    if (res.status === 401) {
      showLogin();
      throw new Error("Sign in first.");
    }
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      const long = d.error && d.error.code === "context_length_exceeded";
      const err = new Error(long ? tooLong(d.error.message) : (d.error && d.error.message) || res.statusText);
      err.long = long;
      throw err;
    }
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    let ended = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buf += value;
      const events = buf.split("\n\n");
      buf = events.pop();
      for (const ev of events) {
        const read = /^: prompt (\d+)\/(\d+)$/.exec(ev);
        if (read) {
          live.read = { done: Number(read[1]), total: Number(read[2]) };
          continue;
        }
        const part = /^: (call|more) ("[^]*")$/.exec(ev);
        if (part) {
          live.draft = (part[1] === "call" ? "" : live.draft) + JSON.parse(part[2]);
          pieces++;
          firstAt ||= performance.now();
          if (r.reasoning && !r.content && !r.thought) {
            r.thought = performance.now() - thinkingAt;
          }
          continue;
        }
        const line = ev.split("\n").find((l) => l.startsWith("data: "));
        if (!line) {
          continue;
        }
        if (line === "data: [DONE]") {
          ended = true;
          continue;
        }
        const d = JSON.parse(line.slice(6));
        if (d.usage) {
          stats.tokens = before + d.usage.completion_tokens;
          stats.total = d.usage.total_tokens;
        }
        if (d.tfswarm) {
          stats.rate = d.tfswarm.decode_tokens_per_s;
        }
        const choice = d.choices && d.choices[0];
        if (!choice) {
          continue;
        }
        if (choice.finish_reason === "length") {
          stats.end = "Stopped at the token limit";
        }
        const delta = choice.delta || {};
        if (delta.reasoning_content || delta.content) {
          pieces++;
          firstAt ||= performance.now();
          thinkingAt ||= performance.now();
        }
        for (const t of delta.tool_calls || []) {
          const k = calls[t.index || 0] ||= { id: "", name: "", arguments: "" };
          k.id += t.id || "";
          k.name += (t.function && t.function.name) || "";
          k.arguments += (t.function && t.function.arguments) || "";
        }
        r.reasoning += delta.reasoning_content || "";
        if (delta.content) {
          if (r.reasoning && !r.content) {
            r.thought = performance.now() - thinkingAt;
          }
          r.content += delta.content;
          live.draft = "";
        }
      }
      timer ||= setTimeout(draw, Math.max(0, drawn + Math.max(90, cost * 4) - performance.now()));
    }
    if (!ended) {
      throw new Error("The connection closed before the reply was finished.");
    }
    if (r.reasoning && !r.content && !r.thought && thinkingAt) {
      r.thought = performance.now() - thinkingAt;
    }
    return calls.filter(Boolean);
  };
  try {
    await findPassages(c, c.messages.indexOf(m), live.abort.signal);
    for (;;) {
      const calls = await round();
      if (!calls.length || (r.steps && r.steps.length >= MAX_ROUNDS)) {
        break;
      }
      (r.steps ||= []).push({ content: r.content, reasoning: r.reasoning, calls });
      r.content = "";
      r.reasoning = "";
      r.thought = 0;
      live.draft = "";
      draw();
      const { files } = chatFiles(c, c.messages.indexOf(m));
      for (const k of calls) {
        k.result = await runTool(k, files, live.abort.signal);
        live.abort.signal.throwIfAborted();
        draw();
      }
    }
  } catch (e) {
    if (live.abort.signal.aborted) {
      stats.end = "Stopped";
      stats.tokens = pieces;
    } else if (e.long && draft && !r.steps) {
      talk.live = null;
      return takeBack(c, draft, e.message);
    } else {
      r.error = e.message;
    }
  }
  clearTimeout(timer);
  stats.first = firstAt ? firstAt - start : 0;
  r.stats = stats;
  talk.live = null;
  if (talk.chats.has(c.id)) {
    await keep(c);
  }
  drawChats();
  setText($("chatstatus"), r.error ? "The reply failed." : "The reply is finished.");
  if (c === talk.current) {
    redraw(m);
    toEnd();
  }
  drawComposer();
}

$("chatform").addEventListener("submit", (ev) => ev.preventDefault());
$("chatsend").addEventListener("click", () => {
  if (talk.live) {
    talk.live.abort.abort();
  } else {
    sendMessage();
  }
});
$("chatinput").addEventListener("keydown", (ev) => {
  if (ev.key !== "Enter" || ev.shiftKey) {
    return;
  }
  // An Enter that picks a word in an input method does not send; 229 is how Safari reports one.
  if (ev.isComposing || ev.keyCode === 229) {
    return;
  }
  ev.preventDefault();
  sendMessage();
});
$("chatinput").addEventListener("input", () => {
  sessionStorage.setItem("draft:" + talk.current.id, $("chatinput").value);
  drawComposer();
});

// Files that are not text, by what the model would need to read to use them.
const IMAGE = /\.(png|jpe?g|gif|webp|bmp|ico|tiff?|heic|avif|psd)$/i;
const DOCUMENT = /\.(pdf|docx|xlsx|pptx|od[tsp]|epub)$/i;
const MEDIA = [
  ["audio", /^audio\//, /\.(mp3|wav|flac|ogg|m4a|aac)$/i, "audio"],
  ["video", /^video\/(?!mp2t|vnd\.dlna)/, /\.(mp4|mov|mkv|avi|webm)$/i, "a video"],
  ["file", /msword|ms-excel|ms-powerpoint|rtf$/, /\.(doc|xls|ppt|rtf)$/i, "an old kind of document"],
  ["file", /zip|x-tar|gzip|x-7z|x-rar/, /\.(zip|tar|t?gz|7z|rar|xz|zst|gguf|safetensors|exe|dll|iso)$/i, "not text"],
];

// A text file's contents, or null if it is not one.
function decodeText(bytes) {
  const b = new Uint8Array(bytes);
  const utf16 = b[0] === 0xff && b[1] === 0xfe ? "utf-16le" : b[0] === 0xfe && b[1] === 0xff ? "utf-16be" : "";
  let text;
  try {
    text = new TextDecoder(utf16 || "utf-8", { fatal: true }).decode(b);
  } catch (e) {
    text = utf16 ? "\0" : new TextDecoder("windows-1252").decode(b);
  }
  return /[\0-\x08\x0e-\x1a\x1c-\x1f]/.test(text) ? null : text.replace(/\r\n?/g, "\n");
}

// An image as the model sees one: at most about a million pixels, as PNG or JPEG.
async function readImage(f) {
  if (!modelInputs.includes("image")) {
    return { why: `${f.name} is an image, and this model cannot see images.` };
  }
  let bitmap;
  try {
    bitmap = await createImageBitmap(f);
  } catch (e) {
    return { why: `${f.name} is not a kind of image this browser can open.` };
  }
  const scale = Math.min(1, Math.sqrt(2 ** 20 / (bitmap.width * bitmap.height)));
  const canvas = el("canvas", { width: Math.max(1, Math.round(bitmap.width * scale)), height: Math.max(1, Math.round(bitmap.height * scale)) });
  const g = canvas.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.imageSmoothingQuality = "high";
  g.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const png = canvas.toDataURL("image/png");
  return { image: png.length < 400000 ? png : canvas.toDataURL("image/jpeg", 0.92), width: canvas.width, height: canvas.height };
}

async function readDocument(f) {
  if (f.size > MAX_DOCUMENT) {
    return { why: `${f.name} is too large: the limit is ${MAX_DOCUMENT >> 20} MB.` };
  }
  try {
    const text = await fileWork({ kind: "extract", bytes: await f.arrayBuffer() }, 60);
    if (!text.trim()) {
      return { why: `${f.name} has no text in it. Its pages may be pictures.` };
    }
    return text.length > MAX_TEXT_FILE ? { why: `${f.name} has too much text in it.` } : { text };
  } catch (e) {
    return { why: `${f.name} could not be read: ${e.message}.` };
  }
}

async function readFile(f) {
  if (/^image\/(?!svg)/.test(f.type) || IMAGE.test(f.name)) {
    return readImage(f);
  }
  if (f.type === "application/pdf" || DOCUMENT.test(f.name)) {
    return readDocument(f);
  }
  const kind = MEDIA.find(([, type, name]) => type.test(f.type) || name.test(f.name));
  if (kind) {
    return { why: `${f.name} is ${kind[3]}, which cannot be read here.${kind[0] === "file" && kind[3] !== "not text" ? " Save it as a newer kind, or as plain text." : ""}` };
  }
  if (f.size > MAX_TEXT_FILE) {
    return { why: `${f.name} is too large: the limit is ${MAX_TEXT_FILE >> 20} MB.` };
  }
  let text;
  try {
    text = decodeText(await f.arrayBuffer());
  } catch (e) {
    return { why: `${f.name} could not be read.` };
  }
  if (text === null) {
    return { why: `${f.name} is not a kind of file that can be read here.` };
  }
  return text.trim() ? { text } : { why: `${f.name} is empty.` };
}

async function addFiles(files) {
  const c = talk.current;
  const refused = [];
  for (const f of files) {
    const slow = setTimeout(() => note(`Reading ${f.name}...`), 400);
    const got = await readFile(f);
    clearTimeout(slow);
    if (got.why) {
      refused.push(got.why);
    } else if (c === talk.current) {
      talk.files.push({ name: f.name, ...got });
    }
  }
  if (c === talk.current) {
    note(refused.join("\n"));
    drawFiles();
  }
}

// A problem with what is about to be sent, above the message box.
function note(text) {
  $("chatnote").replaceChildren(...(text ? [el("span", {}, text), iconButton("close", "Dismiss", () => note(""))] : []));
}

function fileChip(f, files, remove) {
  const tokens = guessTokens(f);
  const ctx = last && last.run.settings && last.run.settings.ctx;
  const long = isLong(f, talk.current);
  return el("span", { class: "filechip" + (ctx && tokens > ctx && !long ? " over" : "") },
    previewButton(files, f, "ghost open", f.image ? el("img", { src: f.image, alt: "" }) : icon("clip"), f.name,
      el("span", { class: "muted" }, long ? "long, so the model searches it" : `about ${plural(tokens, "token")}`)),
    iconButton("close", `Remove ${f.name}`, remove));
}

const MAX_PREVIEW = 200000;
let previewing = { files: [], at: 0 };

function previewButton(files, f, look, ...kids) {
  const label = `Preview ${f.name}`;
  return el("button", { type: "button", class: look, title: label, "aria-label": label, onclick: () => {
    previewing = { files, at: files.indexOf(f) };
    drawPreview();
    $("filedlg").showModal();
  } }, ...kids);
}

// Shows a file as the model is given it.
function drawPreview() {
  const { files, at } = previewing;
  const f = files[at];
  const isDocument = DOCUMENT.test(f.name);
  const about = [f.image ? `${f.width} x ${f.height} pixels` : plural(f.text.replace(/\n$/, "").split("\n").length, "line"), `about ${plural(guessTokens(f), "token")}`];
  if (isDocument) {
    about.push("only its text is kept");
  }
  if (!f.image && f.text.length > MAX_PREVIEW) {
    about.push(`showing the first ${MAX_PREVIEW.toLocaleString()} characters`);
  }
  if (files.length > 1) {
    about.push(`file ${at + 1} of ${files.length}`);
  }
  $("filetitle").textContent = f.name;
  $("fileabout").textContent = about.join(", ");
  const kind = /\.(\w+)$/.exec(f.name);
  const text = () => el("pre", { class: "mono" }, highlight(f.text.slice(0, MAX_PREVIEW), isDocument || !kind ? "" : kind[1].toLowerCase()));
  $("filebody").replaceChildren(f.image ? el("img", { src: f.image, alt: f.name, width: f.width, height: f.height }) : text());
  $("filebody").scrollTop = 0;
  $("filecopy").hidden = !!f.image;
  $("fileback").hidden = files.length < 2;
  $("filenext").hidden = files.length < 2;
  $("fileback").disabled = at === 0;
  $("filenext").disabled = at === files.length - 1;
}

function stepPreview(d) {
  if (previewing.files[previewing.at + d]) {
    previewing.at += d;
    drawPreview();
  }
}

$("fileback").addEventListener("click", () => stepPreview(-1));
$("filenext").addEventListener("click", () => stepPreview(1));
$("filecopy").addEventListener("click", () => copyOn($("filecopy"), previewing.files[previewing.at].text));
$("filedlg").addEventListener("keydown", (ev) => {
  if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
    ev.preventDefault();
    stepPreview(ev.key === "ArrowLeft" ? -1 : 1);
  }
});
$("filedlg").addEventListener("close", () => $("filebody").replaceChildren());

function drawFiles() {
  $("chatfiles").replaceChildren(...talk.files.map((f) => fileChip(f, talk.files, () => {
    talk.files = talk.files.filter((x) => x !== f);
    drawFiles();
  })));
  drawComposer();
}

$("chatattach").addEventListener("click", () => $("chatfile").click());
$("chatfile").addEventListener("change", async (ev) => {
  await addFiles([...ev.target.files]);
  ev.target.value = "";
  $("chatinput").focus();
});
// Anywhere on the page, so a drop that misses the chat does not open the file over it.
const dragging = (ev) => !$("chatview").hidden && talk.current && ev.dataTransfer && ev.dataTransfer.types.includes("Files");
addEventListener("dragover", (ev) => {
  if (dragging(ev)) {
    ev.preventDefault();
    $("chatmain").classList.add("dropping");
  }
});
addEventListener("dragleave", (ev) => {
  if (!ev.relatedTarget) {
    $("chatmain").classList.remove("dropping");
  }
});
addEventListener("drop", (ev) => {
  $("chatmain").classList.remove("dropping");
  if (dragging(ev)) {
    ev.preventDefault();
    addFiles([...ev.dataTransfer.files]);
  }
});
$("chatinput").addEventListener("paste", (ev) => {
  const files = [...ev.clipboardData.files];
  if (files.length && !ev.clipboardData.types.includes("text/plain")) {
    ev.preventDefault();
    addFiles(files);
  }
});

const chatFields = { "c-system": "system", "c-think": "think", "c-effort": "effort", "c-temp": "temperature", "c-topp": "top_p", "c-topk": "top_k", "c-max": "max_tokens", "c-seed": "seed", "c-stop": "stop", "c-files": "files", "c-code": "code" };

function fillChatSettings() {
  for (const [id, key] of Object.entries(chatFields)) {
    $(id).value = talk.current.settings[key] ?? DEFAULTS[key];
  }
  // Older chats say "on", which is now the default.
  if ($("c-code").selectedIndex < 0) {
    $("c-code").value = "";
  }
  setText($("c-temp-now"), Number(talk.current.settings.temperature).toFixed(2));
  setText($("c-topp-now"), Number(talk.current.settings.top_p).toFixed(2));
}

for (const [id, key] of Object.entries(chatFields)) {
  $(id).addEventListener("input", () => {
    if (!$(id).checkValidity() || ($(id).value === "" && typeof DEFAULTS[key] === "number")) {
      return;
    }
    talk.current.settings[key] = $(id).value;
    setText($("c-temp-now"), Number(talk.current.settings.temperature).toFixed(2));
    setText($("c-topp-now"), Number(talk.current.settings.top_p).toFixed(2));
  });
  $(id).addEventListener("change", () => {
    fillChatSettings();
    drawFiles();
    save(talk.current);
  });
}
$("c-reset").addEventListener("click", () => {
  Object.assign(talk.current.settings, DEFAULTS, { system: talk.current.settings.system });
  fillChatSettings();
  save(talk.current);
});

// Draws Markdown into `box`, keeping the blocks that have not changed so a streaming reply stays selectable.
// It is a model's text, so nothing in it becomes HTML.
// Thinking is shown as written: it often holds code outside backticks, where Markdown would eat the asterisks.
function thoughts(box, text) {
  box.classList.add("thoughts");
  if (box.textContent !== text) {
    box.replaceChildren(text);
  }
}

function prose(box, text) {
  const list = splitBlocks(text);
  const old = box.children;
  let same = 0;
  while (same < list.length && same < old.length && old[same].source === list[same]) {
    same++;
  }
  while (old.length > same) {
    box.lastChild.remove();
  }
  for (const source of list.slice(same)) {
    const node = drawBlock(source, 0);
    node.source = source;
    box.append(node);
  }
}

const FENCE = /^ {0,3}(`{3,}|~{3,})([^`]*)$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*)$/;
const RULE = /^ {0,3}([-*_])(\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}>/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+|$)/;
const TABLE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const MATH = /^\s*(\$\$|\\\[)/;

const opensBlock = (line) => FENCE.test(line) || HEADING.test(line) || RULE.test(line) || QUOTE.test(line) || ITEM.test(line) || MATH.test(line);

function closesFence(line, mark) {
  const t = line.trim();
  return t.length >= mark.length && t === mark[0].repeat(t.length);
}

function splitBlocks(text) {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const start = i;
    const line = lines[i++];
    let m;
    if (line.trim() === "") {
      continue;
    }
    if ((m = FENCE.exec(line))) {
      while (i < lines.length && !closesFence(lines[i++], m[1])) {
        // Everything up to the closing fence is code.
      }
    } else if ((m = MATH.exec(line))) {
      const close = m[1] === "$$" ? "$$" : "\\]";
      let rest = line.trim().slice(2);
      while (!rest.includes(close) && i < lines.length && lines[i].trim() !== "") {
        rest = lines[i++];
      }
    } else if (HEADING.test(line) || RULE.test(line)) {
      // One line.
    } else if (QUOTE.test(line)) {
      while (i < lines.length && QUOTE.test(lines[i])) {
        i++;
      }
    } else if ((m = ITEM.exec(line))) {
      i = endOfList(lines, i, m);
    } else if (line.includes("|") && i < lines.length && lines[i].includes("-") && TABLE.test(lines[i])) {
      while (i < lines.length && lines[i].includes("|")) {
        i++;
      }
    } else {
      while (i < lines.length && lines[i].trim() !== "" && !opensBlock(lines[i])) {
        i++;
      }
    }
    out.push(lines.slice(start, i).join("\n"));
  }
  return out;
}

function endOfList(lines, i, first) {
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  let code = "";
  while (i < lines.length) {
    const line = lines[i];
    const lead = line.length - line.trimStart().length;
    if (code) {
      code = closesFence(line, code) ? "" : code;
      i++;
      continue;
    }
    if (line.trim() === "") {
      let next = i + 1;
      while (next < lines.length && lines[next].trim() === "") {
        next++;
      }
      const m = next < lines.length && ITEM.exec(lines[next]);
      const deep = next < lines.length && lines[next].length - lines[next].trimStart().length >= base + 2;
      if (!deep && !(m && /\d/.test(m[2]) === ordered && !RULE.test(lines[next]))) {
        return i;
      }
      i = next;
      continue;
    }
    const m = ITEM.exec(line);
    if (lead < base + 2 && ((m && (/\d/.test(m[2]) !== ordered || RULE.test(line))) || (!m && opensBlock(line)))) {
      return i;
    }
    const f = FENCE.exec(line.trimStart());
    if (f) {
      code = f[1];
    }
    i++;
  }
  return i;
}

function drawBlock(source, depth) {
  const lines = source.split("\n");
  let m;
  if (depth > 10) {
    return el("p", {}, source);
  }
  if ((m = FENCE.exec(lines[0]))) {
    const shut = lines.length > 1 && closesFence(lines[lines.length - 1], m[1]);
    return codeBlock(lines.slice(1, shut ? -1 : undefined).join("\n"), m[2].trim().split(/\s/)[0]);
  }
  if (MATH.test(source)) {
    return el("pre", { class: "math" }, source.trim().replace(/^(\$\$|\\\[)\s*|\s*(\$\$|\\\])$/g, ""));
  }
  if ((m = HEADING.exec(source))) {
    return words(el("h" + Math.min(6, m[1].length + 1)), m[2].replace(/\s+#+\s*$/, ""));
  }
  if (RULE.test(source)) {
    return el("hr");
  }
  if (QUOTE.test(source)) {
    return el("blockquote", {}, ...splitBlocks(lines.map((l) => l.replace(/^ {0,3}> ?/, "")).join("\n")).map((b) => drawBlock(b, depth + 1)));
  }
  if (ITEM.test(lines[0])) {
    return drawItems(lines, depth);
  }
  if (lines.length > 1 && lines[0].includes("|") && TABLE.test(lines[1])) {
    return drawTable(lines);
  }
  return words(el("p"), lines.map((l) => l.trim()).join("\n"));
}

function drawItems(source, depth) {
  const lines = source.map((l) => l.replace(/^\t+/, (t) => "    ".repeat(t.length)));
  const first = ITEM.exec(lines[0]);
  const base = first[1].length;
  const ordered = /\d/.test(first[2]);
  const items = [];
  let inset = 0;
  let code = "";
  for (const line of lines) {
    const m = ITEM.exec(line);
    if (m && !code && m[1].length < base + 2) {
      inset = m[0].trimEnd().length + 1;
      items.push([line.slice(m[0].length)]);
    } else {
      const lead = line.length - line.trimStart().length;
      items[items.length - 1].push(line.slice(Math.min(lead, inset)));
    }
    const f = FENCE.exec(line.trimStart());
    if (code) {
      code = closesFence(line, code) ? "" : code;
    } else if (f) {
      code = f[1];
    }
  }
  const list = el(ordered ? "ol" : "ul", ordered ? { start: parseInt(first[2], 10) } : {});
  for (const item of items) {
    const box = /^\[([ xX])\]\s/.exec(item[0]);
    if (box) {
      item[0] = (box[1] === " " ? "☐ " : "☑ ") + item[0].slice(4);
    }
    const kids = splitBlocks(item.join("\n")).map((b) => drawBlock(b, depth + 1));
    if (kids.length && kids[0].tagName === "P") {
      kids.splice(0, 1, el("span", { class: "words" }, ...kids[0].childNodes));
    }
    list.append(el("li", {}, ...kids));
  }
  return list;
}

function drawTable(lines) {
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((x) => x.trim().replaceAll("\\|", "|"));
  const sides = cells(lines[1]).map((c) => c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : null);
  const row = (l, tag) => el("tr", {}, ...cells(l).map((x, i) => words(el(tag, { style: sides[i] ? "text-align:" + sides[i] : null }), x)));
  return el("div", { class: "scroll" }, el("table", {}, el("thead", {}, row(lines[0], "th")), el("tbody", {}, ...lines.slice(2).map((l) => row(l, "td")))));
}

const INLINE = new RegExp([
  "\\\\\\(([\\s\\S]{1,600}?)\\\\\\)", // 1: math
  "\\$\\$([^$]{1,600})\\$\\$", // 2: math
  "\\\\([\\\\`*_{}\\[\\]()#+\\-.!~>|$])", // 3: an escaped character
  "(`+)([^`]|[^`][\\s\\S]{0,2000}?[^`])\\4(?!`)", // 4, 5: code
  "!?\\[([^\\[\\]]{1,500})\\]\\((https?://[^\\s)]{1,1000})[^)\\n]{0,300}\\)", // 6, 7: a link
  "\\*\\*(\\S(?:[\\s\\S]{0,2000}?\\S)?)\\*\\*(?!\\*)", // 8: bold
  "(?<!\\w)__(\\S(?:[\\s\\S]{0,2000}?\\S)?)__(?!\\w)", // 9: bold
  "\\*(?![\\s*])([^*]{0,600}?[^\\s*])\\*(?!\\*)", // 10: italic
  "(?<!\\w)_(?![\\s_])([^_]{0,600}?[^\\s_])_(?!\\w)", // 11: italic
  "~~(\\S(?:[^~]{0,600}?\\S)?)~~", // 12: struck out
  "(https?://[^\\s<>()\\[\\]\"'`]{1,1000}[^\\s<>()\\[\\]\"'`.,;:!?*_])", // 13: an address
  "(<br\\s*/?>)", // 14
].join("|"), "g");

function words(box, text, depth = 0) {
  if (depth > 6) {
    box.append(text);
    return box;
  }
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    box.append(text.slice(at, m.index));
    at = m.index + m[0].length;
    const inner = (tag, t) => words(el(tag), t, depth + 1);
    const link = (href, label) => el("a", { href, target: "_blank", rel: "noopener noreferrer" }, label);
    if (m[1] || m[2]) {
      box.append(el("code", { class: "math" }, m[1] || m[2]));
    } else if (m[3]) {
      box.append(m[3]);
    } else if (m[4]) {
      box.append(el("code", {}, /^ .* $/s.test(m[5]) ? m[5].slice(1, -1) : m[5]));
    } else if (m[7]) {
      box.append(link(m[7], m[6]));
    } else if (m[8] || m[9]) {
      box.append(inner("strong", m[8] || m[9]));
    } else if (m[10] || m[11]) {
      box.append(inner("em", m[10] || m[11]));
    } else if (m[12]) {
      box.append(inner("s", m[12]));
    } else if (m[13]) {
      box.append(link(m[13], m[13]));
    } else {
      box.append(el("br"));
    }
  }
  box.append(text.slice(at));
  return box;
}

function codeBlock(code, lang) {
  const copy = el("button", { type: "button", class: "ghost small", onclick: () => copyOn(copy, code) }, "Copy");
  return el("div", { class: "code" }, el("div", { class: "codehead" }, el("span", {}, lang || "text"), copy), el("pre", { class: "mono", tabindex: "0" }, highlight(code, lang.toLowerCase())));
}

const HASH = new Set(["py", "python", "sh", "bash", "shell", "zsh", "yaml", "yml", "toml", "ruby", "rb", "r", "perl", "dockerfile", "makefile", "cmake", "powershell", "ps1", "elixir", "nix", "ini"]);
const DASH = new Set(["sql", "lua", "haskell", "hs", "ada", "elm"]);
const MARKUP = new Set(["html", "xml", "svg", "vue"]);
const PLAIN = new Set(["", "text", "txt", "plaintext", "markdown", "md", "output", "console", "log", "csv"]);
const KEYWORDS = new Set(("abstract alignas and as asm assert async await auto base begin bool boolean break byte case catch char class comptime const constexpr continue crate def default defer del delete do done double " +
  "elif else elseif end enum errdefer esac except export extends extern f32 f64 false fi final finally float fn for foreach from func function global go goto i32 i64 if impl implements import in inline instanceof int interface is " +
  "lambda let local long loop match mod module move mut namespace new nil None nonlocal not null nullptr of operator or orelse override package pass priv private protected pub public raise readonly record ref return " +
  "self Self short signed sizeof static str string struct super switch template then this throw throws trait True False true try type typedef typename typeof u8 u32 u64 undefined union unsafe unsigned until use using usize var virtual void volatile when where while with yield").split(" "));
const SQL = new Set("select from where insert into values update set delete create table drop alter join left right inner outer on group by order having limit as and or not null primary key foreign references index union all distinct case when then else end".split(" "));

// Colors comments, strings, numbers, keywords and calls, well enough for any common language.
function highlight(code, lang) {
  const box = el("code");
  if (PLAIN.has(lang) || code.length > 60000) {
    box.append(code);
    return box;
  }
  if (lang === "diff" || lang === "patch") {
    for (const line of code.split(/(?<=\n)/)) {
      box.append(line.startsWith("+") ? el("span", { class: "h-s" }, line) : line.startsWith("-") ? el("span", { class: "h-d" }, line) : line);
    }
    return box;
  }
  const comment = MARKUP.has(lang) ? "<!--[\\s\\S]*?(?:-->|$)" : HASH.has(lang) ? "(?<![\\w$&{])#[^\\n]*" : DASH.has(lang) ? "--[^\\n]*" : lang === "json" ? "(?!)" : "//[^\\n]*|/\\*[\\s\\S]*?(?:\\*/|$)";
  const string = "\"\"\"[\\s\\S]*?(?:\"\"\"|$)|'''[\\s\\S]*?(?:'''|$)|\"(?:[^\"\\\\\\n]|\\\\.)*\"|'(?:[^'\\\\\\n]|\\\\.)*'|`(?:[^`\\\\]|\\\\.)*`";
  const word = MARKUP.has(lang) ? "</?[\\w:-]+|/?>" : "[A-Za-z_$][\\w$]*";
  const token = new RegExp(`(${comment})|(${string})|(\\b\\d[\\w.]*)|(${word})`, "g");
  let at = 0;
  for (const m of code.matchAll(token)) {
    let kind = m[1] ? "c" : m[2] ? "s" : m[3] ? "n" : "";
    if (m[4]) {
      const set = lang === "sql" ? SQL.has(m[4].toLowerCase()) : KEYWORDS.has(m[4]);
      kind = MARKUP.has(lang) || set ? "k" : code[m.index + m[0].length] === "(" ? "f" : "";
    }
    if (kind) {
      box.append(code.slice(at, m.index), el("span", { class: "h-" + kind }, m[0]));
      at = m.index + m[0].length;
    }
  }
  box.append(code.slice(at));
  return box;
}
