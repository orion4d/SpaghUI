// Community chat is independent of the workflow, its session and MCP.
(() => {
  "use strict";
  const el = id => document.getElementById("irc-" + id);
  const panel = el("chat"), toggle = el("toggle"), log = el("log");
  const nick = el("nick"), password = el("password"), message = el("message");
  const encoder = new TextEncoder();
  const clock = new Intl.DateTimeFormat(undefined, {hour: "2-digit", minute: "2-digit"});
  let session = "", cursor = 0, unread = 0, timer, sending = false;
  try { nick.value = localStorage.getItem("spaghui.irc.nick") || ""; } catch {}

  function showError(text = "") {
    el("error").textContent = text;
    el("error").hidden = !text;
  }

  function badge(count) {
    unread = count;
    el("unread").hidden = !count;
    el("unread").textContent = count > 99 ? "99+" : String(count);
  }

  function updateInput() {
    const bytes = encoder.encode(message.value).length;
    el("length").textContent = bytes + " / 400 B";
    el("length").classList.toggle("irc-long", bytes > 400);
    el("compose").querySelector("button").disabled =
      sending || !message.value.trim() || bytes > 400 || panel.dataset.state !== "joined";
  }

  function showState(state) {
    const labels = {offline: "Offline", connecting: "Connecting…", joined: "Online",
      reconnecting: "Reconnecting…", error: "Offline"};
    panel.dataset.state = toggle.dataset.state = state;
    el("state").textContent = labels[state];
    el("login").hidden = Boolean(session);
    el("room").hidden = !session;
    message.disabled = state !== "joined";
    updateInput();
  }

  function append(item) {
    if (item.id <= cursor) return;
    cursor = item.id;
    const row = document.createElement("p");
    const author = document.createElement("b");
    author.textContent = item.nick || "Chat";
    author.classList.toggle("irc-own", item.own);
    const time = document.createElement("time");
    time.textContent = clock.format(item.time);
    row.append(author, time, document.createElement("br"), item.text);
    log.append(row);
    if (log.childElementCount > 200) log.firstElementChild.remove();
    if (!item.own && (panel.hidden || document.hidden)) badge(unread + 1);
  }

  function render(data) {
    if (data.state === "offline" || data.state === "error") {
      reset(data.error || "Chat session ended.");
      return;
    }
    const joined = data.state === "joined" && panel.dataset.state !== "joined";
    showState(data.state);
    el("identity").textContent = data.nick;
    el("count").textContent = data.members.length + " online";
    el("members").textContent = data.members.join(" · ");
    el("topic").textContent = data.topic;
    el("topic").hidden = !data.topic;
    const follow = log.scrollHeight - log.clientHeight - log.scrollTop < 36;
    data.messages.forEach(append);
    if (follow) log.scrollTop = log.scrollHeight;
    if (joined && !panel.hidden && panel.contains(document.activeElement)) message.focus();
  }

  async function post(action, key, fields = {}) {
    const response = await fetch("/api/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, session: key, after: cursor, ...fields}),
      signal: AbortSignal.timeout(10000), redirect: "error", keepalive: action === "disconnect"
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Chat unavailable.");
    return data;
  }

  async function poll(key) {
    try {
      const data = await post("poll", key);
      if (key !== session) return;
      if (panel.dataset.state === "unreachable") showError();
      render(data);
    } catch {
      if (key !== session) return;
      showState("reconnecting");
      panel.dataset.state = "unreachable";
      showError("Local server unavailable. Retrying…");
    }
    if (key === session) timer = setTimeout(() => poll(key), panel.hidden ? 2500 : 900);
  }

  function reset(error = "") {
    clearTimeout(timer);
    session = "";
    cursor = 0;
    sending = false;
    message.value = password.value = "";
    log.replaceChildren();
    el("members").textContent = el("identity").textContent = el("topic").textContent = "";
    el("members").hidden = el("topic").hidden = true;
    el("count").setAttribute("aria-expanded", "false");
    el("count").textContent = "0 online";
    badge(0);
    showState(error ? "error" : "offline");
    showError(error);
  }

  el("login").addEventListener("submit", async event => {
    event.preventDefault();
    if (session) return;
    const key = session = crypto.randomUUID().replaceAll("-", "");
    const name = nick.value.trim();
    showError();
    showState("connecting");
    el("identity").textContent = name;
    el("leave").focus();
    const result = post("connect", key, {nick: name, password: password.value});
    password.value = "";
    try {
      const data = await result;
      if (session !== key) {
        await post("disconnect", key);
        return;
      }
      try { localStorage.setItem("spaghui.irc.nick", name); } catch {}
      render(data);
      if (key === session) poll(key);
    } catch (error) {
      if (key === session) reset(error.message);
    }
  });

  el("compose").addEventListener("submit", async event => {
    event.preventDefault();
    if (el("compose").querySelector("button").disabled) return;
    const key = session, text = message.value;
    sending = true;
    showError();
    updateInput();
    try {
      await post("send", key, {text});
      if (key === session && message.value === text) message.value = "";
    } catch (error) {
      if (key === session) showError(error.message);
    } finally {
      if (key === session) {
        sending = false;
        updateInput();
        message.focus();
      }
    }
  });

  el("leave").addEventListener("click", async () => {
    const key = session;
    if (!key) return;
    try {
      await post("disconnect", key);
      if (session === key) reset();
    } catch {
      if (session === key) showError("Disconnect failed. Retry when the local server is available.");
    }
  });
  window.addEventListener("pagehide", () => {
    if (!session) return;
    const body = JSON.stringify({action: "disconnect", session});
    navigator.sendBeacon("/api/chat", new Blob([body], {type: "application/json"}));
    reset();
  });
  el("count").addEventListener("click", () => {
    const list = el("members");
    list.hidden = !list.hidden;
    el("count").setAttribute("aria-expanded", String(!list.hidden));
  });
  message.addEventListener("input", updateInput);

  function setOpen(open) {
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    if (open) {
      badge(0);
      log.scrollTop = log.scrollHeight;
      (!session ? nick : message.disabled ? el("leave") : message).focus();
    } else {
      password.value = "";
      toggle.focus();
    }
  }
  const toolbar = document.querySelector(".toolbar");
  new ResizeObserver(() => {
    panel.style.setProperty("--irc-top", toolbar.getBoundingClientRect().bottom + 8 + "px");
  }).observe(toolbar);
  toggle.addEventListener("click", () => setOpen(panel.hidden));
  el("hide").addEventListener("click", () => setOpen(false));
  panel.addEventListener("keydown", event => {
    event.stopPropagation();
    if (event.key === "Escape") setOpen(false);
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !panel.hidden) badge(0);
  });
  reset();
})();
