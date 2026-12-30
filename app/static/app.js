"use strict";
(() => {
  const $ = (id) => document.getElementById(id);

  // ---------------- Constants + State ----------------
  // Audio bar rest proportions matching Figma Listening indicator (7 bars: 10, 18, 24, 28, 24, 18, 10)
  const BAR_WEIGHTS = [0.36, 0.64, 0.86, 1.0, 0.86, 0.64, 0.36];
  const ALERT_ICONS = {
    error: "/static/assets/icon-error.svg",
    warning: "/static/assets/icon-warning.svg",
    success: "/static/assets/icon-success.svg",
  };
  // Mic failure in browser mode -> [alert title, alert text]; "failed" shows the browser's own message
  const MIC_ALERTS = {
    blocked: ["Microphone blocked.", "Allow it, then press Start."],
    missing: ["No microphone found.", "Connect a microphone, then press Start."],
    busy: ["Microphone in use.", "Close other apps that use it, then press Start."],
    insecure: ["Microphone needs a secure page.", "Open this page over https or on localhost."],
    failed: ["Microphone unavailable.", ""],
  };

  const logEl = $("log");
  const bars = Array.from($("ind-bars").querySelectorAll(".bar"));
  const orbImgs = Array.from(document.querySelectorAll(".orb-img"));
  const auraImgs = Array.from(document.querySelectorAll(".aura-img"));

  const turns = new Map();          // "session:turn" -> DOM refs + metadata
  const pendingIntents = new Set(); // "session:turn" currently awaiting intent reply
  const transcribingTurns = new Set(); // "session:turn" paused at endpoint, awaiting final text

  let backendState = "loading";
  let backendMsg = "";
  let cfg = null;
  let ws = null;
  let quitting = false;
  let showDetails = false;
  let muted = false;
  let starting = false;
  let micError = null;              // { code: key of MIC_ALERTS, detail } after getUserMedia fails
  let reconnecting = false;
  let hadSession = false;
  let sessionStartMs = null;
  let lastLevelNorm = 0;            // 0..1 normalized mic level for orb + bars
  let alertActionFn = null;
  let recoveryTimer = null;
  let reconnectTimer = null;
  let quietTimer = null;
  let heardVoice = false;
  let greetingShown = false;
  // Demo dialogue (server: app/dialogue/)
  // Stage hint per dialogue step while Kiko waits for an answer
  const STEP_HINTS = {
    ask_number: "Say your order number, or type it below",
    ask_number_retry: "Say your order number, or type it below",
    number_too_long: "Say your order number, or type it below",
    readback_wrong: "Type your order number below, or say it again",
    readback: "Say yes or no, tap a button, or type the number below",
    readback_retry: "Say yes or no, tap a button, or type the number below",
    verify: "Type the last four digits of your phone number",
    verify_retry: "Type the last four digits of your phone number",
    verify_use_keypad: "Type the last four digits of your phone number",
    ask_address: "Type the new delivery address",
    address_retry: "Type the new delivery address",
    address_use_keypad: "Type the new delivery address",
    confirm_action: "Say yes or no, or use the buttons",
    confirm_heard_address: "Say yes, or type the correct address below",
    offer_action: "Say yes or no, or use the buttons",
    agent_offer: "Say yes or no, or use the buttons",
    clarify: "Say which one, or use the buttons",
    clarify_conflict: "Say which one, or use the buttons",
    clarify_retry: "Say which one, or use the buttons",
    fallback_offer_agent: "Say yes or no, or use the buttons",
    ask_email: "Type your email address below",
    email_retry: "Type your email address below",
    address_heard_wrong: "Type the new delivery address",
    confirm_action_retry: "Say yes or no, or use the buttons",
    type_limit: "Say yes or no, or use the buttons",
    calm_offer_agent: "Say yes or no, or use the buttons",
    resume: "Answer Kiko's question above",
  };
  let curSession = null;            // session index from the latest status event
  let endReason = null;             // why the last session ended: user | goodbye | idle | muted | no_audio | ...
  let agentWait = null;             // { key, card } while the simulated "Connecting to an agent" is showing
  let askKey = null;                // turn whose reply asked the user something (stage hint until answered)
  let askHint = "";                 // that stage hint: what Kiko is waiting for (see STEP_HINTS)
  let lastFinalOrd = -1;            // order of the newest final turn: older replies must not change the stage
  const turnOrd = (session, turn) => Number(session) * 100000 + Number(turn);

  // Browser audio capture state: getUserMedia -> AudioWorklet (16 kHz) -> Int16 100 ms frames over /ws
  const cap = { stream: null, ctx: null, node: null, sink: null, streaming: false, info: null };
  let pingTimer = null;
  let pingId = 0;
  const pings = new Map();

  const browserMode = () => !!cfg && cfg.source === "browser";
  const fmtSec = (x) => (x === null || x === undefined) ? "–" : `${Number(x).toFixed(2)} s`;
  const fmtConf = (x) => (x === null || x === undefined) ? "–" : Number(x).toFixed(3);

  function formatIntentLabel(raw, reply) {
    const confPct = (reply && reply.confidence !== null && reply.confidence !== undefined)
      ? `${Math.round(Number(reply.confidence) * 100)}%`
      : null;
    if (reply && reply.smalltalk && raw) {
      const s = String(raw).replace(/_/g, " ");
      return s.charAt(0).toUpperCase() + s.slice(1);
    }
    if (reply && reply.fallback === "low_confidence") {
      return confPct ? `Low confidence · ${confPct}` : "Low confidence";
    }
    if (reply && reply.fallback) return `Fallback: ${reply.fallback.replace(/_/g, " ")}`;
    if (!raw) return null;
    const clean = String(raw).replace(/_/g, " ");
    const label = clean.charAt(0).toUpperCase() + clean.slice(1);
    return confPct ? `${label} · ${confPct}` : label;
  }

  function formatDuration(ms) {
    const totalSec = Math.max(1, Math.round(ms / 1000));
    if (totalSec < 60) return `${totalSec} s`;
    const mins = Math.round(totalSec / 60);
    return `${mins} min`;
  }

  // ---------------- Stage Visual State ----------------
  function setOrbAndAura(orbKind, auraKind) {
    orbImgs.forEach((el) => el.classList.toggle("is-active", el.dataset.orb === orbKind));
    auraImgs.forEach((el) => el.classList.toggle("is-active", el.dataset.aura === auraKind));
  }

  function showAlert(type, title, msg, actionLabel, onAction) {
    const box = $("alert");
    if (!type) {
      box.hidden = true;
      alertActionFn = null;
      return;
    }
    box.hidden = false;
    box.dataset.type = type;
    $("alert-icon").src = ALERT_ICONS[type] || ALERT_ICONS.error;
    $("alert-title").textContent = title || "";
    $("alert-msg").textContent = msg || "";
    const act = $("alert-action");
    if (actionLabel) {
      act.hidden = false;
      act.textContent = actionLabel;
      alertActionFn = onAction || null;
    } else {
      act.hidden = true;
      alertActionFn = null;
    }
  }

  function resetQuietWatch() {
    clearTimeout(quietTimer);
    quietTimer = null;
    heardVoice = false;
  }

  function armQuietWatch() {
    resetQuietWatch();
    quietTimer = setTimeout(() => {
      if (backendState === "listening" && !muted && !heardVoice && turns.size === 0) {
        showAlert("warning", "Mic seems quiet.", "Check your microphone input level or device.");
      }
    }, 5000);
  }

  function setLevel(db) {
    const dbEl = $("mic-db");
    if (db === null || db === undefined || muted) {
      lastLevelNorm = 0;
      $("orb-wrap").style.setProperty("--orb-scale", "1");
      document.querySelector(".stage-aura").style.setProperty("--aura-scale", "1");
      dbEl.hidden = backendState !== "listening";
      dbEl.textContent = muted ? "muted" : "– dB";
      dbEl.classList.remove("is-hot");
      if (!muted) {
        bars.forEach((b, i) => { b.style.height = `${Math.round(4 + BAR_WEIGHTS[i] * 18)}px`; });
      }
      return;
    }
    if (db > -42 && !heardVoice) {
      heardVoice = true;
      if ($("alert-title").textContent === "Mic seems quiet.") showAlert(null);
    }
    dbEl.hidden = false;
    dbEl.textContent = `${db.toFixed(0)} dB`;
    dbEl.classList.toggle("is-hot", db > -6);
    const norm = Math.max(0, Math.min(1, (db + 55) / 48)); // -55..-7 dBFS -> 0..1
    lastLevelNorm = lastLevelNorm * 0.45 + norm * 0.55;
    $("orb-wrap").style.setProperty("--orb-scale", (1 + lastLevelNorm * 0.08).toFixed(3));
    document.querySelector(".stage-aura").style.setProperty("--aura-scale", (1 + lastLevelNorm * 0.05).toFixed(3));
    const jitter = [0.92, 1.05, 0.96, 1.08, 0.97, 1.04, 0.9];
    bars.forEach((b, i) => {
      const base = 6 + BAR_WEIGHTS[i] * 6;
      const amp = BAR_WEIGHTS[i] * 18 * lastLevelNorm * jitter[i];
      b.style.height = `${Math.max(5, Math.min(28, Math.round(base + amp)))}px`;
    });
  }

  let lastUi = "";

  function setStatusTitle(el, text) {
    if (el.textContent === text) return;
    el.textContent = text;
    el.classList.remove("is-swap");
    void el.offsetWidth; // restart micro transition cleanly on state change
    el.classList.add("is-swap");
  }

  function renderStage() {
    const isThinking = pendingIntents.size > 0 || backendState === "finalizing";
    const isActive = backendState === "listening" || backendState === "finalizing";

    let ui = "idle";
    if (reconnecting) ui = "reconnecting";
    else if (backendState === "error") ui = "error";
    else if (backendState === "loading") ui = "loading";
    else if (starting) ui = "starting";
    else if (micError) ui = "mic_error";
    else if (isThinking) ui = "thinking";
    else if (backendState === "listening" && muted) ui = "muted";
    else if (backendState === "listening" && agentWait) ui = "agent";
    else if (backendState === "listening") ui = "listening";
    else if (backendState === "busy") ui = "busy";
    else if (backendState === "stopped" && (hadSession || turns.size > 0)) ui = "ended";
    else ui = "idle";

    const prevUi = lastUi;
    lastUi = ui;
    document.body.dataset.ui = ui;

    const titleEl = $("status-title");
    const subEl = $("status-sub");
    const indEl = $("indicator");
    const primaryBtn = $("btn-primary");
    const primaryLabel = $("btn-primary-label");
    const muteBtn = $("btn-mute");
    const swapTitle = (t) => (prevUi ? setStatusTitle(titleEl, t) : (titleEl.textContent = t));

    if (!micError || micError.code !== "blocked") $("mic-help").hidden = true;

    // Default button mode
    const showEnd = isActive || (reconnecting && hadSession);
    primaryBtn.dataset.mode = showEnd ? "end" : "start";
    primaryLabel.textContent = showEnd ? "End conversation" : (starting ? "Starting…" : "Start conversation");
    primaryBtn.disabled = starting || reconnecting || backendState === "loading" || backendState === "error" || backendState === "finalizing";

    // Mute works in every source mode: the server replaces muted audio with silence
    const canMute = backendState === "listening" && !reconnecting;
    muteBtn.disabled = !canMute;
    muteBtn.setAttribute("aria-pressed", String(muted && canMute));
    muteBtn.title = muted ? "Unmute microphone (M)" : "Mute microphone (M)";

    if (ui !== "listening") {
      setLevel(null);
    } else {
      const dbEl = $("mic-db");
      dbEl.hidden = false;
      if (!dbEl.textContent || dbEl.textContent === "muted") dbEl.textContent = "– dB";
    }

    switch (ui) {
      case "loading":
        setOrbAndAura("idle", "idle");
        swapTitle("Loading assistant…");
        subEl.textContent = backendMsg || "Loading speech and intent models";
        indEl.dataset.kind = "loading";
        showAlert(null);
        break;
      case "starting":
        setOrbAndAura("idle", "idle");
        swapTitle("Starting…");
        subEl.textContent = "Connecting microphone to Kiko";
        indEl.dataset.kind = "loading";
        showAlert(null);
        break;
      case "idle":
        setOrbAndAura("idle", "idle");
        swapTitle("Ready when you are");
        subEl.textContent = "Press Start, then just talk. No need to record first.";
        indEl.dataset.kind = "none";
        if (!recoveryTimer) showAlert(null);
        break;
      case "listening":
        setOrbAndAura("listening", "listening");
        swapTitle("Listening");
        subEl.textContent = transcribingTurns.size > 0 ? "Transcribing…"
          : (askKey ? askHint : "Go ahead, I'm all ears");
        indEl.dataset.kind = "listening";
        if (!recoveryTimer) showAlert(null);
        break;
      case "agent":
        // Simulated handoff: there is no agent behind this, so the text says so
        setOrbAndAura("agent", "agent");
        swapTitle("Connecting to an agent");
        subEl.textContent = "Demo only: no agent will join";
        indEl.dataset.kind = "loading";
        if (!recoveryTimer) showAlert(null);
        break;
      case "muted":
        setOrbAndAura("idle", "muted");
        swapTitle("You're muted");
        subEl.textContent = "Kiko can’t hear you. Unmute to keep talking.";
        indEl.dataset.kind = "muted";
        showAlert(null);
        break;
      case "thinking":
        setOrbAndAura("thinking", "thinking");
        swapTitle("Thinking");
        subEl.textContent = "Finding your answer…";
        indEl.dataset.kind = "thinking";
        showAlert(null);
        break;
      case "ended":
        setOrbAndAura("idle", "idle");
        swapTitle("Conversation ended");
        subEl.textContent = quitting
          ? "The app was shut down. You can close this window."
          : (endReason === "idle"
            ? `Ended after ${idleText()} without speech. Press Start to begin again.`
            : "Thanks for talking with Kiko. Press Start to begin again.");
        indEl.dataset.kind = "none";
        if (quitting) primaryBtn.disabled = true;
        showAlert(null);
        break;
      case "mic_error": {
        setOrbAndAura("idle", "idle");
        swapTitle("Microphone needed");
        subEl.textContent = "Kiko needs your mic to hear you";
        indEl.dataset.kind = "none";
        const [title, msg] = MIC_ALERTS[micError.code] || MIC_ALERTS.failed;
        const text = msg || micError.detail || "Please try again.";
        if (micError.code === "blocked") {
          showAlert("error", title, text, "How to allow", () => {
            $("mic-help").hidden = !$("mic-help").hidden;
          });
        } else {
          showAlert("error", title, text);
        }
        break;
      }
      case "reconnecting":
        setOrbAndAura("idle", "muted");
        swapTitle("Reconnecting…");
        subEl.textContent = "Your conversation is saved";
        indEl.dataset.kind = "loading";
        showAlert("warning", "Connection lost.", "Reconnecting…", "Retry", () => {
          clearTimeout(reconnectTimer);
          connect();
        });
        break;
      case "busy":
        setOrbAndAura("idle", "muted");
        swapTitle("Assistant in use");
        subEl.textContent = "Another session is active right now";
        indEl.dataset.kind = "none";
        primaryBtn.disabled = false;
        showAlert("warning", "In use.", backendMsg || "Please try again in a few minutes.");
        break;
      case "error":
        setOrbAndAura("idle", "muted");
        swapTitle("Server error");
        subEl.textContent = backendMsg || "The speech server encountered an error.";
        indEl.dataset.kind = "none";
        showAlert("error", "Error.", backendMsg || "Restart the backend to recover.");
        break;
    }
  }

  // ---------------- Conversation Log ----------------
  function ensureNonEmpty() {
    $("log-empty").hidden = true;
    logEl.classList.remove("is-empty");
  }

  function scrollLogBottom() {
    logEl.scrollTop = logEl.scrollHeight;
  }

  function appendGreetingIfNeeded() {
    if (greetingShown || turns.size > 0) return;
    greetingShown = true;
    ensureNonEmpty();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-bot";
    wrap.dataset.system = "greeting";
    const who = document.createElement("span");
    who.className = "msg-who";
    who.textContent = "Kiko";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = "Hi! I'm Kiko, your store assistant. How can I help you today?";
    wrap.append(who, bubble);
    logEl.appendChild(wrap);
    scrollLogBottom();
  }

  function appendLogNote(text) {
    ensureNonEmpty();
    const p = document.createElement("p");
    p.className = "log-note";
    p.textContent = text;
    logEl.appendChild(p);
    scrollLogBottom();
  }

  function ensureTurn(session, turn) {
    const key = `${session}:${turn}`;
    if (turns.has(key)) return turns.get(key);
    ensureNonEmpty();

    const userEl = document.createElement("div");
    userEl.className = "msg msg-user";

    const userWho = document.createElement("span");
    userWho.className = "msg-who";
    userWho.textContent = "You · speaking";

    const userBubble = document.createElement("div");
    userBubble.className = "bubble is-partial";
    userBubble.textContent = "…";

    const tagsEl = document.createElement("div");
    tagsEl.className = "tags";
    tagsEl.hidden = true;

    const detailsEl = document.createElement("div");
    detailsEl.className = "turn-details";
    detailsEl.hidden = !showDetails;
    detailsEl.innerHTML = `<dl>
      <dt>intent</dt><dd data-d="intent">–</dd>
      <dt>confidence</dt><dd data-d="conf">–</dd>
      <dt>top-3</dt><dd data-d="top3">–</dd>
      <dt>fallback</dt><dd data-d="fallback">–</dd>
      <dt>number</dt><dd data-d="num">–</dd>
      <dt>first partial</dt><dd data-d="fp">–</dd>
      <dt>final</dt><dd data-d="fin">–</dd>
      <dt>inference</dt><dd data-d="inf">–</dd>
      <dt>total</dt><dd data-d="total">–</dd>
      <dt>RTT</dt><dd data-d="rtt">–</dd>
    </dl>`;

    userEl.append(userWho, userBubble, tagsEl, detailsEl);
    logEl.appendChild(userEl);

    const t = {
      key,
      userEl,
      userWho,
      userBubble,
      tagsEl,
      detailsEl,
      detailsPinned: false,
      botEl: null,
      botBubble: null,
      final: false,
      replied: false,
    };
    turns.set(key, t);
    scrollLogBottom();
    return t;
  }

  function dd(t, k) {
    return t.detailsEl.querySelector(`[data-d="${k}"]`);
  }

  function ensureBotSlot(t) {
    if (t.botEl) return t.botEl;
    const botEl = document.createElement("div");
    botEl.className = "msg msg-bot";
    const who = document.createElement("span");
    who.className = "msg-who";
    who.textContent = "Kiko";
    botEl.appendChild(who);
    t.userEl.insertAdjacentElement("afterend", botEl);
    t.botEl = botEl;
    return botEl;
  }

  // ---------------- Demo dialogue cards (order status, simulated agent) ----------------
  function idleText() {
    const s = Number((cfg && cfg.idle_end_s) || 0);
    if (s >= 60) {
      const m = Math.round(s / 60);
      return `${m} minute${m === 1 ? "" : "s"}`;
    }
    return `${Math.round(s)} seconds`;
  }

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // Reply text: lines starting with "- " (replies.json step lists) become a numbered list, other lines paragraphs
  function fillReply(node, text) {
    node.replaceChildren();
    let list = null;
    for (const line of String(text || "").split("\n")) {
      if (line.startsWith("- ")) {
        if (!list) list = node.appendChild(el("ol", "reply-steps"));
        list.appendChild(el("li", "", line.slice(2)));
      } else if (line.trim()) {
        list = null;
        node.appendChild(el("p", "reply-line", line));
      }
    }
  }

  // Order card for a track_order reply. The server makes the order up from its number (no order database),
  // so the card always says "Demo data" and the tracking-link button sends nothing.
  function renderOrderCard(o) {
    const card = el("div", "order-card");
    const head = el("div", "oc-head");
    const who = el("div");
    who.append(el("div", "oc-title", `Order #${o.number}`),
      el("div", "oc-sub", `${o.item} · ${o.quantity} item${o.quantity === 1 ? "" : "s"} · Demo data`));
    const status = el("span", "oc-status", o.status.charAt(0).toUpperCase() + o.status.slice(1));
    status.dataset.status = o.status;
    head.append(who, status);
    const addr = renderOrderAddress(o);

    const bar = el("div", "oc-bar");
    const fill = el("span");
    fill.style.width = `${Math.round((o.step / Math.max(1, o.steps.length - 1)) * 100)}%`;
    bar.appendChild(fill);

    const steps = el("ol", "oc-steps");
    o.steps.forEach((s, i) => {
      const li = el("li", i <= o.step ? "is-done" : "");
      li.append(el("span", "oc-dot"), el("span", "oc-step", s.charAt(0).toUpperCase() + s.slice(1)));
      steps.appendChild(li);
    });

    if (o.status === "cancelled") {
      // order_actions.cancel_order card_status: no ETA and no tracking link for a cancelled demo order
      card.classList.add("is-cancelled");
      card.append(head, addr, bar, steps, el("div", "oc-eta", "Cancelled · Demo only, nothing was really cancelled"));
      return card;
    }
    const eta = el("div", "oc-eta", `${o.status === "delivered" ? "Delivered" : "Arrives"} ${o.date_text}`);
    const btn = el("button", "oc-btn", "Send tracking link");
    btn.type = "button";
    btn.onclick = () => {
      btn.textContent = "Demo only: no link was sent";
      btn.disabled = true;
    };
    card.append(head, addr, bar, steps, eta, btn);
    return card;
  }

  // "Ship to" row. change_shipping_address: before the yes the new address shows as proposed,
  // after it the new address is the delivery address and the old one is struck through.
  function renderOrderAddress(o) {
    const row = el("div", "oc-addr");
    row.append(el("span", "oc-addr-label", "Ship to"), el("span", "oc-addr-main", o.address));
    if (o.previous_address) {
      row.classList.add("is-changed");
      const old = el("span", "oc-addr-note");
      old.append("Changed from ", el("s", "", o.previous_address));
      row.append(old);
    } else if (o.new_address) {
      row.append(el("span", "oc-addr-note is-new", `New: ${o.new_address} (waiting for your yes)`));
    }
    return row;
  }

  function renderAgentCard() {
    const card = el("div", "agent-card");
    const text = el("div", "ag-text");
    text.append(el("div", "ag-title", "Connecting you to an agent"), el("div", "ag-sub", "Demo only: no agent will join"));
    const cancel = el("button", "ag-cancel", "Cancel");
    cancel.type = "button";
    cancel.onclick = () => endAgentWait("cancelled");
    card.append(el("span", "ag-avatar", "CS"), text, cancel);
    return card;
  }

  function closeAgentCard(card, how) {
    card.classList.add("is-ended");
    card.querySelector(".ag-title").textContent = how === "cancelled" ? "Agent request cancelled" : "Back with Kiko";
    card.querySelector(".ag-sub").textContent = "Demo only: no agent joined";
    card.querySelector(".ag-cancel").hidden = true;
  }

  function endAgentWait(how) {
    if (!agentWait) return;
    closeAgentCard(agentWait.card, how);
    agentWait = null;
    renderStage();
  }

  // ---------------- Transcript + Reply Events ----------------
  function onPartial(e) {
    const t = ensureTurn(e.session, e.turn);
    if (t.final) return;
    t.userWho.textContent = "You · speaking";
    t.userBubble.textContent = e.text || "…";
    if (e.first_partial_s !== undefined) dd(t, "fp").textContent = fmtSec(e.first_partial_s);
    scrollLogBottom();
  }

  function onEndpoint(e) {
    const t = ensureTurn(e.session, e.turn);
    if (!t.final) {
      t.userWho.textContent = "You · transcribing…";
      transcribingTurns.add(t.key);
      renderStage();
    }
  }

  function onFinal(e) {
    const t = ensureTurn(e.session, e.turn);
    t.final = true;
    transcribingTurns.delete(t.key);
    t.userWho.textContent = e.status && e.status !== "ok" ? `You · ${e.status}` : "You";
    t.userBubble.classList.remove("is-partial");
    t.userBubble.classList.toggle("is-timeout", Boolean(e.status && e.status !== "ok"));
    t.userBubble.textContent = e.text || "(no text)";
    const L = e.latency || {};
    if (L.first_partial_s !== undefined) dd(t, "fp").textContent = fmtSec(L.first_partial_s);
    if (L.final_s !== undefined) dd(t, "fin").textContent = fmtSec(L.final_s);
    // The user said something new: the order-number hint and the simulated agent wait are over
    lastFinalOrd = Math.max(lastFinalOrd, turnOrd(e.session, e.turn));
    if (e.text && askKey && askKey !== t.key) askKey = null;
    if (e.text && agentWait && agentWait.key !== t.key) endAgentWait("back");
    scrollLogBottom();
    renderStage();
  }

  function onThinking(e) {
    const t = ensureTurn(e.session, e.turn);
    if (t.replied) return;
    pendingIntents.add(t.key);
    const botEl = ensureBotSlot(t);
    if (!t.botBubble) {
      const img = document.createElement("img");
      img.className = "typing-bubble";
      img.src = "/static/assets/typing-bubble.svg";
      img.width = 68;
      img.height = 36;
      img.alt = "Kiko is thinking";
      botEl.appendChild(img);
      t.botBubble = img;
    }
    scrollLogBottom();
    renderStage();
  }

  function onReply(e) {
    const t = ensureTurn(e.session, e.turn);
    const r = e.reply || {};
    t.replied = true;
    pendingIntents.delete(t.key);

    // Render Intent + optional Entity tags under user's final bubble
    t.tagsEl.textContent = "";
    const intentLabel = formatIntentLabel(r.intent, r);
    if (intentLabel) {
      const intentBtn = document.createElement("button");
      intentBtn.type = "button";
      intentBtn.className = "tag tag-intent";
      intentBtn.textContent = intentLabel;
      intentBtn.title = "Click to toggle confidence and latency details";
      intentBtn.onclick = () => {
        t.detailsPinned = !t.detailsPinned;
        t.detailsEl.hidden = !(showDetails || t.detailsPinned);
      };
      t.tagsEl.appendChild(intentBtn);
    }
    if (r.number) {
      const numTag = document.createElement("span");
      numTag.className = "tag tag-entity";
      numTag.textContent = `Order #${r.number}`;
      t.tagsEl.appendChild(numTag);
    }
    t.tagsEl.hidden = t.tagsEl.childElementCount === 0;

    // Populate technical details drawer
    dd(t, "intent").textContent = r.intent || "– (not classified)";
    dd(t, "conf").textContent = fmtConf(r.confidence);
    dd(t, "top3").textContent = (r.top3 || []).map((x) => `${x.intent} ${fmtConf(x.confidence)}`).join(" · ") || "–";
    dd(t, "fallback").textContent = r.fallback ? `yes: ${r.fallback}` : (r.smalltalk ? "no (smalltalk)" : "no");
    dd(t, "num").textContent = r.number_echoed ? `echoed (${r.number})` : (r.number ? `detected (${r.number})` : "–");
    dd(t, "inf").textContent = (r.inference_ms === null || r.inference_ms === undefined)
      ? "–" : `${Number(r.inference_ms).toFixed(1)} ms`;
    dd(t, "total").textContent = (r.total_response_s === null || r.total_response_s === undefined)
      ? "–" : fmtSec(r.total_response_s);
    dd(t, "rtt").textContent = (r.net_rtt_ms === null || r.net_rtt_ms === undefined)
      ? (browserMode() ? "–" : "n/a") : `${Number(r.net_rtt_ms).toFixed(0)} ms`;

    // Render bot text bubble (replacing typing indicator if present)
    const botEl = ensureBotSlot(t);
    const bubble = document.createElement("div");
    bubble.className = r.fallback ? "bubble is-fallback" : "bubble";
    fillReply(bubble, r.reply);
    if (t.botBubble) t.botBubble.replaceWith(bubble);
    else botEl.appendChild(bubble);
    t.botBubble = bubble;

    // Demo dialogue extras (a snapshot after reconnecting replays replies, so replace instead of adding twice)
    (t.extras || []).forEach((x) => x.remove());
    const newest = turnOrd(e.session, e.turn) >= lastFinalOrd;
    const live = backendState === "listening" && Number(e.session) === Number(curSession);
    t.extras = addDialogueExtras(r, botEl, t.key, newest && live);

    scrollLogBottom();
    renderStage();
  }

  // ---------------- Dialogue Extras (order card, typing box, choice buttons) ----------------
  // Order card, simulated agent, typing box, and the stage hint for one reply. active = newest reply of the live
  // session: only then does the agent wait start and the typing box accept input.
  function addDialogueExtras(r, botEl, key, active) {
    const extras = [];
    if (r.order) extras.push(renderOrderCard(r.order));
    if (r.handoff) {
      const card = renderAgentCard();
      extras.push(card);
      if (active) agentWait = { key, card };
      else closeAgentCard(card, "back");
    }
    if (active) closeInputCards();  // only the newest reply's typing box stays open
    if (r.buttons) extras.push(renderChoice(r.buttons, active));  // Yes/No next to the typing box
    if (r.input) extras.push(renderInputCard(r.input, active));
    extras.forEach((x) => botEl.appendChild(x));
    if (active) {
      const step = r.dialogue && r.dialogue.step;
      askHint = STEP_HINTS[step] || "";
      askKey = askHint ? key : null;
    }
    return extras;
  }

  // Typing box for a dialogue step that waits for typed input (server: Dialogue.respond_typed). The phone digits
  // are a password field so nobody nearby reads them; the backend never logs what was typed.
  const INPUT_KINDS = {
    phone: { label: "Last 4 digits of your phone number", type: "password", mode: "numeric", max: 4 },
    address: { label: "New delivery address", type: "text", mode: "text", max: 200 },
    order_number: { label: "Order number", type: "text", mode: "numeric", max: 12 },
    email: { label: "Email address for the invoice", type: "email", mode: "email", max: 120 },
  };

  function closeInputCards() {
    logEl.querySelectorAll(".input-card:not(.is-done)").forEach((f) => {
      f.querySelectorAll("input, button").forEach((x) => { x.disabled = true; });
      f.classList.add("is-done");
    });
  }

  function renderInputCard({ kind, value, options }, active) {
    if (kind === "choice") return renderChoice(options || [], active);
    const k = INPUT_KINDS[kind] || INPUT_KINDS.order_number;
    const card = el("form", "input-card");
    const label = el("label", "ic-label", k.label);
    const input = el("input", "ic-field");
    input.type = k.type;
    input.inputMode = k.mode;
    input.maxLength = k.max;
    input.autocomplete = "off";
    if (value) input.value = value; // address Kiko heard: the user can fix a mishearing before sending
    label.appendChild(input);
    const btn = el("button", "oc-btn", "Send");
    btn.type = "submit";
    card.append(label, btn);
    if (!active) {
      input.disabled = true;
      btn.disabled = true;
      card.classList.add("is-done");
    }
    card.onsubmit = (ev) => {
      ev.preventDefault();
      const value = input.value.trim();
      if (!value) return;
      send({ type: "typed", value });
      input.value = "";
      closeInputCards();
    };
    // phones: no autofocus, the on-screen keyboard would cover the orb and the reply until the user taps the box
    if (active && !window.matchMedia("(pointer: coarse)").matches) setTimeout(() => input.focus(), 0);
    return card;
  }

  // Answer buttons (agent offer, "Do you want to ...?", Yes/No): the server sends label + value, the value goes back
  // as typed
  function renderChoice(options, active) {
    const card = el("div", "input-card choice-card");
    for (const { label, value } of options) {
      const btn = el("button", "oc-btn", label);
      btn.type = "button";
      btn.disabled = !active;
      btn.onclick = () => {
        send({ type: "typed", value });
        closeInputCards();
      };
      card.appendChild(btn);
    }
    if (!active) card.classList.add("is-done");
    return card;
  }

  // Reply to typed input: a "You · typed" bubble (what the server says is safe to show) and Kiko's answer
  let typedCount = 0;
  function onTypedReply(e) {
    const r = e.reply || {};
    ensureNonEmpty();
    const userEl = el("div", "msg msg-user");
    userEl.append(el("span", "msg-who", "You · typed"), el("div", "bubble", r.text_final || ""));
    const botEl = el("div", "msg msg-bot");
    const botBubble = el("div", "bubble");
    fillReply(botBubble, r.reply);
    botEl.append(el("span", "msg-who", "Kiko"), botBubble);
    logEl.append(userEl, botEl);
    const live = backendState === "listening" && Number(e.session) === Number(curSession);
    typedCount += 1;
    addDialogueExtras(r, botEl, `typed:${typedCount}`, live);
    scrollLogBottom();
    renderStage();
  }

  function clearLog() {
    turns.clear();
    pendingIntents.clear();
    transcribingTurns.clear();
    greetingShown = false;
    agentWait = null;
    askKey = null;
    if (backendState === "stopped" && !quitting) hadSession = false;
    Array.from(logEl.children).forEach((child) => {
      if (child.id !== "log-empty") child.remove();
    });
    $("log-empty").hidden = false;
    logEl.classList.add("is-empty");
    renderStage();
  }

  function setShowDetails(on) {
    showDetails = on;
    $("btn-details").setAttribute("aria-pressed", String(on));
    $("tech-bar").hidden = !on;
    turns.forEach((t) => {
      t.detailsEl.hidden = !(showDetails || t.detailsPinned);
    });
  }

  // ---------------- Backend State & Events ----------------
  function setConfig(c) {
    if (!c) return;
    cfg = c;
    $("chip-model").textContent = `model: ${c.model}`;
    $("chip-preset").textContent = `preset: ${c.preset}`;
    $("chip-source").textContent = c.source === "wav"
      ? `source: WAV (${(c.input_wavs || []).length})`
      : (c.source === "browser" ? "source: browser mic" : "source: laptop mic");
    if (c.intent) {
      $("chip-thr").textContent = `threshold: ${c.intent.threshold}${c.intent.echo_number ? "" : " · no-echo"}`;
    }
    $("privacy").hidden = !c.hosting;
    renderStage();
  }

  function setBackendStatus(st, msg, info) {
    const prev = backendState;
    backendState = st;
    backendMsg = msg || "";
    if (info && info.session !== undefined && info.session !== null) curSession = info.session;
    if (st === "listening") {
      starting = false;
      hadSession = true;
      micError = null;
      if (prev !== "listening") {
        endReason = null;
        sessionStartMs = Date.now();
        appendGreetingIfNeeded();
        armQuietWatch();
      }
    } else {
      if (st !== "ready") starting = false;
      // a later status (e.g. the lock being released) repeats "stopped" without the reason: keep the first one
      if (st === "stopped" && prev !== "stopped") endReason = (info && info.reason) || null;
      resetQuietWatch();
      if (prev === "listening" || st === "error") {
        stopCapture();
        muted = false;
      }
      endAgentWait("back");
      askKey = null;
      if (st === "stopped" && (prev === "listening" || prev === "finalizing") && sessionStartMs) {
        const why = endReason === "idle" ? " · no speech" : "";
        appendLogNote(`Conversation ended · ${formatDuration(Date.now() - sessionStartMs)}${why}`);
        sessionStartMs = null;
      }
      if (st !== "finalizing") {
        pendingIntents.clear();
        transcribingTurns.clear();
      }
    }
    renderStage();
  }

  function handle(e) {
    switch (e.type) {
      case "snapshot":
        setConfig(e.config);
        if (e.status) setBackendStatus(e.status.state, e.status.message, e.status);
        // Laptop-mic mode: a reloaded or reconnected tab picks up a mute that is still on (browser mode: always null)
        if (e.mute && e.mute.muted && e.status && e.status.state === "listening" && e.mute.session === e.status.session) {
          muted = true;
          applyMute();
        }
        Object.values(e.turns || {})
          .sort((a, b) => (a.session - b.session) || (a.turn - b.turn))
          .forEach((t) => {
            if (t.type === "final" || t.status) onFinal(t);
            else if (t.text) onPartial(t);
            else ensureTurn(t.session, t.turn);
            if (t.reply) onReply(t);
            else if (t.intent_pending) onThinking(t);
          });
        break;
      case "config": setConfig(e); break;
      case "status": setBackendStatus(e.state, e.message, e); break;
      case "level": if (backendState === "listening" && !browserMode()) setLevel(e.rms_dbfs); break;
      case "turn": ensureTurn(e.session, e.turn); break;
      case "partial": onPartial(e); break;
      case "turn_endpoint": onEndpoint(e); break;
      case "final": onFinal(e); break;
      case "intent_start": onThinking(e); break;
      case "reply": onReply(e); break;
      case "typed_reply": onTypedReply(e); break;
      case "mute":
        // Server confirms a mute change (in laptop-mic mode also one made in another tab)
        if (backendState === "listening") {
          muted = !!e.muted;
          applyMute();
        }
        break;
      case "mute_result":
        if (!e.ok) {
          muted = !!e.muted && backendState === "listening";
          applyMute();
          showAlert("warning", "Couldn't change mute.", e.error || "Please try again.");
        }
        break;
      case "quit":
        quitting = true;
        hadSession = true;
        setBackendStatus("stopped", "The app was shut down.");
        break;
      case "start_result":
        if (e.ok) {
          cap.streaming = true;
          startPing();
        } else {
          starting = false;
          stopCapture();
          muted = false;
          if (e.in_use) setBackendStatus("busy", e.error);
          else {
            renderStage();
            showAlert("error", "Could not start.", e.error || "Please try again.");
          }
        }
        break;
      case "pong": {
        const t0 = pings.get(e.id);
        if (t0 !== undefined) {
          pings.delete(e.id);
          const rtt = performance.now() - t0;
          $("chip-rtt").hidden = false;
          $("chip-rtt").textContent = `RTT ${rtt.toFixed(0)} ms`;
          send({ type: "rtt", rtt_ms: rtt });
        }
        break;
      }
      default: break;
    }
  }

  // ---------------- WebSocket + Browser Mic AudioWorklet ----------------
  function send(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
  }

  function startPing() {
    stopPing();
    pingTimer = setInterval(() => {
      if (!cap.streaming) return;
      pingId += 1;
      pings.set(pingId, performance.now());
      if (pings.size > 20) pings.delete(pings.keys().next().value);
      send({ type: "ping", id: pingId });
    }, 2000);
  }

  function stopPing() {
    if (pingTimer) clearInterval(pingTimer);
    pingTimer = null;
    pings.clear();
  }

  async function openCapture() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone requires HTTPS or localhost");
    }
    // Raw mono capture matching laptop sounddevice pipeline (no browser DSP)
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    let ctx = null;
    let src = null;
    let resampler = "browser";
    try {
      ctx = new AudioContext({ sampleRate: 16000 });
      src = ctx.createMediaStreamSource(stream);
    } catch (_err) {
      if (ctx) ctx.close().catch(() => {});
      ctx = new AudioContext();
      src = ctx.createMediaStreamSource(stream);
      resampler = "worklet";
    }
    await ctx.audioWorklet.addModule("/static/capture-worklet.js?v=kiko1");
    const node = new AudioWorkletNode(ctx, "capture-processor");
    const sink = ctx.createGain();
    sink.gain.value = 0; // keep worklet pulling audio without echoing to speakers
    src.connect(node);
    node.connect(sink);
    sink.connect(ctx.destination);

    const track = stream.getAudioTracks()[0];
    const st = track && track.getSettings ? track.getSettings() : {};
    cap.info = {
      context_rate: ctx.sampleRate,
      resampler,
      format: "int16le",
      chunk_samples: 1600,
      track: {
        sampleRate: st.sampleRate,
        channelCount: st.channelCount,
        echoCancellation: st.echoCancellation,
        noiseSuppression: st.noiseSuppression,
        autoGainControl: st.autoGainControl,
      },
      user_agent: navigator.userAgent,
    };

    node.port.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === "info") { cap.info.worklet = m; return; }
      if (m.type !== "chunk" || !cap.streaming) return;
      const f = m.data;
      const pcm = new Int16Array(f.length);
      if (muted) {
        // Send silent frames while muted so the backend session stays alive without capturing audio
        if (ws && ws.readyState === WebSocket.OPEN) ws.send(pcm.buffer);
        setLevel(null);
        return;
      }
      let ss = 0;
      for (let i = 0; i < f.length; i++) {
        const v = Math.max(-1, Math.min(1, f[i]));
        ss += v * v;
        pcm[i] = Math.max(-32768, Math.min(32767, Math.round(v * 32768)));
      }
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(pcm.buffer);
      setLevel(20 * Math.log10(Math.max(Math.sqrt(ss / f.length), 1e-6)));
    };
    Object.assign(cap, { stream, ctx, node, sink });
  }

  function stopCapture() {
    cap.streaming = false;
    stopPing();
    if (cap.stream) cap.stream.getTracks().forEach((t) => t.stop());
    if (cap.ctx) cap.ctx.close().catch(() => {});
    Object.assign(cap, { stream: null, ctx: null, node: null, sink: null });
  }

  function micErrorCode(err) {
    const name = (err && err.name) || "";
    // getUserMedia and AudioWorklet exist only on https or localhost (plain http from another device fails here)
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return "insecure";
    if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") return "blocked";
    if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") return "missing";
    if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") return "busy";
    return "failed";
  }

  async function startBrowser() {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      reconnecting = true;
      renderStage();
      return;
    }
    starting = true;
    micError = null;
    muted = false;
    renderStage();
    try {
      await openCapture();
    } catch (err) {
      starting = false;
      stopCapture();
      micError = { code: micErrorCode(err), detail: (err && (err.message || err.name)) || String(err) };
      renderStage();
      return;
    }
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      starting = false;
      stopCapture();
      reconnecting = true;
      renderStage();
      return;
    }
    send({ type: "start", audio_info: cap.info });
  }

  async function postApi(path) {
    try {
      const r = await fetch(path, { method: "POST" });
      const j = await r.json();
      if (!j.ok && j.error) showAlert("warning", "Notice.", j.error);
    } catch (err) {
      showAlert("error", "Request failed.", String(err));
    }
  }

  function connect() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      if (reconnecting) {
        reconnecting = false;
        showAlert("success", "Reconnected.", "You're back online.");
        clearTimeout(recoveryTimer);
        recoveryTimer = setTimeout(() => {
          recoveryTimer = null;
          renderStage();
        }, 2500);
        renderStage();
      }
    };

    ws.onmessage = (m) => {
      try { handle(JSON.parse(m.data)); } catch (err) { console.error(err); }
    };

    ws.onclose = () => {
      starting = false;
      stopCapture();
      resetQuietWatch();
      muted = false;
      if (quitting) {
        setBackendStatus("stopped", "The app was shut down.");
        return;
      }
      reconnecting = true;
      renderStage();
      clearTimeout(reconnectTimer);
      reconnectTimer = setTimeout(connect, 2000);
    };
  }

  // ---------------- User Interactions ----------------
  function toggleConversation() {
    if ($("btn-primary").disabled) return;
    const mode = $("btn-primary").dataset.mode;
    if (mode === "end") {
      if (browserMode()) send({ type: "stop" });
      else postApi("/api/stop");
    } else {
      if (browserMode()) startBrowser();
      else {
        starting = true;
        renderStage();
        postApi("/api/start").finally(() => {
          if (backendState !== "listening") { starting = false; renderStage(); }
        });
      }
    }
  }

  // Apply the current `muted` value to the page: browser mode stops real audio leaving the tab at once
  function applyMute() {
    if (cap.stream) cap.stream.getAudioTracks().forEach((t) => { t.enabled = !muted; });
    setLevel(null);
    renderStage();
  }

  function toggleMute() {
    if (backendState !== "listening" || reconnecting) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) return; // the server must hear about it
    muted = !muted; // optimistic; the server's "mute" event confirms it, "mute_result" reverts it on failure
    applyMute();
    send({ type: "mute", on: muted });
  }

  $("btn-primary").onclick = toggleConversation;
  $("btn-mute").onclick = toggleMute;

  $("alert-action").onclick = () => {
    if (typeof alertActionFn === "function") alertActionFn();
  };

  $("btn-clear").onclick = clearLog;
  $("btn-details").onclick = () => setShowDetails(!showDetails);

  // Example chips act as spoken prompt cues and prefill the demo type bar
  $("chips").addEventListener("click", (ev) => {
    const chip = ev.target.closest(".chip");
    if (!chip) return;
    $("chips").querySelectorAll(".chip.is-picked").forEach((c) => c.classList.remove("is-picked"));
    chip.classList.add("is-picked");
    const phrase = chip.textContent.trim();
    $("type-input").value = phrase;
    if (backendState === "ready" || backendState === "stopped") {
      $("status-sub").textContent = `Press Start, then try saying: “${phrase}”`;
    } else if (backendState === "listening" && !muted) {
      $("status-sub").textContent = `Try saying: “${phrase}”`;
    }
  });

  // shortcut: backend /ws only accepts audio frames (no text-turn endpoint); keep Figma type bar intact
  $("type-bar").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = $("type-input").value.trim();
    showAlert(
      "warning",
      "Voice input only.",
      val ? `Press Start conversation and say “${val}” aloud.` : "Press Start conversation and speak into your microphone."
    );
  });

  // Keyboard shortcuts: Space to start/end, M to mute/unmute
  document.addEventListener("keydown", (ev) => {
    if (ev.repeat || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (ev.code === "Space" && tag !== "BUTTON" && ev.target !== resizerEl) {
      ev.preventDefault();
      toggleConversation();
    } else if (ev.key === "m" || ev.key === "M") {
      toggleMute();
    }
  });

  // ---------------- Sidebar Resize ----------------
  // Sidebar drag-to-resize (desktop): drag left/right edge, double-click to reset to 455px
  const SIDEBAR_DEFAULT = 455;
  const SIDEBAR_MIN = 320;
  const SIDEBAR_KEY = "kiko_sidebar_w";
  const shellEl = document.querySelector(".shell");
  const resizerEl = $("sidebar-resizer");

  function clampSidebarW(w) {
    const maxW = Math.max(SIDEBAR_MIN, Math.min(760, window.innerWidth - 360));
    return Math.round(Math.max(SIDEBAR_MIN, Math.min(maxW, w)));
  }

  function applySidebarW(w, save = true) {
    const clamped = clampSidebarW(w);
    shellEl.style.setProperty("--sidebar-w", `${clamped}px`);
    resizerEl.setAttribute("aria-valuenow", String(clamped));
    if (save) {
      try { localStorage.setItem(SIDEBAR_KEY, String(clamped)); } catch (_e) { /* storage disabled */ }
    }
  }

  try {
    const savedW = Number(localStorage.getItem(SIDEBAR_KEY));
    if (savedW >= SIDEBAR_MIN) applySidebarW(savedW, false);
  } catch (_e) { /* ignore */ }

  let dragging = false;
  resizerEl.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || window.innerWidth <= 980) return;
    dragging = true;
    document.body.classList.add("is-resizing");
    resizerEl.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  });
  resizerEl.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    applySidebarW(window.innerWidth - ev.clientX, false);
  });
  const endDrag = (ev) => {
    if (!dragging) return;
    dragging = false;
    document.body.classList.remove("is-resizing");
    if (resizerEl.hasPointerCapture(ev.pointerId)) resizerEl.releasePointerCapture(ev.pointerId);
    const cur = parseInt(shellEl.style.getPropertyValue("--sidebar-w"), 10);
    if (ev.type === "pointerup" && ev.clientX > 0) applySidebarW(window.innerWidth - ev.clientX, true);
    else if (cur) applySidebarW(cur, true);
  };
  resizerEl.addEventListener("pointerup", endDrag);
  resizerEl.addEventListener("pointercancel", endDrag);
  resizerEl.addEventListener("dblclick", () => applySidebarW(SIDEBAR_DEFAULT, true));
  resizerEl.addEventListener("keydown", (ev) => {
    const cur = parseInt(getComputedStyle(shellEl).getPropertyValue("--sidebar-w"), 10) || SIDEBAR_DEFAULT;
    if (ev.key === "ArrowLeft") { ev.preventDefault(); applySidebarW(cur + 24, true); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); applySidebarW(cur - 24, true); }
    else if (ev.key === "Home" || ev.key === "Enter") { ev.preventDefault(); applySidebarW(SIDEBAR_DEFAULT, true); }
  });
  window.addEventListener("resize", () => {
    if (window.innerWidth <= 980) return;
    const cur = parseInt(shellEl.style.getPropertyValue("--sidebar-w"), 10);
    if (cur) applySidebarW(cur, false);
  });

  if (new URLSearchParams(location.search).get("details") === "1") setShowDetails(true);
  renderStage();
  connect();
})();
