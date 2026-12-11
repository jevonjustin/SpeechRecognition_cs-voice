"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const LABEL = { loading: "Server loading", ready: "Ready", listening: "Listening", finalizing: "Finalizing",
                  stopped: "Stopped", error: "Error", busy: "In use" };
  const conv = $("conv");
  const turns = new Map();          // "session:turn" -> {row, bubble, lat, data}
  const seenSessions = new Set();
  let state = "loading";
  let quitting = false;
  let ws = null;
  let showAll = false;              // tombol "Show details": chip teknis, latency, dan semua panel detail (default tersembunyi)
  let cfg = null;                   // event config dari backend
  const browserMode = () => !!cfg && cfg.source === "browser";
  // --- sumber browser: getUserMedia -> AudioWorklet (16 kHz) -> frame int16 100 ms lewat WebSocket ---
  const cap = { stream: null, ctx: null, node: null, sink: null, streaming: false, info: null };
  let pingTimer = null;
  let pingId = 0;
  const pings = new Map();          // id -> performance.now() saat ping dikirim

  const fmt = (x) => (x === null || x === undefined) ? "–" : `${Number(x).toFixed(2)} s`;

  function setStatus(st, msg) {
    const prev = state;
    state = st;
    $("status").dataset.state = st;
    $("status-label").textContent = LABEL[st] || st;
    const m = $("status-msg");
    m.textContent = msg || "";
    m.classList.toggle("err", st === "error");
    $("btn-start").disabled = !(st === "ready" || st === "stopped" || st === "busy");
    $("btn-stop").disabled = st !== "listening";
    if (st !== "listening") {
      setLevel(null);
      // sesi berakhir (Stop, idle 3 menit, error): berhenti mengirim audio dan matikan mic
      if (prev === "listening" || st === "error") stopCapture();
    }
  }

  function setLevel(db) {
    const fill = $("meter-fill");
    if (db === null) { fill.style.width = "0"; $("meter-val").textContent = "– dB"; return; }
    const pct = Math.max(0, Math.min(100, (db + 60) / 60 * 100));   // -60..0 dBFS
    fill.style.width = `${pct}%`;
    fill.classList.toggle("hot", db > -6);
    $("meter-val").textContent = `${db.toFixed(0)} dB`;
  }

  function setConfig(c) {
    if (!c) return;
    $("chip-model").textContent = `model: ${c.model}`;
    $("chip-preset").textContent = `preset: ${c.preset}`;
    cfg = c;
    $("chip-source").textContent = c.source === "wav" ? `source: WAV replay (${c.input_wavs.length})`
      : (c.source === "browser" ? "source: browser" : "source: mic");
    $("btn-quit").hidden = !!c.hosting;           // mode hosting: pengguna tidak boleh mematikan server
    $("privacy").hidden = !c.hosting;
    $("foot-t").textContent = String(c.endpoint_silence_s);
    $("foot-log").textContent = c.save_audio ? "⚠ audio is saved (--save-audio)" : "audio is not saved";
    if (c.intent) {
      $("chip-thr").textContent = `threshold: ${c.intent.threshold}${c.intent.echo_number ? "" : " · no-echo"}`;
    }
  }

  function ensureTurn(session, turn) {
    const key = `${session}:${turn}`;
    if (turns.has(key)) return turns.get(key);
    $("empty")?.remove();
    if (!seenSessions.has(session)) {
      seenSessions.add(session);
      const sep = document.createElement("div");
      sep.className = "session-sep";
      sep.textContent = `Session ${session}`;
      conv.appendChild(sep);
    }
    const row = document.createElement("div");
    row.className = "turn";
    row.innerHTML = `
      <div><div class="who">Customer · turn ${turn + 1}</div>
        <div class="bubble partial">…</div>
        <div class="lat"><span data-k="fp">first partial: –</span><span data-k="fin">final: –</span>
          <span data-k="st"></span></div></div>
      <div><div class="who">Assistant</div>
        <div class="agent waiting" aria-live="polite">…</div>
        <details class="detail"><summary>Details</summary>
          <dl>
            <dt>intent</dt><dd data-d="intent">–</dd>
            <dt>confidence</dt><dd data-d="conf">–</dd>
            <dt>top-3</dt><dd data-d="top3">–</dd>
            <dt>fallback</dt><dd data-d="fallback">–</dd>
            <dt>template</dt><dd data-d="tpl">–</dd>
            <dt>number echo</dt><dd data-d="num">–</dd>
            <dt>inference</dt><dd data-d="inf">–</dd>
            <dt>total response</dt><dd data-d="total">–</dd>
            <dt>network RTT</dt><dd data-d="rtt">–</dd>
          </dl>
        </details></div>`;
    conv.appendChild(row);
    const t = { row, bubble: row.querySelector(".bubble"), lat: row.querySelector(".lat"), final: false,
                agent: row.querySelector(".agent"), details: row.querySelector("details") };
    t.details.open = showAll;
    turns.set(key, t);
    row.scrollIntoView({ block: "end", behavior: "smooth" });
    return t;
  }

  const latSpan = (t, k) => t.lat.querySelector(`[data-k="${k}"]`);

  function onPartial(e) {
    const t = ensureTurn(e.session, e.turn);
    if (t.final) return;
    t.bubble.textContent = e.text;
    if (e.first_partial_s !== undefined) latSpan(t, "fp").textContent = `first partial: ${fmt(e.first_partial_s)}`;
  }

  function onEndpoint(e) {
    const t = ensureTurn(e.session, e.turn);
    if (!t.final) latSpan(t, "st").textContent = "finalizing…";
  }

  function onFinal(e) {
    const t = ensureTurn(e.session, e.turn);
    t.final = true;
    t.bubble.classList.remove("partial");
    t.bubble.classList.toggle("timeout", e.status !== "ok");
    t.bubble.textContent = e.text || "(no text)";
    const L = e.latency || {};
    latSpan(t, "fp").textContent = `first partial: ${fmt(L.first_partial_s)}`;
    latSpan(t, "fin").textContent = `final: ${fmt(L.final_s)}`;
    const st = latSpan(t, "st");
    st.textContent = e.status === "ok" ? "" : `status: ${e.status}`;
    st.className = e.status === "ok" ? "" : "bad";
  }

  const dd = (t, k) => t.row.querySelector(`[data-d="${k}"]`);
  const pct = (x) => (x === null || x === undefined) ? "–" : Number(x).toFixed(3);

  function onThinking(e) {
    const t = ensureTurn(e.session, e.turn);
    if (t.replied) return;
    t.agent.className = "agent thinking";
    t.agent.textContent = "thinking…";
  }

  function onReply(e) {
    const t = ensureTurn(e.session, e.turn);
    const r = e.reply || {};
    t.replied = true;
    t.agent.className = r.fallback ? `agent fallback fb-${r.fallback}` : "agent";
    t.agent.textContent = r.reply || "";
    dd(t, "intent").textContent = r.intent || "– (not classified)";
    dd(t, "conf").textContent = pct(r.confidence);
    dd(t, "top3").textContent = (r.top3 || []).map((x) => `${x.intent} ${pct(x.confidence)}`).join(" · ") || "–";
    dd(t, "fallback").textContent = r.fallback ? `yes: ${r.fallback}`
      : (r.smalltalk ? "no (small-talk rule, not a RoBERTa prediction)" : "no");
    dd(t, "tpl").textContent = r.template_id || "–";
    dd(t, "num").textContent = r.number_echoed ? `yes (${r.number})` : (r.number ? `no (${r.number})` : "no");
    dd(t, "inf").textContent = (r.inference_ms === null || r.inference_ms === undefined)
      ? "– (not classified)" : `${Number(r.inference_ms).toFixed(1)} ms`;
    dd(t, "total").textContent = (r.total_response_s === null || r.total_response_s === undefined)
      ? "–" : `${fmt(r.total_response_s)} (final ${fmt(r.final_s)})`;
    dd(t, "rtt").textContent = (r.net_rtt_ms === null || r.net_rtt_ms === undefined)
      ? (browserMode() ? "–" : "– (not browser mode)") : `${Number(r.net_rtt_ms).toFixed(0)} ms (latest round trip)`;
  }

  function setShowAll(on) {
    showAll = on;
    const b = $("btn-details");
    b.textContent = on ? "Hide details" : "Show details";
    b.setAttribute("aria-pressed", String(on));
    document.body.classList.toggle("details-on", on);   // chip teknis, latency, catatan kaki, panel detail
    turns.forEach((t) => { t.details.open = on; });
  }

  function handle(e) {
    switch (e.type) {
      case "snapshot":
        setConfig(e.config);
        if (e.status) setStatus(e.status.state, e.status.message);
        Object.values(e.turns || {}).sort((a, b) => (a.session - b.session) || (a.turn - b.turn)).forEach((t) => {
          if (t.type === "final" || t.status) onFinal(t);
          else if (t.text) onPartial(t);
          else ensureTurn(t.session, t.turn);
          if (t.reply) onReply(t);
          else if (t.intent_pending) onThinking(t);
        });
        break;
      case "config": setConfig(e); break;
      case "status": setStatus(e.state, e.message); break;
      case "level": if (state === "listening" && !browserMode()) setLevel(e.rms_dbfs); break;
      case "turn": ensureTurn(e.session, e.turn); break;
      case "partial": onPartial(e); break;
      case "turn_endpoint": onEndpoint(e); break;
      case "final": onFinal(e); break;
      case "intent_start": onThinking(e); break;
      case "reply": onReply(e); break;
      case "quit": quitting = true; setStatus("stopped", "The app was shut down (Quit). You can close this window."); break;
      case "start_result":
        if (e.ok) { cap.streaming = true; startPing(); }
        else { stopCapture(); if (e.in_use) setStatus("busy", e.error); else $("status-msg").textContent = e.error || ""; }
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

  function send(obj) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }

  function startPing() {   // ringan: satu ping per 2 s hanya selama sesi browser aktif
    stopPing();
    pingTimer = setInterval(() => {
      if (!cap.streaming) return;
      pingId += 1;
      pings.set(pingId, performance.now());
      if (pings.size > 20) pings.delete(pings.keys().next().value);
      send({ type: "ping", id: pingId });
    }, 2000);
  }
  function stopPing() { if (pingTimer) clearInterval(pingTimer); pingTimer = null; pings.clear(); }

  async function openCapture() {
    // Tanpa AGC/noise suppression/echo cancellation: sinyal mentah seperti jalur mic laptop (sounddevice).
    const stream = await navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    let ctx = null;
    let src = null;
    let resampler = "browser";
    try {                         // Chrome/Edge: AudioContext 16 kHz, browser yang me-resample input mic
      ctx = new AudioContext({ sampleRate: 16000 });
      src = ctx.createMediaStreamSource(stream);
    } catch (err) {               // mis. Firefox: rate konteks harus sama dengan perangkat -> resample di worklet
      if (ctx) ctx.close();
      ctx = new AudioContext();
      src = ctx.createMediaStreamSource(stream);
      resampler = "worklet";
    }
    await ctx.audioWorklet.addModule("/static/capture-worklet.js?v=en1");
    const node = new AudioWorkletNode(ctx, "capture-processor");
    const sink = ctx.createGain();
    sink.gain.value = 0;          // node harus terhubung ke graf supaya diproses; keluaran dibisukan
    src.connect(node); node.connect(sink); sink.connect(ctx.destination);
    const track = stream.getAudioTracks()[0];
    const st = track && track.getSettings ? track.getSettings() : {};
    cap.info = { context_rate: ctx.sampleRate, resampler, format: "int16le", chunk_samples: 1600,
                 track: { sampleRate: st.sampleRate, channelCount: st.channelCount, echoCancellation: st.echoCancellation,
                          noiseSuppression: st.noiseSuppression, autoGainControl: st.autoGainControl },
                 user_agent: navigator.userAgent };
    node.port.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === "info") { cap.info.worklet = m; return; }
      if (m.type !== "chunk" || !cap.streaming) return;
      const f = m.data;
      const pcm = new Int16Array(f.length);
      let ss = 0;
      for (let i = 0; i < f.length; i++) {
        const v = Math.max(-1, Math.min(1, f[i]));
        ss += v * v;
        pcm[i] = Math.max(-32768, Math.min(32767, Math.round(v * 32768)));   // kebalikan persis /32768 backend
      }
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(pcm.buffer);
      setLevel(20 * Math.log10(Math.max(Math.sqrt(ss / f.length), 1e-6)));   // meter level dihitung di browser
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

  async function startBrowser() {
    $("btn-start").disabled = true;
    try {
      await openCapture();
    } catch (err) {
      stopCapture();
      $("status-msg").textContent = (err && err.name === "NotAllowedError")
        ? "Microphone access was blocked. Allow it in your browser settings and press Start again."
        : `Could not open the microphone (${(err && err.name) || err}).`;
      $("btn-start").disabled = false;
      return;
    }
    send({ type: "start", audio_info: cap.info });
  }

  function connect() {
    ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch (err) { console.error(err); } };
    ws.onclose = () => {
      stopCapture();
      if (quitting) { setStatus("stopped", "The app was shut down. You can close this window."); return; }
      setStatus("error", "Lost connection to the server. Trying again…");
      setTimeout(connect, 2000);
    };
  }

  async function post(path) {
    try {
      const r = await fetch(path, { method: "POST" });
      const j = await r.json();
      if (!j.ok && j.error) $("status-msg").textContent = j.error;
    } catch (err) { $("status-msg").textContent = String(err); }
  }

  $("btn-start").onclick = () => (browserMode() ? startBrowser() : post("/api/start"));
  $("btn-stop").onclick = () => (browserMode() ? send({ type: "stop" }) : post("/api/stop"));
  $("btn-details").onclick = () => setShowAll(!showAll);
  $("btn-quit").onclick = () => { quitting = true; post("/api/quit"); };
  if (new URLSearchParams(location.search).get("details") === "1") setShowAll(true);   // ?details=1 (demo/screenshot)
  setStatus("loading", "Connecting…");
  connect();
})();
