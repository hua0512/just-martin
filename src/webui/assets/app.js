const state = {
  activeTab: "overview",
  allowMutations: false,
  sse: null,
  samples: [],
  sampleIdx: 0,
  selectedScopeStem: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 3000);
}

function fmtUsd(microUsd) {
  return `$${((microUsd || 0) / 1_000_000).toFixed(4)}`;
}

function fmtPct(v) {
  return v == null ? "n/a" : `${(v * 100).toFixed(1)}%`;
}

function fmtTs(ms) {
  if (!ms) return "-";
  return new Date(ms).toLocaleString();
}

function fmtDay(dayUtc) {
  const d = new Date(dayUtc * 86_400_000);
  return `${String(d.getUTCMonth() + 1).padStart(2, "0")}-${String(d.getUTCDate()).padStart(2, "0")}`;
}

function clearEl(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
}

function cell(text, mono = false) {
  const td = document.createElement("td");
  td.textContent = text == null ? "" : String(text);
  if (mono) td.style.fontFamily = "var(--mono)";
  return td;
}

async function apiGet(path) {
  const res = await fetch(path, { credentials: "same-origin" });
  if (res.status === 401) {
    showLogin();
    throw new Error("unauthorized");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(path, body, csrf = true) {
  const headers = { "Content-Type": "application/json" };
  if (csrf) headers["X-Martin-CSRF"] = "1";
  const res = await fetch(path, {
    method: "POST",
    credentials: "same-origin",
    headers,
    body: JSON.stringify(body || {}),
  });
  if (res.status === 401) {
    showLogin();
    throw new Error("unauthorized");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function showLogin() {
  disconnectSse();
  $("app-views").classList.add("hidden");
  $("logout-btn").classList.add("hidden");
  $("login-view").classList.remove("hidden");
  $("token-input").focus();
}

function showApp() {
  $("login-view").classList.add("hidden");
  $("app-views").classList.remove("hidden");
  $("logout-btn").classList.remove("hidden");
}

function disconnectSse() {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
  $("sse-dot").classList.remove("live");
  $("sse-status").textContent = "Disconnected";
}

function connectSse() {
  disconnectSse();
  const es = new EventSource("/api/v1/read/stream");
  state.sse = es;
  const feed = $("sse-feed");

  const appendEvent = (label, data, eventId = null, scopeKey = null) => {
    const li = document.createElement("li");
    if (eventId) li.dataset.eventId = eventId;
    if (scopeKey) li.dataset.scope = scopeKey;
    li.textContent = `[${new Date().toLocaleTimeString()}] ${label} ${data}`;
    feed.prepend(li);
    while (feed.children.length > 60) feed.removeChild(feed.lastChild);
  };

  es.addEventListener("connected", () => {
    $("sse-dot").classList.add("live");
    $("sse-status").textContent = "Live";
  });

  es.addEventListener("stage_decision", (e) => {
    const d = JSON.parse(e.data);
    appendEvent("GATE", `${d.scope} -> ${d.action} (${d.provider}, ${d.latencyMs}ms${d.shadow ? ", shadow" : ""})`, null, d.scope);
  });

  es.addEventListener("outbound_delivered", (e) => {
    const d = JSON.parse(e.data);
    appendEvent("SENT", `${d.scope} [${d.kind}]`, d.messageId || null, d.scope);
  });

  es.addEventListener("run_end", (e) => {
    const d = JSON.parse(e.data);
    appendEvent("RUN_END", `${d.scope} steps=${d.steps}${d.cancelled ? " (cancelled)" : ""}`, null, d.scope);
  });

  es.addEventListener("event_recalled", (e) => {
    const d = JSON.parse(e.data);
    if (d.eventId && d.scope) {
      const sel = `[data-scope="${CSS.escape(d.scope)}"][data-event-id="${CSS.escape(d.eventId)}"]`;
      document.querySelectorAll(sel).forEach((n) => n.remove());
    }
    appendEvent("RECALL", `scrubbed ${d.scope}`);
  });

  es.addEventListener("resync", () => {
    appendEvent("RESYNC", "stream lagged; refreshing overview");
    loadOverview().catch(() => {});
  });

  es.onerror = () => {
    $("sse-dot").classList.remove("live");
    $("sse-status").textContent = "Reconnecting...";
  };
}

function renderCostChart(series) {
  const wrap = $("cost-chart");
  clearEl(wrap);
  const svgNS = "http://www.w3.org/2000/svg";
  const w = 520;
  const h = 180;
  const padL = 44;
  const padB = 26;
  const padT = 14;
  const plotW = w - padL - 12;
  const plotH = h - padT - padB;
  const maxCost = Math.max(100, ...series.map((d) => d.estCostMicroUsd || 0));

  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

  const step = plotW / Math.max(1, series.length);
  series.forEach((pt, idx) => {
    const barW = Math.max(10, step * 0.52);
    const x = padL + idx * step + (step - barW) / 2;
    const barH = Math.max(2, ((pt.estCostMicroUsd || 0) / maxCost) * plotH);
    const y = padT + (plotH - barH);

    const rect = document.createElementNS(svgNS, "rect");
    rect.setAttribute("x", x.toFixed(1));
    rect.setAttribute("y", y.toFixed(1));
    rect.setAttribute("width", barW.toFixed(1));
    rect.setAttribute("height", barH.toFixed(1));
    rect.setAttribute("rx", "3");
    rect.setAttribute("fill", "#4c9aff");
    const title = document.createElementNS(svgNS, "title");
    title.textContent = `${fmtDay(pt.dayUtc)}: ${fmtUsd(pt.estCostMicroUsd)} | ${pt.calls} calls | hit ${(pt.cacheHitPct || 0).toFixed(1)}%`;
    rect.appendChild(title);
    svg.appendChild(rect);

    const lbl = document.createElementNS(svgNS, "text");
    lbl.setAttribute("x", (x + barW / 2).toFixed(1));
    lbl.setAttribute("y", (h - 8).toFixed(1));
    lbl.setAttribute("text-anchor", "middle");
    lbl.setAttribute("fill", "#8b9bb4");
    lbl.setAttribute("font-size", "10");
    lbl.textContent = fmtDay(pt.dayUtc);
    svg.appendChild(lbl);
  });

  const maxLbl = document.createElementNS(svgNS, "text");
  maxLbl.setAttribute("x", "4");
  maxLbl.setAttribute("y", String(padT + 9));
  maxLbl.setAttribute("fill", "#8b9bb4");
  maxLbl.setAttribute("font-size", "10");
  maxLbl.textContent = fmtUsd(maxCost);
  svg.appendChild(maxLbl);

  wrap.appendChild(svg);
}

async function loadOverview() {
  const [ovData, usageData] = await Promise.all([
    apiGet("/api/v1/read/overview?days=7"),
    apiGet("/api/v1/read/usage?days=7&limit=60"),
  ]);
  const ov = ovData.overview;
  const lb = ovData.liveBudget;
  state.allowMutations = !!ovData.allowMutations;
  $("mode-badge").textContent = ovData.mode || "live";
  $("budget-alert-badge").classList.toggle("hidden", !lb.globalExceeded);
  $("cache-alert-badge").classList.toggle("hidden", !lb.cacheHitAlertActive);

  const kpis = [
    {
      label: "Today Est. Spend",
      value: fmtUsd(ov.todayCostMicroUsd),
      sub: lb.globalBudgetMicroUsd ? `Cap ${fmtUsd(lb.globalBudgetMicroUsd)} (${lb.policy})` : `7d total ${fmtUsd(ov.periodCostMicroUsd)}`,
    },
    {
      label: "Today Calls / Errors",
      value: `${ov.todayCalls} / ${ov.todayErrorCalls}`,
      sub: `7d calls: ${ov.periodCalls} · dropped: ${lb.droppedRecords}`,
    },
    {
      label: "Today Cache Hit %",
      value: `${(ov.todayCacheHitPct || 0).toFixed(1)}%`,
      sub: lb.rolling1hCacheHitPct != null ? `1h rolling: ${lb.rolling1hCacheHitPct.toFixed(1)}% (n=${lb.rolling1hSamples})` : `Input ${ov.todayInputTokens} tok`,
    },
    {
      label: "Active Scopes / Reminders",
      value: `${ov.activeScopes} / ${ov.activeReminders}`,
      sub: `Gate labeled: ${ov.gateDecisionsLabeled}/${ov.gateDecisionsTotal}`,
    },
  ];
  const grid = $("kpi-grid");
  clearEl(grid);
  for (const k of kpis) {
    const card = document.createElement("div");
    card.className = "kpi";
    const l = document.createElement("div");
    l.className = "kpi-label";
    l.textContent = k.label;
    const v = document.createElement("div");
    v.className = "kpi-value";
    v.textContent = k.value;
    const s = document.createElement("div");
    s.className = "kpi-sub";
    s.textContent = k.sub;
    card.append(l, v, s);
    grid.appendChild(card);
  }

  $("chart-meta").textContent = ovData.dedicatedReadPool ? "WAL Read-Only Pool" : "In-Memory Pool";
  renderCostChart(ov.dailySeries || []);

  const tbody = $("usage-table").querySelector("tbody");
  clearEl(tbody);
  for (const row of usageData.breakdown || []) {
    const tr = document.createElement("tr");
    tr.append(
      cell(row.scope, true),
      cell(row.role, true),
      cell(row.model, true),
      cell(row.calls, true),
      cell(row.errorCalls, true),
      cell(row.inputTokens, true),
      cell(row.cachedTokens, true),
      cell(`${(row.cacheHitPct || 0).toFixed(1)}%`, true),
      cell(row.outputTokens, true),
      cell(fmtUsd(row.estCostMicroUsd), true),
    );
    tbody.appendChild(tr);
  }
}

async function loadGate() {
  const [repData, sampleData] = await Promise.all([
    apiGet("/api/v1/read/gate/report?min_labels=30"),
    apiGet("/api/v1/read/gate/samples?per_stratum=15"),
  ]);
  const r = repData.report;
  const metrics = [
    ["Total Decisions", `${r.total} (${r.shadow} shadow)`],
    ["Respond Rate", fmtPct(repData.respondRate)],
    ["Precision", fmtPct(repData.precision)],
    ["Miss Rate", fmtPct(repData.missRate)],
    ["Est. Recall", fmtPct(repData.estimatedRecall)],
    ["Latency p50/p95", `${r.latency_p50_ms}ms / ${r.latency_p95_ms}ms`],
  ];
  const mWrap = $("gate-metrics");
  clearEl(mWrap);
  for (const [k, v] of metrics) {
    const box = document.createElement("div");
    box.className = "kv-box";
    const kl = document.createElement("div");
    kl.className = "muted";
    kl.textContent = k;
    const vl = document.createElement("div");
    vl.style.fontFamily = "var(--mono)";
    vl.style.fontWeight = "600";
    vl.textContent = v;
    box.append(kl, vl);
    mWrap.appendChild(box);
  }

  const tbody = $("gate-fit-table").querySelector("tbody");
  clearEl(tbody);
  for (const p of (repData.fit && repData.fit.providers) || []) {
    const tr = document.createElement("tr");
    tr.append(
      cell(p.provider, true),
      cell(`${p.labeled_respond}/${p.labeled_silent}`, true),
      cell(p.platt_a.toFixed(3), true),
      cell(p.gate_bias.toFixed(3), true),
      cell(`${p.brier_before.toFixed(3)} -> ${p.brier_after.toFixed(3)}`, true),
      cell(p.sufficient_samples ? "YES" : "NO", true),
    );
    tbody.appendChild(tr);
  }
  $("gate-patch-pre").textContent = JSON.stringify(repData.recommendedPatch || {}, null, 2);

  state.samples = sampleData.samples || [];
  state.sampleIdx = 0;
  renderCurrentSample();
}

function renderCurrentSample() {
  const card = $("sample-card");
  clearEl(card);
  const canMutate = state.allowMutations;
  $("label-respond-btn").disabled = !canMutate || state.sampleIdx >= state.samples.length;
  $("label-silent-btn").disabled = !canMutate || state.sampleIdx >= state.samples.length;

  if (state.sampleIdx >= state.samples.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "No more unlabelled gate samples in this batch. Click Load More.";
    card.appendChild(p);
    return;
  }
  const s = state.samples[state.sampleIdx];
  const meta = document.createElement("div");
  meta.className = "muted";
  meta.style.marginBottom = "8px";
  meta.textContent = `#${s.decision_id} · ${s.scope} · model=${s.model_action} · final=${s.final_action} (p=${(s.model_prob || 0).toFixed(2)}) · [${state.sampleIdx + 1}/${state.samples.length}]`;
  card.appendChild(meta);

  for (const m of s.messages || []) {
    const line = document.createElement("div");
    line.className = "msg-line";
    const sp = document.createElement("strong");
    sp.textContent = `${m.speaker}: `;
    const tx = document.createElement("span");
    tx.textContent = m.text;
    line.append(sp, tx);
    card.appendChild(line);
  }
}

async function submitGateLabel(label) {
  if (!state.allowMutations || state.sampleIdx >= state.samples.length) return;
  const s = state.samples[state.sampleIdx];
  try {
    await apiPost("/api/v1/admin/gate/label", { decisionId: s.decision_id, label });
    state.sampleIdx += 1;
    renderCurrentSample();
    showToast(`Labeled #${s.decision_id} as ${label}`);
  } catch (e) {
    showToast(`Label failed: ${e.message}`);
  }
}

async function loadScopes() {
  const data = await apiGet("/api/v1/read/scopes");
  const tbody = $("scopes-table").querySelector("tbody");
  clearEl(tbody);
  for (const s of data.scopes || []) {
    const tr = document.createElement("tr");
    tr.className = "clickable";
    tr.append(
      cell(s.scope, true),
      cell(s.messageCount, true),
      cell(s.tempoTag || "-", true),
      cell(s.activeReminders, true),
      cell(fmtUsd(s.todayCostMicroUsd), true),
      cell(s.hasMask ? "yes" : "-", true),
    );
    tr.addEventListener("click", () => loadScopeDetail(s.stem));
    tbody.appendChild(tr);
  }
}

async function loadScopeDetail(stem) {
  state.selectedScopeStem = stem;
  const data = await apiGet(`/api/v1/read/scopes/${encodeURIComponent(stem)}/events?limit=60`);
  $("scope-detail-title").textContent = data.scope;
  const list = $("scope-events");
  clearEl(list);
  for (const ev of data.events || []) {
    const div = document.createElement("div");
    div.className = "msg-line";
    div.dataset.scope = data.scope;
    div.dataset.eventId = ev.eventId;
    const head = document.createElement("div");
    head.className = "muted";
    head.textContent = `#${ev.seq} · ${fmtTs(ev.ts)} · ${ev.actorName || ev.actorId} (${ev.trustTier})`;
    const body = document.createElement("div");
    body.textContent = ev.text || `[${ev.eventType}]`;
    div.append(head, body);
    list.appendChild(div);
  }
  $("mask-editor-wrap").classList.remove("hidden");
  $("mask-json-input").value = data.maskJson || "{\n  \"gateBias\": 0.0\n}\n";
  $("save-mask-btn").disabled = !data.masksWritable;
  $("mask-save-status").textContent = data.masksWritable ? "" : "Read-only or in-memory persona";
}

async function loadJargon() {
  const data = await apiGet("/api/v1/read/jargon?limit=200");
  const tbody = $("jargon-table").querySelector("tbody");
  clearEl(tbody);
  for (const j of data.jargon || []) {
    const tr = document.createElement("tr");
    tr.append(
      cell(j.jargonId, true),
      cell(j.scope, true),
      cell(j.term),
      cell(j.meaning || (j.needsReverify ? "(needs reverify)" : "")),
      cell(j.status, true),
      cell(`${j.obsCount}/${j.distinctSpeakers}`, true),
    );
    const actTd = document.createElement("td");
    if (state.allowMutations) {
      const wrap = document.createElement("div");
      wrap.className = "row";
      wrap.style.marginTop = "0";
      const pinBtn = document.createElement("button");
      pinBtn.type = "button";
      pinBtn.className = "btn primary";
      pinBtn.textContent = "Pin";
      pinBtn.addEventListener("click", async () => {
        try {
          await apiPost(`/api/v1/admin/jargon/${j.jargonId}/update`, { status: "PINNED" });
          showToast(`Pinned #${j.jargonId}`);
          await loadJargon();
        } catch (e) {
          showToast(`Pin failed: ${e.message}`);
        }
      });
      const editBtn = document.createElement("button");
      editBtn.type = "button";
      editBtn.className = "btn ghost";
      editBtn.textContent = "Edit";
      editBtn.addEventListener("click", async () => {
        const nextMeaning = window.prompt(`Edit meaning for "${j.term}":`, j.meaning || "");
        if (nextMeaning == null || !nextMeaning.trim()) return;
        try {
          await apiPost(`/api/v1/admin/jargon/${j.jargonId}/update`, {
            status: "PINNED",
            meaning: nextMeaning.trim(),
          });
          showToast(`Pinned & updated #${j.jargonId}`);
          await loadJargon();
        } catch (e) {
          showToast(`Edit failed: ${e.message}`);
        }
      });
      const rejBtn = document.createElement("button");
      rejBtn.type = "button";
      rejBtn.className = "btn danger";
      rejBtn.textContent = "Reject";
      rejBtn.addEventListener("click", async () => {
        try {
          await apiPost(`/api/v1/admin/jargon/${j.jargonId}/update`, { status: "REJECTED" });
          showToast(`Rejected #${j.jargonId}`);
          await loadJargon();
        } catch (e) {
          showToast(`Reject failed: ${e.message}`);
        }
      });
      wrap.append(pinBtn, editBtn, rejBtn);
      actTd.appendChild(wrap);
    } else {
      actTd.textContent = "-";
    }
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }
}

async function loadReminders() {
  const hist = $("reminders-history-toggle").checked ? "true" : "false";
  const data = await apiGet(`/api/v1/read/reminders?history=${hist}`);
  const tbody = $("reminders-table").querySelector("tbody");
  clearEl(tbody);
  for (const r of data.reminders || []) {
    const tr = document.createElement("tr");
    const sched = r.scheduleKind === "cron" ? `cron: ${r.cronExpr || ""}` : "once";
    tr.append(
      cell(r.shortId, true),
      cell(r.scope, true),
      cell(sched, true),
      cell(r.tzSpec, true),
      cell(fmtTs(r.runAt), true),
      cell(`${r.fireCount}/${r.maxFires}`, true),
      cell(r.status, true),
      cell(r.goal),
    );
    const actTd = document.createElement("td");
    if (state.allowMutations && (r.status === "SCHEDULED" || r.status === "RUNNING")) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn danger";
      btn.textContent = "Cancel";
      btn.addEventListener("click", async () => {
        try {
          await apiPost(`/api/v1/admin/reminders/${encodeURIComponent(r.taskId)}/cancel`, {});
          showToast(`Cancelled reminder ${r.shortId}`);
          await loadReminders();
        } catch (e) {
          showToast(`Cancel failed: ${e.message}`);
        }
      });
      actTd.appendChild(btn);
    } else {
      actTd.textContent = "-";
    }
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }
}

async function loadConfigAndPersona() {
  const [cfg, persona] = await Promise.all([
    apiGet("/api/v1/read/config/safe"),
    apiGet("/api/v1/read/persona/readonly"),
  ]);
  const envWrap = $("env-flags");
  clearEl(envWrap);
  for (const item of cfg.envStatus || []) {
    const span = document.createElement("span");
    span.className = `pill ${item.isSet ? "set" : "unset"}`;
    span.textContent = `${item.envName}: ${item.isSet ? "SET" : "unset"}`;
    envWrap.appendChild(span);
  }
  $("roles-pre").textContent = JSON.stringify(cfg.activeRoles || [], null, 2);
  $("limits-pre").textContent = JSON.stringify({ limits: cfg.limits, telemetry: cfg.telemetry }, null, 2);

  const pWrap = $("persona-files");
  clearEl(pWrap);
  for (const f of persona.coreFiles || []) {
    const card = document.createElement("div");
    card.className = "persona-card";
    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.justifyContent = "space-between";
    const name = document.createElement("strong");
    name.textContent = f.relativePath;
    const meta = document.createElement("span");
    meta.className = "muted";
    meta.textContent = f.exists ? `${f.chars} chars · read-only` : "not present";
    head.append(name, meta);
    card.appendChild(head);
    if (f.exists && f.preview) {
      const pre = document.createElement("pre");
      pre.textContent = f.preview;
      card.appendChild(pre);
    }
    pWrap.appendChild(card);
  }
}

async function loadWebChatAndSetup() {
  const [setup, hist] = await Promise.all([
    apiGet("/api/v1/read/setup/status"),
    apiGet("/api/v1/read/webchat/history?limit=60"),
  ]);
  $("setup-live-badge").textContent = setup.liveLlm ? "live" : "mock";
  $("setup-roles-pre").textContent = setup.activeRoles || "direct/mock";
  renderWebChatHistory(hist.events || []);
}

function appendWebChatBubble(roleLabel, text, isBot) {
  const box = $("webchat-messages");
  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${isBot ? "bot" : "user"}`;
  const hdr = document.createElement("div");
  hdr.className = "chat-role";
  hdr.textContent = roleLabel;
  const body = document.createElement("div");
  body.textContent = text;
  wrap.append(hdr, body);
  box.appendChild(wrap);
  box.scrollTop = box.scrollHeight;
  return body;
}

function renderWebChatHistory(events) {
  const box = $("webchat-messages");
  clearEl(box);
  if (!events.length) {
    appendWebChatBubble("system", "Start chatting with Martin in private/webui/owner (or paste an API key on the right).", true);
    return;
  }
  // `WebReadPool::query_scope_events` already returns events in chronological (seq ASC) order.
  for (const ev of events) {
    const isBot =
      ev.actorId === "just-martin" ||
      ev.eventType === "bot_reply" ||
      ev.eventType === "bot_followup" ||
      ev.eventType === "external_self_msg";
    appendWebChatBubble(isBot ? "Martin" : (ev.actorName || "Owner"), ev.text || "", isBot);
  }
}

async function sendWebChatMessage(text) {
  const trimmed = (text || "").trim();
  if (!trimmed) return;
  appendWebChatBubble("Owner", trimmed, false);
  const botBody = appendWebChatBubble("Martin", "...", true);
  $("webchat-status-badge").textContent = "streaming";
  $("webchat-meta").textContent = "";
  let streamed = "";
  try {
    const res = await fetch("/api/v1/admin/webchat/send", {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        "X-Martin-CSRF": "1",
      },
      body: JSON.stringify({ text: trimmed, stream: true }),
    });
    if (res.status === 401) {
      showLogin();
      return;
    }
    if (!res.ok || !res.body) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let currentEvent = "message";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split(/\r?\n/);
      buf = lines.pop() || "";
      for (const line of lines) {
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const payload = line.slice(5).trim();
          if (!payload) continue;
          try {
            const obj = JSON.parse(payload);
            if (currentEvent === "delta" && obj.text) {
              streamed += obj.text;
              botBody.textContent = streamed;
              $("webchat-messages").scrollTop = $("webchat-messages").scrollHeight;
            } else if (currentEvent === "done") {
              botBody.textContent = obj.reply || streamed || "(no reply)";
              $("webchat-meta").textContent = `gate=${obj.gateAction || "-"} · provider=${obj.provider || "-"}`;
            } else if (currentEvent === "error") {
              botBody.textContent = `Error: ${obj.error || "unknown"}`;
            }
          } catch {}
        }
      }
    }
  } catch (e) {
    botBody.textContent = `Error: ${e.message}`;
    showToast(e.message);
  } finally {
    $("webchat-status-badge").textContent = "ready";
  }
}

async function loadTraces() {
  const scopeFilter = ($("traces-scope-filter").value || "").trim();
  const qs = scopeFilter ? `?scope=${encodeURIComponent(scopeFilter)}&limit=80` : "?limit=80";
  const data = await apiGet(`/api/v1/read/traces${qs}`);
  const tbody = $("traces-table").querySelector("tbody");
  clearEl(tbody);
  const rows = data.traces || [];
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = cell("No recorded turn traces yet.");
    td.colSpan = 7;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  for (const t of rows) {
    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    tr.append(
      cell(fmtTs(t.ts)),
      cell(t.scope, true),
      cell(t.downgradeReason ? `${t.gateAction} (<- ${t.modelAction})` : t.gateAction, true),
      cell(`${(t.gateProb || 0).toFixed(2)} / ${(t.gateEntropy || 0).toFixed(2)}`, true),
      cell(`${t.zone1Chars}/${t.zone2Chars}/${t.zone3Chars}/${t.zone4Chars}`, true),
      cell(`${t.inputTokens} (${t.cachedTokens})`, true),
      cell(t.decisionLatencyMs, true),
    );
    tr.addEventListener("click", () => {
      $("trace-detail-pre").textContent = JSON.stringify(t, null, 2);
    });
    tbody.appendChild(tr);
  }
}

async function loadFacts() {
  const scopeFilter = ($("facts-scope-filter").value || "").trim();
  const statusFilter = $("facts-status-filter").value || "ALL";
  const params = new URLSearchParams({ limit: "120" });
  if (scopeFilter) params.set("scope", scopeFilter);
  if (statusFilter && statusFilter !== "ALL") params.set("status", statusFilter);
  const data = await apiGet(`/api/v1/read/facts?${params.toString()}`);
  const tbody = $("facts-table").querySelector("tbody");
  clearEl(tbody);
  const rows = data.facts || [];
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = cell("No recorded memory facts matching this filter.");
    td.colSpan = 8;
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }
  for (const f of rows) {
    const tr = document.createElement("tr");
    const authBits = [];
    if (f.isPinned) authBits.push("PIN");
    if (f.hasSelfAuthority) authBits.push("self");
    if (f.hasTrustedAuthority) authBits.push("trusted");
    authBits.push(`${f.distinctActors || 0} spk / ${f.evidenceCount || 0} ev`);
    const statusLabel = `${f.status} (${authBits.join(", ")})`;
    const validLabel = f.validToMs
      ? `${fmtTs(f.validFromMs)} .. ${fmtTs(f.validToMs)}`
      : `since ${fmtTs(f.validFromMs)}`;
    const valText = f.supersededByValue
      ? `${f.objectValue} -> [${f.supersededByValue}]`
      : f.objectValue;

    tr.append(
      cell(f.factId, true),
      cell(f.scope, true),
      cell(f.subjectEntity, true),
      cell(f.predicate, true),
      cell(valText),
      cell(statusLabel, true),
      cell(validLabel, true),
    );
    const actTd = document.createElement("td");
    if (state.allowMutations && f.status !== "REVOKED") {
      const wrap = document.createElement("div");
      wrap.className = "row";
      const runFactAction = async (action, extra = {}) => {
        try {
          await apiPost(`/api/v1/admin/facts/${encodeURIComponent(f.factId)}/action`, {
            action,
            ...extra,
          });
          showToast(`Fact ${f.factId}: ${action}`);
          await loadFacts();
        } catch (e) {
          showToast(`Fact ${action} failed: ${e.message}`);
        }
      };
      if (f.status === "CONTESTED") {
        const confirmBtn = document.createElement("button");
        confirmBtn.type = "button";
        confirmBtn.className = "btn primary";
        confirmBtn.textContent = "Confirm";
        confirmBtn.addEventListener("click", () => runFactAction("confirm"));
        wrap.appendChild(confirmBtn);
      }
      const pinBtn = document.createElement("button");
      pinBtn.type = "button";
      pinBtn.className = "btn ghost";
      pinBtn.textContent = f.isPinned ? "Unpin" : "Pin";
      pinBtn.addEventListener("click", () => runFactAction(f.isPinned ? "unpin" : "pin"));
      wrap.appendChild(pinBtn);

      if (f.status === "ACTIVE" || f.status === "CONTESTED") {
        const supBtn = document.createElement("button");
        supBtn.type = "button";
        supBtn.className = "btn ghost";
        supBtn.textContent = "Supersede";
        supBtn.addEventListener("click", async () => {
          const nextVal = window.prompt(`Supersede ${f.subjectEntity} ${f.predicate} with:`, f.objectValue);
          if (nextVal && nextVal.trim()) {
            await runFactAction("supersede", { replacementValue: nextVal.trim() });
          }
        });
        wrap.appendChild(supBtn);
      }
      const revBtn = document.createElement("button");
      revBtn.type = "button";
      revBtn.className = "btn danger";
      revBtn.textContent = "Revoke";
      revBtn.addEventListener("click", () => runFactAction("revoke"));
      wrap.appendChild(revBtn);
      actTd.appendChild(wrap);
    } else {
      actTd.textContent = "-";
    }
    tr.appendChild(actTd);
    tbody.appendChild(tr);
  }
}

async function refreshActiveTab() {
  if (state.activeTab === "overview") return loadOverview();
  if (state.activeTab === "webchat") return loadWebChatAndSetup();
  if (state.activeTab === "traces") return loadTraces();
  if (state.activeTab === "gate") return loadGate();
  if (state.activeTab === "scopes") return loadScopes();
  if (state.activeTab === "facts") return loadFacts();
  if (state.activeTab === "approvals") return loadApprovalsAndArtifacts();
  if (state.activeTab === "jargon") return loadJargon();
  if (state.activeTab === "reminders") return loadReminders();
  if (state.activeTab === "config") return loadConfigAndPersona();
}

function setActiveTab(name) {
  state.activeTab = name;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== name));
  refreshActiveTab().catch((e) => {
    if (e.message !== "unauthorized") showToast(e.message);
  });
}

function bindEvents() {
  $("nav-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (btn && btn.dataset.tab) setActiveTab(btn.dataset.tab);
  });

  $("refresh-btn").addEventListener("click", () => {
    refreshActiveTab().catch((e) => {
      if (e.message !== "unauthorized") showToast(e.message);
    });
  });

  $("hot-reload-btn").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/v1/admin/reload", {});
      showToast(`Reloaded config (${(res.summary && res.summary.activeRoles) || "ok"})`);
      refreshActiveTab().catch(() => {});
    } catch (e) {
      showToast(`Reload failed: ${e.message}`);
    }
  });

  $("webchat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("webchat-input");
    const msg = input.value;
    input.value = "";
    await sendWebChatMessage(msg);
  });

  $("webchat-status-cmd").addEventListener("click", () => {
    sendWebChatMessage("/status");
  });

  $("setup-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("setup-result").textContent = "Activating...";
    try {
      const res = await apiPost("/api/v1/admin/setup/configure", {
        provider: $("setup-provider").value,
        apiKey: $("setup-apikey").value,
        model: $("setup-model").value || null,
        baseUrl: $("setup-baseurl").value || null,
      });
      $("setup-apikey").value = "";
      $("setup-result").textContent = `Active: ${res.provider} (${res.model})`;
      $("setup-live-badge").textContent = "live";
      $("setup-roles-pre").textContent = res.activeRoles || "";
      showToast(`Provider ${res.provider} activated live`);
    } catch (err) {
      $("setup-result").textContent = err.message;
      showToast(`Setup error: ${err.message}`);
    }
  });

  $("traces-reload-btn").addEventListener("click", () => {
    loadTraces().catch((e) => showToast(e.message));
  });

  $("facts-reload-btn").addEventListener("click", () => {
    loadFacts().catch((e) => showToast(e.message));
  });
  $("facts-status-filter").addEventListener("change", () => {
    loadFacts().catch((e) => showToast(e.message));
  });
  const aprReload = $("approvals-reload-btn");
  if (aprReload) {
    aprReload.addEventListener("click", () => {
      loadApprovalsAndArtifacts().catch((e) => showToast(e.message));
    });
  }

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").textContent = "";
    try {
      await apiPost("/api/v1/auth/login", { token: $("token-input").value }, false);
      $("token-input").value = "";
      showApp();
      connectSse();
      await refreshActiveTab();
    } catch (err) {
      $("login-error").textContent = err.message;
    }
  });

  $("logout-btn").addEventListener("click", async () => {
    try {
      await apiPost("/api/v1/auth/logout", {}, true);
    } catch {}
    showLogin();
  });

  $("label-respond-btn").addEventListener("click", () => submitGateLabel("respond"));
  $("label-silent-btn").addEventListener("click", () => submitGateLabel("silent"));
  $("label-skip-btn").addEventListener("click", () => {
    if (state.sampleIdx < state.samples.length) {
      state.sampleIdx += 1;
      renderCurrentSample();
    }
  });
  $("fetch-samples-btn").addEventListener("click", () => loadGate().catch((e) => showToast(e.message)));
  $("reload-gate-btn").addEventListener("click", () => loadGate().catch((e) => showToast(e.message)));
  $("reminders-history-toggle").addEventListener("change", () => loadReminders().catch((e) => showToast(e.message)));

  $("save-mask-btn").addEventListener("click", async () => {
    if (!state.selectedScopeStem) return;
    try {
      await apiPost(`/api/v1/admin/scopes/${encodeURIComponent(state.selectedScopeStem)}/mask`, {
        maskJson: $("mask-json-input").value,
      });
      $("mask-save-status").textContent = "Saved & hot-reloaded.";
      showToast("Scope mask saved");
    } catch (e) {
      $("mask-save-status").textContent = e.message;
      showToast(`Mask error: ${e.message}`);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (state.activeTab !== "gate") return;
    if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.key === "r" || e.key === "R") submitGateLabel("respond");
    else if (e.key === "s" || e.key === "S") submitGateLabel("silent");
    else if (e.code === "Space") {
      e.preventDefault();
      if (state.sampleIdx < state.samples.length) {
        state.sampleIdx += 1;
        renderCurrentSample();
      }
    }
  });
}

async function loadApprovalsAndArtifacts(focusSlug) {
  const [aprData, artData] = await Promise.all([
    apiGet("/api/v1/read/approvals?limit=50"),
    apiGet("/api/v1/read/artifacts?limit=50"),
  ]);
  const tbody = document.querySelector("#approvals-table tbody");
  if (tbody) {
    clearEl(tbody);
    for (const a of aprData.approvals || []) {
      const tr = document.createElement("tr");

      const idTd = document.createElement("td");
      const idCode = document.createElement("code");
      idCode.textContent = a.shortId || "";
      idTd.appendChild(idCode);

      const scopeTd = cell(a.scope || "");

      const toolTd = document.createElement("td");
      const toolCode = document.createElement("code");
      toolCode.textContent = a.toolName || "";
      toolTd.appendChild(toolCode);

      const statusTd = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = a.status || "";
      statusTd.appendChild(badge);

      const argsTd = document.createElement("td");
      const argsCode = document.createElement("code");
      argsCode.textContent = (a.argsJson || "").slice(0, 140);
      argsTd.appendChild(argsCode);

      const actTd = document.createElement("td");
      if (a.status === "PENDING") {
        const okBtn = document.createElement("button");
        okBtn.className = "btn primary";
        okBtn.textContent = "Approve";
        okBtn.onclick = async () => {
          const r = await apiPost(`/api/v1/admin/approvals/${encodeURIComponent(a.shortId)}/resolve`, { approve: true });
          showToast(r.message || "Approved");
          loadApprovalsAndArtifacts().catch(() => {});
        };
        const noBtn = document.createElement("button");
        noBtn.className = "btn ghost";
        noBtn.textContent = "Reject";
        noBtn.onclick = async () => {
          const r = await apiPost(`/api/v1/admin/approvals/${encodeURIComponent(a.shortId)}/resolve`, { approve: false });
          showToast(r.message || "Rejected");
          loadApprovalsAndArtifacts().catch(() => {});
        };
        actTd.append(okBtn, " ", noBtn);
      }

      tr.append(idTd, scopeTd, toolTd, statusTd, argsTd, actTd);
      tbody.appendChild(tr);
    }
  }
  const listEl = $("artifacts-list");
  if (listEl) {
    clearEl(listEl);
    for (const art of artData.artifacts || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn ghost";
      btn.textContent = `${art.title || art.slug} (${art.slug})`;
      btn.onclick = () => renderSandboxedArtifact(art.slug);
      listEl.appendChild(btn);
    }
  }
  if (focusSlug) {
    await renderSandboxedArtifact(focusSlug);
  }
}

async function renderSandboxedArtifact(slug) {
  const data = await apiGet(`/api/v1/read/artifacts/${encodeURIComponent(slug)}`);
  const meta = $("artifact-meta");
  if (meta) meta.textContent = `${data.title || data.slug} · ${data.scope} · ${data.sizeBytes} bytes`;
  const frame = $("artifact-sandbox-frame");
  if (frame && data.kind === "html_sandbox") {
    frame.setAttribute("sandbox", "allow-scripts");
    frame.setAttribute("referrerpolicy", "no-referrer");
    frame.removeAttribute("srcdoc");
    frame.src = `/api/v1/read/artifacts/${encodeURIComponent(data.slug || slug)}/raw`;
  }
}

async function boot() {
  bindEvents();
  const artMatch = /^\/a\/([A-Za-z0-9_-]{1,64})$/.exec(window.location.pathname || "");
  try {
    await loadOverview();
    showApp();
    connectSse();
    if (artMatch) {
      setActiveTab("approvals");
      await loadApprovalsAndArtifacts(artMatch[1]);
    }
  } catch (err) {
    if (err && err.message === "unauthorized") {
      showLogin();
    } else {
      showToast(`Load error: ${err && err.message ? err.message : "unknown"}`);
    }
  }
}

boot();
