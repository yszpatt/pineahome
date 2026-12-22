(function () {
  "use strict";

  const TAB_META = {
    overview: { title: "运行总览", desc: "实时查看硬件负载、服务健康度、一键诊断与快捷控制" },
    ai: { title: "对话与视觉模型", desc: "配置 MiniCPM / OpenAI 兼容多模态大模型与 VLM 日调用预算" },
    voice: { title: "语音与唤醒服务", desc: "配置语音识别模式、SenseVoice 端点、麦克风增益、唤醒词与 TTS 播报" },
    ha: { title: "Home Assistant 与安全保护", desc: "配置 HA 局域网连接、长效令牌及关键供电保护规则" },
    rooms: { title: "房间、设备与场景", desc: "可视编排各房间传感器、控制卡片顺序、别名及场景模式" },
    vision: { title: "空间守护与规则", desc: "调整 NPU 检测帧率、ROI 监测区域框选与四大主动守护规则" },
    system: { title: "设备、看门狗与后台安全", desc: "配置设备信息、息屏策略、温控阈值、后台端口及访问口令" }
  };

  const DEVICE_TYPES = [
    ["light", "light (灯光)"],
    ["switch", "switch (开关/插座)"],
    ["climate", "climate (空调)"],
    ["cover", "cover (窗帘)"],
    ["lock", "lock (门锁)"],
    ["sensor", "sensor (只读传感器)"],
    ["binary_sensor", "binary_sensor (门窗/人体)"],
    ["fan", "fan (风扇)"],
    ["media_player", "media_player (媒体/音箱)"]
  ];

  const ACCENT_OPTIONS = [
    ["green", "松果绿 (green)"],
    ["yellow", "暖琥珀 (yellow)"],
    ["cyan", "清透青 (cyan)"],
    ["purple", "柔和紫 (purple)"]
  ];

  const state = {
    tab: "overview",
    activeRoomIdx: 0,
    status: null,
    draft: null,
    baselineJson: "",
    secretStatus: {},
    meta: {},
    clearSecrets: new Set(),
    secretInputs: {
      "home_assistant.token": "",
      "voice.asr_api_key": "",
      "ai.api_key": "",
      "web.auth_token": ""
    },
    token: sessionStorage.getItem("pinea_web_token") || "",
    pollTimer: null,
    diagResults: { ha: null, asr: null, llm: null, realtime: null, tts: null },
    visionContext: null,
    visionEvents: [],
    pickerCallback: null,
    pickerEntities: [],
    dirty: false
  };

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function wildcardMatches(pattern, text) {
    if (!pattern || !text) return false;
    const escaped = String(pattern).trim().replace(/[.+^${}()|[\]\\]/g, "\\$&");
    const rx = new RegExp("^" + escaped.replace(/\*/g, ".*").replace(/\?/g, ".") + "$", "i");
    return rx.test(String(text).trim());
  }

  function isProtectedEntity(eid) {
    const pats = (state.draft && state.draft.home_assistant && state.draft.home_assistant.protected_entities) || [];
    return pats.some((p) => wildcardMatches(p, eid));
  }

  function showToast(msg, kind) {
    const bar = $("toast-bar");
    bar.textContent = msg;
    bar.className = "toast-bar " + (kind || "ok");
    clearTimeout(bar._hideTimer);
    bar._hideTimer = setTimeout(() => {
      bar.classList.add("hidden");
    }, 5500);
  }

  function updateDirtyUI() {
    if (!state.draft) return;
    const hasSecretChange = Object.values(state.secretInputs).some((v) => v.trim() !== "") || state.clearSecrets.size > 0;
    const changed = hasSecretChange || JSON.stringify(state.draft) !== state.baselineJson;
    state.dirty = changed;
    $("dirty-badge").classList.toggle("hidden", !changed);
    $("btn-discard").classList.toggle("hidden", !changed);
  }

  function markDirty() {
    updateDirtyUI();
  }

  async function apiFetch(url, opts) {
    const headers = Object.assign({ "Content-Type": "application/json" }, (opts && opts.headers) || {});
    if (state.token) {
      headers["X-Pinea-Token"] = state.token;
    }
    const res = await fetch(url, Object.assign({}, opts, { headers }));
    if (res.status === 401) {
      $("auth-gate").classList.remove("hidden");
      stopPolling();
      throw new Error("需要访问口令验证");
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || ("HTTP " + res.status));
    }
    return data;
  }

  async function refreshStatus() {
    try {
      const data = await apiFetch("/api/status");
      state.status = data;
      updateSidebarStatus();
      if (state.tab === "overview") {
        renderOverview();
      }
    } catch (err) {
      // Ignore transient poll errors silently unless visible toast desired
    }
  }

  async function loadConfigFromServer() {
    const data = await apiFetch("/api/config");
    state.draft = data.config;
    state.baselineJson = JSON.stringify(data.config);
    state.secretStatus = data.secret_status || {};
    state.meta = data.meta || {};
    state.clearSecrets.clear();
    Object.keys(state.secretInputs).forEach((k) => {
      state.secretInputs[k] = "";
    });
    if (state.activeRoomIdx >= (state.draft.rooms || []).length) {
      state.activeRoomIdx = 0;
    }
    updateDirtyUI();
    renderCurrentTab();
  }

  function updateSidebarStatus() {
    const st = state.status;
    if (!st) return;
    const haChip = $("chip-ha");
    if (st.ha && st.ha.connected) {
      haChip.textContent = "HA: 在线 (" + (st.ha.entity_count || 0) + ")";
      haChip.className = "pill pill-teal";
    } else {
      haChip.textContent = st.ha && st.ha.mode === "unconfigured" ? "HA: 待配令牌" : "HA: 离线";
      haChip.className = "pill pill-amber";
    }

    const wakeChip = $("chip-wake");
    const wk = st.voice && st.voice.wake_word;
    if (wk && wk.running) {
      wakeChip.textContent = "唤醒: 监听中";
      wakeChip.className = "pill pill-teal";
    } else if (wk && wk.enabled) {
      wakeChip.textContent = st.device && st.device.privacy_mode ? "唤醒: 隐私暂停" : "唤醒: 已启用";
      wakeChip.className = "pill pill-amber";
    } else {
      wakeChip.textContent = "唤醒: 关闭";
      wakeChip.className = "pill pill-muted";
    }

    const ip = (st.health && st.health.wlan_ip && st.health.wlan_ip !== "-") ? st.health.wlan_ip : location.hostname;
    const port = (st.web && st.web.port) || 8088;
    $("sidebar-meta").textContent = ip + ":" + port + " · " + ((st.ai && st.ai.auth_mode) || "未配 AI");
    if (st.device && st.device.name) {
      $("brand-sub").textContent = st.device.name;
    }
  }

  function startPolling() {
    stopPolling();
    if (document.visibilityState !== "visible") return;
    if (state.tab === "overview") {
      state.pollTimer = setInterval(() => {
        if (state.tab === "overview" && document.visibilityState === "visible") {
          refreshStatus();
        }
      }, 5000);
    } else if (state.tab === "vision") {
      state.pollTimer = setInterval(() => {
        if (state.tab === "vision" && document.visibilityState === "visible") {
          refreshVisionLiveBanner();
        }
      }, 3000);
    }
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function switchTab(tabId) {
    state.tab = tabId;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabId);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === "tab-" + tabId);
    });
    const meta = TAB_META[tabId] || TAB_META.overview;
    $("page-title").textContent = meta.title;
    $("page-desc").textContent = meta.desc;
    renderCurrentTab();
    if (tabId === "overview") {
      refreshStatus();
      startPolling();
    } else if (tabId === "vision") {
      refreshVisionRuntime();
      startPolling();
    } else {
      stopPolling();
    }
  }

  function renderCurrentTab() {
    if (!state.draft && state.tab !== "overview") return;
    switch (state.tab) {
      case "overview": renderOverview(); break;
      case "ai": renderAiTab(); break;
      case "voice": renderVoiceTab(); break;
      case "ha": renderHaTab(); break;
      case "rooms": renderRoomsTab(); break;
      case "vision": renderVisionTab(); break;
      case "system": renderSystemTab(); break;
    }
  }

  // ---------------- Shared Secret Widget ----------------
  function renderSecretField(opts) {
    const dotted = opts.dotted;
    const info = state.secretStatus[dotted] || {};
    const clearing = state.clearSecrets.has(dotted);
    const val = state.secretInputs[dotted] || "";
    const placeholder = clearing
      ? "将在保存时清除已有密钥"
      : (info.configured ? ("已配置 (" + (info.hint || "***") + ")，留空保持不变") : (opts.emptyPlaceholder || "未配置，请输入"));
    const badge = clearing
      ? '<span class="pill pill-danger">保存后清空</span>'
      : (info.configured ? '<span class="pill pill-teal">已配置 (' + esc(info.hint || "***") + ")</span>" : '<span class="pill pill-muted">未配置</span>');
    return `
      <div class="field">
        <div class="card-head">
          <label for="${esc(opts.id)}">${esc(opts.label)}</label>
          ${badge}
        </div>
        <div class="field-row">
          <input id="${esc(opts.id)}" type="password" autocomplete="off" data-secret="${esc(dotted)}" value="${esc(val)}" placeholder="${esc(placeholder)}" />
          <button type="button" class="btn btn-secondary btn-sm" data-clear-secret="${esc(dotted)}">${clearing ? "撤销清空" : "清空"}</button>
        </div>
        ${opts.hint ? '<div class="text-xs muted">' + esc(opts.hint) + "</div>" : ""}
      </div>
    `;
  }

  function wireSecretFields(container) {
    container.querySelectorAll("input[data-secret]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const dotted = inp.dataset.secret;
        state.secretInputs[dotted] = inp.value;
        if (inp.value.trim() !== "") {
          state.clearSecrets.delete(dotted);
        }
        markDirty();
      });
    });
    container.querySelectorAll("button[data-clear-secret]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dotted = btn.dataset.clearSecret;
        if (state.clearSecrets.has(dotted)) {
          state.clearSecrets.delete(dotted);
        } else {
          state.clearSecrets.add(dotted);
          state.secretInputs[dotted] = "";
        }
        markDirty();
        renderCurrentTab();
      });
    });
  }

  function renderDiagResult(kind) {
    const res = state.diagResults[kind];
    if (!res) return '<div class="diag-box muted">尚未测试</div>';
    if (res.loading) return '<div class="diag-box muted">正在设备端发起只读检测...</div>';
    if (res.ok) {
      return '<div class="diag-box ok">' + esc(res.message || "检测通过") + (res.reply ? (" · 回复: " + esc(res.reply)) : "") + "</div>";
    }
    return '<div class="diag-box err">' + esc(res.error || res.message || "检测失败") + "</div>";
  }

  // ---------------- Tab 1: Overview ----------------
  function renderOverview() {
    const root = $("tab-overview");
    const st = state.status;
    if (!st) {
      root.innerHTML = '<div class="card"><p class="muted">正在读取设备运行状态...</p></div>';
      return;
    }
    const h = st.health || {};
    const ha = st.ha || {};
    const dev = st.device || {};
    const vis = st.vision || {};
    const vc = st.voice || {};
    const wk = vc.wake_word || {};
    const ai = st.ai || {};

    const tempVal = Number(h.soc_temp || 0);
    const tierMap = { online: ["完全在线", "pill-teal"], lan_only: ["仅局域网", "pill-amber"], offline: ["离线", "pill-danger"] };
    const tierInfo = tierMap[h.degrade_tier] || ["运行中", "pill-muted"];

    const alertsHtml = (st.alerts && st.alerts.length)
      ? st.alerts.map((al) => `
          <div class="alert-item">
            <div>
              <strong>${esc(al.title || "系统提示")}</strong>
              <div class="text-xs muted">${esc(al.message || "")}</div>
            </div>
            <span class="pill ${al.severity === "warning" ? "pill-amber" : "pill-muted"}">${esc(al.source || "sys")}</span>
          </div>
        `).join("")
      : '<p class="text-xs muted">暂无告警记录，系统运行平稳。</p>';

    root.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div>
            <h3>硬件资源与网络</h3>
            <p class="text-xs muted">设备名: ${esc(dev.name || "-")} · 部署位置: ${esc(dev.placement || "-")}</p>
          </div>
          <div class="chip-row">
            <span class="pill ${tierInfo[1]}">${esc(tierInfo[0])}</span>
            ${h.throttled ? '<span class="pill pill-danger">高温降频中</span>' : ""}
            <button type="button" class="btn btn-secondary btn-sm" id="ov-refresh-btn">立即刷新</button>
          </div>
        </div>
        <div class="grid-4">
          <div class="metric-box">
            <span class="metric-label">SoC 温度</span>
            <span class="metric-value">${tempVal > 0 ? tempVal.toFixed(1) + "°C" : "--"}</span>
            <span class="metric-sub">CPU ${Number(h.cpu_pct || 0).toFixed(1)}%</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">Linux 内存</span>
            <span class="metric-value">${Number(h.ram_pct || 0).toFixed(0)}%</span>
            <span class="metric-sub">${esc(h.ram_str || "-/-")}</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">NPU / CMM 显存</span>
            <span class="metric-value">${Number(h.cmm_pct || 0).toFixed(0)}%</span>
            <span class="metric-sub">${esc(h.cmm_str || "-/-")}</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">局域网地址</span>
            <span class="metric-value mono" style="font-size:16px;">${esc((h.wlan_ip && h.wlan_ip !== "-") ? h.wlan_ip : location.hostname)}</span>
            <span class="metric-sub">后台端口 ${esc((st.web && st.web.port) || 8088)}</span>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>核心服务运行状态</h3>
        <div class="grid-4">
          <div class="metric-box">
            <span class="metric-label">Home Assistant</span>
            <span class="metric-value">${ha.connected ? "在线" : "未就绪"}</span>
            <span class="metric-sub">${esc(ha.mode || "-")} · ${esc(ha.entity_count || 0)} 实体</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">语音与唤醒</span>
            <span class="metric-value">${wk.running ? "监听中" : (wk.enabled ? "已暂停" : "已关闭")}</span>
            <span class="metric-sub">ASR: ${esc(vc.asr_mode || "-")}</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">视觉空间感知</span>
            <span class="metric-value">${vis.active ? (Number(vis.fps || 0).toFixed(1) + " FPS") : esc(vis.mode || "idle")}</span>
            <span class="metric-sub">今日 VLM ${esc(ai.calls_today || 0)} / ${esc(ai.daily_budget || 0)}</span>
          </div>
          <div class="metric-box">
            <span class="metric-label">对话/多模态模型</span>
            <span class="metric-value" style="font-size:15px;">${ai.configured ? "已就绪" : "未配置"} · ${esc(ai.protocol === "chat_completions" ? "http" : "o5-realtime")}</span>
            <span class="metric-sub">${esc(ai.model || "-")} (${esc(ai.auth_mode || "-")}) · ${esc(ai.realtime_state || "idle")}</span>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h3>设备快捷控制</h3>
          <div class="chip-row">
            <button type="button" class="btn ${dev.privacy_mode ? "btn-danger" : "btn-secondary"} btn-sm" data-act="toggle_privacy">
              ${dev.privacy_mode ? "隐私模式: 已开启 (点击恢复)" : "开启隐私模式"}
            </button>
            <button type="button" class="btn btn-secondary btn-sm" data-act="refresh_ha">同步 HA 状态</button>
            <button type="button" class="btn btn-secondary btn-sm" data-act="manual_vlm_review">VLM 客厅复核</button>
            <button type="button" class="btn btn-secondary btn-sm" data-act="restart_wake_listener">重启唤醒监听</button>
            <button type="button" class="btn btn-secondary btn-sm" data-act="${dev.screen_awake ? "enter_standby" : "wake_screen"}">
              ${dev.screen_awake ? "息屏待机" : "唤醒屏幕"}
            </button>
          </div>
          <div class="field">
            <label>设备补光灯亮度 (当前 ${esc(dev.fill_light_duty || 0)}%)</label>
            <div class="chip-row">
              <button type="button" class="btn ${dev.fill_light_duty === 0 ? "btn-primary" : "btn-secondary"} btn-sm" data-light="0">关闭 (0%)</button>
              <button type="button" class="btn ${dev.fill_light_duty > 0 && dev.fill_light_duty <= 50 ? "btn-primary" : "btn-secondary"} btn-sm" data-light="25">柔光 (25%)</button>
              <button type="button" class="btn ${dev.fill_light_duty > 50 ? "btn-primary" : "btn-secondary"} btn-sm" data-light="80">高亮 (80%)</button>
            </div>
          </div>
        </div>

        <div class="card">
          <h3>服务连通性一键诊断</h3>
          <div class="chip-row">
            <button type="button" class="btn btn-secondary btn-sm" data-diag="ha">测试 HA 连接</button>
            <button type="button" class="btn btn-secondary btn-sm" data-diag="asr">测试 SenseVoice ASR</button>
            <button type="button" class="btn btn-secondary btn-sm" data-diag="llm">测试 MiniCPM 模型</button>
            <button type="button" class="btn btn-secondary btn-sm" data-diag="realtime">测试 o5 握手</button>
          </div>
          <div class="stack-sm">
            <div><span class="text-xs muted">Home Assistant：</span>${renderDiagResult("ha")}</div>
            <div><span class="text-xs muted">语音识别 ASR：</span>${renderDiagResult("asr")}</div>
            <div><span class="text-xs muted">对话大模型：</span>${renderDiagResult("llm")}</div>
            <div><span class="text-xs muted">o5 Realtime 握手：</span>${renderDiagResult("realtime")}</div>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>最近运行日志与告警</h3>
        <div class="stack-sm">${alertsHtml}</div>
      </div>
    `;

    $("ov-refresh-btn").addEventListener("click", () => refreshStatus());
    root.querySelectorAll("[data-act]").forEach((btn) => {
      btn.addEventListener("click", () => runDeviceAction({ action: btn.dataset.act }));
    });
    root.querySelectorAll("[data-light]").forEach((btn) => {
      btn.addEventListener("click", () => runDeviceAction({ action: "set_fill_light", duty: Number(btn.dataset.light) }));
    });
    root.querySelectorAll("[data-diag]").forEach((btn) => {
      btn.addEventListener("click", () => runDiagnostic(btn.dataset.diag));
    });
  }

  // ---------------- Tab 2: AI / LLM ----------------
  function renderAiTab() {
    const root = $("tab-ai");
    const ai = state.draft.ai || (state.draft.ai = {});
    const caps = ai.capabilities || (ai.capabilities = {
      multi_image: true,
      max_frames: 3,
      json_mode: "prompt",
      max_tokens: 350,
      max_tokens_field: "max_tokens",
      temperature: 0.2
    });
    const rt = ai.realtime || (ai.realtime = {
      enabled: true,
      mode: "full_duplex",
      omni_mode: "video",
      input_mode: "fc_duplex",
      protocol_version: "5",
      voice: "builtin:zh-female-calm.wav",
      echo_mode: "auto",
      input_volume: 1.0,
      output_volume: 0.65,
      mic_gate_while_playing: false,
      allow_barge_in: true,
      gate_tail_ms: 200,
      idle_timeout_s: 25,
      max_session_s: 180,
      enable_video: true,
      video_jpeg_quality: 60,
      fallback_to_legacy_voice: true,
      system_prompt: ""
    });
    const protocol = ai.protocol || "o5_realtime";
    const tempVal = (caps.temperature === null || caps.temperature === undefined) ? "" : caps.temperature;
    const authMode = state.meta.auth_mode || "";
    const account = state.meta.account || "";
    const keyConfigured = Boolean(state.secretStatus["ai.api_key"]?.configured);
    const authBanner = (authMode === "modelbest_devsig" && !keyConfigured)
      ? `<div class="diag-box ok">当前正在使用板载 ModelBest 设备签名鉴权 (devsig)${account ? " · 绑定账号: " + esc(account) : ""}。o5 Realtime 握手将按每次连接生成 RFC 9421 单次签名；若使用 o5gw 或账号专属 Key 请在下方填写 API Key 切换 Bearer。</div>`
      : (keyConfigured
          ? '<div class="diag-box">当前使用自定义 Bearer API Key 鉴权（o5 握手将仅携带 Authorization: Bearer，不附加设备签名）。如需切回板载 ModelBest 设备绑定签名，点击下方「清空」后保存。</div>'
          : '<div class="diag-box muted">尚未配置 API Key；若设备已绑定 ModelBest 账号则自动回退 devsig 签名，否则需填写个人 API Key 才能连接 o5 Realtime。</div>');

    root.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div>
            <h3>多模态对话与视觉大模型 (o5 Realtime / OpenAI 兼容)</h3>
            <p class="text-xs muted">默认全切 MiniCPM-o-5.5 实时全模态对话；保留 chat_completions 作为局域网/旧接口高级兼容回退</p>
          </div>
          <div class="chip-row">
            <button type="button" class="btn btn-secondary btn-sm" id="ai-test-btn">测试当前模型参数</button>
            <button type="button" class="btn btn-secondary btn-sm" id="ai-test-realtime-btn">测试 o5 握手</button>
          </div>
        </div>
        ${authBanner}
        <div class="grid-2">
          <div class="field">
            <label for="ai-protocol">协议模式 (ai.protocol)</label>
            <select id="ai-protocol">
              <option value="o5_realtime" ${protocol === "o5_realtime" ? "selected" : ""}>o5_realtime — WebSocket 全模态实时（推荐/默认）</option>
              <option value="chat_completions" ${protocol === "chat_completions" ? "selected" : ""}>chat_completions — OpenAI HTTP 兼容（高级回退）</option>
            </select>
          </div>
          <div class="field">
            <label for="ai-realtime-url">Realtime 端点 (ai.realtime_url)</label>
            <div class="field-row">
              <input id="ai-realtime-url" type="text" value="${esc(ai.realtime_url || "wss://api.modelbest.cn/v1/realtime")}" placeholder="wss://api.modelbest.cn/v1/realtime" />
              <button type="button" class="btn btn-secondary btn-sm" id="ai-realtime-official">ModelBest 官方</button>
            </div>
          </div>
        </div>
        <div class="field">
          <label>接口预设快捷填入</label>
          <div class="chip-row">
            <button type="button" class="btn btn-secondary btn-sm" data-aibase="https://api.modelbest.cn/v1">ModelBest 官方</button>
            <button type="button" class="btn btn-secondary btn-sm" data-aibase="http://192.168.9.57:11434/v1">局域网 Ollama</button>
            <button type="button" class="btn btn-secondary btn-sm" data-aibase="">清空地址 (自动绑定)</button>
          </div>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="ai-base">接口地址 (api_base)</label>
            <input id="ai-base" type="text" value="${esc(ai.api_base || "")}" placeholder="https://api.modelbest.cn/v1" />
          </div>
          ${renderSecretField({
            id: "ai-key",
            dotted: "ai.api_key",
            label: "API Key (可选)",
            emptyPlaceholder: "留空以自动使用板载设备绑定签名"
          })}
          <div class="field">
            <label for="ai-model">模型名称 (model)</label>
            <input id="ai-model" type="text" value="${esc(ai.model || "")}" placeholder="MiniCPM-o-5.5" />
            <div class="chip-row">
              <button type="button" class="btn btn-ghost btn-sm" data-aimodel="MiniCPM-o-5.5" data-aiprotocol="o5_realtime" data-airealtime="wss://api.modelbest.cn/v1/realtime">MiniCPM-o-5.5 (默认实时)</button>
              <button type="button" class="btn btn-ghost btn-sm" data-aimodel="MiniCPM-V-4.7-35B-A3B" data-aiprotocol="chat_completions">MiniCPM-V-4.7-35B-A3B (HTTP)</button>
              <button type="button" class="btn btn-ghost btn-sm" data-aimodel="MiniCPM-o-2.6" data-aiprotocol="chat_completions">MiniCPM-o-2.6 (HTTP)</button>
              <button type="button" class="btn btn-ghost btn-sm" data-aimodel="qwen2.5-vl" data-aiprotocol="chat_completions">qwen2.5-vl (局域网)</button>
            </div>
          </div>
          <div class="grid-2">
            <div class="field">
              <label for="ai-timeout">请求超时 (秒)</label>
              <input id="ai-timeout" type="number" step="0.5" min="2" max="120" value="${esc(ai.timeout_s ?? 12)}" />
            </div>
            <div class="field">
              <label for="ai-budget">每日 VLM 调用预算 (次)</label>
              <input id="ai-budget" type="number" step="1" min="0" max="10000" value="${esc(ai.daily_vlm_budget ?? 100)}" />
            </div>
            <div class="field">
              <label for="ai-reserve">低优任务预算保留比例 (budget_reserve_pct, 0~90)</label>
              <input id="ai-reserve" type="number" step="1" min="0" max="90" value="${esc(ai.budget_reserve_pct ?? 20)}" />
            </div>
            <div class="field">
              <label for="ai-max-tokens-field">最大输出字段 (max_tokens_field)</label>
              <select id="ai-max-tokens-field">
                <option value="max_tokens" ${caps.max_tokens_field === "max_tokens" ? "selected" : ""}>max_tokens</option>
                <option value="max_completion_tokens" ${caps.max_tokens_field === "max_completion_tokens" ? "selected" : ""}>max_completion_tokens</option>
              </select>
            </div>
          </div>
        </div>
        <div class="sub-card">
          <div class="card-head">
            <div>
              <h4>o5 实时语音与全模态对话 (ai.realtime)</h4>
              <p class="text-xs muted">1 秒音频 unit 时钟 · 16kHz 双工 AEC · 512×384 JPEG 隐私遮罩上行 · 空闲自动断连省额度</p>
            </div>
            <button type="button" class="btn btn-secondary btn-sm" id="ai-test-vision-btn">测试视觉输入 (probe_vision)</button>
          </div>
          <div class="grid-3">
            <label class="switch-line">
              <span><strong>启用实时语音对话 (enabled)</strong></span>
              <input id="ai-rt-enabled" type="checkbox" ${rt.enabled !== false ? "checked" : ""} />
            </label>
            <label class="switch-line">
              <span><strong>允许说话打断 (allow_barge_in)</strong></span>
              <input id="ai-rt-barge-in" type="checkbox" ${rt.allow_barge_in !== false ? "checked" : ""} />
            </label>
            <label class="switch-line">
              <span><strong>播放期半双工硬门控</strong></span>
              <input id="ai-rt-mic-gate" type="checkbox" ${rt.mic_gate_while_playing ? "checked" : ""} />
            </label>
            <label class="switch-line">
              <span><strong>启用视频帧上行 (enable_video)</strong></span>
              <input id="ai-rt-enable-video" type="checkbox" ${rt.enable_video !== false ? "checked" : ""} />
            </label>
            <label class="switch-line">
              <span><strong>失败自动降级传统语音</strong></span>
              <input id="ai-rt-fallback" type="checkbox" ${rt.fallback_to_legacy_voice !== false ? "checked" : ""} />
            </label>
            <div class="field">
              <label for="ai-rt-mode">会话模式 (mode)</label>
              <select id="ai-rt-mode">
                <option value="full_duplex" ${rt.mode !== "omni" ? "selected" : ""}>full_duplex — llama.cpp-omni 唯一支持（推荐）</option>
                <option value="omni" ${rt.mode === "omni" ? "selected" : ""}>omni — 旧配置兼容（保存/连接自动映射为 full_duplex）</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-omni-mode">交互模态 (omni_mode)</label>
              <select id="ai-rt-omni-mode">
                <option value="video" ${rt.omni_mode === "video" ? "selected" : ""}>video — 看+听+说</option>
                <option value="audio" ${rt.omni_mode === "audio" ? "selected" : ""}>audio — 仅听+说</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-input-mode">工具调用模式 (input_mode)</label>
              <select id="ai-rt-input-mode">
                <option value="fc_duplex" ${rt.input_mode === "fc_duplex" ? "selected" : ""}>fc_duplex — 支持 HA 工具调用</option>
                <option value="full_duplex" ${rt.input_mode === "full_duplex" ? "selected" : ""}>full_duplex — 纯对话</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-proto-ver">协议版本 (protocol_version)</label>
              <select id="ai-rt-proto-ver">
                <option value="5" ${String(rt.protocol_version) === "5" ? "selected" : ""}>5 — 当前</option>
                <option value="4" ${String(rt.protocol_version) === "4" ? "selected" : ""}>4 — 兼容</option>
                <option value="3" ${String(rt.protocol_version) === "3" ? "selected" : ""}>3 — 旧版</option>
                <option value="auto" ${String(rt.protocol_version) === "auto" ? "selected" : ""}>auto</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-audio-fmt">下行音频解码 (audio_output_format)</label>
              <select id="ai-rt-audio-fmt">
                <option value="auto" ${(rt.audio_output_format || "auto") === "auto" ? "selected" : ""}>auto — 自动识别 f32le/pcm16（推荐）</option>
                <option value="f32le" ${rt.audio_output_format === "f32le" ? "selected" : ""}>f32le — 24kHz float32 (MiniCPM-o-5.5)</option>
                <option value="pcm16" ${rt.audio_output_format === "pcm16" ? "selected" : ""}>pcm16 — 24kHz S16_LE</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-voice">音色 (voice)</label>
              <input id="ai-rt-voice" list="voice-ref-presets" type="text" value="${esc(rt.voice || "builtin:zh-female-calm.wav")}" placeholder="builtin:zh-female-calm.wav" />
              <datalist id="voice-ref-presets">
                <option value="builtin:zh-female-calm.wav"></option>
                <option value="builtin:ref_minicpm_signature_fix.wav"></option>
                <option value="builtin:zh-female-bright.wav"></option>
              </datalist>
            </div>
            <div class="field">
              <label for="ai-rt-echo-mode">回声消除模式 (echo_mode)</label>
              <select id="ai-rt-echo-mode">
                <option value="auto" ${rt.echo_mode === "auto" ? "selected" : ""}>auto — 优先硬件 VQE</option>
                <option value="hwref" ${rt.echo_mode === "hwref" ? "selected" : ""}>hwref — o5-hwref-capture</option>
                <option value="axfixed" ${rt.echo_mode === "axfixed" ? "selected" : ""}>axfixed — AX630C VQE</option>
                <option value="subband" ${rt.echo_mode === "subband" ? "selected" : ""}>subband — 子带抑制</option>
                <option value="half_duplex" ${rt.echo_mode === "half_duplex" ? "selected" : ""}>half_duplex — 半双工兜底</option>
                <option value="gate" ${rt.echo_mode === "gate" ? "selected" : ""}>gate — 硬门控</option>
                <option value="off" ${rt.echo_mode === "off" ? "selected" : ""}>off</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-rt-output-vol">扬声器音量 (output_volume, 0~1.0)</label>
              <input id="ai-rt-output-vol" type="number" step="0.05" min="0" max="1" value="${esc(rt.output_volume ?? 0.65)}" />
            </div>
            <div class="field">
              <label for="ai-rt-input-vol">麦克风输入增益 (input_volume)</label>
              <input id="ai-rt-input-vol" type="number" step="0.05" min="0" max="1" value="${esc(rt.input_volume ?? 1.0)}" />
            </div>
            <div class="field">
              <label for="ai-rt-gate-tail">播放门控尾沿 (gate_tail_ms)</label>
              <input id="ai-rt-gate-tail" type="number" step="10" min="0" max="5000" value="${esc(rt.gate_tail_ms ?? 200)}" />
            </div>
            <div class="field">
              <label for="ai-rt-jpeg-quality">视频上行质量 (jpeg_quality, 30~85)</label>
              <input id="ai-rt-jpeg-quality" type="number" step="1" min="30" max="85" value="${esc(rt.video_jpeg_quality ?? 60)}" />
            </div>
            <div class="field">
              <label for="ai-rt-idle-timeout">空闲自动断开秒数 (idle_timeout_s)</label>
              <input id="ai-rt-idle-timeout" type="number" step="1" min="1" max="3600" value="${esc(rt.idle_timeout_s ?? 25)}" />
            </div>
            <div class="field">
              <label for="ai-rt-max-session">单次最长会话秒数 (max_session_s)</label>
              <input id="ai-rt-max-session" type="number" step="1" min="1" max="3600" value="${esc(rt.max_session_s ?? 180)}" />
            </div>
          </div>
          <div class="field">
            <label for="ai-rt-system-prompt">自定义系统提示词 (system_prompt，留空使用内置 PineaHome 角色)</label>
            <textarea id="ai-rt-system-prompt" rows="2" placeholder="留空使用内置客厅中控人格与工具调用提示">${esc(rt.system_prompt || "")}</textarea>
          </div>
        </div>
        <div class="sub-card">
          <div class="card-head">
            <div>
              <h4>多模态能力与请求体参数 (ai.capabilities)</h4>
              <p class="text-xs muted">控制多帧上传上限、JSON 输出模式、token 字段兼容与温度（留空则不发送 temperature）</p>
            </div>
          </div>
          <div class="grid-3">
            <label class="switch-line">
              <span><strong>允许多帧输入 (multi_image)</strong></span>
              <input id="ai-cap-multi" type="checkbox" ${caps.multi_image !== false ? "checked" : ""} />
            </label>
            <div class="field">
              <label for="ai-cap-frames">最多帧数 (max_frames)</label>
              <input id="ai-cap-frames" type="number" min="1" max="8" value="${esc(caps.max_frames ?? 3)}" />
            </div>
            <div class="field">
              <label for="ai-cap-json">JSON 模式 (json_mode)</label>
              <select id="ai-cap-json">
                <option value="prompt" ${caps.json_mode === "prompt" ? "selected" : ""}>prompt — 仅提示词要求 JSON</option>
                <option value="json_object" ${caps.json_mode === "json_object" ? "selected" : ""}>json_object — 携带 response_format</option>
              </select>
            </div>
            <div class="field">
              <label for="ai-cap-tokens">最大输出 token (max_tokens)</label>
              <input id="ai-cap-tokens" type="number" min="1" max="4096" value="${esc(caps.max_tokens ?? 350)}" />
            </div>
            <div class="field">
              <label for="ai-cap-temp">采样温度 temperature (留空为 null 不发送)</label>
              <input id="ai-cap-temp" type="number" step="0.05" min="0" max="2" value="${esc(tempVal)}" placeholder="留空不发送" />
            </div>
          </div>
        </div>
        <div>
          <div class="text-xs muted" style="margin-bottom:4px;">模型与 o5 握手连通性测试结果：</div>
          ${renderDiagResult("llm")}
          ${renderDiagResult("realtime")}
        </div>
      </div>
    `;

    wireSecretFields(root);
    const bindNum = (id, key, fallback) => {
      $(id).addEventListener("input", (e) => {
        const raw = e.target.value.trim();
        ai[key] = raw === "" ? fallback : Number(raw);
        markDirty();
      });
    };
    $("ai-protocol").addEventListener("change", (e) => { ai.protocol = e.target.value; markDirty(); });
    $("ai-realtime-url").addEventListener("input", (e) => { ai.realtime_url = e.target.value.trim(); markDirty(); });
    $("ai-realtime-official").addEventListener("click", () => {
      ai.realtime_url = "wss://api.modelbest.cn/v1/realtime";
      $("ai-realtime-url").value = ai.realtime_url;
      markDirty();
    });
    $("ai-base").addEventListener("input", (e) => { ai.api_base = e.target.value.trim(); markDirty(); });
    $("ai-model").addEventListener("input", (e) => { ai.model = e.target.value.trim(); markDirty(); });
    bindNum("ai-timeout", "timeout_s", 12);
    bindNum("ai-budget", "daily_vlm_budget", 100);
    bindNum("ai-reserve", "budget_reserve_pct", 20);
    $("ai-cap-multi").addEventListener("change", (e) => { caps.multi_image = e.target.checked; markDirty(); });
    $("ai-cap-frames").addEventListener("input", (e) => { caps.max_frames = Number(e.target.value || 1); markDirty(); });
    $("ai-cap-json").addEventListener("change", (e) => { caps.json_mode = e.target.value; markDirty(); });
    $("ai-cap-tokens").addEventListener("input", (e) => { caps.max_tokens = Number(e.target.value || 350); markDirty(); });
    $("ai-max-tokens-field").addEventListener("change", (e) => { caps.max_tokens_field = e.target.value; markDirty(); });
    $("ai-cap-temp").addEventListener("input", (e) => {
      const raw = e.target.value.trim();
      caps.temperature = raw === "" ? null : Number(raw);
      markDirty();
    });
    // Realtime card bindings
    $("ai-rt-enabled").addEventListener("change", (e) => { rt.enabled = e.target.checked; markDirty(); });
    $("ai-rt-barge-in").addEventListener("change", (e) => { rt.allow_barge_in = e.target.checked; markDirty(); });
    $("ai-rt-mic-gate").addEventListener("change", (e) => { rt.mic_gate_while_playing = e.target.checked; markDirty(); });
    $("ai-rt-enable-video").addEventListener("change", (e) => { rt.enable_video = e.target.checked; markDirty(); });
    $("ai-rt-fallback").addEventListener("change", (e) => { rt.fallback_to_legacy_voice = e.target.checked; markDirty(); });
    $("ai-rt-omni-mode").addEventListener("change", (e) => { rt.omni_mode = e.target.value; markDirty(); });
    $("ai-rt-mode").addEventListener("change", (e) => { rt.mode = e.target.value; markDirty(); });
    $("ai-rt-input-mode").addEventListener("change", (e) => { rt.input_mode = e.target.value; markDirty(); });
    $("ai-rt-proto-ver").addEventListener("change", (e) => { rt.protocol_version = e.target.value; markDirty(); });
    $("ai-rt-audio-fmt").addEventListener("change", (e) => { rt.audio_output_format = e.target.value; markDirty(); });
    $("ai-rt-voice").addEventListener("input", (e) => { rt.voice = e.target.value.trim(); markDirty(); });
    $("ai-rt-echo-mode").addEventListener("change", (e) => { rt.echo_mode = e.target.value; markDirty(); });
    $("ai-rt-output-vol").addEventListener("input", (e) => { rt.output_volume = Number(e.target.value || 0); markDirty(); });
    $("ai-rt-input-vol").addEventListener("input", (e) => { rt.input_volume = Number(e.target.value || 0); markDirty(); });
    $("ai-rt-gate-tail").addEventListener("input", (e) => { rt.gate_tail_ms = Number(e.target.value || 0); markDirty(); });
    $("ai-rt-jpeg-quality").addEventListener("input", (e) => { rt.video_jpeg_quality = Number(e.target.value || 60); markDirty(); });
    $("ai-rt-idle-timeout").addEventListener("input", (e) => { rt.idle_timeout_s = Number(e.target.value || 25); markDirty(); });
    $("ai-rt-max-session").addEventListener("input", (e) => { rt.max_session_s = Number(e.target.value || 180); markDirty(); });
    $("ai-rt-system-prompt").addEventListener("input", (e) => { rt.system_prompt = e.target.value; markDirty(); });

    root.querySelectorAll("[data-aibase]").forEach((b) => b.addEventListener("click", () => {
      state.draft.ai.api_base = b.dataset.aibase;
      $("ai-base").value = b.dataset.aibase;
      markDirty();
    }));
    root.querySelectorAll("[data-aimodel]").forEach((b) => b.addEventListener("click", () => {
      state.draft.ai.model = b.dataset.aimodel;
      $("ai-model").value = b.dataset.aimodel;
      if (b.dataset.aiprotocol) {
        state.draft.ai.protocol = b.dataset.aiprotocol;
        $("ai-protocol").value = b.dataset.aiprotocol;
      }
      if (b.dataset.airealtime) {
        state.draft.ai.realtime_url = b.dataset.airealtime;
        $("ai-realtime-url").value = b.dataset.airealtime;
      }
      markDirty();
    }));
    $("ai-test-btn").addEventListener("click", () => runDiagnostic("llm"));
    $("ai-test-realtime-btn").addEventListener("click", () => runDiagnostic("realtime"));
    $("ai-test-vision-btn").addEventListener("click", () => runDiagnostic("llm", { probe_vision: true }));
  }

  // ---------------- Tab 3: Voice / ASR / Wake / TTS ----------------
  function renderVoiceTab() {
    const root = $("tab-voice");
    const v = state.draft.voice || {};
    const wk = v.wake_word || (v.wake_word = { enabled: false, threshold: 0.18, cooldown_s: 2.0, keywords: [] });
    const kws = Array.isArray(wk.keywords) ? wk.keywords : [];
    const localModels = (state.meta && state.meta.local_models) || [];

    const kwRows = kws.map((kw, idx) => `
      <tr>
        <td><input type="text" data-kw-text="${idx}" value="${esc(kw.text || "")}" placeholder="你好松果" /></td>
        <td><input type="text" class="mono" data-kw-py="${idx}" value="${esc(kw.pinyin || "")}" placeholder="ni3 hao3 song1 guo3" /></td>
        <td style="width:76px;"><button type="button" class="btn btn-ghost btn-sm" data-kw-del="${idx}">删除</button></td>
      </tr>
    `).join("");

    root.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div>
            <h3>语音识别 (ASR) 与录音参数</h3>
            <p class="text-xs muted">推荐使用 lan 模式：设备 NPU 仅响应唤醒词，唤醒后整句走局域网 SenseVoice 高精度识别</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="voice-test-asr">测试 ASR 服务</button>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="v-asr-mode">语音识别路由模式 (asr_mode)</label>
            <select id="v-asr-mode">
              <option value="lan" ${v.asr_mode === "lan" ? "selected" : ""}>lan — 推荐：仅局域网 SenseVoice</option>
              <option value="auto" ${v.asr_mode === "auto" ? "selected" : ""}>auto — SenseVoice 优先，失败回退离线 KWS</option>
              <option value="offline_first" ${v.asr_mode === "offline_first" ? "selected" : ""}>offline_first — 离线指令优先</option>
              <option value="offline" ${v.asr_mode === "offline" ? "selected" : ""}>offline — 纯本机离线命令词</option>
            </select>
          </div>
          <div class="field">
            <label for="v-asr-url">局域网 ASR 地址 (asr_url)</label>
            <input id="v-asr-url" type="text" value="${esc(v.asr_url || "")}" placeholder="http://192.168.9.57:9991/v1" />
          </div>
          <div class="field">
            <label for="v-asr-model">ASR 模型标识 (asr_model)</label>
            <input id="v-asr-model" type="text" value="${esc(v.asr_model || "sensevoice")}" />
          </div>
          ${renderSecretField({
            id: "v-asr-key",
            dotted: "voice.asr_api_key",
            label: "ASR API Key (可选)",
            emptyPlaceholder: "局域网无鉴权可留空"
          })}
          <div class="field">
            <label for="v-off-model">本机 NPU 声学模型路径 (${state.meta.offline_model_exists ? "文件存在" : "未在本地检测到"})</label>
            <input id="v-off-model" list="local-mud-list" type="text" value="${esc(v.offline_model || "")}" />
            <datalist id="local-mud-list">
              ${localModels.map((m) => `<option value="${esc(m)}"></option>`).join("")}
            </datalist>
          </div>
          <div class="field">
            <label for="v-off-th">离线指令置信阈值 (${esc(v.offline_threshold ?? 0.3)})</label>
            <input id="v-off-th" type="number" step="0.01" min="0.05" max="1" value="${esc(v.offline_threshold ?? 0.3)}" />
          </div>
        </div>
        <div>
          ${renderDiagResult("asr")}
        </div>
        <div class="grid-4">
          <div class="field">
            <label for="v-gain">麦克风数字增益: <span id="v-gain-val">${esc(v.mic_dig_gain ?? 36)}</span></label>
            <input id="v-gain" type="range" min="0" max="120" step="1" value="${esc(v.mic_dig_gain ?? 36)}" />
          </div>
          <div class="field">
            <label for="v-rec-max">最长录音 (秒)</label>
            <input id="v-rec-max" type="number" step="0.5" min="2" max="20" value="${esc(v.record_max_s ?? 6)}" />
          </div>
          <div class="field">
            <label for="v-sil-stop">静音自动停止 (秒)</label>
            <input id="v-sil-stop" type="number" step="0.1" min="0.3" max="5" value="${esc(v.silence_stop_s ?? 1.2)}" />
          </div>
          <div class="field">
            <label for="v-sil-db">静音阈值 (dBFS)</label>
            <input id="v-sil-db" type="number" step="1" min="-60" max="-10" value="${esc(v.silence_threshold_db ?? -42)}" />
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>离线语音唤醒 (独立子进程 KWS)</h3>
            <p class="text-xs muted">唤醒词需匹配带声调全拼 (ni3 hao3 song1 guo3)；保存后将在后台平滑重启唤醒进程</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="wk-add-btn">+ 添加唤醒词</button>
        </div>
        <div class="grid-3">
          <label class="switch-line">
            <span><strong>启用语音唤醒</strong></span>
            <input id="wk-enabled" type="checkbox" ${wk.enabled ? "checked" : ""} />
          </label>
          <div class="field">
            <label for="wk-th">唤醒灵敏阈值: <span id="wk-th-val">${Number(wk.threshold ?? 0.18).toFixed(2)}</span> (越低越灵敏)</label>
            <input id="wk-th" type="range" min="0.05" max="0.60" step="0.01" value="${esc(wk.threshold ?? 0.18)}" />
          </div>
          <div class="field">
            <label for="wk-cd">触发冷却时间 (秒)</label>
            <input id="wk-cd" type="number" step="0.5" min="0.5" max="30" value="${esc(wk.cooldown_s ?? 2.0)}" />
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>显示文本 (如：你好松果)</th><th>带声调拼音 (空格分隔)</th><th>操作</th></tr>
            </thead>
            <tbody>${kwRows || '<tr><td colspan="3" class="muted text-xs">暂无唤醒词，将回退内置默认词条</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>TTS 语音播报与本机扬声器</h3>
            <p class="text-xs muted">支持本机静态 WAV（离线零延迟）、VoxCPM2 实时合成、aplay 提示音与 HA 音箱告警</p>
          </div>
          <div class="chip-row">
            <select id="tts-static-prompt" style="max-width:170px;">
              <option value="welcome_home">welcome_home</option>
              <option value="auto_leave">auto_leave</option>
              <option value="auto_leave_warning">auto_leave_warning</option>
              <option value="mode_guard_on">mode_guard_on</option>
              <option value="mode_guard_off">mode_guard_off</option>
              <option value="pet_on_sofa">pet_on_sofa</option>
              <option value="leave_audit">leave_audit</option>
              <option value="fall_guard">fall_guard</option>
            </select>
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-static">试听静态WAV</button>
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-voxcpm-probe">探测VoxCPM2</button>
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-voxcpm-play">试听VoxCPM2</button>
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-local">播放本机提示音</button>
            <button type="button" class="btn btn-secondary btn-sm" id="tts-test-ha">播报音箱测试句</button>
          </div>
        </div>
        <div class="grid-3">
          <label class="switch-line">
            <span><strong>启用本机扬声器 (local_speaker_enabled)</strong></span>
            <input id="v-local-speaker" type="checkbox" ${v.local_speaker_enabled !== false ? "checked" : ""} />
          </label>
          <div class="field">
            <label for="v-speaker-gain">本机扬声器数字增益: <span id="v-speaker-gain-val">${esc(v.local_speaker_gain ?? 45)}</span> / 90</label>
            <input id="v-speaker-gain" type="range" min="0" max="90" step="1" value="${esc(v.local_speaker_gain ?? 45)}" />
          </div>
          <div class="field">
            <label for="v-guard-prompt-mode">守护提示音模式 (guard_prompt_mode)</label>
            <select id="v-guard-prompt-mode">
              <option value="static_wav" ${(v.guard_prompt_mode || "static_wav") === "static_wav" ? "selected" : ""}>static_wav — 静态 WAV 优先（推荐）</option>
              <option value="voxcpm2" ${v.guard_prompt_mode === "voxcpm2" ? "selected" : ""}>voxcpm2 — 云端实时合成</option>
              <option value="ha_speaker" ${v.guard_prompt_mode === "ha_speaker" ? "selected" : ""}>ha_speaker — HA 小爱音箱</option>
              <option value="off" ${v.guard_prompt_mode === "off" ? "selected" : ""}>off — 关闭守护语音</option>
            </select>
          </div>
          <label class="switch-line">
            <span><strong>动态文案回退 VoxCPM2</strong></span>
            <input id="v-voxcpm-fallback" type="checkbox" ${v.voxcpm_dynamic_fallback !== false ? "checked" : ""} />
          </label>
          <div class="field">
            <label for="v-tts-ref-audio">统一参考音色 (tts_ref_audio)</label>
            <input id="v-tts-ref-audio" list="voice-ref-presets" type="text" value="${esc(v.tts_ref_audio || "builtin:zh-female-calm.wav")}" placeholder="builtin:zh-female-calm.wav" />
          </div>
          <div class="field">
            <label for="v-audio-assets-dir">静态音频目录 (audio_assets_dir)</label>
            <input id="v-audio-assets-dir" type="text" value="${esc(v.audio_assets_dir || "assets/audio")}" placeholder="assets/audio" />
          </div>
          <div class="field">
            <label for="v-duplex-route">hwref 路由 (duplex.hwref_route, 0~4)</label>
            <input id="v-duplex-route" type="number" min="0" max="4" step="1" value="${esc(((v.duplex || {}).hwref_route) ?? 3)}" />
          </div>
          <div class="field">
            <label for="v-duplex-play-rate">hwref 播放采样率 (hwref_play_rate)</label>
            <select id="v-duplex-play-rate">
              <option value="48000" ${Number(((v.duplex || {}).hwref_play_rate) ?? 48000) === 48000 ? "selected" : ""}>48000 Hz（与官方一致）</option>
              <option value="24000" ${Number(((v.duplex || {}).hwref_play_rate) ?? 48000) === 24000 ? "selected" : ""}>24000 Hz</option>
              <option value="16000" ${Number(((v.duplex || {}).hwref_play_rate) ?? 48000) === 16000 ? "selected" : ""}>16000 Hz</option>
            </select>
          </div>
          <div class="field">
            <label for="v-speaker">播报音箱实体 (speaker_entity)</label>
            <div class="field-row">
              <input id="v-speaker" type="text" value="${esc(v.speaker_entity || "")}" />
              <button type="button" class="btn btn-secondary btn-sm" id="v-speaker-pick">选择</button>
            </div>
          </div>
          <div class="field">
            <label for="v-tts-svc">TTS 服务 (tts_service)</label>
            <input id="v-tts-svc" type="text" value="${esc(v.tts_service || "tts.cloud_say")}" />
          </div>
          <label class="switch-line">
            <span><strong>告警优先音箱播报</strong></span>
            <input id="v-pref-ha" type="checkbox" ${v.prefer_ha_speaker_for_alerts ? "checked" : ""} />
          </label>
        </div>
        ${state.diagResults.tts ? '<div>' + renderDiagResult("tts") + "</div>" : ""}
      </div>
    `;

    wireSecretFields(root);
    $("v-asr-mode").addEventListener("change", (e) => { v.asr_mode = e.target.value; markDirty(); });
    $("v-asr-url").addEventListener("input", (e) => { v.asr_url = e.target.value.trim(); markDirty(); });
    $("v-asr-model").addEventListener("input", (e) => { v.asr_model = e.target.value.trim(); markDirty(); });
    $("v-off-model").addEventListener("input", (e) => { v.offline_model = e.target.value.trim(); markDirty(); });
    $("v-off-th").addEventListener("input", (e) => { v.offline_threshold = Number(e.target.value || 0.3); markDirty(); });
    $("v-gain").addEventListener("input", (e) => {
      v.mic_dig_gain = Number(e.target.value);
      $("v-gain-val").textContent = String(v.mic_dig_gain);
      markDirty();
    });
    $("v-rec-max").addEventListener("input", (e) => { v.record_max_s = Number(e.target.value || 6); markDirty(); });
    $("v-sil-stop").addEventListener("input", (e) => { v.silence_stop_s = Number(e.target.value || 1.2); markDirty(); });
    $("v-sil-db").addEventListener("input", (e) => { v.silence_threshold_db = Number(e.target.value || -42); markDirty(); });

    $("wk-enabled").addEventListener("change", (e) => { wk.enabled = e.target.checked; markDirty(); });
    $("wk-th").addEventListener("input", (e) => {
      wk.threshold = Number(e.target.value);
      $("wk-th-val").textContent = wk.threshold.toFixed(2);
      markDirty();
    });
    $("wk-cd").addEventListener("input", (e) => { wk.cooldown_s = Number(e.target.value || 2); markDirty(); });
    $("wk-add-btn").addEventListener("click", () => {
      wk.keywords = kws.concat([{ text: "", pinyin: "" }]);
      markDirty();
      renderVoiceTab();
    });
    root.querySelectorAll("[data-kw-text]").forEach((inp) => {
      inp.addEventListener("input", () => {
        wk.keywords[Number(inp.dataset.kwText)].text = inp.value;
        markDirty();
      });
    });
    root.querySelectorAll("[data-kw-py]").forEach((inp) => {
      inp.addEventListener("input", () => {
        wk.keywords[Number(inp.dataset.kwPy)].pinyin = inp.value;
        markDirty();
      });
    });
    root.querySelectorAll("[data-kw-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        wk.keywords.splice(Number(btn.dataset.kwDel), 1);
        markDirty();
        renderVoiceTab();
      });
    });

    const dup = v.duplex || (v.duplex = { hwref_route: 3, hwref_play_rate: 48000 });
    $("v-local-speaker").addEventListener("change", (e) => { v.local_speaker_enabled = e.target.checked; markDirty(); });
    $("v-speaker-gain").addEventListener("input", (e) => {
      v.local_speaker_gain = Number(e.target.value);
      $("v-speaker-gain-val").textContent = String(v.local_speaker_gain);
      markDirty();
    });
    $("v-guard-prompt-mode").addEventListener("change", (e) => { v.guard_prompt_mode = e.target.value; markDirty(); });
    $("v-tts-ref-audio").addEventListener("input", (e) => { v.tts_ref_audio = e.target.value.trim(); markDirty(); });
    $("v-voxcpm-fallback").addEventListener("change", (e) => { v.voxcpm_dynamic_fallback = e.target.checked; markDirty(); });
    $("v-audio-assets-dir").addEventListener("input", (e) => { v.audio_assets_dir = e.target.value.trim(); markDirty(); });
    $("v-duplex-route").addEventListener("input", (e) => { dup.hwref_route = Number(e.target.value || 0); markDirty(); });
    $("v-duplex-play-rate").addEventListener("change", (e) => { dup.hwref_play_rate = Number(e.target.value || 48000); markDirty(); });
    $("v-speaker").addEventListener("input", (e) => { v.speaker_entity = e.target.value.trim(); markDirty(); });
    $("v-speaker-pick").addEventListener("click", () => {
      openEntityPicker("media_player", (ent) => {
        v.speaker_entity = ent.entity_id;
        markDirty();
        renderVoiceTab();
      });
    });
    $("v-tts-svc").addEventListener("input", (e) => { v.tts_service = e.target.value.trim(); markDirty(); });
    $("v-pref-ha").addEventListener("change", (e) => { v.prefer_ha_speaker_for_alerts = e.target.checked; markDirty(); });

    $("voice-test-asr").addEventListener("click", () => runDiagnostic("asr"));
    $("tts-test-static").addEventListener("click", () => runTtsTest("static_wav", { prompt_id: $("tts-static-prompt").value }));
    $("tts-test-voxcpm-probe").addEventListener("click", () => runTtsTest("voxcpm2_probe", { play: false }));
    $("tts-test-voxcpm-play").addEventListener("click", () => runTtsTest("voxcpm2_probe", { play: true }));
    $("tts-test-local").addEventListener("click", () => runTtsTest("local_tone"));
    $("tts-test-ha").addEventListener("click", () => runTtsTest("ha_speaker"));
  }

  // ---------------- Tab 4: HA & Protected Entities ----------------
  function renderHaTab() {
    const root = $("tab-ha");
    const ha = state.draft.home_assistant || {};
    const prot = Array.isArray(ha.protected_entities) ? ha.protected_entities : (ha.protected_entities = []);

    const protRows = prot.map((pat, idx) => `
      <div class="switch-line" style="background:#fff;">
        <span class="mono">${esc(pat)}</span>
        <button type="button" class="btn btn-ghost btn-sm" data-prot-del="${idx}">移除</button>
      </div>
    `).join("");

    root.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div>
            <h3>Home Assistant 连接配置</h3>
            <p class="text-xs muted">支持 WebSocket 实时订阅与 REST 轮询自动降级回退</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="ha-test-btn">测试 HA 连接</button>
        </div>
        <div class="grid-2">
          <div class="field">
            <label for="ha-url">Home Assistant 地址 (url)</label>
            <input id="ha-url" type="url" value="${esc(ha.url || "")}" placeholder="http://192.168.9.28:8123" />
          </div>
          ${renderSecretField({
            id: "ha-token",
            dotted: "home_assistant.token",
            label: "长效访问令牌 (token)",
            emptyPlaceholder: "在 HA 个人资料最底部创建长期访问令牌"
          })}
          <label class="switch-line">
            <span><strong>启用 WebSocket 实时推送</strong></span>
            <input id="ha-ws" type="checkbox" ${ha.ws_enabled !== false ? "checked" : ""} />
          </label>
          <div class="grid-2">
            <div class="field">
              <label for="ha-poll">轮询回退间隔 (秒)</label>
              <input id="ha-poll" type="number" step="0.5" min="1" max="120" value="${esc(ha.poll_interval_s ?? 5)}" />
            </div>
            <div class="field">
              <label for="ha-timeout">请求超时 (秒)</label>
              <input id="ha-timeout" type="number" step="0.5" min="1" max="60" value="${esc(ha.timeout_s ?? 4)}" />
            </div>
          </div>
          <div class="field">
            <label for="ha-notify">移动端通知服务 (notify_service)</label>
            <input id="ha-notify" type="text" value="${esc(ha.notify_service || "")}" placeholder="notify.mobile_app_phone" />
          </div>
        </div>
        <div>
          <div class="text-xs muted" style="margin-bottom:4px;">连接测试结果：</div>
          ${renderDiagResult("ha")}
        </div>
      </div>

      <div class="card card-warn">
        <div class="card-head">
          <div>
            <h3>关键供电设备硬保护 (protected_entities)</h3>
            <p class="text-xs muted">匹配以下通配符的实体将在 HA 客户端底层被拦截（禁止触控、语音、AI、场景与测试开关触发断电，仅允许读取功率等只读传感）。</p>
          </div>
          <button type="button" class="btn btn-amber btn-sm" id="prot-pick-btn">+ 从 HA 实体勾选添加</button>
        </div>
        <div class="field-row">
          <input id="prot-add-inp" type="text" class="mono" placeholder="输入通配符规则，例如 *cuco_cn_845634950_v3* 或 switch.server_plug" />
          <button type="button" class="btn btn-secondary btn-sm" id="prot-add-btn">添加规则</button>
        </div>
        <div class="grid-2">
          ${protRows || '<p class="text-xs muted">当前无供电保护规则。强烈建议保留 U300、UPS、HP800 等关键供电插座规则。</p>'}
        </div>
      </div>
    `;

    wireSecretFields(root);
    $("ha-url").addEventListener("input", (e) => { ha.url = e.target.value.trim(); markDirty(); });
    $("ha-ws").addEventListener("change", (e) => { ha.ws_enabled = e.target.checked; markDirty(); });
    $("ha-poll").addEventListener("input", (e) => { ha.poll_interval_s = Number(e.target.value || 5); markDirty(); });
    $("ha-timeout").addEventListener("input", (e) => { ha.timeout_s = Number(e.target.value || 4); markDirty(); });
    $("ha-notify").addEventListener("input", (e) => { ha.notify_service = e.target.value.trim(); markDirty(); });
    $("ha-test-btn").addEventListener("click", () => runDiagnostic("ha"));

    $("prot-add-btn").addEventListener("click", () => {
      const val = $("prot-add-inp").value.trim();
      if (!val) return;
      if (!prot.includes(val)) {
        prot.push(val);
        markDirty();
        renderHaTab();
      }
    });
    $("prot-pick-btn").addEventListener("click", () => {
      openEntityPicker("", (ent) => {
        if (!prot.includes(ent.entity_id)) {
          prot.push(ent.entity_id);
          markDirty();
          renderHaTab();
        }
      });
    });
    root.querySelectorAll("[data-prot-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        prot.splice(Number(btn.dataset.protDel), 1);
        markDirty();
        renderHaTab();
      });
    });
  }

  // ---------------- Tab 5: Rooms, Devices & Scenes ----------------
  function renderRoomsTab() {
    const root = $("tab-rooms");
    const rooms = state.draft.rooms || (state.draft.rooms = []);
    const scenes = state.draft.scenes || (state.draft.scenes = []);
    if (state.activeRoomIdx >= rooms.length) state.activeRoomIdx = Math.max(0, rooms.length - 1);
    const room = rooms[state.activeRoomIdx];

    const roomTabsHtml = rooms.map((r, idx) => `
      <button type="button" class="btn ${idx === state.activeRoomIdx ? "btn-primary" : "btn-secondary"} btn-sm" data-room-sel="${idx}">
        ${esc(r.name || r.id || ("房间 " + (idx + 1)))} (${(r.devices || []).length})
      </button>
    `).join("");

    const devicesHtml = room ? (room.devices || []).map((dev, didx) => {
      const prot = isProtectedEntity(dev.entity_id);
      const typeOpts = DEVICE_TYPES.map(([val, lbl]) =>
        `<option value="${val}" ${dev.type === val ? "selected" : ""}>${esc(lbl)}</option>`
      ).join("");
      return `
        <div class="sub-card">
          <div class="card-head">
            <div class="chip-row">
              <strong>设备 #${didx + 1}</strong>
              ${didx === 0 ? '<span class="pill pill-teal">桌面主控大卡</span>' : ""}
              ${prot ? '<span class="pill pill-amber">受保护实体 (仅只读/拦截开关)</span>' : ""}
            </div>
            <div class="chip-row">
              <button type="button" class="btn btn-ghost btn-sm" data-dev-up="${didx}" ${didx === 0 ? "disabled" : ""}>上移</button>
              <button type="button" class="btn btn-ghost btn-sm" data-dev-dn="${didx}" ${didx === (room.devices.length - 1) ? "disabled" : ""}>下移</button>
              <button type="button" class="btn btn-ghost btn-sm" data-dev-del="${didx}">删除</button>
            </div>
          </div>
          <div class="grid-4">
            <div class="field">
              <label>HA 实体 ID</label>
              <div class="field-row">
                <input type="text" class="mono" data-dev-eid="${didx}" value="${esc(dev.entity_id || "")}" />
                <button type="button" class="btn btn-secondary btn-sm" data-dev-pick="${didx}">选择</button>
              </div>
            </div>
            <div class="field">
              <label>显示名称</label>
              <input type="text" data-dev-name="${didx}" value="${esc(dev.name || "")}" />
            </div>
            <div class="field">
              <label>卡片类型</label>
              <select data-dev-type="${didx}">${typeOpts}</select>
            </div>
            <div class="field">
              <label>语音别名 (逗号分隔)</label>
              <input type="text" data-dev-alias="${didx}" value="${esc((dev.aliases || []).join(", "))}" placeholder="客厅灯, 主灯" />
            </div>
          </div>
        </div>
      `;
    }).join("") : '<p class="muted">暂无房间，请先添加一个房间。</p>';

    const scenesHtml = scenes.map((sc, sidx) => {
      const accentOpts = ACCENT_OPTIONS.map(([val, lbl]) =>
        `<option value="${val}" ${sc.accent === val ? "selected" : ""}>${esc(lbl)}</option>`
      ).join("");
      const acts = Array.isArray(sc.actions) ? sc.actions : [];
      const actsHtml = acts.map((act, aidx) => {
        const svcVal = `${act.domain || "light"}.${act.service || "turn_on"}`;
        const isOn = svcVal === "light.turn_on";
        const isOff = svcVal === "light.turn_off";
        return `
          <div class="grid-4" style="align-items:end;padding-top:6px;border-top:1px dashed var(--border,#e5e0d5);">
            <label class="switch-line" style="margin:0;">
              <input type="checkbox" data-sc-act-en="${sidx}:${aidx}" ${act.enabled !== false ? "checked" : ""} />
              <span>启用动作 #${aidx + 1}</span>
            </label>
            <div class="field">
              <label>服务</label>
              <select data-sc-act-svc="${sidx}:${aidx}">
                <option value="light.turn_on" ${isOn ? "selected" : ""}>light.turn_on (开灯)</option>
                <option value="light.turn_off" ${isOff ? "selected" : ""}>light.turn_off (关灯)</option>
                ${!isOn && !isOff ? `<option value="${esc(svcVal)}" selected>${esc(svcVal)}</option>` : ""}
              </select>
            </div>
            <div class="field">
              <label>目标实体 ID</label>
              <div class="field-row">
                <input type="text" class="mono" data-sc-act-eid="${sidx}:${aidx}" value="${esc(act.entity_id || "")}" placeholder="light.xxx" />
                <button type="button" class="btn btn-secondary btn-sm" data-sc-act-pick="${sidx}:${aidx}">选择</button>
              </div>
            </div>
            <div class="field">
              <label>标签</label>
              <div class="field-row">
                <input type="text" data-sc-act-name="${sidx}:${aidx}" value="${esc(act.name || "")}" placeholder="沙发灯" />
                <button type="button" class="btn btn-ghost btn-sm" data-sc-act-del="${sidx}:${aidx}">删</button>
              </div>
            </div>
          </div>
        `;
      }).join("");
      const triggerDisabled = state.status && state.status.standalone ? "disabled" : "";
      return `
        <div class="sub-card">
          <div class="card-head">
            <strong>场景 #${sidx + 1} · ${esc(sc.name || sc.id || "")}</strong>
            <div class="chip-row">
              <button type="button" class="btn btn-secondary btn-sm" data-sc-trigger="${sidx}" ${triggerDisabled}>立即触发</button>
              <button type="button" class="btn btn-ghost btn-sm" data-sc-act-add="${sidx}">+ 绑定动作</button>
              <button type="button" class="btn btn-ghost btn-sm" data-sc-up="${sidx}" ${sidx === 0 ? "disabled" : ""}>上移</button>
              <button type="button" class="btn btn-ghost btn-sm" data-sc-del="${sidx}">删除</button>
            </div>
          </div>
          <div class="grid-4">
            <div class="field">
              <label>HA 场景 ID</label>
              <div class="field-row">
                <input type="text" class="mono" data-sc-id="${sidx}" value="${esc(sc.id || "")}" placeholder="scene.home_welcome" />
                <button type="button" class="btn btn-secondary btn-sm" data-sc-pick="${sidx}">选择</button>
              </div>
            </div>
            <div class="field">
              <label>按钮名称</label>
              <input type="text" data-sc-name="${sidx}" value="${esc(sc.name || "")}" />
            </div>
            <div class="field">
              <label>语音别名 (逗号分隔)</label>
              <input type="text" data-sc-alias="${sidx}" value="${esc((sc.aliases || []).join(", "))}" />
            </div>
            <div class="field">
              <label>卡片色标</label>
              <select data-sc-acc="${sidx}">${accentOpts}</select>
            </div>
          </div>
          ${actsHtml}
        </div>
      `;
    }).join("");

    root.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div>
            <h3>房间与桌面开关面板</h3>
            <p class="text-xs muted">每个房间的第 1 个设备会渲染为屏幕左侧 P1 主控大卡，其余设备排列在右侧</p>
          </div>
          <div class="chip-row">
            <button type="button" class="btn btn-secondary btn-sm" id="room-add-btn">+ 新增房间</button>
            ${room && rooms.length > 1 ? '<button type="button" class="btn btn-ghost btn-sm" id="room-del-btn">删除当前房间</button>' : ""}
          </div>
        </div>
        <div class="chip-row">${roomTabsHtml}</div>
        ${room ? `
          <div class="grid-3">
            <div class="field">
              <label for="r-id">房间 ID (唯一英文标识)</label>
              <input id="r-id" type="text" class="mono" value="${esc(room.id || "")}" />
            </div>
            <div class="field">
              <label for="r-name">房间显示名称</label>
              <input id="r-name" type="text" value="${esc(room.name || "")}" />
            </div>
            <div class="field">
              <label for="r-climate">房间空调实体 (climate_entity)</label>
              <div class="field-row">
                <input id="r-climate" type="text" class="mono" value="${esc(room.climate_entity || "")}" />
                <button type="button" class="btn btn-secondary btn-sm" id="r-clim-pick">选择</button>
              </div>
            </div>
            <div class="field">
              <label for="r-temp">温度传感器 (temp_sensor)</label>
              <div class="field-row">
                <input id="r-temp" type="text" class="mono" value="${esc(room.temp_sensor || "")}" />
                <button type="button" class="btn btn-secondary btn-sm" id="r-temp-pick">选择</button>
              </div>
            </div>
            <div class="field">
              <label for="r-hum">湿度传感器 (humidity_sensor)</label>
              <div class="field-row">
                <input id="r-hum" type="text" class="mono" value="${esc(room.humidity_sensor || "")}" />
                <button type="button" class="btn btn-secondary btn-sm" id="r-hum-pick">选择</button>
              </div>
            </div>
          </div>
          <div class="card-head" style="margin-top:6px;">
            <h4>当前房间设备 (${(room.devices || []).length})</h4>
            <button type="button" class="btn btn-secondary btn-sm" id="dev-add-btn">+ 添加设备卡片</button>
          </div>
          <div class="stack-sm">${devicesHtml}</div>
        ` : ""}
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>快捷场景模式 (scenes)</h3>
            <p class="text-xs muted">显示在屏幕「场景」2×2 面板与语音场景触发清单中</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="sc-add-btn">+ 添加场景</button>
        </div>
        <div class="stack-sm">${scenesHtml || '<p class="text-xs muted">暂无场景</p>'}</div>
      </div>
    `;

    root.querySelectorAll("[data-room-sel]").forEach((btn) => {
      btn.addEventListener("click", () => { state.activeRoomIdx = Number(btn.dataset.roomSel); renderRoomsTab(); });
    });
    $("room-add-btn").addEventListener("click", () => {
      rooms.push({ id: "room_" + (rooms.length + 1), name: "新房间", devices: [] });
      state.activeRoomIdx = rooms.length - 1;
      markDirty();
      renderRoomsTab();
    });
    if ($("room-del-btn")) {
      $("room-del-btn").addEventListener("click", () => {
        rooms.splice(state.activeRoomIdx, 1);
        state.activeRoomIdx = Math.max(0, state.activeRoomIdx - 1);
        markDirty();
        renderRoomsTab();
      });
    }

    if (room) {
      $("r-id").addEventListener("input", (e) => { room.id = e.target.value.trim(); markDirty(); });
      $("r-name").addEventListener("input", (e) => { room.name = e.target.value; markDirty(); });
      $("r-climate").addEventListener("input", (e) => { room.climate_entity = e.target.value.trim(); markDirty(); });
      $("r-temp").addEventListener("input", (e) => { room.temp_sensor = e.target.value.trim(); markDirty(); });
      $("r-hum").addEventListener("input", (e) => { room.humidity_sensor = e.target.value.trim(); markDirty(); });
      $("r-clim-pick").addEventListener("click", () => openEntityPicker("climate", (ent) => { room.climate_entity = ent.entity_id; markDirty(); renderRoomsTab(); }));
      $("r-temp-pick").addEventListener("click", () => openEntityPicker("sensor", (ent) => { room.temp_sensor = ent.entity_id; markDirty(); renderRoomsTab(); }));
      $("r-hum-pick").addEventListener("click", () => openEntityPicker("sensor", (ent) => { room.humidity_sensor = ent.entity_id; markDirty(); renderRoomsTab(); }));

      $("dev-add-btn").addEventListener("click", () => {
        room.devices = room.devices || [];
        room.devices.push({ entity_id: "", name: "新设备", type: "switch", aliases: [] });
        markDirty();
        renderRoomsTab();
      });
      root.querySelectorAll("[data-dev-eid]").forEach((inp) => inp.addEventListener("input", () => {
        room.devices[Number(inp.dataset.devEid)].entity_id = inp.value.trim();
        markDirty();
      }));
      root.querySelectorAll("[data-dev-name]").forEach((inp) => inp.addEventListener("input", () => {
        room.devices[Number(inp.dataset.devName)].name = inp.value;
        markDirty();
      }));
      root.querySelectorAll("[data-dev-type]").forEach((sel) => sel.addEventListener("change", () => {
        room.devices[Number(sel.dataset.devType)].type = sel.value;
        markDirty();
      }));
      root.querySelectorAll("[data-dev-alias]").forEach((inp) => inp.addEventListener("input", () => {
        room.devices[Number(inp.dataset.devAlias)].aliases = inp.value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
        markDirty();
      }));
      root.querySelectorAll("[data-dev-pick]").forEach((btn) => btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.devPick);
        openEntityPicker("", (ent) => {
          const d = room.devices[idx];
          d.entity_id = ent.entity_id;
          if (!d.name || d.name === "新设备") d.name = ent.friendly_name || ent.entity_id;
          if (DEVICE_TYPES.some(([t]) => t === ent.domain)) d.type = ent.domain;
          markDirty();
          renderRoomsTab();
        });
      }));
      root.querySelectorAll("[data-dev-up]").forEach((btn) => btn.addEventListener("click", () => {
        const i = Number(btn.dataset.devUp);
        if (i > 0) {
          const tmp = room.devices[i - 1];
          room.devices[i - 1] = room.devices[i];
          room.devices[i] = tmp;
          markDirty();
          renderRoomsTab();
        }
      }));
      root.querySelectorAll("[data-dev-dn]").forEach((btn) => btn.addEventListener("click", () => {
        const i = Number(btn.dataset.devDn);
        if (i < room.devices.length - 1) {
          const tmp = room.devices[i + 1];
          room.devices[i + 1] = room.devices[i];
          room.devices[i] = tmp;
          markDirty();
          renderRoomsTab();
        }
      }));
      root.querySelectorAll("[data-dev-del]").forEach((btn) => btn.addEventListener("click", () => {
        room.devices.splice(Number(btn.dataset.devDel), 1);
        markDirty();
        renderRoomsTab();
      }));
    }

    $("sc-add-btn").addEventListener("click", () => {
      scenes.push({ id: "scene.custom_" + (scenes.length + 1), name: "自定义场景", aliases: [], accent: "green" });
      markDirty();
      renderRoomsTab();
    });
    root.querySelectorAll("[data-sc-id]").forEach((inp) => inp.addEventListener("input", () => {
      scenes[Number(inp.dataset.scId)].id = inp.value.trim(); markDirty();
    }));
    root.querySelectorAll("[data-sc-name]").forEach((inp) => inp.addEventListener("input", () => {
      scenes[Number(inp.dataset.scName)].name = inp.value; markDirty();
    }));
    root.querySelectorAll("[data-sc-alias]").forEach((inp) => inp.addEventListener("input", () => {
      scenes[Number(inp.dataset.scAlias)].aliases = inp.value.split(/[,，]/).map((s) => s.trim()).filter(Boolean); markDirty();
    }));
    root.querySelectorAll("[data-sc-acc]").forEach((sel) => sel.addEventListener("change", () => {
      scenes[Number(sel.dataset.scAcc)].accent = sel.value; markDirty();
    }));
    root.querySelectorAll("[data-sc-pick]").forEach((btn) => btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.scPick);
      openEntityPicker("scene", (ent) => {
        scenes[idx].id = ent.entity_id;
        if (!scenes[idx].name || scenes[idx].name === "自定义场景") scenes[idx].name = ent.friendly_name || ent.entity_id;
        markDirty();
        renderRoomsTab();
      });
    }));
    root.querySelectorAll("[data-sc-up]").forEach((btn) => btn.addEventListener("click", () => {
      const i = Number(btn.dataset.scUp);
      if (i > 0) {
        const tmp = scenes[i - 1];
        scenes[i - 1] = scenes[i];
        scenes[i] = tmp;
        markDirty();
        renderRoomsTab();
      }
    }));
    root.querySelectorAll("[data-sc-del]").forEach((btn) => btn.addEventListener("click", () => {
      scenes.splice(Number(btn.dataset.scDel), 1);
      markDirty();
      renderRoomsTab();
    }));
    root.querySelectorAll("[data-sc-trigger]").forEach((btn) => btn.addEventListener("click", () => {
      const sc = scenes[Number(btn.dataset.scTrigger)];
      if (sc && sc.id) {
        runDeviceAction({ action: "trigger_scene", scene_id: sc.id });
      }
    }));
    root.querySelectorAll("[data-sc-act-add]").forEach((btn) => btn.addEventListener("click", () => {
      const sc = scenes[Number(btn.dataset.scActAdd)];
      sc.actions = Array.isArray(sc.actions) ? sc.actions : [];
      sc.actions.push({ enabled: true, name: "", domain: "light", service: "turn_on", entity_id: "" });
      markDirty();
      renderRoomsTab();
    }));
    const parsePair = (val) => val.split(":").map(Number);
    root.querySelectorAll("[data-sc-act-en]").forEach((inp) => inp.addEventListener("change", () => {
      const [si, ai] = parsePair(inp.dataset.scActEn);
      scenes[si].actions[ai].enabled = inp.checked;
      markDirty();
    }));
    root.querySelectorAll("[data-sc-act-svc]").forEach((sel) => sel.addEventListener("change", () => {
      const [si, ai] = parsePair(sel.dataset.scActSvc);
      const [dom, svc] = sel.value.split(".");
      scenes[si].actions[ai].domain = dom || "light";
      scenes[si].actions[ai].service = svc || "turn_on";
      markDirty();
    }));
    root.querySelectorAll("[data-sc-act-eid]").forEach((inp) => inp.addEventListener("input", () => {
      const [si, ai] = parsePair(inp.dataset.scActEid);
      const eid = inp.value.trim();
      const act = scenes[si].actions[ai];
      act.entity_id = eid;
      if (eid.includes(".")) {
        const dom = eid.split(".", 1)[0].trim();
        if (dom) act.domain = dom;
      }
      markDirty();
    }));
    root.querySelectorAll("[data-sc-act-name]").forEach((inp) => inp.addEventListener("input", () => {
      const [si, ai] = parsePair(inp.dataset.scActName);
      scenes[si].actions[ai].name = inp.value;
      markDirty();
    }));
    root.querySelectorAll("[data-sc-act-pick]").forEach((btn) => btn.addEventListener("click", () => {
      const [si, ai] = parsePair(btn.dataset.scActPick);
      openEntityPicker("light", (ent) => {
        const act = scenes[si].actions[ai];
        act.entity_id = ent.entity_id;
        if (!act.name) act.name = ent.friendly_name || ent.entity_id;
        if (ent.domain) act.domain = ent.domain;
        markDirty();
        renderRoomsTab();
      });
    }));
    root.querySelectorAll("[data-sc-act-del]").forEach((btn) => btn.addEventListener("click", () => {
      const [si, ai] = parsePair(btn.dataset.scActDel);
      scenes[si].actions.splice(ai, 1);
      if (scenes[si].actions.length === 0) delete scenes[si].actions;
      markDirty();
      renderRoomsTab();
    }));
  }

  // ---------------- Tab 6: Spatial Guard & Vision Rules ----------------
  function renderRoiSvg(rois) {
    const colors = { sofa: "#2d7a6d", entryway: "#c96d2e" };
    const rects = Object.entries(rois || {}).map(([name, box], idx) => {
      const x1 = Math.max(0, Math.min(1, Number(box[0] || 0))) * 320;
      const y1 = Math.max(0, Math.min(1, Number(box[1] || 0))) * 240;
      const x2 = Math.max(0, Math.min(1, Number(box[2] || 0))) * 320;
      const y2 = Math.max(0, Math.min(1, Number(box[3] || 0))) * 240;
      const w = Math.max(4, x2 - x1);
      const h = Math.max(4, y2 - y1);
      const col = colors[name] || (idx % 2 === 0 ? "#4da897" : "#d98b4e");
      return `
        <rect x="${x1.toFixed(1)}" y="${y1.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}"
              fill="${col}28" stroke="${col}" stroke-width="2" rx="4" />
        <text x="${(x1 + 5).toFixed(1)}" y="${Math.max(14, y1 + 15).toFixed(1)}" fill="#ffffff" font-size="12" font-weight="600">${esc(name)}</text>
      `;
    }).join("");
    return `<svg id="roi-svg-canvas" class="roi-svg" viewBox="0 0 320 240" xmlns="http://www.w3.org/2000/svg">
      <line x1="80" y1="0" x2="80" y2="240" stroke="#36414d" stroke-dasharray="3 3" />
      <line x1="160" y1="0" x2="160" y2="240" stroke="#36414d" stroke-dasharray="3 3" />
      <line x1="240" y1="0" x2="240" y2="240" stroke="#36414d" stroke-dasharray="3 3" />
      <line x1="0" y1="80" x2="320" y2="80" stroke="#36414d" stroke-dasharray="3 3" />
      <line x1="0" y1="160" x2="320" y2="160" stroke="#36414d" stroke-dasharray="3 3" />
      ${rects}
    </svg>`;
  }

  function formatCountdownSec(sec) {
    const s = Math.max(0, Math.round(Number(sec || 0)));
    if (s >= 60) {
      const m = Math.floor(s / 60);
      const r = s % 60;
      return r > 0 ? (m + "分" + r + "秒 (" + s + "s)") : (m + "分 (" + s + "s)");
    }
    return s + "秒";
  }

  function formatAutoLeaveLive(ctx) {
    const data = ctx || {};
    const awayPending = Boolean(data.away_pending);
    const elapsed = Number(data.no_person_elapsed_s || 0);
    const rem = data.auto_leave_remaining_s;
    const guardRem = Number(data.post_leave_guard_remaining_s || 0);
    const threshold = Number(data.auto_leave_threshold_s || 300);
    const reason = String(data.auto_leave_paused_reason || "");

    if (guardRem > 0) {
      return {
        label: "曝光静默保护",
        value: "剩余 " + Math.ceil(guardRem) + "秒",
        sub: "已离家 · 静默期内忽略伪人框"
      };
    }
    if (rem !== null && rem !== undefined) {
      return {
        label: awayPending ? "短时离场观察 (AWAY_PENDING)" : "自动离家倒计时",
        value: formatCountdownSec(rem),
        sub: "已持续无人 " + Math.round(elapsed) + "秒 · 阈值 " + Math.round(threshold) + "秒"
      };
    }
    const reasonMap = {
      disabled: ["已禁用", "当前不会自动切离家或关灯"],
      already_away: ["已离家 (away)", "等待持续确认有人返回开灯"],
      night: ["夜间暂停", "night 模式下暂停自动离家"],
      quiet_hours: ["静音暂停", "静音时段内暂停自动离家"],
      person_present: ["有人在场", awayPending ? "短时离场观察中" : "当前正常在家，未开始离家计时"],
      standalone: ["独立预览", "无实时视觉运行态"]
    };
    const info = reasonMap[reason] || ["待命", "等待视觉帧更新"];
    return { label: "自动离家状态", value: info[0], sub: info[1] };
  }

  function updateVisionLiveDom(ctx) {
    const liveBox = $("vis-auto-leave-live");
    if (liveBox) {
      const info = formatAutoLeaveLive(ctx);
      liveBox.innerHTML = `
        <span class="metric-label">${esc(info.label)}</span>
        <span class="metric-value" style="font-size:16px;">${esc(info.value)}</span>
        <span class="metric-sub">${esc(info.sub)}</span>
      `;
    }
    const armPill = $("vis-arming-pill");
    if (armPill && ctx && ctx.arming_mode) {
      armPill.textContent = "当前布防: " + ctx.arming_mode;
    }
  }

  async function refreshVisionLiveBanner() {
    try {
      const ctx = await apiFetch("/api/vision/context");
      if (ctx) {
        state.visionContext = ctx;
        if (state.tab === "vision") {
          updateVisionLiveDom(ctx);
        }
      }
    } catch (err) {
      // ignore transient runtime polling errors
    }
  }

  function renderVisionTab() {
    const root = $("tab-vision");
    const vis = state.draft.vision || {};
    const rois = vis.rois || (vis.rois = {});
    const rules = vis.rules || (vis.rules = {});
    const localModels = (state.meta && state.meta.local_models) || [];
    const cands = Array.isArray(vis.model_candidates) ? vis.model_candidates : [];
    const privacy = vis.privacy || (vis.privacy = {
      cloud_upload_policy: "by_mode",
      mode_upload_policy: { home: "ask_only", away: "guard_and_ask", night: "guard_and_ask" },
      require_web_auth_for_media: true,
      privacy_masks: []
    });
    const modePolicy = privacy.mode_upload_policy || (privacy.mode_upload_policy = {
      home: "ask_only", away: "guard_and_ask", night: "guard_and_ask"
    });
    const ctx = state.visionContext || {};
    const events = state.visionEvents || [];
    const currentArming = ctx.arming_mode || (vis.monitor && vis.monitor.arming_mode) || "home";
    const policySelect = (id, val) => `
      <select id="${id}">
        ${["off", "ask_only", "guard_and_ask", "by_mode"].map((p) =>
          `<option value="${p}" ${val === p ? "selected" : ""}>${p}</option>`
        ).join("")}
      </select>`;
    const eventsHtml = events.length
      ? events.map((ev) => `
          <div class="alert-item">
            <div>
              <strong>${esc(ev.title || ev.event_type || "事件")}</strong>
              <div class="text-xs muted">${esc(ev.summary || "")}</div>
              <div class="text-xs mono muted">${esc(new Date((ev.ts || 0) * 1000).toLocaleString())} · ${esc(ev.rule_id || ev.event_type || "-")} · ${esc(ev.arming_mode || "-")}</div>
            </div>
            <span class="pill ${ev.severity === "alert" ? "pill-danger" : (ev.severity === "warning" ? "pill-amber" : "pill-muted")}">${esc(ev.severity || "info")}</span>
          </div>
        `).join("")
      : '<p class="text-xs muted">暂无文字事件记录（零图片落盘，仅保留文字时间线）。</p>';

    const roiInputsHtml = Object.entries(rois).map(([name, box]) => `
      <div class="sub-card">
        <div class="card-head">
          <strong>区域: ${esc(name)}</strong>
          <span class="text-xs mono muted">[${(box || []).map((n) => Number(n).toFixed(2)).join(", ")}]</span>
        </div>
        <div class="grid-4">
          ${["x1 左", "y1 上", "x2 右", "y2 下"].map((lbl, cidx) => `
            <div class="field">
              <label>${lbl}</label>
              <input type="number" step="0.01" min="0" max="1" data-roi="${esc(name)}" data-rc="${cidx}" value="${esc(box[cidx] ?? 0)}" />
            </div>
          `).join("")}
        </div>
      </div>
    `).join("");

    const wh = rules.welcome_home || {};
    const al = rules.auto_leave || (rules.auto_leave = {});
    const pet = rules.pet_on_sofa || {};
    const leave = rules.leave_audit || {};
    const fall = rules.fall_guard || {};
    const leaveEntities = Array.isArray(leave.check_entities) ? leave.check_entities : (leave.check_entities = []);
    const liveInfo = formatAutoLeaveLive(ctx);

    root.innerHTML = `
      <div class="card">
        <h3>NPU 视觉检测性能与模型偏好</h3>
        <div class="grid-3">
          <div class="field">
            <label for="vis-idle-fps">无人空闲帧率 (idle_fps)</label>
            <input id="vis-idle-fps" type="number" min="1" max="30" value="${esc(vis.idle_fps ?? 2)}" />
          </div>
          <div class="field">
            <label for="vis-act-fps">有人活跃帧率 (active_fps)</label>
            <input id="vis-act-fps" type="number" min="1" max="30" value="${esc(vis.active_fps ?? 10)}" />
          </div>
          <div class="field">
            <label for="vis-conf">检测置信度阈值: <span id="vis-conf-val">${Number(vis.confidence_threshold ?? 0.45).toFixed(2)}</span></label>
            <input id="vis-conf" type="range" min="0.05" max="0.95" step="0.01" value="${esc(vis.confidence_threshold ?? 0.45)}" />
          </div>
        </div>
        <div class="field">
          <label for="vis-cands">候选 YOLO NPU 模型路径 (每行一个，按顺序尝试加载；重启视觉服务生效)</label>
          <textarea id="vis-cands" class="mono">${esc(cands.join("\n"))}</textarea>
          ${localModels.length ? `<div class="chip-row"><span class="text-xs muted">板端已发现：</span>${localModels.map((m) => `<button type="button" class="btn btn-ghost btn-sm mono" data-add-mud="${esc(m)}">+ ${esc(m)}</button>`).join("")}</div>` : ""}
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>出网隐私策略与布防模式</h3>
            <p class="text-xs muted">按布防模式控制云端口径；局域网地址始终本地处理，画面绝不落盘</p>
          </div>
          <div class="chip-row">
            <span class="pill pill-teal" id="vis-arming-pill">当前布防: ${esc(currentArming)}</span>
            <button type="button" class="btn btn-secondary btn-sm" data-arm-mode="home">在家 home</button>
            <button type="button" class="btn btn-secondary btn-sm" data-arm-mode="away">离家 away</button>
            <button type="button" class="btn btn-secondary btn-sm" data-arm-mode="night">夜间 night</button>
          </div>
        </div>
        <div class="grid-3">
          <div class="field">
            <label for="vis-cloud-policy">云端上传策略 (cloud_upload_policy)</label>
            ${policySelect("vis-cloud-policy", privacy.cloud_upload_policy || "by_mode")}
          </div>
          <div class="field">
            <label for="vis-policy-home">home 模式策略</label>
            ${policySelect("vis-policy-home", modePolicy.home || "ask_only")}
          </div>
          <div class="field">
            <label for="vis-policy-away">away 模式策略</label>
            ${policySelect("vis-policy-away", modePolicy.away || "guard_and_ask")}
          </div>
          <div class="field">
            <label for="vis-policy-night">night 模式策略</label>
            ${policySelect("vis-policy-night", modePolicy.night || "guard_and_ask")}
          </div>
          <label class="switch-line">
            <span><strong>网页查看画面必须验证口令 (require_web_auth_for_media)</strong></span>
            <input id="vis-web-auth-media" type="checkbox" ${privacy.require_web_auth_for_media !== false ? "checked" : ""} />
          </label>
          <div class="metric-box">
            <span class="metric-label">运动 / 预算</span>
            <span class="metric-value" style="font-size:16px;">${Number(ctx.motion_score || 0).toFixed(3)} · 余 ${esc(ctx.budget_remaining ?? "--")}</span>
            <span class="metric-sub">${esc(ctx.last_vlm_summary || "暂无 VLM 摘要")}</span>
          </div>
          <div class="metric-box" id="vis-auto-leave-live">
            <span class="metric-label">${esc(liveInfo.label)}</span>
            <span class="metric-value" style="font-size:16px;">${esc(liveInfo.value)}</span>
            <span class="metric-sub">${esc(liveInfo.sub)}</span>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>空间事件文字时间线</h3>
            <p class="text-xs muted">SQLite 仅存文字与检测元数据，不含任何摄像头图像</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="vis-events-refresh">刷新事件</button>
        </div>
        <div class="stack-sm">${eventsHtml}</div>
      </div>

      <div class="card">
        <h3>监测区域坐标 (ROI 归一化 [0..1])</h3>
        <div class="roi-layout">
          <div>${renderRoiSvg(rois)}</div>
          <div class="stack-sm">${roiInputsHtml}</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <h4>迎宾联动 (welcome_home)</h4>
            <input id="r-wh-en" type="checkbox" ${wh.enabled ? "checked" : ""} />
          </div>
          <div class="grid-2">
            <div class="field"><label>无人判定时长 (秒)</label><input id="r-wh-abs" type="number" min="0" value="${esc(wh.absence_threshold_s ?? 180)}" /></div>
            <div class="field"><label>冷却时间 (秒)</label><input id="r-wh-cd" type="number" min="0" value="${esc(wh.cooldown_s ?? 300)}" /></div>
          </div>
          <label class="switch-line">
            <span>仅在离家模式 (away) 返回时自动开灯 (only_turn_on_from_away)</span>
            <input id="r-wh-away-only" type="checkbox" ${wh.only_turn_on_from_away !== false ? "checked" : ""} />
          </label>
          <div class="field">
            <label>联动触发场景</label>
            <div class="field-row">
              <input id="r-wh-sc" type="text" class="mono" value="${esc(wh.scene_id || "")}" />
              <button type="button" class="btn btn-secondary btn-sm" id="r-wh-pick">选择</button>
            </div>
          </div>
          <div class="field"><label>欢迎播报语</label><input id="r-wh-sp" type="text" value="${esc(wh.speech || "")}" /></div>
        </div>

        <div class="card">
          <div class="card-head">
            <h4>自动离家 (auto_leave)</h4>
            <input id="r-al-en" type="checkbox" ${al.enabled !== false ? "checked" : ""} />
          </div>
          <div id="r-al-err" class="diag-box err hidden"></div>
          <div class="grid-2">
            <div class="field">
              <label for="r-al-th">自动离家时长 (秒)</label>
              <input id="r-al-th" type="number" min="30" max="86400" step="10" value="${esc(al.threshold_s ?? 300)}" />
              <span class="text-xs muted">默认 300s (5 分钟) 方便测试，稳定后建议改为 1800s (30 分钟)</span>
            </div>
            <div class="field">
              <label for="r-al-confirm">有人确认防抖 (秒)</label>
              <input id="r-al-confirm" type="number" min="0" max="60" step="0.5" value="${esc(al.person_confirm_s ?? 2.0)}" />
            </div>
          </div>
          <div class="grid-3">
            <div class="field"><label for="r-al-guard">关灯后静默期 (秒)</label><input id="r-al-guard" type="number" min="0" max="600" step="1" value="${esc(al.post_leave_guard_s ?? 20)}" /></div>
            <div class="field"><label for="r-al-cd">离家冷却 (秒)</label><input id="r-al-cd" type="number" min="0" max="86400" step="10" value="${esc(al.cooldown_s ?? 600)}" /></div>
            <div class="field"><label for="r-al-warn">关灯前提醒 (秒, 0 关闭)</label><input id="r-al-warn" type="number" min="0" max="86400" step="5" value="${esc(al.pre_off_warn_s ?? 60)}" /></div>
          </div>
          <label class="switch-line"><span>忽略宠物，仅按人判定 (ignore_pets)</span><input id="r-al-pets" type="checkbox" ${al.ignore_pets !== false ? "checked" : ""} /></label>
          <label class="switch-line"><span>夜间模式暂停 (pause_in_night)</span><input id="r-al-night" type="checkbox" ${al.pause_in_night !== false ? "checked" : ""} /></label>
          <label class="switch-line"><span>静音时段暂停 (pause_in_quiet_hours)</span><input id="r-al-quiet" type="checkbox" ${al.pause_in_quiet_hours !== false ? "checked" : ""} /></label>
          <div class="field">
            <label for="r-al-sc">联动触发场景</label>
            <div class="field-row">
              <input id="r-al-sc" type="text" class="mono" value="${esc(al.scene_id || "scene.leave_home")}" />
              <button type="button" class="btn btn-secondary btn-sm" id="r-al-pick">选择</button>
            </div>
          </div>
          <div class="field"><label for="r-al-sp">离家播报语 (留空静默，仅记录屏幕/时间线)</label><input id="r-al-sp" type="text" placeholder="留空表示静默不播报" value="${esc(al.speech || "")}" /></div>
        </div>

        <div class="card">
          <div class="card-head">
            <h4>宠物劝阻 (pet_on_sofa)</h4>
            <input id="r-pet-en" type="checkbox" ${pet.enabled ? "checked" : ""} />
          </div>
          <div class="grid-3">
            <div class="field"><label>ROI 区域</label><input id="r-pet-roi" type="text" value="${esc(pet.roi || "sofa")}" /></div>
            <div class="field"><label>驻留秒数</label><input id="r-pet-dwell" type="number" step="0.5" min="0.5" value="${esc(pet.dwell_s ?? 1.5)}" /></div>
            <div class="field"><label>冷却秒数</label><input id="r-pet-cd" type="number" min="5" value="${esc(pet.cooldown_s ?? 45)}" /></div>
          </div>
          <label class="switch-line"><span>触发 L2 VLM 二次复核</span><input id="r-pet-vlm" type="checkbox" ${pet.require_vlm ? "checked" : ""} /></label>
          <div class="field"><label>劝阻播报语</label><input id="r-pet-sp" type="text" value="${esc(pet.speech || "")}" /></div>
          <div class="field"><label>VLM 复核提示词</label><textarea id="r-pet-pr">${esc(pet.vlm_prompt || "")}</textarea></div>
        </div>

        <div class="card">
          <div class="card-head">
            <h4>离家巡检 (leave_audit)</h4>
            <input id="r-lv-en" type="checkbox" ${leave.enabled ? "checked" : ""} />
          </div>
          <div class="grid-2">
            <div class="field"><label>巡检冷却 (秒)</label><input id="r-lv-cd" type="number" min="5" value="${esc(leave.cooldown_s ?? 120)}" /></div>
            <div class="field" style="justify-content:flex-end;">
              <button type="button" class="btn btn-secondary btn-sm" id="r-lv-pick">+ 从 HA 勾选检查实体</button>
            </div>
          </div>
          <div class="stack-sm">
            ${leaveEntities.map((eid, idx) => `
              <div class="switch-line" style="background:#fff;">
                <span class="mono">${esc(eid)}</span>
                <button type="button" class="btn btn-ghost btn-sm" data-lv-del="${idx}">移除</button>
              </div>
            `).join("") || '<p class="text-xs muted">暂无巡检实体</p>'}
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <h4>跌倒看护 (fall_guard)</h4>
            <input id="r-fl-en" type="checkbox" ${fall.enabled ? "checked" : ""} />
          </div>
          <div class="grid-4">
            <div class="field"><label>驻留秒数</label><input id="r-fl-dwell" type="number" step="0.5" min="0.5" value="${esc(fall.dwell_s ?? 2.5)}" /></div>
            <div class="field"><label>冷却秒数</label><input id="r-fl-cd" type="number" min="5" value="${esc(fall.cooldown_s ?? 120)}" /></div>
            <div class="field"><label>宽高比阈值</label><input id="r-fl-ar" type="number" step="0.05" min="0.8" value="${esc(fall.aspect_ratio_threshold ?? 1.35)}" /></div>
            <div class="field"><label>底部最小 Y</label><input id="r-fl-by" type="number" step="0.05" min="0.1" max="1" value="${esc(fall.min_bottom_y ?? 0.65)}" /></div>
          </div>
          <label class="switch-line"><span>触发 L2 VLM 二次复核</span><input id="r-fl-vlm" type="checkbox" ${fall.require_vlm ? "checked" : ""} /></label>
          <div class="field"><label>关怀播报语</label><input id="r-fl-sp" type="text" value="${esc(fall.speech || "")}" /></div>
          <div class="field"><label>VLM 复核提示词</label><textarea id="r-fl-pr">${esc(fall.vlm_prompt || "")}</textarea></div>
        </div>
      </div>
    `;

    $("vis-idle-fps").addEventListener("input", (e) => { vis.idle_fps = Number(e.target.value || 2); markDirty(); });
    $("vis-act-fps").addEventListener("input", (e) => { vis.active_fps = Number(e.target.value || 10); markDirty(); });
    $("vis-conf").addEventListener("input", (e) => {
      vis.confidence_threshold = Number(e.target.value);
      $("vis-conf-val").textContent = vis.confidence_threshold.toFixed(2);
      markDirty();
    });
    $("vis-cands").addEventListener("input", (e) => {
      vis.model_candidates = e.target.value.split("\n").map((s) => s.trim()).filter(Boolean);
      markDirty();
    });
    $("vis-cloud-policy").addEventListener("change", (e) => { privacy.cloud_upload_policy = e.target.value; markDirty(); });
    $("vis-policy-home").addEventListener("change", (e) => { modePolicy.home = e.target.value; markDirty(); });
    $("vis-policy-away").addEventListener("change", (e) => { modePolicy.away = e.target.value; markDirty(); });
    $("vis-policy-night").addEventListener("change", (e) => { modePolicy.night = e.target.value; markDirty(); });
    $("vis-web-auth-media").addEventListener("change", (e) => { privacy.require_web_auth_for_media = e.target.checked; markDirty(); });
    root.querySelectorAll("[data-arm-mode]").forEach((btn) => btn.addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/vision/arm", {
          method: "POST",
          body: JSON.stringify({ arming_mode: btn.dataset.armMode })
        });
        showToast("布防模式已切换为 " + res.arming_mode, "ok");
        await refreshVisionRuntime();
      } catch (err) {
        showToast("切换布防失败: " + err.message, "err");
      }
    }));
    $("vis-events-refresh").addEventListener("click", () => refreshVisionRuntime());
    root.querySelectorAll("[data-add-mud]").forEach((b) => b.addEventListener("click", () => {
      if (!cands.includes(b.dataset.addMud)) {
        cands.unshift(b.dataset.addMud);
        vis.model_candidates = cands;
        markDirty();
        renderVisionTab();
      }
    }));
    root.querySelectorAll("[data-roi]").forEach((inp) => inp.addEventListener("input", () => {
      const name = inp.dataset.roi;
      const cidx = Number(inp.dataset.rc);
      rois[name][cidx] = Math.max(0, Math.min(1, Number(inp.value || 0)));
      const svgWrap = $("roi-svg-canvas").parentElement;
      svgWrap.innerHTML = renderRoiSvg(rois);
      markDirty();
    }));

    const parseNum = (v) => (v === "" ? 0 : Number(v));
    const syncAutoLeaveError = () => {
      const box = $("r-al-err");
      if (!box) return;
      const alTh = Number(al.threshold_s ?? 300);
      const whAbs = Number(wh.absence_threshold_s ?? 180);
      const alConfirm = Number(al.person_confirm_s ?? 2.0);
      const alGuard = Number(al.post_leave_guard_s ?? 20.0);
      const alCd = Number(al.cooldown_s ?? 600.0);
      const alWarn = Number(al.pre_off_warn_s ?? 60.0);
      const alEn = al.enabled !== false;
      const whEn = Boolean(wh.enabled);
      let errMsg = "";
      let warnMsg = "";
      if (!Number.isFinite(alTh) || alTh < 30 || alTh > 86400) {
        errMsg = "自动离家时长 (threshold_s) 必须为 30 ~ 86400 秒之间的数字";
      } else if (alEn && whEn && Number.isFinite(whAbs) && alTh <= whAbs) {
        errMsg = "自动离家时长 (" + alTh + "s) 必须大于迎宾无人判定时长 (" + whAbs + "s)";
      } else if (!Number.isFinite(alConfirm) || alConfirm < 0 || alConfirm > 60) {
        errMsg = "有人确认防抖 (person_confirm_s) 必须为 0 ~ 60 秒之间的数字";
      } else if (!Number.isFinite(alGuard) || alGuard < 0 || alGuard > 600) {
        errMsg = "关灯后静默期 (post_leave_guard_s) 必须为 0 ~ 600 秒之间的数字";
      } else if (!Number.isFinite(alCd) || alCd < 0 || alCd > 86400) {
        errMsg = "离家冷却 (cooldown_s) 必须为 0 ~ 86400 秒之间的数字";
      } else if (!Number.isFinite(alWarn) || alWarn < 0 || alWarn > 86400) {
        errMsg = "关灯前提醒 (pre_off_warn_s) 必须为 0 ~ 86400 秒之间的数字";
      } else if (alWarn > 0 && alWarn >= alTh) {
        warnMsg = "提示：关灯前提醒 (" + alWarn + "s) ≥ 自动离家时长 (" + alTh + "s)，运行时不会发出预提醒";
      }
      if (errMsg) {
        box.textContent = errMsg;
        box.className = "diag-box err";
      } else if (warnMsg) {
        box.textContent = warnMsg;
        box.className = "diag-box muted";
      } else {
        box.textContent = "";
        box.className = "diag-box err hidden";
      }
    };
    syncAutoLeaveError();

    $("r-wh-en").addEventListener("change", (e) => { wh.enabled = e.target.checked; syncAutoLeaveError(); markDirty(); });
    $("r-wh-abs").addEventListener("input", (e) => { wh.absence_threshold_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-wh-cd").addEventListener("input", (e) => { wh.cooldown_s = parseNum(e.target.value); markDirty(); });
    $("r-wh-away-only").addEventListener("change", (e) => { wh.only_turn_on_from_away = e.target.checked; markDirty(); });
    $("r-wh-sc").addEventListener("input", (e) => { wh.scene_id = e.target.value.trim(); markDirty(); });
    $("r-wh-sp").addEventListener("input", (e) => { wh.speech = e.target.value; markDirty(); });
    $("r-wh-pick").addEventListener("click", () => openEntityPicker("scene", (ent) => { wh.scene_id = ent.entity_id; markDirty(); renderVisionTab(); }));

    $("r-al-en").addEventListener("change", (e) => { al.enabled = e.target.checked; syncAutoLeaveError(); markDirty(); });
    $("r-al-th").addEventListener("input", (e) => { al.threshold_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-al-confirm").addEventListener("input", (e) => { al.person_confirm_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-al-guard").addEventListener("input", (e) => { al.post_leave_guard_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-al-cd").addEventListener("input", (e) => { al.cooldown_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-al-warn").addEventListener("input", (e) => { al.pre_off_warn_s = parseNum(e.target.value); syncAutoLeaveError(); markDirty(); });
    $("r-al-pets").addEventListener("change", (e) => { al.ignore_pets = e.target.checked; markDirty(); });
    $("r-al-night").addEventListener("change", (e) => { al.pause_in_night = e.target.checked; markDirty(); });
    $("r-al-quiet").addEventListener("change", (e) => { al.pause_in_quiet_hours = e.target.checked; markDirty(); });
    $("r-al-sc").addEventListener("input", (e) => { al.scene_id = e.target.value.trim(); markDirty(); });
    $("r-al-sp").addEventListener("input", (e) => { al.speech = e.target.value; markDirty(); });
    $("r-al-pick").addEventListener("click", () => openEntityPicker("scene", (ent) => { al.scene_id = ent.entity_id; markDirty(); renderVisionTab(); }));

    $("r-pet-en").addEventListener("change", (e) => { pet.enabled = e.target.checked; markDirty(); });
    $("r-pet-roi").addEventListener("input", (e) => { pet.roi = e.target.value.trim(); markDirty(); });
    $("r-pet-dwell").addEventListener("input", (e) => { pet.dwell_s = Number(e.target.value || 1.5); markDirty(); });
    $("r-pet-cd").addEventListener("input", (e) => { pet.cooldown_s = Number(e.target.value || 45); markDirty(); });
    $("r-pet-vlm").addEventListener("change", (e) => { pet.require_vlm = e.target.checked; markDirty(); });
    $("r-pet-sp").addEventListener("input", (e) => { pet.speech = e.target.value; markDirty(); });
    $("r-pet-pr").addEventListener("input", (e) => { pet.vlm_prompt = e.target.value; markDirty(); });

    $("r-lv-en").addEventListener("change", (e) => { leave.enabled = e.target.checked; markDirty(); });
    $("r-lv-cd").addEventListener("input", (e) => { leave.cooldown_s = Number(e.target.value || 120); markDirty(); });
    $("r-lv-pick").addEventListener("click", () => openEntityPicker("", (ent) => {
      if (!leaveEntities.includes(ent.entity_id)) {
        leaveEntities.push(ent.entity_id);
        markDirty();
        renderVisionTab();
      }
    }));
    root.querySelectorAll("[data-lv-del]").forEach((btn) => btn.addEventListener("click", () => {
      leaveEntities.splice(Number(btn.dataset.lvDel), 1);
      markDirty();
      renderVisionTab();
    }));

    $("r-fl-en").addEventListener("change", (e) => { fall.enabled = e.target.checked; markDirty(); });
    $("r-fl-dwell").addEventListener("input", (e) => { fall.dwell_s = Number(e.target.value || 2.5); markDirty(); });
    $("r-fl-cd").addEventListener("input", (e) => { fall.cooldown_s = Number(e.target.value || 120); markDirty(); });
    $("r-fl-ar").addEventListener("input", (e) => { fall.aspect_ratio_threshold = Number(e.target.value || 1.35); markDirty(); });
    $("r-fl-by").addEventListener("input", (e) => { fall.min_bottom_y = Number(e.target.value || 0.65); markDirty(); });
    $("r-fl-vlm").addEventListener("change", (e) => { fall.require_vlm = e.target.checked; markDirty(); });
    $("r-fl-sp").addEventListener("input", (e) => { fall.speech = e.target.value; markDirty(); });
    $("r-fl-pr").addEventListener("input", (e) => { fall.vlm_prompt = e.target.value; markDirty(); });
  }

  // ---------------- Tab 7: Device, Watchdog & Web Admin Security ----------------
  function renderSystemTab() {
    const root = $("tab-system");
    const dev = state.draft.device || (state.draft.device = {});
    const wd = state.draft.watchdog || (state.draft.watchdog = {});
    const web = state.draft.web || (state.draft.web = { enabled: true, host: "0.0.0.0", port: 8088, auth_token: "" });
    const rooms = state.draft.rooms || [];
    const thermalInvalid = Number(wd.temp_recover_c ?? 70) >= Number(wd.temp_throttle_c ?? 78);

    root.innerHTML = `
      <div class="card">
        <h3>终端基础策略 (device)</h3>
        <div class="grid-3">
          <div class="field"><label for="d-name">设备名称</label><input id="d-name" type="text" value="${esc(dev.name || "")}" /></div>
          <div class="field"><label for="d-place">摆放场景</label><input id="d-place" type="text" value="${esc(dev.placement || "")}" /></div>
          <div class="field">
            <label for="d-room">默认首页房间</label>
            <select id="d-room">
              ${rooms.map((r) => `<option value="${esc(r.id)}" ${dev.default_room === r.id ? "selected" : ""}>${esc(r.name)} (${esc(r.id)})</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="d-standby">自动息屏待机 (秒, 0 为常亮)</label>
            <input id="d-standby" type="number" min="0" max="86400" value="${esc(dev.standby_timeout_s ?? 120)}" />
          </div>
          <label class="switch-line">
            <span><strong>检测到人体自动亮屏</strong></span>
            <input id="d-autowake" type="checkbox" ${dev.auto_wake_on_presence !== false ? "checked" : ""} />
          </label>
        </div>
      </div>

      <div class="card">
        <h3>系统看门狗与温控阈值 (watchdog)</h3>
        ${thermalInvalid ? '<div class="diag-box err">恢复温度必须低于降频触发温度！</div>' : ""}
        <div class="grid-3">
          <div class="field"><label for="w-int">健康采样间隔 (秒)</label><input id="w-int" type="number" step="0.5" min="1" value="${esc(wd.health_interval_s ?? 3)}" /></div>
          <div class="field"><label for="w-th">SoC 高温降频触发 (°C)</label><input id="w-th" type="number" step="0.5" value="${esc(wd.temp_throttle_c ?? 78)}" /></div>
          <div class="field"><label for="w-rc">SoC 降温恢复阈值 (°C)</label><input id="w-rc" type="number" step="0.5" value="${esc(wd.temp_recover_c ?? 70)}" /></div>
          <div class="field"><label for="w-ram">内存告警比例 (%)</label><input id="w-ram" type="number" step="1" min="50" max="99" value="${esc(wd.ram_warn_pct ?? 85)}" /></div>
          <div class="field"><label for="w-cmm">CMM 显存告警比例 (%)</label><input id="w-cmm" type="number" step="1" min="50" max="99" value="${esc(wd.cmm_warn_pct ?? 85)}" /></div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>网页配置后台与访问控制 (web)</h3>
            <p class="text-xs muted">修改监听开关、绑定地址或端口号需重启板端 PineaHome 应用后生效</p>
          </div>
          <div class="chip-row">
            <button type="button" class="btn btn-secondary btn-sm" id="sys-export-cfg">导出脱敏 YAML 备份</button>
            <button type="button" class="btn btn-danger btn-sm" id="sys-exit-app">重启 / 退出应用</button>
          </div>
        </div>
        <div class="grid-2">
          <label class="switch-line">
            <span><strong>启用 Web 后台服务</strong></span>
            <input id="web-en" type="checkbox" ${web.enabled !== false ? "checked" : ""} />
          </label>
          <div class="grid-2">
            <div class="field"><label for="web-host">监听地址 (host)</label><input id="web-host" type="text" class="mono" value="${esc(web.host || "0.0.0.0")}" /></div>
            <div class="field"><label for="web-port">监听端口 (port)</label><input id="web-port" type="number" min="1" max="65535" value="${esc(web.port ?? 8088)}" /></div>
          </div>
        </div>
        ${renderSecretField({
          id: "web-auth-tok",
          dotted: "web.auth_token",
          label: "后台访问口令 (可选，建议对外网映射时设置)",
          emptyPlaceholder: "留空表示局域网内免密访问"
        })}
      </div>
    `;

    wireSecretFields(root);
    $("d-name").addEventListener("input", (e) => { dev.name = e.target.value; markDirty(); });
    $("d-place").addEventListener("input", (e) => { dev.placement = e.target.value; markDirty(); });
    $("d-room").addEventListener("change", (e) => { dev.default_room = e.target.value; markDirty(); });
    $("d-standby").addEventListener("input", (e) => { dev.standby_timeout_s = Number(e.target.value || 0); markDirty(); });
    $("d-autowake").addEventListener("change", (e) => { dev.auto_wake_on_presence = e.target.checked; markDirty(); });

    $("w-int").addEventListener("input", (e) => { wd.health_interval_s = Number(e.target.value || 3); markDirty(); });
    $("w-th").addEventListener("input", (e) => { wd.temp_throttle_c = Number(e.target.value || 78); markDirty(); });
    $("w-rc").addEventListener("input", (e) => { wd.temp_recover_c = Number(e.target.value || 70); markDirty(); });
    $("w-ram").addEventListener("input", (e) => { wd.ram_warn_pct = Number(e.target.value || 85); markDirty(); });
    $("w-cmm").addEventListener("input", (e) => { wd.cmm_warn_pct = Number(e.target.value || 85); markDirty(); });

    $("web-en").addEventListener("change", (e) => { web.enabled = e.target.checked; markDirty(); });
    $("web-host").addEventListener("input", (e) => { web.host = e.target.value.trim(); markDirty(); });
    $("web-port").addEventListener("input", (e) => { web.port = Number(e.target.value || 8088); markDirty(); });

    $("sys-export-cfg").addEventListener("click", async () => {
      try {
        const headers = state.token ? { "X-Pinea-Token": state.token } : {};
        const res = await fetch("/api/config/export", { headers });
        if (res.status === 401) {
          $("auth-gate").classList.remove("hidden");
          throw new Error("需要访问口令验证");
        }
        if (!res.ok) {
          throw new Error("HTTP " + res.status);
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "pinea_home_config.yaml";
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        showToast("导出失败: " + err.message, "err");
      }
    });

    $("sys-exit-app").addEventListener("click", () => {
      if (confirm("确认让设备端 PineaHome 应用退出（由守护/启动脚本重启或返回桌面）？")) {
        runDeviceAction({ action: "exit_app" });
      }
    });
  }

  // ---------------- Actions, Save & Diagnostics ----------------
  async function saveConfig() {
    if (!state.draft) return;
    const btn = $("btn-save");
    btn.disabled = true;
    btn.textContent = "保存中...";
    try {
      const payloadCfg = clone(state.draft);
      Object.entries(state.secretInputs).forEach(([dotted, val]) => {
        const [sec, key] = dotted.split(".");
        payloadCfg[sec] = payloadCfg[sec] || {};
        payloadCfg[sec][key] = val.trim();
      });
      const res = await apiFetch("/api/config", {
        method: "POST",
        body: JSON.stringify({
          config: payloadCfg,
          clear_secrets: Array.from(state.clearSecrets)
        })
      });

      if (state.secretInputs["web.auth_token"].trim()) {
        state.token = state.secretInputs["web.auth_token"].trim();
        sessionStorage.setItem("pinea_web_token", state.token);
      } else if (state.clearSecrets.has("web.auth_token")) {
        state.token = "";
        sessionStorage.removeItem("pinea_web_token");
      }

      state.draft = res.config;
      state.baselineJson = JSON.stringify(res.config);
      state.secretStatus = res.secret_status || {};
      state.clearSecrets.clear();
      Object.keys(state.secretInputs).forEach((k) => { state.secretInputs[k] = ""; });
      updateDirtyUI();
      renderCurrentTab();
      refreshStatus();

      let msg = "配置已保存并热生效 (" + (res.applied || []).length + " 项模块已更新)";
      if (res.restart_required) {
        msg += " · 注意：Web 端口/监听地址变更需重启应用后生效";
      }
      if (res.warnings && res.warnings.length) {
        msg += " · 提示: " + res.warnings.join("; ");
      }
      showToast(msg, res.restart_required ? "warn" : "ok");
    } catch (err) {
      showToast("保存失败: " + err.message, "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "保存并热生效";
    }
  }

  async function refreshVisionRuntime() {
    try {
      const [ctx, evs] = await Promise.all([
        apiFetch("/api/vision/context").catch(() => null),
        apiFetch("/api/vision/events?limit=20&offset=0").catch(() => null)
      ]);
      if (ctx) state.visionContext = ctx;
      if (evs) state.visionEvents = evs.events || [];
    } catch (err) {
      // ignore transient runtime refresh errors
    }
    if (state.tab === "vision" && state.draft) {
      renderVisionTab();
    }
  }

  async function runDeviceAction(payload) {
    try {
      const res = await apiFetch("/api/actions", { method: "POST", body: JSON.stringify(payload) });
      const kind = (res.ok === false || res.partial) ? "warn" : "ok";
      showToast(res.message || "指令已执行", kind);
      setTimeout(refreshStatus, 250);
    } catch (err) {
      showToast("执行失败: " + err.message, "err");
    }
  }

  async function runDiagnostic(kind, extraBody) {
    state.diagResults[kind] = { loading: true };
    renderCurrentTab();
    try {
      const d = state.draft || {};
      let body = {};
      if (kind === "ha") {
        const ha = d.home_assistant || {};
        body = {
          url: ha.url,
          token: state.secretInputs["home_assistant.token"],
          clear_token: state.clearSecrets.has("home_assistant.token"),
          timeout_s: ha.timeout_s
        };
      } else if (kind === "asr") {
        const v = d.voice || {};
        body = {
          asr_url: v.asr_url,
          asr_model: v.asr_model,
          offline_model: v.offline_model,
          asr_api_key: state.secretInputs["voice.asr_api_key"],
          clear_asr_api_key: state.clearSecrets.has("voice.asr_api_key")
        };
      } else if (kind === "llm") {
        const ai = d.ai || {};
        const rt = ai.realtime || {};
        body = {
          protocol: ai.protocol || "o5_realtime",
          api_base: ai.api_base,
          realtime_url: ai.realtime_url,
          model: ai.model,
          timeout_s: ai.timeout_s,
          protocol_version: rt.protocol_version || "5",
          omni_mode: rt.omni_mode || (ai.protocol === "chat_completions" ? "video" : "audio"),
          voice: rt.voice || "",
          api_key: state.secretInputs["ai.api_key"],
          clear_api_key: state.clearSecrets.has("ai.api_key"),
          capabilities: ai.capabilities || {}
        };
        if (extraBody && typeof extraBody === "object") {
          body = Object.assign(body, extraBody);
        }
      } else if (kind === "realtime") {
        const ai = d.ai || {};
        const rt = ai.realtime || {};
        body = {
          protocol: "o5_realtime",
          api_base: ai.api_base,
          realtime_url: ai.realtime_url,
          model: ai.model,
          timeout_s: ai.timeout_s,
          protocol_version: rt.protocol_version || "5",
          omni_mode: rt.omni_mode || "video",
          voice: rt.voice || "",
          api_key: state.secretInputs["ai.api_key"],
          clear_api_key: state.clearSecrets.has("ai.api_key")
        };
        if (extraBody && typeof extraBody === "object") {
          body = Object.assign(body, extraBody);
        }
      }
      const endpoint = kind === "realtime" ? "/api/test/realtime" : ("/api/test/" + kind);
      state.diagResults[kind] = await apiFetch(endpoint, { method: "POST", body: JSON.stringify(body) });
    } catch (err) {
      state.diagResults[kind] = { ok: false, error: err.message };
    }
    renderCurrentTab();
  }

  async function runTtsTest(mode, extraBody) {
    state.diagResults.tts = { loading: true };
    renderVoiceTab();
    try {
      const v = (state.draft && state.draft.voice) || {};
      const payload = Object.assign({
        mode,
        speaker_entity: v.speaker_entity,
        tts_service: v.tts_service
      }, extraBody || {});
      if (mode === "voxcpm2_probe") {
        payload.api_key = state.secretInputs["ai.api_key"];
        payload.clear_api_key = state.clearSecrets.has("ai.api_key");
      }
      state.diagResults.tts = await apiFetch("/api/test/tts", {
        method: "POST",
        body: JSON.stringify(payload)
      });
    } catch (err) {
      state.diagResults.tts = { ok: false, error: err.message };
    }
    renderVoiceTab();
  }

  // ---------------- HA Entity Picker Modal ----------------
  async function fetchPickerEntities(forceRefresh) {
    const dom = $("picker-domain").value;
    const q = $("picker-search").value.trim();
    $("picker-status").textContent = forceRefresh ? "正在从 Home Assistant 拉取最新实体列表..." : "正在加载实体列表...";
    try {
      const url = "/api/ha/entities?domain=" + encodeURIComponent(dom) + "&q=" + encodeURIComponent(q) + (forceRefresh ? "&refresh=1" : "");
      const res = await apiFetch(url);
      state.pickerEntities = res.entities || [];
      renderPickerList();
      $("picker-status").textContent = "共匹配 " + state.pickerEntities.length + " 个实体" + (res.ha_connected ? "" : " (HA 当前离线)");
    } catch (err) {
      $("picker-status").textContent = "加载失败: " + err.message;
    }
  }

  function renderPickerList() {
    const list = $("picker-list");
    if (!state.pickerEntities.length) {
      list.innerHTML = '<div style="padding:16px;" class="muted text-xs">未找到匹配的实体，可尝试切换域筛选或点击「从 HA 刷新」。</div>';
      return;
    }
    list.innerHTML = state.pickerEntities.slice(0, 200).map((ent, idx) => `
      <div class="picker-row" data-pick-idx="${idx}">
        <div>
          <div><strong>${esc(ent.friendly_name)}</strong> ${ent.protected ? '<span class="pill pill-amber">受保护</span>' : ""}</div>
          <div class="text-xs mono muted">${esc(ent.entity_id)}</div>
        </div>
        <span class="pill pill-muted">${esc(ent.state)}${ent.unit ? " " + esc(ent.unit) : ""}</span>
      </div>
    `).join("");
    list.querySelectorAll("[data-pick-idx]").forEach((row) => {
      row.addEventListener("click", () => {
        const picked = state.pickerEntities[Number(row.dataset.pickIdx)];
        $("entity-modal").classList.add("hidden");
        if (state.pickerCallback && picked) {
          state.pickerCallback(picked);
        }
      });
    });
  }

  function openEntityPicker(defaultDomain, onSelect) {
    state.pickerCallback = onSelect;
    $("picker-domain").value = defaultDomain || "";
    $("picker-search").value = "";
    $("entity-modal").classList.remove("hidden");
    fetchPickerEntities(false);
  }

  // ---------------- Boot & Events ----------------
  async function init() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $("btn-save").addEventListener("click", saveConfig);
    $("btn-discard").addEventListener("click", () => {
      if (state.baselineJson) {
        state.draft = JSON.parse(state.baselineJson);
        state.clearSecrets.clear();
        Object.keys(state.secretInputs).forEach((k) => { state.secretInputs[k] = ""; });
        updateDirtyUI();
        renderCurrentTab();
        showToast("已恢复到上次保存的配置", "ok");
      }
    });

    $("picker-close").addEventListener("click", () => $("entity-modal").classList.add("hidden"));
    $("picker-domain").addEventListener("change", () => fetchPickerEntities(false));
    $("picker-search").addEventListener("input", () => fetchPickerEntities(false));
    $("picker-refresh").addEventListener("click", () => fetchPickerEntities(true));

    $("auth-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      state.token = $("auth-input").value.trim();
      $("auth-error").classList.add("hidden");
      try {
        const authStatus = await apiFetch("/api/auth/status");
        if (authStatus.auth_required && !authStatus.authenticated) {
          $("auth-error").textContent = "访问口令不正确，请重试";
          $("auth-error").classList.remove("hidden");
          return;
        }
        sessionStorage.setItem("pinea_web_token", state.token);
        $("auth-gate").classList.add("hidden");
        await Promise.all([loadConfigFromServer(), refreshStatus()]);
        startPolling();
      } catch (err) {
        $("auth-error").textContent = err.message;
        $("auth-error").classList.remove("hidden");
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && state.tab === "overview") {
        refreshStatus();
        startPolling();
      } else if (document.visibilityState === "visible" && state.tab === "vision") {
        refreshVisionLiveBanner();
        startPolling();
      } else {
        stopPolling();
      }
    });

    try {
      const authStatus = await apiFetch("/api/auth/status");
      if (authStatus.auth_required && !authStatus.authenticated) {
        $("auth-gate").classList.remove("hidden");
        return;
      }
      await Promise.all([loadConfigFromServer(), refreshStatus()]);
      startPolling();
    } catch (err) {
      showToast("初始化加载失败: " + err.message, "err");
    }
  }

  init();
})();
