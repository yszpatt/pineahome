# PineaHome（松果智控终端）完整功能与架构设计文档

> **设备定位**：面向客厅桌面部署、具备端云协同主动视觉感知能力的独立智能家居控制终端（MaixCAM2 / 松果CAM，AX630C + 2.4" 640×480 电容触摸屏）。

---

## 1. 设计目标与定位

- **部署形态**：独立自包含的 MaixPy 应用（本仓库根目录 `pinea_home/`），直接对接局域网 Home Assistant（`http://192.168.9.28:8123`）、局域网 SenseVoice 语音识别（`http://192.168.9.57:9991/v1`）以及云端/局域网 MiniCPM-V / MiniCPM-o 多模态模型。
- **主摆放位置**：**客厅桌面**（`living_room_table`），视角可覆盖客厅活动区与沙发区域；因此默认首屏聚焦**客厅环境与高频设备**，空间视觉规则以 **客厅沙发区（`sofa`）与入户动线（`entryway`）** 为首要 ROI，语音播报支持近场本机提示与客厅智能音箱联动转发。
- **核心差异化**：把传统“被动点按/固定语音词”的桌面开关屏，升级为「触控中控 + 多模态语音 Agent + 三级端云空间主动感知」三位一体的家庭中控节点。

---

## 2. 完整功能模块规划

### 模块 A：640×480 触控中控与待机面板（交互基座）
沿用 `pinea_lab` 已验证的 Night Mode 高对比度深色卡片设计语言（按钮热区 ≥ 88×64 px，适配 2.4 英寸手指触控）：
1. **待机氛围屏（Standby）**：大字时钟与日期、客厅温湿度/当前开启设备统计、HA 在线状态与空间感知守护徽章；点击屏幕任意位置或按 `Func` 键立即唤醒。无人超时自动进入低亮待机。
2. **首页场景快控（Home）**：顶部客厅环境概览 + 4 个大号一键场景卡（回家模式、离家模式、观影模式、睡眠模式）+ 底部最新 AI 空间洞察/告警摘要条。
3. **房间与设备控制（Devices）**：顶部房间胶囊切换（`客厅` 默认优先 / `玄关` / `主卧`），单屏展示 2×2 大设备卡：
   - 照明（`light.*`）：开关切换 + `25% / 60% / 100%` 亮度快选；
   - 空调（`climate.*`）：开关/模式显示 + `-1℃ / +1℃` 调温；
   - 窗帘（`cover.*`）：`开 / 停 / 关` 三态大按钮；
   - 开关与传感器（`switch.*` / `binary_sensor.*` / `sensor.*`）：实时状态展示与一键切换。
4. **HA 状态实时双向同步**：通过 Home Assistant WebSocket API（`/api/websocket`）订阅 `state_changed` 事件（缺失 `websockets` 库或断链时自动降级为 REST 轮询），确保手机端/米家操作在松果屏毫秒级同步。

### 模块 B：多模态语音控制与 Agent 调度
1. **触发入口**：
   - 侧面物理 `Func` 按键：**短按**唤醒/开始语音指令，**长按 ≥ 1.2s** 一键切换硬件级隐私模式，**双击 ≤ 0.4s** 在待机屏与主界面间切换；
   - 屏幕顶栏固定 `[语音]` 按钮；
   - 语音悬浮弹窗展示录音状态、实时麦克风电平条（dBFS）、识别文本与执行回复。
2. **语音识别（ASR）**：16kHz 单声道 PCM 录音（带静音尾判提前结束与互斥锁），编码 WAV POST 至局域网 SenseVoice 服务（`http://192.168.9.57:9991/v1/audio/transcriptions`）。
3. **双层意图解析与工具执行（Intent Agent）**：
   - **L1 局域网/离线快路径**：中文规则解析器零延迟匹配“打开/关闭客厅灯”“空调调到25度”“打开窗帘”“启动观影模式”“开启隐私模式”“补光灯60%”等高频口令，外网断开时照常可用；
   - **L2 云端多模态实时全双工 / Tool Calling**：默认经 `wss://api.modelbest.cn/v1/realtime`（`MiniCPM-o-5.5`，`mode=full_duplex`，`input_mode=fc_duplex`）提供听+看+说全双工对话与 `HAToolExecutor` 工具调用，留空 API Key 时自动使用板载 `modelbest_devsig` 直通；同时保留 HTTP 回退模型（`fallback_http_model`，默认 `MiniCPM-V-4.7-35B-A3B`）与旧版 ASR/离线规则兜底。
   - **双工音频采集与回放**：通过 `o5-hwref-capture`（`hwref_route=3`、`48kHz` 播音重采样）使用 5 字节帧头协议（播放帧 `0x50`、清空缓冲帧 `0x46`）串行传输 PCM，并与录音/提示音共享仲裁锁避免竞态。
4. **播报路由（TTSRouter）与守护模式提示音**：
   - 守护模式提示音（`voice.guard_prompt_mode`）支持 `"static_wav"`（默认，预生成 8 条 PCM16 WAV 存于 `assets/audio/` 经 `aplay -q -D plughw:0,1` 异步播报）、`"voxcpm2"`（流式合成，统一固定参考音色 `builtin:zh-female-calm.wav`）、`"ha_speaker"` 与 `"off"`；
   - 高优先级客厅告警且 HA 在线时，可联动转发至客厅智能音箱播报并同步屏幕提示卡。
5. **高危动作安全分级**：门锁解锁、安防撤防（`lock.unlock`、`alarm_control_panel.alarm_disarm` 等）默认拦截并弹出屏幕二次确认卡，确认后才执行。

### 模块 C：客厅空间主动感知引擎（三级端云协同流水线）
| 层级 | 运行位置 | 职责 | 性能与隐私策略 |
| :--- | :--- | :--- | :--- |
| **L1 本地视觉初筛** | 板载 AX630C NPU（MaixPy） | 人形/宠物检测、ROI 重叠（沙发/玄关区）、离家后状态核查、异常低矮姿态初筛 | 无人 2 fps 降耗降温，检测到目标动态提速至 10 fps；日常画面不出局域网 |
| **L2 多模态深度复核** | MiniCPM-V / MiniCPM-o API | 仅当 L1 命中规则且冷却期已过时，上传单帧关键图 + HA 上下文做 JSON 结构化复核 | 区分“宠物睡觉 vs 啃咬抓挠沙发”“弯腰拿东西 vs 跌倒”；受每日额度预算保护 |
| **L3 局域网执行联动** | 本地 Agent + HA | 触发迎宾场景、音箱语音劝阻、离家忘关灯/窗提醒、HA 手机通知推送 | 全链路局域网毫秒级执行；单规则独立冷却防重复打扰 |

**内置 5 项感知规则（均可在“感知”页或 Web 后台独立启停）**：
1. `welcome_home`（玄关/客厅迎宾）：离开超过 `absence_threshold_s`（默认 180 秒）后重新检测到人进入（或 `away → home` 双向确认），触发回家问候/迎宾场景；
2. `auto_leave`（自动离家，两级滞回）：客厅持续无人超过 `threshold_s`（默认测试值 300 秒，稳定后建议 1800 秒）后自动进入 `away` 守护并触发离家场景；支持关灯前提醒（`pre_off_warn_s`）、双向防抖确认（`person_confirm_s`）、关灯后曝光跳变静默期（`post_leave_guard_s`）、冷却时长（`cooldown_s`）、仅跟踪人忽略宠物（`ignore_pets`）以及夜间/静音时段暂停；
3. `pet_on_sofa`（宠物上沙发劝阻）：宠物检测框持续进入客厅 `sofa` ROI 超过 `dwell_s`（默认 1.5 秒）→ L2 复核确认 → 语音劝阻 + 屏幕告警 + 可选 HA 通知；
4. `leave_audit`（离家防呆巡检）：触发离家模式时自动检查客厅/全屋未关闭灯光与开窗传感器并语音/屏幕提示；
5. `fall_guard`（跌倒看护，默认关闭可手动开启）：人体框宽高比呈横卧且位于画面下部持续 `dwell_s`（默认 2.5 秒）→ L2 复核确认 → 主动告警。

> **零图片落盘约束**：视觉关键帧仅存纯内存 `MemoryKeyframeRing`（上限 `150KB`），`data/` 目录仅允许持久化 `events.db*` 事件记录；隐私遮罩绘制异常时强制 fail-closed。

### 模块 D：Home Assistant 双向集成（Phase 1 + Phase 2 演进）
- **Phase 1（当前交付）**：HA REST + WebSocket 客户端，覆盖状态实时订阅、设备控制、场景触发、Webhook 调用与手机通知推送。
- **Phase 2（已预留扩展位）**：通过 MQTT Discovery 将松果CAM 注册为 HA 原生设备（`binary_sensor.pinea_presence`、`binary_sensor.pinea_pet_alert`、`switch.pinea_privacy_mode`、`light.pinea_fill_light`、`sensor.pinea_soc_temp`、`notify` 弹窗通道）。

### 模块 E：硬件隐私、7×24 可靠性与三级断网降级
1. **硬件级一键隐私模式**：顶栏点击 `[隐私]` 或长按 `Func` ≥ 1.2s，立即调用 `cam.close()` 释放摄像头与 `AX_POOL`、同步关闭 `A6` 指示灯、页面展示隐私盾牌，触控中控与物理键语音不受影响。
2. **资源单所有权 & 防 OTA 抢占**：
   - 继承 `BusyGuard`（维护 `/maixapp/modelbest/run/busy`）；
   - `VisionPipeline` 为 `camera.Camera` 唯一持有者，严禁多处并发打开；
   - `AudioManager` 通过互斥锁串行化录音与播音；
   - 主程序退出 `finally` 块严格依次停止线程、关闭相机与释放锁文件。
3. **热保护与系统看门狗（`SystemWatchdog`）**：周期采集 CPU、Linux 内存、CMM/NPU 显存、SoC 温度与 CW2015 电池电压；温度 ≥ 78℃ 自动开启 `throttled` 降帧保护，降至 ≤ 70℃ 恢复。
4. **三级断网降级**：
   - `online`（HA + 云端 VLM 均可用）：完整端云协同与多模态 Agent；
   - `lan_only`（外网断开 / 无 VLM Key，局域网正常）：触控控 HA、SenseVoice 语音、离线中文规则、L1 本地视觉规则全部照常可用，L2 降级为跳过或按 L1 策略决策；
   - `offline`（HA 断连）：本地时钟、硬件遥测、正面补光灯与自动重连退避照常工作。

### 模块 F：板载外设与排母扩展预留
- **板载即用**：正面补光灯（`B25 / PWM6`，`0/25/60/100%`）、底部状态灯（`A6`）、`CW2015` 电量计。
- **Phase 3 排母扩展**：`I2C7/I2C6` 接温湿度光照传感器、`UART2 (B0/B1)` 接 24GHz 毫米波存在雷达（隐私关摄后依然实现人来亮屏）、`PWM4/5` 接双轴巡检云台。

---

## 3. 640×480 UI 布局规范

```text
┌─────────────────────────────────────────────────────────────────┐  y: 0..44
│ 13:02  ● HA在线  客厅守护中          49℃  100%   [隐私]  [语音] │
├─────────────────────────────────────────────────────────────────┤  y: 44..424
│                                                                 │
│   主内容区 (640 × 380)：                                          │
│   · 首页 (Home)   ：客厅摘要卡 + 4 大场景按钮 + 最新空间洞察条       │
│   · 设备 (Devices)：房间胶囊 + 2×2 大设备卡片(灯/空调/窗帘/开关)     │
│   · 感知 (Vision) ：左侧 282×212 预览/框选 + 右侧 4 规则开关/复核    │
│   · 系统 (System) ：服务状态/VLM额度 + CPU/RAM/CMM/温度 + 补光灯     │
│                                                                 │
│   * 待机模式 (Standby)：全屏大时钟 + 客厅摘要，点击任意位置唤醒       │
├─────────────────────────────────────────────────────────────────┤  y: 424..480
│    [ 首页 ]        [ 设备 ]        [ 感知 ]        [ 系统 ]      │
└─────────────────────────────────────────────────────────────────┘
  * 浮层：语音交互弹窗 (VoiceOverlay) / 高危二次确认卡 (ConfirmDialog) / 告警横幅 (AlertToast)
```

---

## 4. 工程目录与核心契约

```text
pinea_home/
├── AGENTS.md / DESIGN.md / README.md / app.yaml / config.yaml / icon.png
├── config.py               # 分层配置合并（config.yaml + config.local.yaml + 环境变量）
├── hardware.py             # BusyGuard / B25 补光灯 / A6 状态灯 / Func 键手势识别
├── main.py                 # 640×480 主循环、服务编排、待机与安全退出
├── assets/
│   ├── audio/              # 8 条预生成守护模式静态提示音 WAV
│   ├── ui/                 # 640×480 预渲染 UI 切图与图标
│   └── voice/              # 统一固定参考音色（zh-female-calm.wav）
├── core/
│   ├── alert_dispatcher.py # 告警分发、静音时段与异步语音/HA 通知路由
│   ├── event_bus.py        # 线程安全发布订阅总线
│   ├── modelbest_auth.py   # ModelBest devsig 直通与 Bearer 鉴权
│   ├── o5_protocol.py      # MiniCPM-o 实时 WS 握手签名、编解码与重采样
│   ├── state_store.py      # 全局状态唯一数据源 + dirty 渲染通知
│   └── watchdog.py         # 系统遥测、温控迟滞降频、三态网络降级评估
├── ha/
│   ├── client.py           # HA WebSocket 实时订阅 + REST 轮询回退 + 服务调用
│   └── tools.py            # Agent 工具集 Schema + protected_entities 高危守卫
├── vision/
│   ├── event_store.py      # SQLite 感知事件库（data/events.db，不存图片）
│   ├── motion.py           # 轻量网格运动检测
│   ├── rules.py            # 确定性 ROI / 滞回自动离家 / 驻留 / 冷却 / 离家巡检规则引擎
│   ├── vlm_client.py       # 多模态复核客户端 + 日预算控制
│   └── pipeline.py         # 单实例 Camera + 内存关键帧环 + AX630C NPU 管线（严格响应隐私模式）
├── voice/
│   ├── audio_mgr.py        # 音频互斥仲裁、16kHz 录音/WAV 编码、aplay 播放与反馈提示音
│   ├── asr_client.py       # 局域网 SenseVoice ASR 客户端
│   ├── duplex_audio.py     # o5-hwref-capture 5 字节帧头协议双工后端与回声管理
│   ├── intent_agent.py     # 中文离线规则快解析 + 多模态 Tool Calling 兜底
│   ├── kws_worker.py       # 离线唤醒词监听
│   ├── o5_realtime_session.py # MiniCPM-o-5.5 实时全双工会话状态机
│   ├── offline_asr.py      # 板载离线 ASR
│   ├── tts_router.py       # 守护提示音（static_wav / voxcpm2 / ha_speaker）路由
│   ├── voice_ref.py        # 统一参考音色加载与 data URI 封装
│   └── voxcpm_client.py    # VoxCPM2 SSE 流式合成客户端
├── ui/
│   ├── theme.py            # Night Mode 调色板、卡片/按钮原语与 HitMap 命中测试
│   ├── screens/            # standby.py / home.py / devices.py / scenes.py / vision.py / system.py
│   └── overlays/           # voice_overlay.py / device_sheet.py / alert_toast.py
├── web/
│   ├── server.py           # stdlib HTTP 配置后台与 /api/* 路由（端口 8088）
│   ├── diagnostics.py      # HA / ASR / LLM / Realtime / TTS 诊断探测
│   └── static/             # 配置后台静态前端（index.html / app.js / style.css）
├── scripts/                # check.sh / deploy.sh / device_smoke.sh / voice_probe.sh / gen_prompt_wavs.py
└── tests/                  # 主机端单元测试（与 maix 硬件库解耦）
```

---

## 5. 分阶段实施路线与部署说明

- **Phase 1（MVP — 已交付）**：
  完整目录骨架、640×480 触控 UI、`Func` 三手势、HA REST+WS 双向控制与安全确认门、SenseVoice 语音控制与离线规则、L1/L2/L3 空间感知闭环（含运动检测、`events.db` 事件库、内存关键帧环、`auto_leave` 两级滞回自动离家）、Web 配置后台（8088）、温控看门狗与主机端单元测试。
- **Phase 1.5（实时全双工与守护语音 — 已交付）**：
  接入 `MiniCPM-o-5.5` 实时全双工语音/视觉对话（`o5-hwref-capture` 5 字节帧头协议 + `fc_duplex` 工具调用）、守护模式静态提示音（8 条 WAV）与 `VoxCPM2` 统一参考音色合成、音频互斥仲裁与实机语音探针脚本（`voice_probe.sh`）。
- **Phase 2（双向 MQTT & 历史回溯 — 规划中）**：
  新增 `ha/mqtt_bridge.py` 接入 Mosquitto 实现 MQTT Discovery 反向发现。
- **Phase 3（排母外设扩展 — 规划中）**：
  `UART2` 毫米波雷达唤醒、`I2C` 温湿度传感器、`PWM4/5` 双轴巡检云台。

### 上板部署与凭证配置
1. 创建 `pinea_home/config.local.yaml`（已被 `.gitignore` 忽略），填入 HA 长期访问令牌（Long-Lived Access Token）、真实 `entity_id` 以及可选的 API Key（留空可直通板载 `modelbest_devsig`）；
2. 主机端先跑 `./scripts/check.sh` 确认编译、JS 语法与全量单元测试通过；
3. 使用 `./scripts/deploy.sh --dry-run` 预览同步清单，确认后执行 `./scripts/deploy.sh --restart` 同步至 `/maixapp/apps/pinea_home` 并重启应用；
4. 使用 `./scripts/device_smoke.sh` 与 `./scripts/voice_probe.sh` 执行只读冒烟与语音链路探针验证。
