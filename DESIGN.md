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
   - **L2 云端多模态 Tool Calling**：对于复杂组合指令或带视觉问句（如“看看沙发上是谁”“帮我把客厅弄成适合看电影的状态”），在启用 VLM Key 且未处于隐私模式时按需截取单帧画面，经 OpenAI 兼容 `/chat/completions` 接口调用 `HAToolExecutor` 工具集执行。
4. **播报路由（TTSRouter）**：本机 1W 扬声器负责近场提示音与交互确认；当存在高优先级客厅告警（如宠物上沙发）且 HA 在线、已配置客厅智能音箱实体时，通过 HA TTS 服务自动转发到客厅音箱播报并同步屏幕提示卡。
5. **高危动作安全分级**：门锁解锁、安防撤防（`lock.unlock`、`alarm_control_panel.alarm_disarm` 等）默认拦截并弹出屏幕二次确认卡，确认后才执行。

### 模块 C：客厅空间主动感知引擎（三级端云协同流水线）
| 层级 | 运行位置 | 职责 | 性能与隐私策略 |
| :--- | :--- | :--- | :--- |
| **L1 本地视觉初筛** | 板载 AX630C NPU（MaixPy） | 人形/宠物检测、ROI 重叠（沙发/玄关区）、离家后状态核查、异常低矮姿态初筛 | 无人 2 fps 降耗降温，检测到目标动态提速至 10 fps；日常画面不出局域网 |
| **L2 多模态深度复核** | MiniCPM-V / MiniCPM-o API | 仅当 L1 命中规则且冷却期已过时，上传单帧关键图 + HA 上下文做 JSON 结构化复核 | 区分“宠物睡觉 vs 啃咬抓挠沙发”“弯腰拿东西 vs 跌倒”；受每日额度预算保护 |
| **L3 局域网执行联动** | 本地 Agent + HA | 触发迎宾场景、音箱语音劝阻、离家忘关灯/窗提醒、HA 手机通知推送 | 全链路局域网毫秒级执行；单规则独立冷却防重复打扰 |

**首批内置 4 项感知规则（均可在“感知”页独立启停）**：
1. `welcome_home`（玄关/客厅迎宾）：离开超过 `absence_threshold_s`（默认 180 秒）后重新检测到人进入，触发回家问候/迎宾场景；
2. `pet_on_sofa`（宠物上沙发劝阻）：宠物检测框持续进入客厅 `sofa` ROI 超过 `dwell_s`（默认 1.5 秒）→ L2 复核确认 → 语音劝阻 + 屏幕告警 + 可选 HA 通知；
3. `leave_audit`（离家防呆巡检）：触发离家模式时自动检查客厅/全屋未关闭灯光与开窗传感器并语音/屏幕提示；
4. `fall_guard`（跌倒看护，默认关闭可手动开启）：人体框宽高比呈横卧且位于画面下部持续 `dwell_s`（默认 2.5 秒）→ L2 复核确认 → 主动告警。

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
├── DESIGN.md / README.md / app.yaml / config.yaml / icon.png
├── config.py               # 分层配置合并（config.yaml + config.local.yaml + 环境变量）
├── hardware.py             # BusyGuard / B25 补光灯 / A6 状态灯 / Func 键手势识别
├── main.py                 # 640×480 主循环、服务编排、待机与安全退出
├── core/
│   ├── event_bus.py        # 线程安全发布订阅总线
│   ├── state_store.py      # 全局状态唯一数据源 + dirty 渲染通知
│   └── watchdog.py         # 系统遥测、温控迟滞降频、三态网络降级评估
├── ha/
│   ├── client.py           # HA WebSocket 实时订阅 + REST 轮询回退 + 服务调用
│   └── tools.py            # Agent 工具集 Schema + 高危动作二次确认守卫
├── vision/
│   ├── rules.py            # 确定性 ROI / 驻留 / 冷却 / 离家巡检规则引擎
│   ├── vlm_client.py       # OpenAI 兼容 MiniCPM-V/o 复核客户端 + 日预算控制
│   └── pipeline.py         # 单实例 Camera + AX630C NPU 管线（严格响应隐私模式）
├── voice/
│   ├── audio_mgr.py        # 16kHz 互斥录音/播音 + WAV 编码 + 反馈提示音
│   ├── asr_client.py       # 局域网 SenseVoice ASR 客户端
│   ├── tts_router.py       # 本机提示 + HA 客厅智能音箱 TTS 转发路由
│   └── intent_agent.py     # 中文离线规则快解析 + 多模态 LLM Tool Calling
└── ui/
    ├── theme.py            # Night Mode 调色板、卡片/按钮原语与 HitMap 命中测试
    ├── screens/            # standby.py / home.py / devices.py / vision.py / system.py
    └── overlays/           # voice_overlay.py / alert_toast.py
```

---

## 5. 分阶段实施路线与部署说明

- **Phase 1（MVP — 本次落盘实现）**：
  完整目录骨架、640×480 5 视图 + 3 浮层触控 UI、`Func` 三手势、HA REST+WS 双向控制与安全确认门、SenseVoice 语音控制与离线规则、L1/L2/L3 空间感知闭环、温控看门狗与全套主机端单元测试。
- **Phase 2（双向 MQTT & 历史回溯）**：
  新增 `ha/mqtt_bridge.py` 接入 Mosquitto 实现 MQTT Discovery 反向发现、本地告警截图轮转存储。
- **Phase 3（实时语音打断与排母外设）**：
  MiniCPM-o 流式语音交互、`UART2` 毫米波雷达唤醒、`I2C` 温湿度传感器。

### 上板部署与凭证配置
1. 复制并创建 `pinea_home/config.local.yaml`（已被 `.gitignore` 忽略），填入 HA 长期访问令牌（Long-Lived Access Token）、真实 `entity_id` 以及可选的 MiniCPM API Key；
2. 打包或 `scp -r pinea_home root@<松果CAM_IP>:/maixapp/apps/pinea_home`；
3. 主机端先跑 `python3 -m unittest discover -s tests -v` 验证逻辑无误后再上板联调。
