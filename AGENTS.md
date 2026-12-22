# AGENTS.md — PineaHome 运维与开发 Runbook

面向 MaixCAM2（AX630C，640×480 2.4" 触摸屏）的客厅桌面智能家居中控与主动空间感知应用。

## 项目定位与目录速览

| 目录 | 职责 |
| --- | --- |
| `core/` | 事件总线、状态存储、告警分发、看门狗、O5 协议与 ModelBest 鉴权 |
| `vision/` | 摄像头管线、内存关键帧环、运动检测、规则引擎、VLM 客户端、事件库 |
| `voice/` | KWS 唤醒、离线/在线 ASR、音频管理、TTS 路由、O5 实时全双工会话 |
| `ha/` | Home Assistant REST 客户端与受保护实体安全门（`protected_entities`） |
| `ui/` | LVGL/Canvas 主题、页面与叠加层渲染 |
| `web/` | stdlib HTTP 配置后台、诊断接口、静态前端（`web/static/`） |
| `assets/` | 静态 UI 切图（`assets/ui/`）、守护模式提示音（`assets/audio/`）与统一参考音色（`assets/voice/`） |
| `tests/` | 主机端单元测试（与 `maix` 硬件库解耦） |
| `scripts/` | 本地检查、部署、实机冒烟、语音探针与资源生成脚本 |

## 常用命令

```bash
./scripts/check.sh                        # compileall + node --check + 全量 unittest
./scripts/check.sh --quick                # 仅 compileall + node --check
./scripts/check.sh --target tests/test_scenes_rules.py
./scripts/deploy.sh --dry-run             # 仅预览 rsync 清单与远端 stat，不写设备
./scripts/deploy.sh --restart             # 同步后经 auto_start.txt 重启 launcher.service
./scripts/device_smoke.sh                 # 实机只读冒烟（零控灯、零云端额度）
./scripts/device_smoke.sh --with-ai       # 显式开启云端 realtime/llm/vision ask 探测
./scripts/voice_probe.sh                  # 语音链路只读探针（零外放、零密钥回显）
./scripts/voice_probe.sh --with-cloud     # 含设备端 devsig 只读云端模型与 VoxCPM2 首包探测
./scripts/gen_prompt_wavs.py --dry-run    # 预览守护模式静态提示音 WAV 批量生成清单
```

- 手工全量单测：`PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v`
- 手工编译：`PYTHONPYCACHEPREFIX=/tmp/pinea_pycache python3 -m compileall -q .`
- JS 语法：`node --check web/static/app.js`

## 实机 SSH / 重启与安全红线

- 设备地址固定使用 `root@192.168.9.32`（漏写 `root@` 会卡密码）；Web 后台 `http://192.168.9.32:8088`。
- 远端应用目录：`/maixapp/apps/pinea_home`。
- 重启命令：`echo pinea_home > /maixapp/auto_start.txt && systemctl restart launcher.service && rm -f /maixapp/auto_start.txt`。
- **严禁读取、修改或回显 `config.local.yaml` 及任何密钥 / Token**；部署脚本只记录其 `stat` 并校验同步前后一致。
- **严禁未经授权执行 `push` / `merge` / `tag` / 真实部署或重启设备**。
- **严禁控制真实电源插座，严禁未经确认操作灯 / 锁**；场景调试动作必须走 `protected_entities` 守卫。
- 同步必须强制排除：`config.local.yaml`、`data/`、`tmp/`、`tests/`、`scripts/`、`.git`、`.git*`、`__pycache__/`、`*.pyc`、`.DS_Store`。

## MaixCAM2 / MiniCPM-o-5.5 硬件与协议避坑清单（实测）

- **TTS 播放**：禁用 `maix.audio.Player.play()` 流式播 TTS（会触发 GIL 冻屏并断麦）；改走 `o5-hwref-capture` 或 `aplay -q -D plughw:0,1`。
- **`o5-hwref-capture` 协议**：stdin 仅接受 5 字节帧头协议（播放帧 `struct.pack('<BI', 0x50, len(chunk)) + chunk`，偶数长度且 ≤ `0xFFFA`；清空缓冲帧 `0x46` + 长度 `0`），严禁直接写入裸 PCM。
- **守护模式提示音与音色**：默认 `voice.guard_prompt_mode: "static_wav"`（8 条预生成 WAV 存于 `assets/audio/`，规则触发异步播放）；VoxCPM2 统一固定参考音色 `builtin:zh-female-calm.wav`（`assets/voice/`）。
- **图像对象**：`maix.image.Image` 的 `size` / `mode` 是 callable（需调用取值），且没有 `convert` 方法；编码必须走 `to_jpeg`。
- **绘制与遮罩**：`draw_rect` 颜色必须传 `image.Color.from_rgb(0,0,0)` 对象；隐私遮罩失败必须 fail-closed，返回 `None`。
- **MiniCPM-o-5.5 协议**：默认实时模型 `MiniCPM-o-5.5`，仅走 `wss://api.modelbest.cn/v1/realtime`（`mode=full_duplex`，配 `modelbest_devsig` 直通）；禁止打 HTTP `/chat/completions`（会返回 404 `lis_route_denied`）。HTTP 回退模型单独配置为 `fallback_http_model`（默认 `MiniCPM-V-4.7-35B-A3B`），绝不复用 realtime 模型 ID。
- **零图片落盘**：严格禁止图片/视频落盘，`data/` 仅允许 `events.db*`；`MemoryKeyframeRing` 纯内存保存，总量上限 `150KB`。
- **场景调试绑定与自动离家**：
  - `scene.leave_home` → 关闭 `light.philips_cn_53515531_bulb_s_2_light`
  - `scene.home_welcome` → 打开 `light.philips_cn_53515531_bulb_s_2_light`
  - 两者均须经 `protected_entities` 守卫，禁止绕过安全门直接调用 HA。
  - `auto_leave` 采用两级滞回防抖（无人计时 `threshold_s`、双向确认 `person_confirm_s`、关灯前提醒 `pre_off_warn_s`、关灯后静默期 `post_leave_guard_s`），默认测试阈值 `300s`，稳定后可在 Web 后台调整。

## 提交与验证习惯

- 改动前先跑对应单测作基线；交付前至少跑 `bash -n scripts/*.sh` 与 `./scripts/check.sh --quick`。
- 不修改无关既有业务代码；提交信息用清晰的中文/英文短句说明意图。
