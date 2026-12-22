# PineaHome（松果智控终端）

面向 **MaixCAM2 / 松果CAM（AX630C，640×480 2.4" 电容触摸屏）** 的客厅桌面智能家居控制终端与主动空间感知应用。

完整架构与功能设计见 [DESIGN.md](./DESIGN.md)。

## 快速配置

不要把密钥直接写进 `config.yaml`。请在 `pinea_home/` 下新建 `config.local.yaml`（已被 `.gitignore` 忽略）覆盖你的真实环境参数：

```yaml
home_assistant:
  url: "http://192.168.9.28:8123"
  token: "你的_HA_Long_Lived_Access_Token"

voice:
  asr_url: "http://192.168.9.57:9991/v1"
  speaker_entity: "media_player.living_room_speaker"
  guard_prompt_mode: "static_wav"        # "off" | "static_wav" | "voxcpm2" | "ha_speaker"
  tts_ref_audio: "builtin:zh-female-calm.wav"

ai:
  protocol: "o5_realtime"                # 默认 MiniCPM-o-5.5 实时全双工
  api_base: "https://api.modelbest.cn/v1"
  realtime_url: "wss://api.modelbest.cn/v1/realtime"
  api_key: ""                            # 留空自动使用板载 modelbest_devsig
  model: "MiniCPM-o-5.5"
  fallback_http_model: "MiniCPM-V-4.7-35B-A3B"

rooms:
  - id: "living_room"
    name: "客厅"
    devices:
      - entity_id: "light.living_room_main"
        name: "客厅主灯"
        type: "light"
      - entity_id: "climate.living_room_ac"
        name: "客厅空调"
        type: "climate"
      - entity_id: "cover.living_room_curtain"
        name: "客厅窗帘"
        type: "cover"
```

也支持通过环境变量注入：`PINEA_HA_URL`、`PINEA_HA_TOKEN`、`PINEA_ASR_URL`、`PINEA_VLM_URL`、`PINEA_VLM_API_KEY`、`PINEA_VLM_MODEL`。

## 主机端测试

所有核心逻辑、HA 工具安全门、空间感知规则、语音对话协议与看门狗策略均与 `maix` 硬件库解耦，可在开发机直接运行检查：

```bash
./scripts/check.sh          # compileall + node --check + 全量 unittest
./scripts/check.sh --quick  # 仅 compileall + node --check
```

## 上板部署与验证

设备端应用目录为 `/maixapp/apps/pinea_home`，Web 配置后台位于 `http://<设备IP>:8088`（默认 `192.168.9.32:8088`）：

```bash
./scripts/deploy.sh --dry-run   # 预览同步清单与 config.local.yaml stat，不写入设备
./scripts/deploy.sh --restart   # 同步并重启 launcher.service
./scripts/device_smoke.sh       # 实机只读冒烟（零控灯、零云端额度）
./scripts/voice_probe.sh        # 语音链路只读探针（零外放、零密钥回显）
```

也可在 MaixOS 应用桌面点击 **松果智控终端** 图标运行。如需重新生成守护模式静态提示音 WAV，可运行 `./scripts/gen_prompt_wavs.py --dry-run` 预览。

完整运维与安全规范见 [AGENTS.md](./AGENTS.md)。
