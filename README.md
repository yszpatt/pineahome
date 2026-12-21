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

ai:
  api_base: "https://api.example.com/v1"
  api_key: "你的_MiniCPM_API_Key"
  model: "MiniCPM-V"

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

所有核心逻辑、HA 工具安全门、空间感知规则、语音意图解析与看门狗策略均与 `maix` 硬件库解耦，可在开发机直接运行测试：

```bash
python3 -m compileall -q .
python3 -m unittest discover -s tests -v
```

## 上板运行

将 `pinea_home/` 同步到设备端 `/maixapp/apps/pinea_home` 后启动 `python3 main.py`（或在 MaixOS 应用桌面点击 **松果智控终端** 图标运行）。
