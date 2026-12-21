# `configs/gram/` — 官方配置快照与路径适配副本

固定官方仓库 commit：`285f44efb1f00090e23ce86284a8b7fb4ff8a008`（2024-12-19）
来源：`https://raw.githubusercontent.com/Giordano-Cicchetti/GRAM/285f44efb1f00090e23ce86284a8b7fb4ff8a008/config/gram/...`

## 1. `official_snapshot/`（逐字节官方原件，仅作审计基准，勿改）

| 文件 | 官方路径 | SHA256 |
| :--- | :--- | :--- |
| `default_model_cfg.json` | `config/gram/default_model_cfg.json` | `d4ffe6e85e96a82f0311fb4251e75b458ecebf01a8c989f805448910543b2abc` |
| `default_run_cfg.json` | `config/gram/default_run_cfg.json` | `86e9750a5eaecd2e7b5e3c30ec325753be36f0e2607c9d99321d949127456a73` |
| `retrieval-msrvtt.json` | `config/gram/finetune_cfg/retrieval-msrvtt.json` | `7d7ad6a6ad1a683c1c89c28e37280b68161cb8a81671645e577fe399905345da` |

官方 `retrieval-msrvtt.json` 含作者机器硬编码路径 `/mnt/media/HDD_4TB/giordano/MSRVTT/...`，保持原样以便审计。

关键协议字段（未改动，来自上述快照）：
- 测试 val 项：`task = "ret%tvas"`、`vision_sample_num = 8`、`audio_sample_num = 1`、`vision_format = "video_rawvideo"`、`vision_transforms = "crop_flip"`、`batch_size = 64`、`txt = "datasets/annotations/msrvtt/descs_ret_test.json"`。
- 训练 train 项：`vision_sample_num = 4`、`task = "ret%tv%ta"`（**不可用于测试**）。
- `default_model_cfg.json`：`contra_dim = 512`、`vision_encoder_type = "evaclip01_giant"`、`audio_encoder_type = "beats"`、`vision_resolution = 224`、`audio_melbins = 64`、`audio_target_length = 1024`、`itm_rerank_num = 50`、`ret_bidirection_evaluation = false`。
- `default_run_cfg.json`：`fp16 = true`、`bf16 = false`、`use_ddp = true` 等。

## 2. `retrieval-msrvtt.colab.json`（可用于 Colab 的副本，只改路径字段）

相对官方快照**仅以下 6 个字段**改变（其余键与值逐项相同）：

| 字段 | 官方快照值 | colab 副本值 |
| :--- | :--- | :--- |
| `run_cfg.default` | `./config/gram/default_run_cfg.json` | `/content/gram-repro/configs/gram/official_snapshot/default_run_cfg.json` |
| `model_cfg.default` | `./config/gram/default_model_cfg.json` | `/content/gram-repro/configs/gram/official_snapshot/default_model_cfg.json` |
| `data_cfg.train[0].vision` | `/mnt/media/HDD_4TB/giordano/MSRVTT/videos/videos` | `/content/data/msrvtt/video_train` |
| `data_cfg.train[0].audio` | `/mnt/media/HDD_4TB/giordano/MSRVTT/audios` | `/content/data/msrvtt/audio_train` |
| `data_cfg.val[0].vision` | `/mnt/media/HDD_4TB/giordano/MSRVTT/video_test` | `/content/data/msrvtt/video_test` |
| `data_cfg.val[0].audio` | `/mnt/media/HDD_4TB/giordano/MSRVTT/audio_test` | `/content/data/msrvtt/audio_test` |

SHA256：`0633a083e0143389b21ed38369f82c1fb95216c1c965639fbc5f7588403756ec`

注意：`txt` 字段仍为官方相对路径 `datasets/annotations/msrvtt/descs_ret_test.json`，因此运行 `run.py` 时工作目录必须是官方仓库根目录 `/content/gram-repro/third_party/GRAM`（笔记本即如此执行）。

若你的项目/数据路径不是 `/content/gram-repro`、`/content/data/msrvtt`，**只修改对应路径字段**并在此文件记录 diff（同时写入 `repro_outputs/SCIENTIFIC_CHANGELOG.md`）。

## 3. `smoke/retrieval-msrvtt.smoke16.json`（仅冒烟，不可用于指标结论）

基于 colab 副本再改 2 个字段，用于 16 条样本冒烟：
- `data_cfg.val[0].txt` → `/content/gram-repro/configs/gram/smoke/descs_ret_test_smoke16.json`
  （该文件由 `notebooks/colab_extract.ipynb` 从官方 `descs_ret_test.json` 取前 16 条生成，不手工改写 `desc/subtitle`）
- `data_cfg.val[0].batch_size` → `16`

SHA256：`cb3ab0e2766280f28f5eeef37d25814da658f13e7e607c0bc7169935c32deb11`

其余字段（含 `vision_sample_num = 8`、`task = "ret%tvas"` 等）均与官方一致。冒烟结果**不能**作为 `|ΔR@1| <= 0.5 pp` 的判定依据。
