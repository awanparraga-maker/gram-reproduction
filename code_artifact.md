# 个人手动操作清单（你只需要做这些事）

WorkBuddy 负责在**本地写代码、跑单元测试、推送 GitHub、以及最后算指标画图**；你只需要负责**魔搭 ModelScope 账号/阿里云绑定授权、启动 Notebook GPU 实例、上传数据与权重、运行调度笔记本并下载小体积特征**。

|   |   |   |
| - | - | - |

> 对应计划文档：`gram_workbuddy.md`（本目录下，v5 魔搭 ModelScope Notebook 版）。主验收目标只有一项：**MSR-VTT 测试集 1,000 条上的 T-VAS 零样本检索**（T2V R@1 54.8 / R@10 82.9；V2T R@1 52.9 / R@10 82.9，容差 |ΔR@1| ≤ 0.5 个百分点）。图 3 相关性需要 **7 个模型变体**的特征，单模型算不了。

> 平台变更说明：Kaggle 触发风控后曾改用腾讯云 Cloud Studio，现按用户要求改为 **魔搭 ModelScope Notebook**（底层阿里云 PAI-DSW）。历史平台文件（`notebooks/kaggle_run.ipynb`、`notebooks/cloudstudio_run.ipynb` 及对应 `configs/gram/retrieval-msrvtt.{kaggle,cloudstudio}.json`）均已删除，现行文件为 `notebooks/modelscope_run.ipynb` 与 `configs/gram/retrieval-msrvtt.modelscope.json`。

---

## 阶段一：本地准备（0 元，约 5～10 分钟）

- [ ] **1. 本地项目文件夹**：`D:\Workbuddy_work\gram-repro`（路径里尽量不要有中文和空格）。
- [ ] **2. GitHub 仓库**：`https://github.com/awanparraga-maker/gram-reproduction`（Public 或 Private 都可以），确保本机已能 `git push`（ModelScope 访问 GitHub 可能受限，主要用它在本地同步；云端可直接上传 zip）。
- [ ] **3. 确认代码已提交推送**：让 WorkBuddy 提交并推送本次 ModelScope 迁移改动，确认线上能看到 `notebooks/modelscope_run.ipynb`、`configs/gram/retrieval-msrvtt.modelscope.json`、`src/`、`scripts/`。
- [ ] **4. 确认本地测试通过**：WorkBuddy 已跑过 `scripts/test_local.py`（73 checks 通过）；该自测不依赖云端平台。

---

## 阶段二：魔搭 ModelScope Notebook 跑官方评测与抽特征（免费额度内，约 40～90 分钟；图 3 多模型阶段另计）

> **ModelScope Notebook 免费资源说明（以官方页面实时显示为准）**：
>
> - 入口：`https://modelscope.cn/my/mynotebook`（国际站 `https://modelscope.ai/my/mynotebook`）；注册/登录魔搭账号后，按提示**绑定阿里云账号**（通常需实名认证，授权时勾选全部选项，漏勾会失败）领取免费初始额度。
> - GPU 环境：**NVIDIA A10 24GB 显存、8 核 32GB 内存**（底层阿里云 PAI-DSW）；免费 GPU 初始额度约 **36 小时**（新用户一次性，并非每月刷新；以页面倒计时为准）；CPU 环境（8 核 32GB）长期免费。
> - 使用限制：**单次运行上限 10 小时**，**空闲超过 1 小时自动关闭**；**关闭浏览器/离开页面不会停止实例**，任务结束务必在「我的 Notebook」页面点击**停止**，避免空耗 GPU 额度。
> - 持久化存储：`/mnt/workspace` 挂载 **100GB** 免费持久化存储（实例关闭后保留，不提供 SLA，重要数据请自行下载备份；长期无活动可能被清理）；用 `du -sh /mnt/workspace` / `df -h /mnt/workspace` 查看用量。
> - 网络：外网访问受限（官方说明包括 HuggingFace 等，Google Drive 通常不可用）；GitHub 克隆/安装依赖可能失败或较慢，可改用上传 zip、魔搭站内数据集/模型下载。

### 2.1 准备数据与权重（一次性）

- [ ] **5. 上传 MSR-VTT 测试集到 `/mnt/workspace/data/msrvtt/`**：
  - 目录结构必须是：
    - `/mnt/workspace/data/msrvtt/video_test/<video_id>.mp4`（1,000 个）
    - `/mnt/workspace/data/msrvtt/audio_test/<video_id>.mp3`（1,000 个；官方 `msrvtt_ret` 只认 `.mp3`，缺一个少一条）
  - 建议本地先压成 `msrvtt-test.zip`，通过 WebIDE/JupyterLab 左侧文件树上传到 `/mnt/workspace/`，再在终端：
    ```bash
    mkdir -p /mnt/workspace/data/msrvtt && unzip -q /mnt/workspace/msrvtt-test.zip -d /mnt/workspace/data/msrvtt
    rm -f /mnt/workspace/msrvtt-test.zip
    ```
  - 也可把数据打成魔搭数据集或放到可访问的对象存储再在实例内下载；上传后删除 zip 省空间（总配额 100GB）。
- [ ] **6. 上传官方 checkpoint 到 `/mnt/workspace/models/`**：
  - 内容为官方 Model Zoo 的 `GRAM_pretrained_5modalities`（含 `ckpt/` 与 `log/`；**不要混入其他变体**）；
  - 官方权重托管在 Google Drive，ModelScope Notebook 外网受限、无法直连：请在本地或其他可访问环境下载后压成 zip 上传，解压到：  
    `/mnt/workspace/models/GRAM_pretrained_5modalities/{ckpt,log}`；
  - notebook §5 会自动在 `/mnt/workspace/models/` 下查找含 `ckpt/` 权重文件的目录作为 `MODEL_DIR`；缺了会直接报错停下。

### 2.2 启动 Notebook 实例并导入项目

- [ ] **7. 启动 Notebook 实例**：打开「我的 Notebook」→ 选择 **GPU 环境**（页面显示 A10 24GB / 8 核 32GB 规格，默认镜像即可）→ 点击启动/查看实例；若弹出新版提示，选择「体验新版」进入 WebIDE（或使用 JupyterLab）。
- [ ] **8. 放置项目代码到 `/mnt/workspace/gram-repro`**：首选在 WebIDE 终端尝试：
  ```bash
  git clone https://github.com/awanparraga-maker/gram-reproduction.git /mnt/workspace/gram-repro
  ```
  若外网受限导致 GitHub 克隆失败：在本地把仓库压成 `gram-reproduction.zip`，通过文件树上传到 `/mnt/workspace/` 后解压，确保顶层目录为 `/mnt/workspace/gram-repro`。
- [ ] **9. 打开调度笔记本**：在 WebIDE/JupyterLab 中打开 `notebooks/modelscope_run.ipynb`（若无法运行 notebook，可按 `repro_outputs/COMMANDS.md` 在终端逐条执行等价命令）。

### 2.3 冒烟 → 全量 → 抽特征

- [ ] **10. §1～§2**：准备目录、克隆/定位项目与官方仓库，确认官方 commit 固定为 `285f44efb1f00090e23ce86284a8b7fb4ff8a008`。
- [ ] **11. §3 环境快照**：生成 `repro_outputs/modelscope_nvidia_smi.txt`、`modelscope_pip_freeze.txt`、`modelscope_df.txt`（**不要**在这里直接 `pip install -r requirements.txt` 覆盖系统预装 CUDA 版 torch；如环境不兼容，让 WorkBuddy 按文档建独立 conda/venv）。确认 `nvidia-smi` 显示 A10 24GB，官方默认仍用 `fp16=true / bf16=false`。
- [ ] **12. §4 数据自检**：1,000 条标注 SHA256 正确、1,000 个 `.mp4` 与 1,000 个 `.mp3` 齐全；缺文件会直接报错停下，并生成 16 条冒烟子集 `configs/gram/smoke/descs_ret_test_smoke16.json`。
- [ ] **13. §5 定位 checkpoint**：确认 `MODEL_DIR` 指向 `/mnt/workspace/models/GRAM_pretrained_5modalities` 且 `ckpt/` 下有权重文件。
- [ ] **14. §6 官方冒烟（16 条）**：确认模型加载成功、前向完成、日志出现 `volume_T2D / volume_D2T` 与 R@K、无 NaN；`WANDB_MODE=disabled` 已规避 wandb。
- [ ] **15. §7 官方全量评测（1,000 条，主验收）**：跑完在 `repro_outputs/modelscope_official_full_eval.log` 中记录 T-VAS 零样本 T2V/V2T 的 R@1、R@10，与 54.8 / 82.9、52.9 / 82.9 对照（R@1 允许 ±0.5 个百分点）；同时确认 54.8/52.9 对应 `volume_*` 还是 `volume_ITM_*`。
- [ ] **16. §8 导出特征**：确认 `/mnt/workspace/gram_outputs/gram_pretrained_tvas/` 下生成 `features.pt` 与 `meta.json`（每模型约 8MB；`dim_ok/norm_ok` 为 True、样本数 1,000）。
- [ ] **17. 下载产物**：在终端打包（只含小特征与日志，不含几 GB 权重）：
  ```bash
  cd /mnt/workspace && zip -r gram_feats.zip gram_outputs && zip -r gram_logs.zip gram-repro/repro_outputs && ls -lh gram_*.zip
  ```
  然后在 WebIDE/JupyterLab 左侧文件树右键 `gram_feats.zip` / `gram_logs.zip` → **Download**。
- [ ] **18. 图 3 多模型阶段（只有要完整复现图 3 才做，耗时更长）**：
  - 需要 7 个模型变体的特征：LanguageBind（零样本/微调）、VAST（零样本/微调）、GRAM（零样本/微调）、VALOR（微调）；
  - 每个变体用各自官方仓库/口径在同一批 1,000 个测试样本上导出，写入 `/mnt/workspace/gram_outputs/<variant>/`，跑完一个立刻打包下载并删除 `/mnt/workspace/models/` 里不再用的大权重，避免占满 100GB 持久化存储或耗尽 36 小时 GPU 额度；
  - 非 GRAM 模型权重下载地址/文件名如不确定，先问 WorkBuddy 或留空跳过（跳过就把图 3 记为“部分变体，不宣称复现 ρ”）。
- [ ] **19. 停止实例（非常重要）**：回到 ModelScope「我的 Notebook」页面点击 **停止**，确认实例不再运行；关闭浏览器不会停止实例，空闲 1 小时虽会自动关闭但仍会消耗额度；单次运行不超过 10 小时。

---

## 阶段三：回到本地收尾（0 元，约 5 分钟）

- [ ] **20. 放好特征文件**：把下载的 `gram_feats.zip` 解压，把 `gram_pretrained_tvas/`（含 `features.pt`、`meta.json`）放到本地 `gram-repro/outputs/`（或按 `eval_offline.py` 期望的 `outputs/<variant>/` 结构）。
- [ ] **21. 让 WorkBuddy 复核指标与画图**：告诉 WorkBuddy：“特征文件已放到 `outputs/`，请运行 `scripts/eval_offline.py`，在本地 CPU 复算 R@1、R@10，核对主目标 T-VAS 零样本 T2V R@1 54.8 / V2T R@1 52.9（±0.5 个百分点）；如 7 个变体的 `1−GRAM` 特征齐全，请按每模型 1 点计算 Pearson ρ（目标 0.923）并生成图 3 散点与图 6 示意矩阵。”
- [ ] **22. 检查结果**：查看终端输出的 R@1/R@10、是否在容差内、`outputs/` 里生成的图表，以及 `repro_outputs/` 里 WorkBuddy 记录的偏差说明。

---

## 阶段四：可选（只有免费额度不可用 / 想扩规模时才做）

- [ ] 如果免费 GPU 额度（约 36 小时）用尽或 A10 不可用，或你想多跑几个子集：
  1. 可先用长期免费的 CPU 环境（8 核 32GB）配置代码与数据，再切换到 GPU 或购买算力；
  2. 确认脚本能跑了再跑 GPU 任务，跑 1～3 小时抽特征；
  3. 下载完特征立刻**停止实例**，避免闲置消耗额度/产生费用。

---

## 随时自查（遇到疑问看这 4 行）

1. **代码放哪？** 本地写 + GitHub 同步；ModelScope Notebook `/mnt/workspace/gram-repro` 中通过 notebook §1–§2 克隆或上传解压官方仓库并固定 commit `285f44ef…`（本地 `third_party/GRAM` 仅审计）。
2. **原始视频/音频与权重放哪？** ModelScope 持久化目录 `/mnt/workspace/data/msrvtt/{video_test,audio_test}` 与 `/mnt/workspace/models/GRAM_pretrained_5modalities/`（zip 通过文件树上传后解压；都不进 Git）。
3. **特征文件放哪？** `/mnt/workspace/gram_outputs/`（100GB 持久化、约 8MB/模型），打包 zip 后从 WebIDE/JupyterLab 文件树下载回本地 `outputs/` 给 WorkBuddy 复核。
4. **指标怎么算通过？** 只有 T-VAS 零样本 R@1 在论文值 ±0.5 个百分点内才算“指标匹配”；图 3 必须 7 个变体齐全才算完整复现 ρ；图 6 只是定性示意。
