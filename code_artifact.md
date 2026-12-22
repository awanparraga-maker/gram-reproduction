# 个人手动操作清单（你只需要做这些事）

WorkBuddy 负责在**本地写代码、跑单元测试、推送 GitHub、以及最后算指标画图**；你只需要负责**腾讯云账号/工作空间授权、在 Cloud Studio 网页里点开 GPU 工作空间运行调度笔记本、搬运小体积特征文件**。

|   |   |   |
| - | - | - |

> 对应计划文档：`gram_workbuddy.md`（本目录下，v4 腾讯云 Cloud Studio 版）。主验收目标只有一项：**MSR-VTT 测试集 1,000 条上的 T-VAS 零样本检索**（T2V R@1 54.8 / R@10 82.9；V2T R@1 52.9 / R@10 82.9，容差 |ΔR@1| ≤ 0.5 个百分点）。图 3 相关性需要 **7 个模型变体**的特征，单模型算不了。

> 平台变更说明：Kaggle 触发风控后，按用户要求改用 **腾讯云 Cloud Studio**（浏览器 IDE）。Kaggle 的 `notebooks/kaggle_run.ipynb` 与 `configs/gram/retrieval-msrvtt.kaggle.json` 已删除，替换为 `notebooks/cloudstudio_run.ipynb` 与 `configs/gram/retrieval-msrvtt.cloudstudio.json`。

---

## 阶段一：本地准备（0 元，约 5～10 分钟）

- [ ] **1. 本地项目文件夹**：`D:\Workbuddy_work\gram-repro`（路径里尽量不要有中文和空格）。
- [ ] **2. GitHub 仓库**：`https://github.com/awanparraga-maker/gram-reproduction`（Public 或 Private 都可以），确保本机已能 `git push`（Cloud Studio 内可直接导入该仓库；Private 需在 Cloud Studio 配置 GitHub 授权，建议保持 Public）。
- [ ] **3. 确认代码已提交推送**：让 WorkBuddy 提交并推送本次 Cloud Studio 迁移改动，确认线上能看到 `notebooks/cloudstudio_run.ipynb`、`configs/gram/retrieval-msrvtt.cloudstudio.json`、`src/`、`scripts/`。
- [ ] **4. 确认本地测试通过**：WorkBuddy 已跑过 `scripts/test_local.py`（73 checks 通过）；该自测不依赖云端平台。

---

## 阶段二：Cloud Studio 云端跑官方评测与抽特征（免费额度内，约 40～90 分钟，图 3 多模型阶段另计）

> **Cloud Studio 免费 GPU 说明（以控制台实际页面为准）**：
>
> - 产品入口：`https://ide.cloud.tencent.com` 或 `https://cloudstudio.net`（腾讯云账号登录，需实名认证；独立于 Kaggle）。
> - GPU 规格：AI 模板工作空间可选 **GPU（Tesla T4 16GB，约 15GB 可用显存，8 核 32GB 内存）**；T4 **仅支持 fp16，不支持 bf16**，官方默认 `fp16=true / bf16=false` 可用。
> - 额度与计费：历史活动为每月 10,000 分钟免费 GPU；**现行规则可能变为资源包机时 + 每日额度 / 后付费**，务必在控制台确认额度与是否会自动转按量计费；**任务结束立即停止/关机工作空间**。
> - 存储：`/workspace` 为工作空间持久化磁盘（容量以 `df -h /workspace` 为准），不要假设无限；大文件放 `/workspace/data`、`/workspace/models`，不要进 Git。

### 2.1 准备数据与权重（一次性）

- [ ] **5. 上传 MSR-VTT 测试集到 `/workspace/data/msrvtt/`**：
  - 目录结构必须是：
    - `/workspace/data/msrvtt/video_test/<video_id>.mp4`（1,000 个）
    - `/workspace/data/msrvtt/audio_test/<video_id>.mp3`（1,000 个；官方 `msrvtt_ret` 只认 `.mp3`，缺一个少一条）
  - 建议本地先压成 `msrvtt-test.zip`，通过 Cloud Studio 文件树（资源管理器）上传到 `/workspace/data/`，再在终端：
    ```bash
    mkdir -p /workspace/data/msrvtt && cd /workspace/data && unzip -q msrvtt-test.zip -d msrvtt
    ```
  - 若已有腾讯云 COS 等对象存储，也可在工作空间用 `coscli`/`wget` 链接下载；上传后删除 zip 省空间。
- [ ] **6. 上传官方 checkpoint 到 `/workspace/models/`**：
  - 内容为官方 Model Zoo 的 `GRAM_pretrained_5modalities`（含 `ckpt/` 与 `log/`；**不要混入其他变体**）；
  - 官方权重托管在 Google Drive，**腾讯云机房通常无法直连 Google Drive**：请在本地或其他可访问环境下载后压成 zip 上传，解压到：  
    `/workspace/models/GRAM_pretrained_5modalities/{ckpt,log}`；
  - notebook §5 会自动在 `/workspace/models/` 下查找含 `ckpt/` 权重文件的目录作为 `MODEL_DIR`；缺了会直接报错停下。

### 2.2 创建并配置工作空间

- [ ] **7. 新建 Cloud Studio 工作空间**：登录后选择 **AI 模板 → PyTorch**，规格选择 **GPU（Tesla T4 16GB）**；如果只能创建 CPU 工作空间，进入工作空间后在规格设置中切换为 GPU 并重启。创建前确认账户额度与计费状态。
- [ ] **8. 导入项目**：通过 Cloud Studio「导入仓库 / Git」连接 `https://github.com/awanparraga-maker/gram-reproduction`，确保代码位于 `/workspace/gram-repro`；或在终端执行：
  ```bash
  git clone https://github.com/awanparraga-maker/gram-reproduction.git /workspace/gram-repro
  ```
  若 GitHub 克隆较慢，可重试或上传仓库 zip（保持目录为 `/workspace/gram-repro`）。
- [ ] **9. 打开调度笔记本**：在 IDE 中打开 `notebooks/cloudstudio_run.ipynb`（Cloud Studio 基于 VS Code，支持 Jupyter Notebook 编辑/运行；若无法运行 notebook，可按 `repro_outputs/COMMANDS.md` 在终端逐条执行等价命令）。

### 2.3 冒烟 → 全量 → 抽特征

- [ ] **10. §1～§2**：准备目录、克隆/定位项目与官方仓库，确认官方 commit 固定为 `285f44efb1f00090e23ce86284a8b7fb4ff8a008`。
- [ ] **11. §3 环境快照**：生成 `repro_outputs/cloudstudio_nvidia_smi.txt`、`cloudstudio_pip_freeze.txt`、`cloudstudio_df.txt`（**不要**在这里直接 `pip install -r requirements.txt` 覆盖系统预装 CUDA 版 torch；如环境不兼容，让 WorkBuddy 按文档建独立 conda/venv）。
- [ ] **12. §4 数据自检**：1,000 条标注 SHA256 正确、1,000 个 `.mp4` 与 1,000 个 `.mp3` 齐全；缺文件会直接报错停下，并生成 16 条冒烟子集 `configs/gram/smoke/descs_ret_test_smoke16.json`。
- [ ] **13. §5 定位 checkpoint**：确认 `MODEL_DIR` 指向 `/workspace/models/GRAM_pretrained_5modalities` 且 `ckpt/` 下有权重文件。
- [ ] **14. §6 官方冒烟（16 条）**：确认模型加载成功、前向完成、日志出现 `volume_T2D / volume_D2T` 与 R@K、无 NaN；`WANDB_MODE=disabled` 已规避 wandb。
- [ ] **15. §7 官方全量评测（1,000 条，主验收）**：跑完在 `repro_outputs/cloudstudio_official_full_eval.log` 中记录 T-VAS 零样本 T2V/V2T 的 R@1、R@10，与 54.8 / 82.9、52.9 / 82.9 对照（R@1 允许 ±0.5 个百分点）；同时确认 54.8/52.9 对应 `volume_*` 还是 `volume_ITM_*`。
- [ ] **16. §8 导出特征**：确认 `/workspace/gram_outputs/gram_pretrained_tvas/` 下生成 `features.pt` 与 `meta.json`（每模型约 8MB；`dim_ok/norm_ok` 为 True、样本数 1,000）。
- [ ] **17. 下载产物**：在终端打包（只含小特征，不含几 GB 权重）：
  ```bash
  cd /workspace && zip -r gram_feats.zip gram_outputs && zip -r gram_logs.zip gram-repro/repro_outputs
  ```
  然后在 Cloud Studio 左侧文件树右键 `gram_feats.zip` / `gram_logs.zip` → **Download**。
- [ ] **18. 图 3 多模型阶段（只有要完整复现图 3 才做，耗时更长）**：
  - 需要 7 个模型变体的特征：LanguageBind（零样本/微调）、VAST（零样本/微调）、GRAM（零样本/微调）、VALOR（微调）；
  - 每个变体用各自官方仓库/口径在同一批 1,000 个测试样本上导出，写入 `/workspace/gram_outputs/<variant>/`，跑完一个立刻打包下载并删除 `/workspace/models/` 里不再用的大权重，避免占满磁盘或耗尽机时；
  - 非 GRAM 模型权重下载地址/文件名如不确定，先问 WorkBuddy 或留空跳过（跳过就把图 3 记为“部分变体，不宣称复现 ρ”）。
- [ ] **19. 释放 GPU（非常重要）**：在 Cloud Studio 控制台点击 **停止 / 关机** 工作空间，确认状态不再是「运行中」，避免继续消耗机时或产生费用。

---

## 阶段三：回到本地收尾（0 元，约 5 分钟）

- [ ] **20. 放好特征文件**：把下载的 `gram_feats.zip` 解压，把 `gram_pretrained_tvas/`（含 `features.pt`、`meta.json`）放到本地 `gram-repro/outputs/`（或按 `eval_offline.py` 期望的 `outputs/<variant>/` 结构）。
- [ ] **21. 让 WorkBuddy 复核指标与画图**：告诉 WorkBuddy：“特征文件已放到 `outputs/`，请运行 `scripts/eval_offline.py`，在本地 CPU 复算 R@1、R@10，核对主目标 T-VAS 零样本 T2V R@1 54.8 / V2T R@1 52.9（±0.5 个百分点）；如 7 个变体的 `1−GRAM` 特征齐全，请按每模型 1 点计算 Pearson ρ（目标 0.923）并生成图 3 散点与图 6 示意矩阵。”
- [ ] **22. 检查结果**：查看终端输出的 R@1/R@10、是否在容差内、`outputs/` 里生成的图表，以及 `repro_outputs/` 里 WorkBuddy 记录的偏差说明。

---

## 阶段四：可选（只有免费额度不可用 / 想扩规模时才做）

- [ ] 如果 Cloud Studio 免费额度用尽或 GPU 规格不可用，或你想多跑几个子集：
  1. 选择其他按量计费的云端 GPU（或使用 Cloud Studio 付费规格），**先开“无卡/CPU 模式”**&#x88C5;好环境并拉好代码；
  2. 确认脚本能跑了再切换 GPU，跑 1～3 小时抽特征；
  3. 下载完特征立刻**停止/销毁实例**，避免闲置扣费。

---

## 随时自查（遇到疑问看这 4 行）

1. **代码放哪？** 本地写 + GitHub 同步；Cloud Studio 工作空间 `/workspace/gram-repro` 中通过 notebook §1–§2 克隆/固定官方仓库 commit `285f44ef…`（本地 `third_party/GRAM` 仅审计）。
2. **原始视频/音频与权重放哪？** Cloud Studio 工作空间 `/workspace/data/msrvtt/{video_test,audio_test}` 与 `/workspace/models/GRAM_pretrained_5modalities/`（zip 上传后解压；都不进 Git）。
3. **特征文件放哪？** 工作空间 `/workspace/gram_outputs/`（持久化、约 8MB/模型），打包 zip 后从 IDE 文件树下载回本地 `outputs/` 给 WorkBuddy 复核。
4. **指标怎么算通过？** 只有 T-VAS 零样本 R@1 在论文值 ±0.5 个百分点内才算“指标匹配”；图 3 必须 7 个变体齐全才算完整复现 ρ；图 6 只是定性示意。
