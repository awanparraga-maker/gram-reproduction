# 个人手动操作清单（你只需要做这些事）

WorkBuddy 负责在**本地写代码、跑单元测试、推送 GitHub、以及最后算指标画图**；你只需要负责**授权、点开 Kaggle 网页跑免费 GPU、搬运小体积特征文件**。

|   |   |   |
| - | - | - |

|   |   |   |
| - | - | - |

> 对应计划文档：`gram_workbuddy.md`（本目录下，v3 Kaggle 版）。主验收目标只有一项：**MSR-VTT 测试集 1,000 条上的 T-VAS 零样本检索**（T2V R@1 54.8 / R@10 82.9；V2T R@1 52.9 / R@10 82.9，容差 |ΔR@1| ≤ 0.5 个百分点）。图 3 相关性需要 **7 个模型变体**的特征，单模型算不了。

---

## 阶段一：本地准备（0 元，约 5～10 分钟）

- [ ] **1. 本地项目文件夹**：`D:\Workbuddy_work\gram-repro`（路径里尽量不要有中文和空格）。
- [ ] **2. GitHub 仓库**：`https://github.com/awanparraga-maker/gram-reproduction`（Public 或 Private 都可以），确保本机已能 `git push`；Kaggle 内需要 `git clone` 此仓库（Private 仓库需在 Kaggle 端配置访问令牌，建议保持 Public）。
- [ ] **3. 把两份文档放进去**：`gram_workbuddy.md` 和本清单已在本目录；改动完成后让 WorkBuddy 提交并推送。
- [ ] **4. 确认本地测试通过**：等 WorkBuddy 跑完 `test_local.py` 且全部通过后，确认代码已推送到 GitHub（能在线看到 `src/`、`scripts/`、`notebooks/kaggle_run.ipynb`、`configs/gram/`）。

---

## 阶段二：Kaggle 云端跑官方评测与抽特征（0 元，约 40～90 分钟，图 3 多模型阶段另计）

> **Kaggle 免费额度与限制**：GPU 配额约 **30 小时/周**（T4×2 或 P100，16GB 显存，仅 fp16 / 不支持 bf16）；交互会话空闲会自动断开；notebook 输出（`/kaggle/working`）上限 **20GB**；临时目录 `/kaggle/temp` 不写入输出。

### 2.1 准备两个私有 Kaggle Dataset（一次性）

- [ ] **5. 上传测试集 Dataset** `msrvtt-test`（私有）：
  - 根目录下直接是 `video_test/<video_id>.mp4`（1,000 个）与 `audio_test/<video_id>.mp3`（1,000 个；官方 `msrvtt_ret` 只认 `.mp3`，缺一个少一条）；
  - 文件大时建议用 Kaggle API（`kaggle datasets create -p <本地目录>` / `datasets version`）上传，或上传 zip 让 Kaggle 解压；
  - 挂载后路径必须是 `/kaggle/input/msrvtt-test/video_test/` 与 `/kaggle/input/msrvtt-test/audio_test/`（如果多了一层目录，右键复制路径或调整上传目录结构）。
- [ ] **6. 上传官方 checkpoint Dataset** `gram-pretrained-5modalities`（私有）：
  - 内容为官方 Model Zoo 的 `GRAM_pretrained_5modalities`（含 `ckpt/` 与 `log/`；**不要混入其他变体**；几 GB 没问题，Dataset 只读挂载正好）；
  - 挂载后 notebook 会自动在 `/kaggle/input/gram-pretrained-5modalities/` 下查找含 `ckpt/` 的目录；
  - 备选：也可以不建 Dataset，在 notebook 里把权重下载到 `/kaggle/temp/models/GRAM_pretrained_5modalities/`（会话内有效，不占输出）。

### 2.2 创建并配置 notebook

- [ ] **7. 新建 Kaggle Notebook**：浏览器打开 `kaggle.com` → `Notebooks` → `New Notebook`（需登录、手机验证以打开 Internet）。
- [ ] **8. 导入调度笔记本**：用 `File → Import Notebook → GitHub` 导入 `notebooks/kaggle_run.ipynb`（或本地 `File → Import Notebook` 上传该 `.ipynb`）。
- [ ] **9. 右侧 Settings 配置**：
  - **Accelerator**：`GPU T4 x2` 或 `GPU P100`（单卡命令已用 `CUDA_VISIBLE_DEVICES=0` 固定一张卡）；
  - **Internet**：`On`（用于克隆你的项目仓库与官方仓库；若连不上 GitHub，先检查网络/重试，或把代码作为 Dataset 上传）；
  - 语言/框架保持默认 Python。
- [ ] **10. 添加数据**：右侧 `Data → Add Input`（或 `+ Add Input`）→ 搜索并挂载你的两个私有 Dataset：`msrvtt-test`、`gram-pretrained-5modalities`。
- [ ] **11. 依次运行 notebook 单元格**：
  - §1～§2：克隆项目到 `/kaggle/working/gram-repro`、克隆官方仓库并固定 commit `285f44efb1f00090e23ce86284a8b7fb4ff8a008`；
  - §3：记录 `nvidia-smi` 与 `pip freeze` 到 `repro_outputs/kaggle_nvidia_smi.txt`、`kaggle_pip_freeze.txt`（**不要**在这里直接 `pip install -r requirements.txt` 覆盖系统包）；
  - §4：数据自检（1,000 条 `.mp4` 与 1,000 条 `.mp3` 齐全、标注 SHA256 正确）；缺文件会直接报错停下。

### 2.3 冒烟 → 全量 → 抽特征

- [ ] **12. §5～§6 官方冒烟（16 条）**：确认 checkpoint 定位成功、模型加载、前向完成、日志出现 `volume_T2D / volume_D2T` 与 R@K、无 NaN；若 `wandb` 要求登录/卡住，已由 `WANDB_MODE=disabled` 规避。
- [ ] **13. §7 官方全量评测（1,000 条，主验收）**：跑完在日志中记录 T-VAS 零样本 T2V/V2T 的 R@1、R@10，与 54.8 / 82.9、52.9 / 82.9 对照（R@1 允许 ±0.5 个百分点）；同时确认 54.8/52.9 对应 `volume_*` 还是 `volume_ITM_*`。
- [ ] **14. §8 导出特征**：确认 `/kaggle/working/gram_outputs/gram_pretrained_tvas/` 下生成 `features.pt` 与 `meta.json`（每个模型约 8MB；`dim_ok/norm_ok` 为 True、样本数 1,000）。
- [ ] **15. 下载产物**：打开右侧 `Data → Output` 面板，下载 `gram_outputs/gram_pretrained_tvas/`（以及 `gram-repro/repro_outputs/` 日志）。需要跨会话保留时用 `Save Version`（输出上限 20GB，小特征远低于上限）。
- [ ] **16. 图 3 多模型阶段（只有要完整复现图 3 才做，耗时更长）**：
  - 需要 7 个模型变体的特征：LanguageBind（零样本/微调）、VAST（零样本/微调）、GRAM（零样本/微调）、VALOR（微调）；
  - 每个变体用各自官方仓库/口径在同一批 1,000 个测试样本上导出，写入 `/kaggle/working/gram_outputs/<variant>/`，跑完一个立刻下载并清理 `/kaggle/temp/models/` 里的大权重，避免触及 20GB 输出上限或耗光 30 小时/周配额；
  - 非 GRAM 模型权重下载地址/文件名如不确定，先问 WorkBuddy 或留空跳过（跳过就把图 3 记为“部分变体，不宣称复现 ρ”）。
- [ ] **17. 释放 GPU（非常重要）**：跑完点击 **Stop Session**（右上角停止按钮），不要开着空闲页面消耗每周 30 小时免费配额。

---

## 阶段三：回到本地收尾（0 元，约 5 分钟）

- [ ] **18. 放好特征文件**：把下载的 `features.pt` / `meta.json` 放到本地 `gram-repro/outputs/gram_pretrained_tvas/`（或按 `eval_offline.py` 期望的 `outputs/<variant>/` 结构）。
- [ ] **19. 让 WorkBuddy 复核指标与画图**：告诉 WorkBuddy：“特征文件已放到 `outputs/`，请运行 `scripts/eval_offline.py`，在本地 CPU 复算 R@1、R@10，核对主目标 T-VAS 零样本 T2V R@1 54.8 / V2T R@1 52.9（±0.5 个百分点）；如 7 个变体的 `1−GRAM` 特征齐全，请按每模型 1 点计算 Pearson ρ（目标 0.923）并生成图 3 散点与图 6 示意矩阵。”
- [ ] **20. 检查结果**：查看终端输出的 R@1/R@10、是否在容差内、`outputs/` 里生成的图表，以及 `repro_outputs/` 里 WorkBuddy 记录的偏差说明。

---

## 阶段四：可选（只有你想花这 10 元以内扩规模时才做）

- [ ] 如果 Kaggle 免费 GPU 配额用尽/连不上 GPU，或你想多跑几个子集：
  1. 去国内按量计费算力平台，**先开“无卡模式”**&#x88C5;环境和拉代码；
  2. 确认脚本能跑了再切**单卡 24GB**（如 3090/4090）跑 1～3 小时抽特征；
  3. 下载完特征立刻**关机并释放实例**，避免闲置扣费。

---

## 随时自查（遇到疑问看这 4 行）

1. **代码放哪？** 本地写 + GitHub 同步；官方仓库固定 commit 在 Kaggle 的 `/kaggle/working/gram-repro/third_party/GRAM`（本地 `third_party/GRAM` 仅审计）。
2. **原始视频/音频与权重放哪？** Kaggle 私有 Dataset：`msrvtt-test`（`/kaggle/input/msrvtt-test/{video_test,audio_test}`）与 `gram-pretrained-5modalities`（`/kaggle/input/gram-pretrained-5modalities/`）；临时下载放 `/kaggle/temp/models/`；都不进 Git。
3. **特征文件放哪？** Kaggle 的 `/kaggle/working/gram_outputs/`，从右侧 `Data → Output` 下载回本地 `outputs/` 给 WorkBuddy 复核。
4. **指标怎么算通过？** 只有 T-VAS 零样本 R@1 在论文值 ±0.5 个百分点内才算“指标匹配”；图 3 必须 7 个变体齐全才算完整复现 ρ；图 6 只是定性示意。
