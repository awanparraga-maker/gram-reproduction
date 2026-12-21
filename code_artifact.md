# 个人手动操作清单（你只需要做这些事）

WorkBuddy 负责在**本地写代码、跑单元测试、推送 GitHub、以及最后算指标画图**；你只需要负责**授权、点开网页跑云端 GPU、搬运小体积特征文件**。

|   |   |   |
| - | - | - |

> 对应计划文档：`gram_workbuddy.md`（本目录下）。主验收目标只有一项：**MSR-VTT 测试集 1,000 条上的 T-VAS 零样本检索**（T2V R@1 54.8 / R@10 82.9；V2T R@1 52.9 / R@10 82.9，容差 |ΔR@1| ≤ 0.5 个百分点）。图 3 相关性需要 **7 个模型变体**的特征，单模型算不了。

---

## 阶段一：本地准备（0 元，约 5～10 分钟）

- [ ] **1. 建一个空文件夹**：比如在 D 盘建一个 `gram-repro` 文件夹（路径里尽量不要有中文和空格）。
- [ ] **2. 建一个 GitHub 仓库**：登录 GitHub 新建一个空仓库（Public 或 Private 都可以，命名为 `gram-repro`），确保你电脑上已经装好 Git 且能正常 `git push`。
- [ ] **3. 打开 WorkBuddy 授权该文件夹**：
  - 切换到**代码开发**模式；
  - **只授权 `gram-repro` 这一个文件夹**（不要授权整个磁盘）；
  - 保留**半自动确认模式**（执行删除或 `git push` 前你看一眼再点同意）。
- [ ] **4. 把两份文档放进去**：把 `gram_workbuddy.md` 和本清单放进 `gram-repro` 文件夹，然后把 `gram_workbuddy.md` 第 6 节的指令复制发给 WorkBuddy。
- [ ] **5. 确认本地测试通过并推送**：等 WorkBuddy 跑完 `test_local.py` 且全部通过后，让它帮你执行 `git push`。刷新你的 GitHub 网页，确认能看到 `src/`、`scripts/`、`notebooks/` 这些文件。

---

## 阶段二：Google Colab 云端跑官方评测与抽特征（0 元，约 40～90 分钟，图 3 多模型阶段另计）

> **省时长口诀**：先用 **CPU** 挂网盘、拉代码；确认没报错了再切 **T4 GPU** 跑评测/抽特征；跑完**立刻断开并删除运行时**！

- [ ] **6. 打开 Google Colab**：浏览器访问 `colab.research.google.com`，登录 Google 账号。
- [ ] **7. 导入调度笔记本**：从 GitHub 打开仓库里的 `notebooks/colab_extract.ipynb`（或上传到 Colab）。
- [ ] **8. 先用 CPU 挂载 Google Drive**：
  - 运行挂载网盘的单元格（允许授权）；
  - 确认左侧文件夹能看到 `/content/drive/MyDrive/`，并新建输出目录 `gram_outputs/`。
- [ ] **9. 切到 T4 GPU 并连接**：
  - 顶部菜单：**Runtime（代码执行程序）→ Change runtime type（更改运行时类型）→ T4 GPU → Save**；
  - 点击右上角 **Connect（连接）**，运行 `!nvidia-smi` 确认看到 Tesla T4（实际显存约 15GB，且只支持 fp16）。
- [ ] **10. 拉官方仓库并准备数据**：
  - 官方仓库固定到 commit `285f44efb1f00090e23ce86284a8b7fb4ff8a008`；
  - 原始测试集（MSR-VTT 测试 1,000 条的**视频**与**单独抽出的音频**）放到 Colab 临时盘 `/content/data/`，**不要下到你自己电脑上**；
  - 提醒：官方配置里作者机器的路径 `/mnt/media/HDD_4TB/...` 要改成 `/content/data/...`（只改路径，不改其他字段）。
- [ ] **11. 先冒烟、再全量跑官方评测（主验收）**：
  - 先用 16 条样本试跑 `run.py --mode testing`，确认模型能加载、日志里出现 `volume_T2D / volume_D2T` 与 R@K；
  - 再跑完整 1,000 条，记录 T-VAS 零样本 T2V/V2T 的 R@1、R@10，与 54.8 / 82.9、52.9 / 82.9 对照（R@1 允许 ±0.5 个百分点）；
  - 若跑之前遇到 `wandb` 要求登录/卡住，让 WorkBuddy 设 `WANDB_MODE=disabled`。
- [ ] **12. 导出特征到 Drive**：
  - 确认 `/content/drive/MyDrive/gram_outputs/` 里已生成小体积特征文件（每个模型约 8MB，`.pt`/`.npz`）。
- [ ] **13. 图 3 多模型阶段（要完整复现图 3 才做，耗时更长）**：
  - 需要 7 个模型变体的特征：LanguageBind（零样本/微调）、VAST（零样本/微调）、GRAM（零样本/微调）、VALOR（微调）；
  - **不要把这 7 份大权重都塞进免费 Google Drive（仅 15GB）**：按 `gram_workbuddy.md` §5.5 逐个下载到 Colab 临时盘，抽完特征（每模型约 8MB）立刻删除权重，只留特征；
  - 非 GRAM 模型的权重下载地址/文件名如不确定，先问 WorkBuddy 或留空跳过（跳过就把图 3 记为“部分变体，不宣称复现 ρ”）。
- [ ] **14. 立刻释放 GPU（非常重要）**：
  - 点击右上角连接状态旁的小箭头 → **Disconnect and delete runtime（断开连接并删除运行时）**，不要只关浏览器标签页。

---

## 阶段三：回到本地收尾（0 元，约 5 分钟）

- [ ] **15. 下载特征文件**：打开 `drive.google.com`，进入 `MyDrive/gram_outputs/`，把生成的小体积特征文件（`.pt` / `.npz`）下载到你本地的 `gram-repro/outputs/` 文件夹里（7 个模型的特征总共也就几十 MB）。
- [ ] **16. 让 WorkBuddy 复核指标与画图**：告诉 WorkBuddy：“特征文件已放到 `outputs/`，请运行 `scripts/eval_offline.py`，在本地 CPU 复算 R@1、R@10，核对主目标 T-VAS 零样本 T2V R@1 54.8 / V2T R@1 52.9（±0.5 个百分点）；如 7 个变体的 `1−GRAM` 特征齐全，请按每模型 1 点计算 Pearson ρ（目标 0.923）并生成图 3 散点与图 6 示意矩阵。”
- [ ] **17. 检查结果**：查看终端输出的 R@1/R@10、是否在容差内、`outputs/` 里生成的图表，以及 `repro_outputs/` 里 WorkBuddy 记录的偏差说明。

---

## 阶段四：可选（只有你想花这 10 元以内扩规模时才做）

- [ ] 如果免费 Colab 一直连不上 GPU，或你想多跑几个子集：
  1. 去国内按量计费算力平台，**先开“无卡模式”**&#x88C5;环境和拉代码；
  2. 确认脚本能跑了再切**单卡 24GB**（如 3090/4090）跑 1～3 小时抽特征；
  3. 下载完特征立刻**关机并释放实例**，避免闲置扣费。

---

## 随时自查（遇到疑问看这 4 行）

1. **代码放哪？** 本地写 + GitHub 同步；官方仓库固定 commit 放在 `third_party/GRAM`。
2. **原始视频/音频放哪？** Colab 临时盘 `/content/data/`（用完自动清），音频是单独预处理目录。
3. **特征文件放哪？** Google Drive `MyDrive/gram_outputs/`（下回本地 `outputs/` 给 WorkBuddy 复核）。
4. **指标怎么算通过？** 只有 T-VAS 零样本 R@1 在论文值 ±0.5 个百分点内才算“指标匹配”；图 3 必须 7 个变体齐全才算完整复现 ρ；图 6 只是定性示意。
