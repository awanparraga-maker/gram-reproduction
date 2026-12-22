# GRAM 论文轻量级复现技术文档（修订版 v5）

> **目标论文**：*Gramian Multimodal Representation Learning and Alignment* (Cicchetti et al., ICLR 2025，22 页)  
> **项目页面**：`https://ispamm.github.io/GRAM/`  
> **官方仓库**：`https://github.com/Giordano-Cicchetti/GRAM`（`main` 分支，固定 commit `285f44efb1f00090e23ce86284a8b7fb4ff8a008`，2024-12-19）  
> **适用环境**：本地 RTX 5060 Laptop (8GB) + WorkBuddy + GitHub + 魔搭 ModelScope Notebook（GPU 环境：NVIDIA A10 24GB 显存，8 核 32GB 内存；官方默认 fp16 可用；新用户免费 GPU 初始额度约 36 小时，单次运行上限 10 小时、空闲 1 小时自动关闭，规则以官方页面为准）  
> **预算约束**：0～10 元（不做原论文约 1B 参数三编码器在 VAST27M 150k 子集上的 4×A100 继续预训练与完整端到端微调）  
> **修订日期**：2026-12-22（v5：运行平台迁移为魔搭 ModelScope Notebook；相对 v1–v4 的修改见文末「修订记录」）

---

## 1. 复现范围与验收标准

### 1.1 本方案要做的

1. **数学模块自测（合成数据）**：实现 GRAM 体积度量与对比损失（`src/gram_loss.py`）与检索指标/相关性工具（`src/metrics.py`），并通过 `scripts/test_local.py` 验证公式、边界与梯度行为（不参与论文指标）。
2. **主目标（指标复现）**：在魔搭 ModelScope Notebook GPU 环境（NVIDIA A10 24GB，单卡）上，使用官方 checkpoint 与**官方评测代码**，在 MSR-VTT 测试集（1,000 条）上复现 **T-V-A-S 零样本**检索指标：
   - Text-to-Video：R@1 = **54.8**，R@10 = **82.9**
   - Video-to-Text：R@1 = **52.9**，R@10 = **82.9**
   - 来源：论文 Table 1（p.8，R@1）、Table 8/9（p.21，R@10）。
3. **完整复现论文图 3（多模型相关性分析）**：按论文 p.7 §3.5，**必须使用多个模型变体的特征**——共 7 个变体：LanguageBind（zs / ft）、VAST（zs / ft）、GRAM（zs / ft）、VALOR（ft）；在**同一批 1,000 个 MSR-VTT 测试样本**上，对每个变体计算 video / audio / text 嵌入的**平均 R@1** 与**平均 1−GRAM**，得到每个模型 1 个点（共 7 个点），再做线性回归与 Pearson 相关系数（论文目标 ρ = 0.923）。**单模型特征只能得到 1 个点，不能计算 ρ**。
4. **离线特征落盘**：从官方 checkpoint 前向中导出参与体积计算的 512 维归一化特征（`feat_t/feat_v/feat_a/feat_s`）到持久化存储目录 `/mnt/workspace/gram_outputs/`（打包后从 ModelScope WebIDE/JupyterLab 文件树下载到本地），供本地（CPU 即可）复核指标与画图。
5. **可选参考**：T-V / T-VA 两组模态的零样本指标仅作参考记录（Table 1：T-V 52.8 / 49.5；T-VA 54.2 / 50.5），**不计入主验收**。
6. **定性示意**：参照论文图 6 的形式，用自选的 4 段视频/音频/文本做余弦相似度 vs GRAM 的 4×4 混淆矩阵示意（**不是复现图 6**，素材不同、不可逐格比对）。

### 1.2 明确不做的

- 不在本地或 ModelScope Notebook 上做 VAST27M 150k 子集的继续预训练（论文 p.8 / p.17：4×A100、1 epoch、batch 256）与下游端到端微调。
- **不产出 fine-tuned（ft）指标作为复现结论**：论文 Table 2（p.8）的 MSR-VTT 微调 R@1（T-V 55.7/56.4、T-VA 58.4/59.0、T-VAS 64.0/64.8）需要重新微调（batch 64），不在本方案内；文档中出现的“ft”仅指**图 3 所需的已发布 ft 检查点特征**，用于相关性散点，不与 Table 2 对照。
- 不做 Table 6 的 from-scratch 消融；若后续做“冻结特征 + 轻量投影头”的小实验，只能命名并标注为“**自设机制验证（非论文可比）**”，禁止写成复现 Table 6。
- 不把图 6 示意结果与论文图 6 逐格比对。

### 1.3 验收标准（三层次判定）

| 层级               | 判定内容                                                           | 通过标准                                                                                                  | 证据                                              |
| :--------------- | :------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------- | :---------------------------------------------- |
| **A. 跑通**        | 官方入口 `run.py --mode testing` 在 MSR-VTT 1,000 条测试样本上完整结束并输出检索日志 | 进程正常退出、无 NaN、评测样本数 = 1,000、日志含 `volume_T2D / volume_D2T`（及 `volume_ITM_*`）                            | `LOG.md`、官方日志/输出 JSON、`ENV.md`                  |
| **B. 指标匹配（主验收）** | 官方 checkpoint + 官方评测代码得到的 T-VAS 零样本指标                          | **|ΔR@1| ≤ 0.5 个百分点**（以论文一位小数口径）：T2V R@1 = 54.8 ± 0.5、V2T R@1 = 52.9 ± 0.5；R@10（82.9 / 82.9）同容差记录作为辅助 | 评测日志 + `status.json`                            |
| **C. 数学自测**      | `python scripts/test_local.py`                                 | 全部断言通过（见 §3.3）                                                                                        | 测试输出日志                                          |
| **图 3（独立子项）**    | 7 个变体各得 1 点的平均 R@1 与平均 1−GRAM，7 点做 Pearson 与线性回归               | 7 个点全部产出、每点标注其 R@1 来源与与论文差异；ρ 与 0.923 对比并记录差异。**仅当 7 个变体的 R@1 可复现时才把 ρ 作为指标匹配项**；否则只作定性结论并标注不可比       | `fig3_points.csv`、散点图、`COMPARABILITY_REPORT.md` |

> 只有 **B 通过** 才可写“指标复现成功”。A 通过但 B 不通过时，只能写“代码运行成功，指标未匹配”，并给出偏差与原因分析。若 B 偏差 > 0.5 个百分点，**不得修改目标值**，应记为偏差并排查协议。

### 1.4 评测协议锁定表（改动任何一项都会影响可比性）

| 项目              | 取值                                                                                                                                                                                                                                                                                                   | 来源                                                                 |
| :-------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------- |
| 测试标注            | `datasets/annotations/msrvtt/descs_ret_test.json`（使用前核对其条数 = 1,000 并记录 SHA256）                                                                                                                                                                                                                       | 官方仓库                                                               |
| 测试配置            | `config/gram/finetune_cfg/retrieval-msrvtt.json` 的 val 项：`task = "ret%tvas"`、`vision_sample_num = 8`、`audio_sample_num = 1`、`vision_format = "video_rawvideo"`、`vision_transforms = "crop_flip"`、`batch_size = 64`                                                                                   | 同上；注意 **train 项为 `vision_sample_num = 4`，不可用于测试**                  |
| 模型配置            | `config/gram/default_model_cfg.json`：`contra_dim = 512`、`vision_encoder_type = "evaclip01_giant"`、`audio_encoder_type = "beats"`、`vision_resolution = 224`、`audio_melbins = 64`、`audio_target_length = 1024`、`itm_rerank_num = 50`、`ret_bidirection_evaluation = false`、`fp16 = true`、`bf16 = false` | 同上（`fp16/bf16` 在 `default_run_cfg.json`）                           |
| 体积矩阵与排序         | `[len(ids_txt), len(ids)]`（行=文本，列=候选）；体积**升序**取最小（`compute_metric_ret_area`，`descending=False`）；点积/ITM 分数才降序                                                                                                                                                                                         | `evaluation/evaluation_mm.py`                                      |
| R@K 分母          | 前向 T2V 分母 = 文本条数（单一 GT 位置）；反向 V2T 分母 = 候选（视频）数，多字幕取 `min(rank)`（命中最近一条即算命中）                                                                                                                                                                                                                          | 同上                                                                 |
| 评分变体            | 官方同时输出 `volume_T2D / volume_D2T`（无 ITM 重排）与 `volume_ITM_T2D / volume_ITM_D2T`（top-50 重排，调用 `compute_slice_scores`）。**必须确认 54.8 / 52.9 对应哪一套**（查检查点附带 `log/` 或复跑对比），并在复现记录中写明；该选择一旦确定不得中途更换                                                                                                           | 同上；Model Zoo 检查点的 `ckpt/` 与 `log/`                                 |
| 体积计算（官方）        | `gram_det = torch.det(G.float())`；`res = torch.sqrt(torch.abs(gram_det))`；3/4/5 个模态分别调用 `volume_computation3/4/5`                                                                                                                                                                                    | `utils/volume.py`                                                  |
| 损失（仅作自测/说明，不训练） | `τ` 为**可学习标量**（初值 `0.07`）；`CE(−Vol/τ, targets, label_smoothing=0.1)` 两个方向取平均；`targets` 基于 all-gather 后的全局 batch；`λ = 0.1`（`L_DAM`）                                                                                                                                                                   | `model/gram.py`、论文 Eq. 5–8（p.6–7）；**label smoothing 论文正文未写、官方代码有** |
| 主检查点            | 官方 Model Zoo 的 TVAS 零样本权重：README 标注为 `GRAM_pretrained_5modalities`（测试列 `TVAS`、R@1 54.8）。**README 命名与模态数疑似错位（54.8 对应 4 个模态 T-V-A-S，55.3 对应再加 depth）——选型以模态字符串 + 配置 + R@1 核对，不按文件夹名**                                                                                                                  | README Model Zoo、论文 Table 1 / Table 4                              |

### 1.5 论文未给出、无法严格复现的事项（写入 `COMPARABILITY_REPORT.md`）

1. **图 3 横轴缩放公式未公开**：论文称 “we compute the proposed GRAM, which we rescale for visualization purposes and use 1 − GRAM”，未给缩放方式；我们按原定义使用 `1 − Vol`（单位归一化向量下 Vol ∈ [0,1]），只对齐 ρ，不对齐横轴刻度。
2. **图 6 的 4 段示例素材未公开**：论文只说来自 YouTube，官方仓库 `assets/` 仅 3 个图片/PDF 文件，不含示例视频/音频；无法复现原图，只能定性示意。
3. **官方 README「Inference for Multi-modal Binding」示例不可运行**：其引用的 `utils/utils_for_fast_inference.py` 在仓库中不存在（404），`utils/build_model.py` 只有 `build_model`，`assets/` 也没有 `videos/`、`audios/`；实际可用入口是 `run.py`（见 §5）。
4. **论文内部小差异**：Table 1 的 T-VA 零样本 T2V R@1 为 54.2，Table 4 的 T-V-A 行为 54.1；引用时以所对标表格为准并注明。
5. **官方 Model Zoo 命名疑似错位**（见 §1.4 主检查点行）。

---

## 2. 推荐项目目录结构与版本固定

```text
gram-repro/
├── src/
│   ├── __init__.py
│   ├── gram_loss.py        # 格拉姆矩阵、体积计算、双向对比损失、数据-锚点匹配损失接口
│   └── metrics.py          # R@K、1-GRAM、跨模型 Pearson ρ、混淆矩阵绘制
├── scripts/
│   ├── test_local.py       # 合成数据单元测试
│   ├── extract_feats.py    # 特征导出（在官方 checkpoint 前向中 dump feat_*；后置步骤）
│   └── eval_offline.py     # 本地 CPU 离线复核指标与画图
├── notebooks/
│   └── modelscope_run.ipynb  # ModelScope 调度：官方冒烟 → 官方全量评测 → 特征导出（含多模型阶段）
├── configs/
│   └── gram/               # 官方配置快照（仅路径改为本机/ModelScope 路径，其余字段不动）
├── third_party/
│   └── GRAM/               # 官方仓库，固定 commit 285f44efb1f00090e23ce86284a8b7fb4ff8a008（可 shallow clone）
├── repro_outputs/          # 运行证据（见 §5.7）
│   ├── SUMMARY.md
│   ├── COMMANDS.md
│   ├── LOG.md
│   ├── ENV.md
│   ├── COMPARABILITY_REPORT.md
│   ├── SCIENTIFIC_CHANGELOG.md
│   └── status.json
├── outputs/                # 从 ModelScope Notebook 下载的特征与图表（不进 Git）
├── .gitignore
└── requirements.txt        # 锁定版本（非仅包名）
```

**`.gitignore` 至少包含**：`data/`、`outputs/`、`repro_outputs/`（如希望入库证据则保留文本、忽略大文件）、`pretrained_weights/`、`pretrained_models/`、`third_party/GRAM/`、`*.pt`、`*.pth`、`*.bin`、`*.ckpt`、`*.npy`、`*.npz`、`*.mp4`、`ckpt/`、`log/`、`wandb/`。

**版本固定**：官方仓库 commit（上）、官方 `preinstall.sh` 依赖（`torch==2.0.1`、`torchvision==0.15.2`、`torchaudio==2.0.2`、`numpy==1.26.4`、`transformers==4.31.0` 等，Python 3.9 / CUDA 11.7 为原作者环境）；ModelScope Notebook 镜像若自带更新的 Python/torch/CUDA，记录实际 `pip freeze` 并与官方版本逐项对比差异，必要时建独立 conda/venv 环境，不直接覆盖系统包。

---

## 3. 核心模块实现规范

### 3.0 特征定义（新增，最高优先级）

- **参与体积计算的特征不是编码器原始 CLS 向量**。官方实现中，每个模态经编码器后接投影头再归一化：
  - `feat_t`：caption 文本 → 文本编码器 → `pool_*` → `contra_head_t` → `F.normalize(..., dim=-1)`
  - `feat_v`：视频 → 视觉编码器 → `contra_head_v` → `F.normalize`
  - `feat_a`：音频 → 音频编码器 → `contra_head_a` → `F.normalize`
  - `feat_s`：字幕 → `contra_head_s` → `F.normalize`（T-VAS 评测存在）
  - 另有 `feat_va / feat_vs / feat_vas` 组合头（锚点为多模态组合时用）
- **维度**：`contra_dim = 512`（不是 BERT 768 / EVA-CLIP ViT-G 的原生维度）。
- **导出时机**：在官方 `model/gram.py` 的 `compute_loss=False` 分支，`evaluation_dict` 已包含 `feat_t/feat_v/feat_a/feat_s`（存在时），**只加 dump 钩子**（保存张量与样本顺序 `ids`），不重写前向与预处理。
- **保存内容**：每个模型一个 `.pt`（或 `.npz`），含 `feat_t/feat_v/feat_a`（及 `feat_s`）、`ids`、来源 checkpoint 名、官方 commit、评测配置名、样本数；fp32；记录 SHA256。
- **图像/音频/字幕预处理**：全部沿用官方 `data/` 加载与配置（8 帧、224、音频 64-mel/1024、字幕最大长度 70），**不得自行设计采样策略**。
- **待核实项（动手写任何自定义加载前必须确认）**：
  1. `ret%tvas` 下字幕模态 S 由 `descs_ret_test.json` 的哪个字段/哪段文本构造（读 `data/loader.py`、`data/IndexAnno.py`）；
  2. `video_rawvideo` 的 8 帧抽样策略（读 `data/vision_mapper.py`）；
  3. 音频是预先抽好的独立目录（官方配置的 `audio` 路径独立于 `vision`），需从视频/原始数据预抽为官方格式，具体采样率/时长/声道以 `data/audio_mapper.py` 为准。

### 3.1 `src/gram_loss.py`

- **输入归一化**：所有模态嵌入先做 L2 归一化（单位范数）。数学上 `det G ≥ 0`，但浮点误差可能产生微小负值；`clamp`/`abs` 是**数值保护**而非定义的一部分。
- **格拉姆矩阵与体积**：  
  $G(v_1, \dots, v_k) = A^\top A \in \mathbb{R}^{k \times k}, \quad \mathrm{Vol}(v_1, \dots, v_k) = \sqrt{\det G}$
  - `k = 2` 时退化为两向量夹角正弦 `sin θ`（论文 p.5 Appendix A.3 Eq. 18）。
  - `k > n`（模态数超过向量维度）时向量线性相关、体积为 0，Gramian 不再提供信息（论文 p.5）；本方案维度 512、k ≤ 5，不触发，但单元测试保留此边界。
- **数值实现（明确区分两条路径，偏差必须登记）**：
  - 计算精度：`G` 统一转 `float32` 再求行列式（与官方 `.float()` 一致）；用 `torch.linalg.det`（替代已弃用的 `torch.det`）。
  - **路径 1（自写损失/自测，`gram_loss.py`）**：`det = torch.linalg.det(G.float())`；`vol = torch.sqrt(torch.clamp(det, min=1e-12))`。说明：`clamp` 把体积地板钉在 `sqrt(1e-12) = 1e-6`，该区域梯度为 0；`d√det/d det = 1/(2√det)` 在 `det→0` 时奇异，clamp 后上界约 `5×10⁵`，即“避免梯度奇异”，不是“梯度爆炸”。
  - **路径 2（对标官方评测，`extract_feats.py`/`eval_offline.py`）**：与官方一致用 `torch.sqrt(torch.abs(det))`；若离线复核改用 clamp，必须验证 1,000 样本上两种写法的 R@K 差异为 0 并登记。
  - 两条路径的差异写入 `SCIENTIFIC_CHANGELOG.md`（声明：数值保护，不改变数学定义，不影响可比性；若评测路径用 clamp 则需验证）。
- **损失函数（与论文 Eq. 5–8 及官方 `model/gram.py` 对齐）**：
  - 记 `V[i, j] = Vol(a_i, m2_i, …, mk_i)`（anchor 在行；非 anchor 模态沿候选索引），`V^T` 用于反方向；
  - `L_D2A = CE(−V / τ, targets)`，`L_A2D = CE(−V^T / τ, targets)`，`targets = arange(B)`（全局 batch 上为 `rank·bs + arange(bs)`）；
  - **`τ` 是可学习标量参数**（官方 `torch.nn.Parameter(torch.tensor(0.07))`），不是固定常数；
  - **`F.cross_entropy` 使用 `label_smoothing = 0.1`**（官方代码；论文正文未写）；
  - 总损失：`L_TOT = ½ (L_D2A + L_A2D) + λ L_DAM`，`λ = 0.1`（论文 Eq. 8）；`L_DAM` 为二分类交叉熵（Eq. 7，含 hard negative mining），本方案不训练，只保留接口与形状/可导性测试；
  - 分母 `K`：论文 Eq. 5/6 写作对 K 个负样本求和；官方实现是在 all-gather 后的全局候选上做交叉熵，即 `K ≈ 全局 batch`。文档按官方口径记录。
  - anchor 可为单模态或**多模态组合**（论文 p.6），官方对应 `contra_head_va/vs/vas`；本方案以 text anchor 为主，组合头仅保留接口说明。


### 3.2 `src/metrics.py`

- **记号**：`V = Vol(v_1, …, v_k)`（越小越对齐）；`1 − GRAM` 记为 `S = 1 − V`（越大越对齐）。字段命名用 `vol_mean`、`one_minus_vol_mean`、`pearson_rho`，避免歧义。
- **R@K**：必须与官方 `evaluation/evaluation_mm.py` 对齐（见 §1.4 协议锁定表）：
  - 前向 T2V：每行一个文本，按体积升序（或 `1−V` 降序）排候选，分母 = 文本数；
  - 反向 V2T：分母 = 候选数，同一候选的多条描述命中最近一条即算命中（`min(rank)`）；
  - 体积/点积两种矩阵的排序方向不可混用；
  - 输出 R@1 / R@10（可选 R@5），按 `T-V`、`T-VA`、`T-VAS` 与 `zs` 分别统计，**不得混算均值**。本方案只产出 zs；不产出 ft。
- **`1−GRAM` 与 R@1 的 Pearson ρ（完整复现图 3 的算法要求）**：
  - 对象是**模型变体**，不是单个样本：7 个变体（LB zs/ft、VAST zs/ft、GRAM zs/ft、VALOR ft）各产生 1 个点，共 7 点；
  - 每点的 x = 该模型在 1,000 个 MSR-VTT 测试样本上的**平均 `1 − Vol(T, V, A)`**（3 个模态，单位归一化特征，在**该模型自己的嵌入空间与维度**中计算，不跨模型混维）；
  - 每点的 y = 该模型的平均 R@1（按各模型官方评测口径，零样本或微调对应其变体名）；
  - 对 7 点做线性回归（最小二乘）与 Pearson ρ，目标 ρ = 0.923；
  - **禁止**用单个模型的逐样本 `1−GRAM` 与 top-1 指示变量算相关冒充论文 ρ；
  - 论文的横轴经过“rescale for visualization”，公式未公开；我们使用原始 `1 − Vol`，只比对 ρ 与趋势，不比对横轴刻度。

### 3.3 `scripts/test_local.py`（断言清单）

1. `k = 2`：`Vol(v1, v2) ≈ sin θ`（误差 `< 1e-5`）。**须限定 `θ ∈ [1e-3, π/2]`**（clamp 地板上 `sin θ < 1e-6` 时会失败），或改用 float64 参考值并注明 clamp 影响。
2. 共线/重复：`θ → 0` 与 `θ = π` 时 `Vol → 0`（且 `Vol ≥ 0`）；`θ = 1e-3` 等边界下 clamp 行为符合预期。
3. 梯度：一般输入、**近共线（`θ = 1e-4`）**、重复向量三类输入反向传播均无 `NaN/Inf`。
4. 边界与不变量：`k > n`（小 `n` 构造）时 `Vol ≈ 0`；体积对向量置换不变；单位向量输入时 `Vol ∈ [0, 1]`；全相等向量 `Vol = 0`。
5. 损失结构：batch 对称时 `L_D2A == L_A2D`；`targets` 构造正确；`τ` 为可学习参数（`requires_grad=True`）；交叉熵含 `label_smoothing=0.1`；`λ = 0.1` 接入正确。
6. R@K：构造小矩阵覆盖 T2V 与 V2T（含一视频多描述取 `min(rank)`）的分母与排序方向；断言与手算一致。

### 3.4 `scripts/extract_feats.py` 与 `scripts/eval_offline.py`

- `extract_feats.py`：**不是**从零写特征管线，而是在官方前向里 dump `feat_*`（见 §3.0）；支持分段保存（每 N 个 batch 写一次盘）以应对远程工作空间会话中断。
- `eval_offline.py`：在本地 CPU 读取特征，复算 R@K 与 `1−GRAM`，与官方日志比对；绘制图 3 散点/回归（若 7 个变体特征齐全）、图 6 示意矩阵；输出 `outputs/metrics.csv`、`outputs/fig3_points.csv`、PNG 图表与 `LOG.md` 摘要。依赖仅需 `numpy/torch(CPU)/matplotlib/scipy`，**不需要本地 GPU**。

---

## 4. 数据集、预处理与存储分工

### 4.1 论文涉及的公开数据集

| 数据集                  | 模态      | 用途      | 备注                                                                                                                                   |
| :------------------- | :------ | :------ | :----------------------------------------------------------------------------------------------------------------------------------- |
| **MSR-VTT**          | T-V-A-S | 下游检索    | 本方案**唯一主目标**：测试集 1,000 条（论文 Table 5：9,000 train / 1,000 test；标注用官方 `datasets/annotations/msrvtt/descs_ret_test.json`，使用前核对条数）；测试 8 帧 |
| VATEX                | T-V-A-S | 下游检索    | 部分原链接已失效（论文 Appendix B.1 使用 14,491 样本），本方案不做                                                                                         |
| DiDeMo / ActivityNet | T-V-A   | 下游检索    | 长视频，下载与解码开销大，本方案不做                                                                                                                   |
| AudioCaps / VGGSound | T-A-V   | 音频检索/分类 | VGGSound 存在外链失效（论文使用 5,000 样本），本方案不做                                                                                                 |
| VAST27M (150k)       | 多模态     | 继续预训练   | 体积巨大，**本方案不下载、不预训练**                                                                                                                 |

- **数据获取入口**：官方仓库 `datasets/annotations/`（含 MSR-VTT 测试标注）；MSR-VTT 原始视频公开链接大量失效，优先使用魔搭 ModelScope 数据集或其他可访问渠道，并在 `ENV.md` 记录数据集版本/校验值；官方配置里测试视频与测试音频是**两个独立目录**（`video_test` / `audio_test` 形式），音频需按官方 `data/audio_mapper.py` 预处理后放置，不是由 dataloader 从视频解码。
- **待核实项**：字幕（S）数据来源、8 帧采样策略、音频预处理参数（见 §3.0）。

### 4.2 严格存储分工（严禁乱放）

1. **原始视频/音频/标注** → **ModelScope 持久化存储 `/mnt/workspace/data/msrvtt/`**（通过 WebIDE/JupyterLab 文件树上传压缩包后解压，或从魔搭数据集/对象存储下载）：不长期存放在本机项目目录，不入库 GitHub；`video_test/<id>.mp4` 与 `audio_test/<id>.mp3` 各 1,000 个。
2. **官方 checkpoint（含 7 个变体所需的权重）** → **ModelScope 持久化存储 `/mnt/workspace/models/`**：在本地或其他可访问环境从官方 Model Zoo 下载后上传 `GRAM_pretrained_5modalities/`（含 `ckpt/` 与 `log/`），测试时只读取权重；先 `df -h /mnt/workspace` / `du -sh /mnt/workspace` 确认 100GB 配额余量，用完可删；**不要放进 GitHub 或 Git 历史**。
3. **提取后的特征（`.pt`/`.npz`）** → **`/mnt/workspace/gram_outputs/`**：体积小（每模型约 8MB），保存在 100GB 持久化存储，打包 zip 后从 WebIDE/JupyterLab 文件树下载到本地 `gram-repro/outputs/` 供 CPU 复核。
4. **源代码与最终图表、`repro_outputs/` 文本证据** → **本地电脑 + GitHub 同步**；`.gitignore` 屏蔽所有权重与大文件。

---

## 5. 执行步骤

### 5.1 步骤 0：环境与代码

- 魔搭 ModelScope Notebook（`https://modelscope.cn/my/mynotebook`，底层阿里云 PAI-DSW）：登录魔搭账号并按提示绑定阿里云账号（通常需实名认证，授权勾选全部选项）领取免费初始额度；选择 **GPU 环境（NVIDIA A10 24GB 显存，8 核 32GB 内存）** 启动，默认镜像即可。新用户免费 GPU 初始额度约 **36 小时**（一次性、并非每月刷新，以页面倒计时为准）；CPU 环境（8 核 32GB）长期免费；**单次运行上限 10 小时、空闲超过 1 小时自动关闭**；关闭浏览器不会停止实例，**任务结束务必在「我的 Notebook」页面点击停止**。A10 支持 fp16 与 bf16，但保持官方默认 `fp16=true / bf16=false`。单卡运行用 `CUDA_VISIBLE_DEVICES=0`，与 `--nproc_per_node 1` 对应。持久化存储 `/mnt/workspace` 提供 100GB，实例关闭后保留（无 SLA，重要数据自行下载备份）。
- 依赖：ModelScope Notebook 镜像自带 Python 3.10+ / 较新 torch/CUDA 与 `modelscope` 包（通常高于官方 `preinstall.sh` 的 Python 3.9 / torch 2.0.1）。**不要直接 `pip install -r requirements.txt` 覆盖预装 CUDA torch**；先记录实际 Python/torch/CUDA 与 `pip freeze`（`repro_outputs/modelscope_*`），优先用预装环境跑冒烟确认 API 兼容，不兼容时再建独立 conda/venv 环境（如 `conda create -n gram python=3.9`）并记录差异。
- ModelScope Notebook **外网访问受限**（官方说明包括 HuggingFace 等，Google Drive 通常不可用）：GitHub 克隆/依赖安装可能失败或较慢，若 `git clone` 失败，在本地下载项目仓库与官方仓库（保留 `.git` 以核对 commit）或打 zip，经 WebIDE/JupyterLab 文件树上传到 `/mnt/workspace/` 解压；官方权重在 Google Drive，必须本地/可访问环境下载后把 `GRAM_pretrained_5modalities/` 压成 zip 上传到 `/mnt/workspace/models/` 解压；MSR-VTT 数据同理上传；魔搭站内模型/数据集下载速度较快。
- 本地 RTX 5060 Laptop 8GB（Blackwell, sm_120）：**不用于运行官方模型**（torch 2.0.1 无 sm_120 支持）；本地只做 CPU 复核与画图。
- 克隆官方仓库并固定 commit：`285f44efb1f00090e23ce86284a8b7fb4ff8a008`（放 `/mnt/workspace/gram-repro/third_party/GRAM`）。
- **`run.py` 在 testing 模式也会在 rank 0 调用 `wandb.init`**（源码无条件执行）：设置 `WANDB_MODE=disabled` 或在配置中禁用；单卡启动用 `torch.distributed.launch --nproc_per_node 1`（官方脚本模板为多卡 `--nproc_per_node 4/8`）。
- 配置里的作者机器路径（`/mnt/media/HDD_4TB/giordano/...`）替换为 ModelScope 路径（`/mnt/workspace/data/msrvtt/...`）；**只改路径，不改模型/数据/指标字段**，改动的 diff 存入 `COMPARABILITY_REPORT.md`。
- 临时输出放 `/mnt/workspace/runs/`；小特征放 `/mnt/workspace/gram_outputs/`，日志摘要同步到仓库 `repro_outputs/`（100GB 持久化存储挂在 `/mnt/workspace`，实例关闭后保留，但不要写满）。

### 5.2 步骤 1：官方冒烟（16 条测试样本）

- 从 `descs_ret_test.json` 取前 16 条（记录 id），准备对应视频、音频；用主检查点（TVAS 零样本权重）与 ModelScope 笔记本生成的 16 条配置 `configs/gram/smoke/retrieval-msrvtt.smoke16.json` 跑 `run.py --mode testing --pretrain_dir <ckpt文件夹> --config <smoke16配置> --output_dir /mnt/workspace/runs/smoke16`（`CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled`）。
- 通过判据：模型加载成功（记录 missing/unexpected keys）、前向完成、日志出现 `volume_T2D` / `volume_D2T` 与 R@K，无 NaN。
- 同步确认字幕 S 与音频进入 dataloader 的方式（对应 §3.0 待核实项）。

### 5.3 步骤 2：官方全量评测（主验收）

- 1,000 条测试样本跑完，保存日志与输出；对照 §1.3 判定 B；确认 54.8 / 52.9 对应 `volume_*` 还是 `volume_ITM_*`，并固定该口径。
- 若不在容差内：记录偏差，按“数据/预处理路径 → 字幕/音频 → ITM 开关 → checkpoint 选型（命名错位）→ 精度/环境”排查，不得调参凑数。

### 5.4 步骤 3：导出 GRAM 特征

|   |   |   |   |   |
| - | - | - | - | - |

- 在官方 `compute_loss=False` 分支加 dump 钩子（不改前向计算），导出 `feat_t/feat_v/feat_a/feat_s` 与 `ids`；校验维度 512、`||f|| ≈ 1`、样本数 1,000；写入 `/mnt/workspace/gram_outputs/gram_pretrained_tvas/`。

### 5.5 步骤 4：完整复现图 3（7 个变体）

| 变体                  | 权重来源                                                                                 | 备注                          |
| :------------------ | :----------------------------------------------------------------------------------- | :-------------------------- |
| GRAM (zs)           | 官方 Model Zoo 的 TVAS 零样本权重（步骤 2 已跑）                                                   | 与主验收同一 checkpoint           |
| GRAM (ft)           | 官方 Model Zoo：`GRAM_finetuned_MSRVTT`（README / 论文 Table 2 为 64.0）                     | MSR-VTT 微调权重                |
| LB (zs)、LB (ft)     | LanguageBind 官方仓库（`PKU-YuanGroup/LanguageBind`）发布的 zero-shot 与 MSR-VTT fine-tuned 权重 | 具体 checkpoint 名与特征维度**待核实** |
| VAST (zs)、VAST (ft) | VAST 官方仓库（`TXH-mercury/VAST`）发布的对应权重                                                 | 同上                          |
| VALOR (ft)          | VALOR 官方发布的 fine-tuned 权重                                                            | 来源/权重名**待核实**               |

- 每个变体：在**同一批 1,000 个测试样本**上，用其**自己的官方编码器与评测脚本**提取 video / audio / text 特征（各自原生维度、单位归一化），计算每样本 `Vol(T, V, A)`、平均 `1 − Vol`；同时取其在该 1,000 样本上的官方 R@1（zs 或 ft 口径映射到变体名）。
- 7 个 `(平均 1−GRAM, 平均 R@1)` 点 → 最小二乘直线 + Pearson ρ，对比 0.923；输出 `outputs/fig3_points.csv` 与散点图。
- 若某些变体的 R@1 或权重无法获得，**不允许伪造替代值**：记录缺失点与原因，图 3 降级为“部分变体散点 + 定性观察”，并明确不宣称复现 ρ。
- 注意：非 GRAM 模型的音频/视频预处理与帧数遵循各自官方评测口径（与 GRAM 不同属正常）；跨模型汇总只比较 (1−GRAM, R@1) 两个数值，不做特征级混合。

### 5.6 步骤 5：数学自测、离线复核与可选/示意项

- 运行 `python scripts/test_local.py`（判定 C）。
- 本地 CPU 运行 `scripts/eval_offline.py`：用导出特征复算 R@K，与官方日志一致；生成图 3 散点（若 7 点齐）。
- 可选：T-V / T-VA 参考指标（需对应配置/权重，不计入主验收）。
- 图 6：自选 4 段视频/音频/文本，按“余弦相似度矩阵 vs 体积矩阵”画 4×4 矩阵，标注“定性示意、素材与论文不同”。

### 5.7 步骤 6：留痕与交付

`repro_outputs/` 至少包含：`SUMMARY.md`（结论 + A/B/C/图 3 状态）、`COMMANDS.md`（可复制命令）、`LOG.md`（关键日志摘要）、`ENV.md`（`pip freeze`、GPU/驱动、官方 commit、数据集/权重校验和）、`COMPARABILITY_REPORT.md`（配置差异、ITM 口径选择、图 3/图 6 限制）、`SCIENTIFIC_CHANGELOG.md`（clamp vs abs、路径修改等所有偏差）、`status.json`（机器可读状态：`runnable` / `metric_matched` / `fig3_status`）。

---

## 6. 给 WorkBuddy 的执行指令模板

可直接复制发给 WorkBuddy：

> “请严格按照 `gram_workbuddy.md` 在当前项目目录生成代码骨架（`src/gram_loss.py`、`src/metrics.py`、`scripts/test_local.py`、`scripts/extract_feats.py`、`scripts/eval_offline.py`、`notebooks/modelscope_run.ipynb`、`configs/gram/` 配置快照、`requirements.txt`、`.gitignore`）。其中：  
> 1）`gram_loss.py/metrics.py/test_local.py` 按文档 §3.1–§3.3 实现并先在本地运行 `python scripts/test_local.py`，确认全部断言通过；  
> 2）ModelScope 阶段先按 §5.2 用官方仓库（固定 commit `285f44ef…`）与官方 checkpoint 跑 16 条样本的官方冒烟，再跑 1,000 条主评测（`CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled`，数据/权重放持久化存储 `/mnt/workspace/data/msrvtt` 与 `/mnt/workspace/models`），**不要用自写特征管线替代官方前向**；  
> 3）`extract_feats.py` 只做官方 `compute_loss=False` 分支的 dump 钩子；  
> 4）不要执行训练、不要改动模型/数据/指标语义；所有配置与数值保护偏差写入 `repro_outputs/SCIENTIFIC_CHANGELOG.md`；  
> 5）完成后先向我汇报本地测试结果与待核实项，等待我确认后再执行 `git push`。”

---

## 7. 常见防踩坑核对项

- **协议优先**：先跑官方 `run.py --mode testing`；README 的「快速推理」片段不可用（缺 `utils/utils_for_fast_inference.py` 与示例音视频）；`run.py` 在 testing 模式也会 `wandb.init`，记得 `WANDB_MODE=disabled`。
- **特征来源**：体积用 512 维 `contra_head + F.normalize` 后的 `feat_*`，不是原始 CLS；测试 8 帧、训练 4 帧；音频是独立预处理目录；字幕构造以官方 `data/` 为准（待核实）。
- **检查点命名**：Model Zoo 的 `5modalities/4modalities` 命名与模态数疑似错位（54.8 对应 T-V-A-S、55.3 对应再加 depth）；按模态字符串 + 配置 + R@1 核对。
- **指标口径**：体积升序、前向/反向分母不同、多字幕取 `min(rank)`；确认 54.8/52.9 对应 `volume_*` 还是 `volume_ITM_*` 并固定；论文 Label smoothing 与可学习 τ 以官方代码为准。
- **图 3**：必须 7 个变体、同一 1,000 样本、每模型 1 点算 ρ；单模型不能算 ρ；横轴 rescale 公式未公开，只对 ρ。
- **图 6**：素材未公开，只能定性示意，不能写“复现图 6”。
- **不混算均值**：T-V / T-VA / T-VAS 分开；zs 与 ft 分开；本方案只产出 zs，ft 仅作图 3 的已发布权重特征且不与 Table 2 对照；Table 6 不可比。
- **论文自身差异**：Table 1 的 T-VA 54.2 vs Table 4 的 54.1；引用标明来源。不要从 PDF OCR 错位表格硬算跨表均值。
- **ModelScope 防中断/额度**：`extract_feats.py` 分段保存到 `/mnt/workspace/gram_outputs/`；先冒烟再全量；GPU（A10 24GB）支持 fp16/bf16，但保持官方 fp16；免费 GPU 初始额度约 36 小时（一次性）、单次运行上限 10 小时、空闲 1 小时自动关闭，**任务结束务必在「我的 Notebook」页面手动停止实例**（关闭浏览器不会停止）；7 个变体权重放 `/mnt/workspace/models/`（先 `df -h /mnt/workspace` 与 `du -sh /mnt/workspace` 确认 100GB 配额，用完即删），只留小特征；每跑完一个变体就把特征打包下载到本地；勿把几 GB 权重写入 Git。
- **本地环境**：RTX 5060 Laptop 8GB（Blackwell/sm_120）跑不了官方锁定的 torch 2.0.1，本地复核走 CPU 即可。
- **预算控制**：如需租卡，先用“无卡模式”配环境，确认能跑再租单卡跑短时任务，拿到特征立刻关机释放。
- **结论措辞**：区分“代码跑通 / 官方评测数字匹配 / 自写数学自测通过”；未达容差就写“未匹配 + 偏差”。

---

## 8. 证据索引（关键事实 → 来源）

| 事实                                                                                                | 来源                                                          |
| :------------------------------------------------------------------------------------------------ | :---------------------------------------------------------- |
| `Vol = sqrt(det G)`、`det G = \|det A\|² ≥ 0`、`k>n` 体积为 0、`k=2` 时 `sin θ`                          | 论文 p.4 Def. 1 / p.5 Theorem 1 Eq. 4、Appendix A.1、A.3 Eq. 18 |
| L_D2A / L_A2D、可学习 τ、anchor 可为单模态或多模态组合、L_DAM、`λ=0.1`、总损失                                          | 论文 p.6–7 Eq. 5–8                                            |
| 图 3：7 个变体、1,000 测试样本、V/A/T 嵌入、`1−GRAM`、ρ=0.923、rescale 说明                                         | 论文 p.7 §3.5、Fig. 3（p.7）                                     |
| MSR-VTT 主目标值 R@1（T-V 52.8/49.5、T-VA 54.2/50.5、T-VAS 54.8/52.9）                                    | 论文 Table 1（p.8）                                             |
| R@10（T-V 82.9/81.7、T-VA 83.9/82.2、T-VAS 82.9/82.9）                                                | 论文 Table 8 / Table 9（p.21）                                  |
| T-VAS+D T2V R@1 = 55.3；T-VA 54.1（Table 4）                                                         | 论文 Table 4（p.10）                                            |
| 微调 R@1（T-V 55.7/56.4、T-VA 58.4/59.0、T-VAS 64.0/64.8）                                              | 论文 Table 2（p.8）                                             |
| 预训练 150k 子集、4×A100、1 epoch、batch 256；微调 batch 64、lr 1e-4 AdamW                                    | 论文 p.8、p.17 Appendix B.1                                    |
| 数据集样本量：VATEX 14,491；VGGSound 5,000；MSR-VTT 9,000/1,000、8 帧                                        | 论文 p.17 Appendix B.1、Table 5（p.17）                          |
| 图 6：4 段 YouTube 素材的 cosine vs GRAM 混淆矩阵                                                           | 论文 p.19–20 Appendix B.4、Fig. 6                              |
| 官方实现：`volume_computation3/4/5`、`sqrt(abs(det))`、`G.float()`                                       | 仓库 `utils/volume.py`                                        |
| 官方特征：`contra_head_*` + `F.normalize`、`contra_dim=512`、`contra_temp` 初值 0.07、`label_smoothing=0.1` | 仓库 `model/gram.py`、`config/gram/default_model_cfg.json`     |
| 评测：体积升序、前向/反向分母、`min(rank)`、ITM 重排、`ret_bidirection_evaluation=false`                             | 仓库 `evaluation/evaluation_mm.py`                            |
| 测试配置：`ret%tvas`、8 帧、单音频、batch 64、标注路径、硬编码数据路径                                                     | 仓库 `config/gram/finetune_cfg/retrieval-msrvtt.json`         |
| README 快速推理缺文件/缺素材；Model Zoo 命名；`wandb.init` 在 testing 也执行                                        | 仓库 README、`utils/` 与 `assets/` 目录、`run.py`                  |
| 依赖版本                                                                                              | 仓库 `preinstall.sh`（Python 3.9 / CUDA 11.7 / torch 2.0.1 等）  |

---


## 修订记录（v1 → v2，2026-12-19）

- 新增 §1「复现范围与验收标准」：T-VAS 零样本为主验收（R@1 ±0.5pp），三层次判定，协议锁定表，未公开/不可复现事项清单。
- 图 3 从“单模型相关性”更正为“**7 个变体、同一 1,000 样本、每模型 1 点算 ρ**”，并加入权重来源表与缺失处理规则；明确 `1−GRAM` 记号与 rescale 不可复现。
- 新增 §3.0 特征定义（512 维 `contra_head` 输出 + `F.normalize`，官方前向 dump 钩子，8 帧测试 / 4 帧训练、音频独立目录、字幕待核实）。
- 明确官方入口与坑：`run.py --mode testing`、README 示例失效、`wandb.init`、硬编码路径、单卡 DDP。
- 损失与体积实现按官方源码补全：可学习 τ（0.07）、`label_smoothing=0.1`、`½` 平均、全 batch all-gather 的 K；clamp 与官方 `sqrt(abs(det))` 的双路径与偏差登记。
- 单元测试断言补边界（θ 范围、近共线梯度、k>n、置换不变、T2V/V2T 分母与多字幕取 min）。
- 细化“ft 不在本方案”、Table 6 不可比、图 6 仅定性示意、论文 Table 1/Table 4 差异、Model Zoo 命名错位。
- 工程部分：固定官方 commit、依赖锁版本、`third_party/GRAM`、`repro_outputs/` 证据包、Colab T4 15GB/fp16/免费 Drive 容量限制、本地 5060 仅 CPU 复核、核对项与证据索引。
- 文件名统一为 `gram_workbuddy.md`（同步修改 `code_artifact.md` 中的引用）。

---

## 修订记录（v2 → v3，2026-12-22：运行平台迁移到 Kaggle）

- 运行平台由 **Google Colab + Google Drive** 改为 **Kaggle Notebooks 免费 GPU**（T4×2 或 P100，16GB，约 30 小时/周配额；仅 fp16），不再使用 Drive 挂载。
- 调度笔记本：删除 `notebooks/colab_extract.ipynb`，新增 `notebooks/kaggle_run.ipynb`（24 个单元格：项目/官方仓库克隆 → 环境快照 → 数据自检 → checkpoint 定位 → 官方冒烟 → 官方全量 → 特征导出；`CUDA_VISIBLE_DEVICES=0` 固定单卡）。
- 配置副本：删除 `configs/gram/retrieval-msrvtt.colab.json`，新增 `configs/gram/retrieval-msrvtt.kaggle.json`（仍只改 6 个路径字段，SHA256 `fa08eef1…`）；`configs/gram/smoke/retrieval-msrvtt.smoke16.json` 路径改为 `/kaggle/...`（SHA256 `f282ecbf…`）；新增 `.gitattributes` 对配置 JSON 设 `-text`，保证 LF 与 SHA256 在 Windows 检出后不变。
- 存储分工：原始视频/音频/标注 → 私有 Kaggle Dataset `msrvtt-test`（只读挂载 `/kaggle/input/msrvtt-test/{video_test,audio_test}`，音频仍为 `<video_id>.mp3`）；官方检查点 → 私有 Kaggle Dataset `gram-pretrained-5modalities`（只读挂载 `/kaggle/input/gram-pretrained-5modalities/`，或临时下载到 `/kaggle/temp/models/`）；小特征 → `/kaggle/working/gram_outputs/`（Data → Output 下载或 Save Version，notebook 输出上限 20GB）；官方 `--output_dir` 与其余临时文件 → `/kaggle/temp/runs/`。
- 环境与限制：Kaggle 镜像 Python/torch/CUDA 通常比官方 pin（Python 3.9 / torch 2.0.1）新，禁止直接 `pip install -r requirements.txt` 覆盖系统包，先记录 `kaggle_nvidia_smi.txt` / `kaggle_pip_freeze.txt` 再冒烟；需要 Settings → Internet On 以 `git clone`；文档、命令清单、证据文件中的路径/平台描述同步为 Kaggle（见 `SCIENTIFIC_CHANGELOG.md` SC-009）。

---

## 修订记录（v3 → v4，2026-12-22：因 Kaggle 触发风控，运行平台迁移到腾讯云 Cloud Studio）

- 起因：Kaggle 账号/平台触发风控，无法继续使用其免费 GPU；运行平台改为**腾讯云 Cloud Studio GPU 工作空间**（AI 模板 PyTorch；Tesla T4 16GB，约 15GB 可用，8 核 32GB 内存，仅 fp16 / 不支持 bf16；免费额度与机时按控制台规则，用完停止工作空间）。
- 调度笔记本：删除 `notebooks/kaggle_run.ipynb`，新增 `notebooks/cloudstudio_run.ipynb`（24 个单元格：项目/官方仓库克隆 → 环境快照 → 数据自检 → `/workspace/models/` checkpoint 定位 → 官方冒烟 → 官方全量 → 特征导出；`CUDA_VISIBLE_DEVICES=0` + `WANDB_MODE=disabled`）。
- 配置副本：删除 `configs/gram/retrieval-msrvtt.kaggle.json`，新增 `configs/gram/retrieval-msrvtt.cloudstudio.json`（仍只改 6 个路径字段，`/workspace/gram-repro`、`/workspace/data/msrvtt`，SHA256 `90f06f6f…`）；`configs/gram/smoke/retrieval-msrvtt.smoke16.json` 路径改为 `/workspace/...`（SHA256 `01a4d44a…`）；`.gitattributes` 的 `-text` 锁定保留。
- 存储分工：原始视频/音频/标注 → 工作空间 `/workspace/data/msrvtt/{video_test,audio_test}`（zip 上传后解压，音频仍为 `<video_id>.mp3`）；官方 checkpoint → `/workspace/models/GRAM_pretrained_5modalities/`（Google Drive 在腾讯云机房通常不可直连，建议本地/可访问环境下载后上传）；小特征 → `/workspace/gram_outputs/`（工作空间持久化磁盘，打包 zip 从 IDE 文件树下载到本地 `outputs/`）；官方 `--output_dir`与临时文件 → `/workspace/runs/`；日志写 `repro_outputs/cloudstudio_*.log`。
- 环境与限制：Cloud Studio AI 模板 Python/torch/CUDA 通常比官方 pin（Python 3.9 / torch 2.0.1 / CUDA 11.7）新，**不要直接 `pip install -r requirements.txt` 覆盖预装 CUDA torch**；先记录 `cloudstudio_nvidia_smi.txt`、`cloudstudio_pip_freeze.txt`、`cloudstudio_df.txt` 再冒烟，不兼容时建独立 conda/venv 环境并记录差异；文档、命令清单、证据文件中的路径/平台描述同步为 Cloud Studio（见 `SCIENTIFIC_CHANGELOG.md` SC-011）。

---

## 修订记录（v4 → v5，2026-12-22：运行平台迁移到魔搭 ModelScope Notebook）

- 起因：按用户要求把运行平台从腾讯云 Cloud Studio 切换为**魔搭 ModelScope Notebook**（底层阿里云 PAI-DSW）。旧文件 `notebooks/cloudstudio_run.ipynb`、`configs/gram/retrieval-msrvtt.cloudstudio.json` 已删除。
- 平台规格：登录魔搭账号并绑定阿里云账号（需实名认证）领取免费初始额度；GPU 环境 **NVIDIA A10 24GB 显存、8 核 32GB 内存**；免费 GPU 初始额度约 **36 小时**（新用户一次性，非每月刷新）；CPU 环境长期免费；**单次运行上限 10 小时、空闲超过 1 小时自动关闭**；关闭浏览器不停止实例，任务结束必须在「我的 Notebook」页面手动停止。A10 支持 fp16/bf16，保持官方 `fp16=true / bf16=false`。
- 持久化存储：`/mnt/workspace` 挂载 100GB 免费持久化存储（实例关闭后保留，无 SLA）；项目 `/mnt/workspace/gram-repro`、数据 `/mnt/workspace/data/msrvtt/{video_test,audio_test}`、权重 `/mnt/workspace/models/GRAM_pretrained_5modalities/`、小特征 `/mnt/workspace/gram_outputs/`、临时输出 `/mnt/workspace/runs/`。
- 调度笔记本：新增 `notebooks/modelscope_run.ipynb`（24 个单元格：项目/官方仓库克隆或上传解压 → 环境快照 → 数据自检 + 16 条冒烟子集 → checkpoint 自动定位 → 官方冒烟 → 官方全量 → 特征导出；`CUDA_VISIBLE_DEVICES=0` + `WANDB_MODE=disabled`）。
- 配置副本：新增 `configs/gram/retrieval-msrvtt.modelscope.json`（仍只改 6 个路径字段，SHA256 `a8458edc…`）；`configs/gram/smoke/retrieval-msrvtt.smoke16.json` 路径改为 `/mnt/workspace/...`（SHA256 `2dbca2b9…`）；`.gitattributes` 的 `-text` 锁定保留。
- 网络与上传：ModelScope Notebook **外网访问受限**（官方说明含 HuggingFace 等，Google Drive 通常不可用）；GitHub 克隆/依赖安装可能失败，项目与官方仓库可本地打包后经 WebIDE/JupyterLab 文件树上传解压；官方权重（Google Drive）与 MSR-VTT 数据须先在本地/可访问环境下载再压缩上传到 `/mnt/workspace/data`、`/mnt/workspace/models`，解压后删除 zip。
- 环境：ModelScope 镜像 Python/torch/CUDA 通常新于官方 pin（Python 3.9 / torch 2.0.1 / CUDA 11.7），**不要直接 `pip install -r requirements.txt` 覆盖预装 CUDA torch**；先记录 `modelscope_nvidia_smi.txt`、`modelscope_pip_freeze.txt`、`modelscope_df.txt` 再冒烟，不兼容时建独立 conda/venv 并记录差异。测试协议（`ret%tvas`、8 帧、batch 64、1,000 条、官方 commit/权重/指标）未改（见 `SCIENTIFIC_CHANGELOG.md` SC-012）。
