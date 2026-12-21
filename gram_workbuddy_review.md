# 《GRAM 论文轻量级复现技术文档》核查报告

- **核查对象**：`gram_workbuddy.md`（并对照检查了配套的 `code_artifact.md`）
- **核查依据**：
  1. 论文：Cicchetti, Grassucci, Sigillo, Comminiello. *Gramian Multimodal Representation Learning and Alignment*. ICLR 2025（本地 PDF，共 22 页；下文页码为论文印刷页码）。
  2. 官方仓库：<https://github.com/Giordano-Cicchetti/GRAM>，`main` 分支提交 `285f44efb1f00090e23ce86284a8b7fb4ff8a008`（2024-12-19，核查日期 2026-12-19）。
  3. 官方项目页：<https://ispamm.github.io/GRAM/>。
- **核查方式**：逐条比对论文公式/表格/图表说明与官方仓库源码（`utils/volume.py`、`model/gram.py`、`evaluation/evaluation_mm.py`、`run.py`、`config/gram/*.json`、`preinstall.sh`、README）。本报告只做文档审查，未执行任何训练/推理。

---

## 一、总体结论

文档的**数学理解基本正确**（Gram 矩阵、`Vol = sqrt(det G)`、`k=2 → sin θ`、L2 归一化、`L_TOT = ½(L_D2A+L_A2D)+0.1·L_DAM`、排除 150k 预训练与端到端微调），对数据集样本量（VATEX 14,491、VGGSound 5,000、MSR-VTT test 1,000）、评测口径分开统计、存储分工的表述也与论文/官方仓库一致。

但作为一份**可验收的复现方案**，存在 4 个高优先级、会导致“跑完也对不上论文数字”的问题：

1. **图 3 的 `1−GRAM` 与 R@1 相关性无法用单一 GRAM 模型特征复现**：论文的 ρ=0.923 是跨 7 个模型变体的相关性，每个模型只产生 1 个数据点。
2. **全文没有写任何量化验收目标**（要复现哪张表、目标 R@1/R@10 是多少、容差多少、什么算“复现成功”）。
3. **“提取多模态特征”的语义未定义**：官方参与体积计算的不是编码器原始 CLS 特征，而是经过 `contra_head_*` 投影并 `F.normalize` 后的 **512 维**特征；论文与官方评测还使用特定帧数/音频配置。按文档现在的写法实现，R@1 不可能对上 54.8。
4. **官方 README 的“快速推理”示例在当前仓库不可运行**（引用的 `utils/utils_for_fast_inference.py` 与示例音视频文件均不存在），文档若据此设计 `extract_feats.py` 会直接卡住；应改走 `run.py --mode testing` 路径。

另有 6 项中优先级问题（官方 `sqrt(abs(det))` 与文档 `clamp` 的偏差未记录、损失函数细节缺失、单元测试边界、可选消融不可比、图 6 无法精确复现、文件名引用不一致）和若干工程风险，详见下文。

---

## 二、必须修正的问题（高优先级）

### H1. 图 3 的相关性分析在单模型特征下不成立

- **文档原文**（§1 第 3 条、§3.2）：“`1 - GRAM` 相似度与 R@1 的相关性分析（对应论文图 3）”“实现 `1 - GRAM` 均值与 R@1 的皮尔逊相关系数（Pearson ρ）计算”。
- **论文事实**（p.7 §3.5、Fig. 3）：ρ=0.923 来自 **7 个模型变体**——LanguageBind（zs/ft）、VAST（zs/ft）、GRAM（zs/ft）、VALOR（ft）；每个模型在 MSR-VTT 的 1,000 个测试样本上对 video/audio/text 嵌入取 `R@1` 与 `1−GRAM` 的均值，得到**每个模型一个点**，7 个点做线性回归与 Pearson 相关。论文还注明：GRAM 值是“rescaled for visualization purposes”（具体缩放方式未给出），所以图的横轴数值本身也无法严格复刻，能对标的只有 ρ。
- **问题**：文档计划只加载 GRAM 自己的特征，只能得到 1 个点，无法计算“相关系数”；若按“每个样本的 1−GRAM 与是否 top-1”算相关，那是另一个统计量（point-biserial 类），不是论文的 ρ；样本数 1,000 与模型数 7 的统计效力完全不同。
- **建议修改**（二选一，写进文档正文）：
  - **A（真复现 Fig. 3）**：范围增加“对至少 3～4 个模型检查点（如 `GRAM_pretrained_5modalities`、VAST zero-shot/finetuned、LanguageBind zero-shot/finetuned、VALOR finetuned）在**同一批 1,000 个测试样本**上各提取一次 T/V/A 特征（512 维、已归一化）”，再用“每模型 1 点”计算 ρ，目标 0.923；并在文档中明确 ρ 是**跨模型相关**。
  - **B（缩范围）**：删掉“对应论文图 3”的表述，改为“单模型 `1−GRAM` 分布统计（描述性，不计算 ρ）”，并写明“不复现图 3”。
- 无论选哪种，都需写明：`1−GRAM` 的“GRAM”指论文的**体积值** `Vol`（记 `S = 1 − Vol`）；图 3 的 x 轴缩放公式论文未给出，是**无法复现的细节**。

### H2. 缺少可验收的量化目标与“复现成功”定义

- **信源**：论文 Table 1（p.8，zero-shot R@1）、Table 2（p.8，finetuned R@1）、Table 8/9（p.21，zero-shot R@1 与 R@10）、Table 4（p.10，模态扩展）以及官方 Model Zoo。
- **可直接写进文档的目标值（MSR-VTT, 1,000 test，zero-shot）**：

| 模态组合 | T2V R@1 | T2V R@10 | V2T R@1 | V2T R@10 | 来源 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| T-V | 52.8 | 82.9 | 49.5 | 81.7 | Table 1 / Table 8 / Table 9 |
| T-VA | 54.2 | 83.9 | 50.5 | 82.2 | Table 1 / Table 8 / Table 9 |
| T-VAS | 54.8 | 82.9 | 52.9 | 82.9 | Table 1 / Table 8 / Table 9 |
| T-VAS + Depth | — | — | — | — | Table 4 仅报 T2V R@1 = 55.3 |

- **需要特别注意的口径**：
  - **fine-tuned 数字不在本方案范围内**。Table 2 的 MSR-VTT finetuned R@1（T-VAS 64.0 / 64.8 等）需要按论文在 MSR-VTT 上微调，与“冻结特征/离线特征”不是同一件事。文档必须写明“不产出 ft 指标，不得与 Table 2 对比”；§3.2 的“zs 与 ft 分开统计”应改为“本方案只产出 zs；ft 不在范围内”。
  - **R@10 只在附录 Table 8/9 出现**，Table 1 只有 R@1；文档引用目标时要标明表格来源。
  - **官方 Model Zoo 的命名与模态列表疑似错位**：README 写“`GRAM_pretrained_5modalities` … `TVAS` … 54.8”与“`GRAM_pretrained_4modalities` … `TVASD` … 55.3”，按论文 Table 4，54.8 对应 T-V-A-S（4 个模态），55.3 对应再加 depth（5 个模态）。**选型时不要按文件夹名，按模态字符串 + config/log 核对**。
  - **论文内部小不一致**：Table 1 的 GRAM T-VA MSR-VTT zero-shot T2V R@1 为 54.2，Table 4 的 T-V-A 行为 54.1。复现时记录你实际跑的配置（`ret%tvas` 见官方 `config/gram/finetune_cfg/retrieval-msrvtt.json`），不要在两表间“折中”。
- **建议**：在 §1 增加“验收标准”小节，至少包含：目标表/图编号、目标数值、允许容差（需你自己事先声明，例如 `|ΔR@1| ≤ 0.5` 个百分点，并解释来源）、以及三层次判定——**A 代码跑通 / B 官方评测脚本在官方权重上得到与论文一致的数字 / C 自写 `gram_loss.py` 的数值自测通过**。只有 B 达到目标值才算“指标复现成功”。

### H3. “提取多模态特征”必须明确到官方实现的输出层与维度

- **论文事实**（p.6 §3.4、p.7）：嵌入要归一化为单位范数；Fig. 2 的描述是“class tokens … mapped into the higher-dimensional latent space … compute the volume”。
- **官方实现**（`model/gram.py`、`config/gram/default_model_cfg.json`）：
  - `feat_t / feat_v / feat_a / feat_s` 等不是编码器的原始 CLS 向量，而是 `Contra_head`（或 `contra_head_t/ s / v / a`，`contra_head_va/vs/vas` 为多模态拼接头的线性层）的**投影输出**，随后 `F.normalize(feat, dim=-1)`；
  - `contra_dim = 512`（不是 BERT 768、BEATs 768 或 EVA-CLIP ViT-G 的维度）；`vision_resolution = 224`；`audio_melbins = 64`、`audio_target_length = 1024`；
  - 评估时 `task` 由配置里的 `ret%tvas` 等决定；模态是否存在决定调用 `volume_computation3/4/5`。
- **文档现状**：只说“提取多模态特征并离线落盘”，没有说明取哪一层、是否经过投影头、输出维度、是否归一化、8 帧还是 4 帧、音频如何切、字幕（S）从哪里来。任何一项不一致，R@1 都不会对上 54.8/52.9。
- **建议**：在 §3.1 前新增“特征定义”小节，明确：
  1. 特征 = 官方 checkpoint 前向得到的 `feat_*`（即 `contra_head` 输出 + `F.normalize`，512 维，fp32 保存）；
  2. 评估配置对齐 `config/gram/finetune_cfg/retrieval-msrvtt.json` 的 val 项：`vision_sample_num = 8`、`audio_sample_num = 1`、`task = "ret%tvas"`、`vision_transforms = "crop_flip"`、`batch_size = 64`；注意 train 项是 4 帧，不要拿训练帧数做测试；
  3. 标注直接使用官方仓库的 `datasets/annotations/msrvtt/descs_ret_test.json`，记录其样本数与 SHA256，不要自行重切 split；
  4. 字幕模态（S）在 `tvas` 任务中的构造方式以官方 `data/` 加载代码为准（本次未展开到 `data/loader.py` 的细节，属于**待核实项**，不要凭论文猜）。
  5. **最优先的做法**：不要先手写 `extract_feats.py`。先在 Colab 上跑通官方 `run.py --mode testing --pretrain_dir <ckpt文件夹> --config ./config/gram/finetune_cfg/retrieval-msrvtt.json --output_dir ... --nproc_per_node 1`（改动仅限把配置里的 `/mnt/media/HDD_4TB/...` 路径替换为实际路径）；确认能复现数字后，再在 `model/gram.py` 的 `compute_loss=False` 分支（该分支已返回 `evaluation_dict`，含 `feat_t/feat_v/feat_a/feat_s`）加一个轻量 dump 钩子导出特征。这样提取脚本与官方评测天然同源。

### H4. 官方 README 的“快速推理”示例不可运行，文档需要改为官方真实入口

- **事实**：README 的 “Inference for Multi-modal Binding” 片段 `from utils.utils_for_fast_inference import get_args, VisionMapper, AudioMapper, build_batch` 与 `./assets/videos/video1.mp4`、`assets/audios/audio1.mp3`：
  - 官方 `utils/` 目录下**不存在** `utils_for_fast_inference.py`（内容为 404）；`utils/build_model.py` 只有 `build_model`，没有 `get_args/build_batch`；
  - `assets/` 只有 `gram_method-compresso-1.png`、`gram_method-compresso.pdf`、`results.png` 三个文件，**没有**示例视频/音频。
- **真正的可用入口**：`run.py` + `scripts/gram/finetune_ret.sh` 里的命令模板，测试模式用 `--mode 'testing' --checkpoint <ckpt.pt>`（README 明示），或 `--pretrain_dir <文件夹>` 加载 Model Zoo 的目录（`ckpt/` 子目录）。
- **三个实操坑**（都在源码中可见）：
  1. `run.py` 在 `dist.get_rank() == 0` 时**无条件**调用 `wandb.init(...)`，即使 `--mode testing` 也会执行；无网络/未登录会卡住或报错。建议设 `WANDB_MODE=disabled`（或 `wandb offline`）。
  2. 配置中的视频/音频路径是作者机器上的硬编码路径（`/mnt/media/HDD_4TB/giordano/...`），必须改为你的路径；这属于**路径/配置修复**，需在复现记录里说明。
  3. 官方按分布式脚本启动（`torch.distributed.launch`），单卡 Colab 要用 `--nproc_per_node 1`；默认 `use_ddp=true`。
- **建议**：文档新增“官方入口与最小冒烟命令”小节，把上面三点写成固定检查项；并明确“README 快速推理片段为失效文档，不复现为阻塞项”（或记录为仓库文档缺陷）。

### H5. 评测协议没有固定下来（官方代码里有多处会影响数字的开关）

文档 §3.2 只写了“输出 T2V/V2T 的 R@1、R@10”，但以下细节在官方代码中直接决定数值是否等于 54.8/52.9，必须写死：

- **排序方向**：体积越小越相似，官方 `compute_metric_ret_area` 对体积矩阵**升序**（`descending=False`）取最小；余弦/点积基线用 `compute_metric_ret` 降序。`metrics.py` 若把 `1 − Vol` 当分数用降序，数值上等价，但需要在文档中说明与官方矩阵的对应关系。
- **前向/反向分母不同**：forward（T2V）分母是文本条数，取唯一 GT 位置；backward（V2T）分母是候选（视频）数，对同一视频的多条描述用 `min(rank)`（命中最近一条即算命中）。MSR-VTT 多字幕场景下，自己重写的 R@K 很容易把 V2T 算错。
- **是否 ITM 重排**：官方评测会额外计算 `volume_ITM_T2D / volume_ITM_D2T`（`itm_rerank_num = 50`，对 top-50 候选做 `model.compute_slice_scores` 重排）；`ret_bidirection_evaluation` 默认 `false`。文档必须写明：对标的 54.8/52.9 对应哪一套（从官方 checkpoint 的 `ckpt/log` 或复跑结果确认），不要把自己“无 ITM”的结果直接和论文表比较。
- **损失与温度**（`model/gram.py`）：`self.contra_temp = nn.Parameter(torch.tensor(0.07))` 是**可学习参数**（论文 p.6 也称 τ 为 learnable scaling parameter）；损失是 `(F.cross_entropy(-volume, targets, label_smoothing=0.1) + F.cross_entropy(-volumeT, targets, label_smoothing=0.1)) / 2`。**`label_smoothing=0.1` 论文正文没有写**，官方代码有；`targets` 基于 all-gather 后的全局 batch 构造（`rank*bs + arange(bs)`）。
- **体积函数的实现**（`utils/volume.py`）：`gram_det = torch.det(G.float())`，`res = torch.sqrt(torch.abs(gram_det))`；`volume_computation3/4/5` 分别对应 3/4/5 个向量（注意 `volume_computation3` 的 docstring 写“4x4 Gram matrix”是注释错误，实际是 3×3）。
- **建议**：在文档 §3.2 增加“评测协议锁定表”，逐项列出以上取值与来源文件；凡改动都登记到 `SCIENTIFIC_CHANGELOG.md`（或本地等价文件），并注明“改变后与论文表不再可比”。

### H6. 图 6 的混淆矩阵无法“对应复现”，只能定性重绘

- **论文事实**（p.19–20 Appendix B.4、Fig. 6）：使用 **4 段来自 YouTube 的 Triple（视频/音频/文本）**（标签为 “A dog is barking” 等 4 类），分别画 cosine-based 与 GRAM 的 4×4 混淆矩阵（Text-to-Video 与 Text-to-Audio 两组）。
- **问题**：这 4 段示例素材不在官方仓库（`assets/` 无视频/音频，见 H4），论文也未给出具体视频 ID；用自己找的 4 段视频画出来的图只是“同类型示意”，不是“复现图 6”。
- **建议**：把文档中的“（对应论文图 6）”改为“（**参照**论文图 6 的形式，自选 4 段视频做定性示意）”；若坚持复现，需要自己找到 4 段含清晰音视频语义的素材并记录来源，同时说明“素材不同，不可与图 6 逐格比对”。

### H7. 文件名与引用不一致

- `gram_workbuddy.md` §5 的指令模板写“请严格按照 `reproduction_plan.md` …”，`code_artifact.md` 第 4 步也写“把 `reproduction_plan.md` 放进 `gram-repro` 文件夹”；但工作区实际文件是 `gram_workbuddy.md`。
- **建议**：统一为一个名字（例如把交付计划重命名为 `reproduction_plan.md`，或把两处引用改为 `gram_workbuddy.md`）。同时检查 `code_artifact.md` 第 13 步“计算 R@1、R@10、1-GRAM 相关性并生成图表”——同样受 H1 影响，需要改写为“导出单模型 1−GRAM 描述统计（若已按 H1-A 提取多模型特征，再计算 ρ）”。

---

## 三、需要修正的数学 / 实现细节（中优先级）

### M1. `clamp(det, min=1e-12)` 与官方 `sqrt(abs(det))` 不一致，要按“显式偏差”记录

- 文档 §3.1 要求“开平方前做 `torch.clamp(det, min=1e-12)`，防止梯度爆炸”；官方是 `torch.sqrt(torch.abs(gram_det))`，无 clamp。
- 论文 p.5 已说明 `det G = |det A|² ≥ 0`，**数学上不会为负**；“负数/NaN”只可能来自浮点误差（尤其是 det→0 时）。因此两种写法都是数值保护，但：
  - `clamp` 在 `det ≤ 1e-12` 区域把体积地板钉在 `1e-6`，且该区域梯度为 0；
  - `abs` 在 0 处导数为次梯度，梯度不连续。
- **评价**：`clamp` 用于**训练/自测损失**是合理选择；但若 `eval_offline.py` 声称“复现官方评测”，建议评测路径与官方一致用 `sqrt(abs(det))`（或明确记录此处为数值保护偏差，并验证 1,000 样本上两种写法导致的 R@1 差异为 0）。
- 梯度表述可更准确：`d√det / d det = 1/(2√det)`，`det→0` 时**奇异**，clamp 后上界约 `5×10⁵`（`det=1e-12`），更准确的说法是“避免 det→0 时梯度奇异”，不是“梯度爆炸”。
- 另：`torch.det` 在新版 PyTorch 已弃用，建议统一用 `torch.linalg.det`；float32 计算与官方 `.float()` 一致，可保留。

### M2. 损失函数描述过于简略，且未对齐官方实现

- 文档 §3.1：“用 `−Vol(·)/τ` 替代点积相似度”“保留 `L_DAM` 接口（权重 λ = 0.1）”。
- 建议补全为可执行公式（与论文 Eq. 5–8 及官方实现一致）：
  - `L_D2A = CE(−V/τ, targets)`、`L_A2D = CE(−Vᵀ/τ, targets)`，其中 `V[i,j] = Vol(a_i, m2_i, …, mk_i)`（anchor 在行，非 anchor 模态沿 batch 索引），`targets = arange(B)`；
  - `L = (L_D2A + L_A2D) / 2 + λ·L_DAM`，`λ = 0.1`；
  - `τ` 为**可学习标量**，官方初值 `0.07`（`torch.nn.Parameter(torch.tensor(0.07))`），不是固定常数；
  - 官方 `F.cross_entropy` 默认带 **`label_smoothing=0.1`**（论文正文未写）；
  - 论文 Eq. 5/6 的分母是对 `K` 个负样本求和，官方实现中 `K` 是 all-gather 后的全局候选数（即约等于全局 batch 大小），文档写成分母 `K` 时要注明这一点。
  - `L_DAM` 是二分类 BCE（Eq. 7，含 hard negative mining），只在 `itm_ratio > 0` 的预训练阶段使用；本方案不训练，只需保留接口并在单元测试中验证形状/可导性即可。
- 另可补一句论文 p.6 的 “anchor 可为单模态，也可为多模态组合（如 VA）”，与官方 `contra_head_va/vs/vas` 对应；本方案以 text anchor 为主，不必实现组合头。

### M3. `test_local.py` 的断言边界需要收紧

文档 §3.3 的 4 条断言方向正确，但：
1. 第 1 条“`k=2` 时 `Vol ≈ sin(θ)`，误差 `< 1e-5`”：若实现带 `clamp(det, min=1e-12)`，当 `θ` 很小时（`sin θ < 1e-6`）体积被夹到 `1e-6`，断言必然失败。应限定测试角度（如 `θ ∈ [1e-3, π/2]`）或改用 float64 参考值，并说明 clamp 引入的地板。
2. 第 2 条“完全相同（共线）→ 体积趋近 0”：可同时断言 `det ≥ 0`，并测 `θ = π`（反向向量）时体积同样为 0（体积对符号不敏感）。
3. 第 3 条“反向传播无 NaN/Inf”：建议增加“近共线（`θ = 1e-4`）”与“重复向量”两种输入下的梯度有限性测试——这正是 clamp 要保护的区域。
4. 建议补：体积对向量**置换不变**、对同尺度缩放行为（单位范数下 `Vol ∈ [0,1]`；非单位向量时随缩放变化，因此实现内应先归一化或断言输入已归一化）、`k > n` 时体积为 0（论文 p.5 说明 `k > n` 线性相关、Gramian 无信息；可选用小维度 `n` 测）、`L_D2A` 与 `L_A2D` 在 batch 对称时相等、`targets` 构造正确。
5. 第 4 条“合成相似度矩阵正确算出 R@1、R@10”：需分别覆盖 T2V（分母=文本数）与 V2T（分母=候选视频数、多字幕取 `min(rank)`）两种口径，否则会把 H5 的错误固化进单元测试。

### M4. “可选消融：冻结特征 + 轻量投影头”不能与论文比较

- 文档 §1、§3.2；论文 Table 6（p.18）的消融是 **from scratch 训练**（MSR-VTT 4 epoch、ActivityNet 20 epoch），不是冻结特征训练投影头。
- 建议在文档中把该可选任务改名为“**自设机制验证（非论文可比）**”：只用于观察“同一批冻结特征上，GRAM 损失 vs 成对余弦损失”的相对趋势，禁止写成“复现 Table 6”；若希望靠近 Table 6，属于新训练实验，需要单独预算与授权。

### M5. “GRAM”记号的用法不严谨

- 论文混用 “GRAM” 指“度量/框架”，也写 “use 1 − GRAM”（p.7）。文档应开篇定义：`V = Vol(v1,…,vk)`（越小越对齐），`S = 1 − V`（越大越对齐），并说明图 3 的 x 轴被作者“rescale for visualization purposes”，公式未公开。
- 这样 `metrics.py` 的字段命名（`vol_mean`, `one_minus_vol_mean`, `pearson_rho`）也更清楚，避免“GRAM 相似度”到底指体积还是 `1−体积` 的歧义。

### M6. 小的事实核对（可顺手改）

- §1 “约 1B 参数 VAST 骨干”：论文 p.8 写的是三编码器合计 1B（BERT-B + BEATs + EVA-CLIP-ViT-G），并说明去掉 VAST 的 fusing layers；措辞可改为“三编码器合计约 1B 参数”。
- §4.1 中 MSR-VTT 的“test_1k”：论文 Table 5 写 MSR-VTT 训练 9,000 / 测试 1,000（8 帧）；建议直接写“测试集 1,000 条（官方 `descs_ret_test.json`，与常见 `test_1k` 一致，使用前核对该 JSON 条数）”。
- §6 第 1 条“不要在 PDF OCR 错位表格上硬算跨表总均值”很好，可再补一句“论文自身也存在小差异（如 Table 1 的 T-VA 54.2 vs Table 4 的 T-VA 54.1），引用时以所对标表格为准并记录”。

---

## 四、工程与环境风险（建议写入文档）

1. **本地 RTX 5060 Laptop 8GB（Blackwell, sm_120）**：官方 `preinstall.sh` 锁定 `torch==2.0.1 / torchvision==0.15.2 / torchaudio==2.0.2`、Python 3.9、CUDA 11.7，这些版本不支持 sm_120；文档把本地只用于**读取离线特征并算指标**（可纯 CPU，无需 GPU），这一点是对的，建议明确写“本地评测不依赖 CUDA”。如果将来本地要跑模型，需另配 cu128 的新版 PyTorch 并重测兼容性。
2. **Colab 免费 T4**：显存约 15GB（不是精确 16GB）、只支持 fp16（无 bf16），官方默认 `fp16=true`、`bf16=false` 可用；但 1B 级三编码器 + 8 帧视觉输入在免费档的 CPU 内存（约 12.7GB）上可能吃紧，且 `run.py` 走 DDP。建议先跑 **8～16 个样本的冒烟测试**（只验证“能加载、能前向、能出 R@1”），再决定 batch 与分辨率；文档缺少冒烟步骤，建议新增。Colab 断连续跑已写到（§6），保留。
3. **官方依赖版本漂移**：Colab 当前 Python 3.10+/CUDA 12.x，与 `preinstall.sh`（Python 3.9 / CUDA 11.7）不同；`requirements.txt` 不能只写包名，至少锁定 `torch/transformers/timm/decord/einops` 等版本；把 Colab 实际 `pip freeze` 结果存档到 `repro_outputs/`。
4. **数据获取细节缺失**：
   - 官方仓库只带 `datasets/annotations/`（含 `msrvtt/descs_ret_test.json`），原始视频/音频要另外下载；官方配置里测试视频与测试音频是**两个独立目录**（`video_test` / `audio_test`），Audio 需要预先抽成音频文件，并未由 dataloader 从视频里解码。
   - 测试是 8 帧（`retrieval-msrvtt.json` val 项 `vision_sample_num: 8`），训练项是 4 帧；视频采样策略（`video_rawvideo` 在 `data/vision_mapper.py` 中如何抽帧）需读源码确认后再写进 `extract_feats.py`，不要默认均匀采样。
   - 字幕模态（S）在 `ret%tvas` 下由哪个字段产生，须在 `data/IndexAnno.py / loader.py` 核实（本次未展开，列为待核实项）。
   - MSR-VTT 原始链接失效问题文档已提醒，建议补“优先用 Hugging Face 镜像并记录数据集版本/校验值”。
5. **官方仓库版本未固定**：文档目录结构没有官方仓库位置。建议加 `third_party/GRAM/`（或 Colab 里 `git clone`），**固定 commit `285f44ef…`**，并在复现记录里写明。
6. **存储与体积**：512 维 × 4 模态 × 1,000 样本 ≈ 8MB/模型（fp32），文档“几十～几百 MB”的估计合理；但 checkpoint 是 GB 级，`.gitignore` 需补 `pretrained_weights/`、`*.pt`、`*.pth`、`ckpt/`、`log/`、`wandb/`，Google Drive 放权重、本地不落大文件。
7. **证据与可追溯性**：文档目前没有“运行记录”设计。建议加 `repro_outputs/`（或等价目录）：`SUMMARY.md / COMMANDS.md / LOG.md / status.json / ENV.md`，记录 git SHA、官方仓库 commit、checkpoint 名称与校验和、配置文件快照、样本 id 列表、每条命令与退出码；并区分“代码跑通 / 评测成功 / 指标匹配”三状态。
8. **`code_artifact.md` 的人工步骤**：第 5 步“让 WorkBuddy 执行 git push”与计划里“等待确认后再 push”一致；但第 9 步提醒“Tesla T4（约 15GB 显存）”可改准确；第 13 步受 H1 影响（见 H7）。

---

## 五、核对无误、可以保留的部分

- Gram 矩阵定义 `G = AᵀA`、`Vol = sqrt(det G)`、`det G ≥ 0`、`k=2 → sin θ`：与论文 p.4 Definition 1、p.5 Theorem 1 / Eq. 4、Appendix A.3 Eq. 18 一致。
- “所有模态嵌入先 L2 归一化”：论文 p.6 明确；官方代码 `F.normalize` 一致。
- `k > n` 时体积为 0、Gramian 无信息：论文 p.5 明确（文档未写错，可补）。
- 双向损失 `L_D2A / L_A2D`、总损失 `½(L_D2A+L_A2D) + 0.1·L_DAM`：论文 Eq. 8 一致。
- 不做 150k 子集 4×A100 预训练与端到端微调：与预算约束一致，且论文 p.8 / p.17 确实为 4×A100、batch 256、1 epoch。
- 数据集样本量：VATEX 14,491、VGGSound 5,000、MSR-VTT 1,000 测试：论文 Appendix B.1 / Table 5 一致。
- “zs 与 ft 分开、T-V / T-VA / T-VAS 分开、不混算均值”：符合论文分表汇报方式，方向正确（只需补“本方案不做 ft”）。
- 存储分工（原始数据在 Colab 临时盘、特征进 Drive、代码与图表进本地/GitHub）：合理，且与 `.gitignore` 设计一致。
- “按批/分段保存中间结果应对 Colab 断连”：合理。
- “不硬算 OCR 错位表格的跨表均值”：严谨。

---

## 六、建议的最小修订清单（按文档位置）

| 位置 | 现状 | 建议修改 |
| :--- | :--- | :--- |
| §1 第 3 条、§3.2 | “1-GRAM 与 R@1 相关性（对应图 3）” | 按 H1 二选一：加“多模型检查点特征提取”或删除 ρ、改为单模型描述统计；写明 `1−GRAM` 记号与 rescale 不可复现 |
| §1 第 3 条“混淆矩阵（图 6）” | 暗示可复现图 6 | 改为“参照图 6 形式，自选 4 段素材做定性示意”（H6） |
| §1 新增“验收标准” | 无 | 加目标表（H2 的表）、容差、三层次判定；明确 ft 不在范围 |
| §2 目录结构 | 无官方仓库、无运行记录 | 加 `third_party/GRAM`（固定 commit）、`repro_outputs/`；`.gitignore` 补权重/日志类（H3、E5、E7） |
| §3.1 前新增“特征定义” | 无 | 512 维 `contra_head` 输出 + `F.normalize`；8 帧 / 单音频；标注文件与 SHA256；预处理以官方 `data/` 为准（H3） |
| §3.1 数值稳定性 | `clamp(det, min=1e-12)` | 保留为数值保护但登记为偏差；评测路径与官方 `sqrt(abs(det))` 对齐或验证差异为 0；改用 `torch.linalg.det`（M1） |
| §3.1 损失 | 一句话带过 | 补公式、可学习 τ（初值 0.07）、`label_smoothing=0.1`、`½` 平均、all-gather 的 K、`λ=0.1`（M2） |
| §3.2 | 只列“输出 R@1/R@10” | 加“评测协议锁定表”：体积升序、前向/反向分母、ITM 重排开关、`ret_bidirection_evaluation=false`、与官方 `evaluation_mm.py` 对齐（H5） |
| §3.3 断言 | 4 条 | 补角度范围/clamp 地板、k>n、置换不变、近共线梯度、T2V/V2T 分母测试（M3） |
| §5 指令模板、文件名 | `reproduction_plan.md` | 与实际文件名 `gram_workbuddy.md` 统一（H7） |
| §5 指令模板 | 直接要求写全部脚本并单测 | 增加“先跑通官方 `run.py` 冒烟与 1,000 样本评测，再决定是否手写 `extract_feats.py`/`metrics.py`”的顺序（H4） |
| §4.2 / §6 | 已较好 | 补“音频独立目录、8 帧 vs 4 帧、字幕来源待核实、官方 checkpoint 命名核对、wandb 关闭、冒烟测试”（H2、H4、E4） |

---

## 七、建议的推进顺序（最小可信路径）

1. **锁定环境与代码**：Colab（Linux）克隆官方仓库到固定 commit；按 `preinstall.sh` 配环境；`WANDB_MODE=disabled`；单卡 `--nproc_per_node 1`。
2. **准备最小数据**：官方 `datasets/annotations/msrvtt/descs_ret_test.json` + 对应测试视频与单独抽出的音频；先取 16 个样本做冒烟，确认 8 帧采样、音频、字幕路径都能进 dataloader。
3. **官方入口复现**：`run.py --mode testing` 加载 `GRAM_pretrained_5modalities`（按 T-V-A-S 配置与 54.8/82.9 核对），先冒烟再跑 1,000 测试；把 `ret_itc_tv`、`volume_T2D/volume_D2T`、`volume_ITM_*` 的日志都留下，确认论文 54.8/52.9 对应哪一种评分。
4. **导出特征**：在官方 `compute_loss=False` 分支 dump `feat_t/feat_v/feat_a/feat_s`（512 维、已归一化），保存为 `outputs/<run_id>/*.pt`，同时保存样本 id 顺序。
5. **自写数学模块**：`gram_loss.py` + `test_local.py` 只在合成数据上验证公式与梯度（不参与官方指标）；`metrics.py` 与官方 `evaluation_mm.py` 对齐（或直接调用官方脚本算 R@K，自写只做交叉校验）。
6. **图 3 / 图 6**：图 3 若要做，按 H1-A 追加多模型特征提取；图 6 按 H6 定性示意。两项都标“非核心验收”。
7. **留痕**：写入 `repro_outputs/`（命令、日志、环境、状态、偏差），最后按“A 跑通 / B 指标匹配 / C 自测通过”三级给出结论。

---

## 八、核查限制

- 本次未运行官方代码，未下载 checkpoint 与 MSR-VTT 原始视频/音频；官方代码结论来自对 `main` 分支（`285f44ef…`）对应文件的直接读取。
- 未逐行核对 `data/loader.py`、`data/IndexAnno.py`、`data/vision_mapper.py` 中字幕与抽帧的细节，相关处已标为“待核实”，需在执行阶段确认。
- 论文 Table 5 因 PDF 文本抽取存在换行错位，本报告只引用了正文明确写出的样本量（14,491 / 5,000 / 9,000 / 1,000）与帧数（8），未从错位表格推算其他统计量。

*报告文件名：`gram_workbuddy_review.md`（与 `gram_workbuddy.md`、`code_artifact.md` 同目录；未改动原文档。）*
