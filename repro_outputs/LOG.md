# LOG（关键运行记录摘要）

## 2026-12-21 本地 scaffold 验证（Windows, CPU only）

### 1) 数学/指标自测 — PASSED

命令：

```bash
python scripts/test_local.py > repro_outputs/local_test_local.log 2>&1
```

结果（退出码 0）：`ALL LOCAL SELF-TESTS PASSED (73 checks)`（torch 2.16.0+cpu，python 3.13.14）

关键结果摘要（仅合成数据，**非论文指标**）：

- `k=2` 退化：`θ∈[1e-2, π/2]` 最大 `|Vol - sinθ| = 8.71e-7 < 1e-5`；`θ=0.01` 误差 `8.71e-7`；`θ=π/2` 误差 0。
- 边界 `θ=1e-3`：`Vol=0.00097656`，`sinθ=0.001`，误差 `2.34e-5`（float32 `cos` 量化导致；容差修订记录见 `SCIENTIFIC_CHANGELOG.md` SC-004，建议同步回文档 §3.3）。
- 共线/重复/反向：`Vol = 1.000e-06`（clamp 地板 `sqrt(1e-12)`），`>= 0`。
- 梯度：一般输入、近共线 `θ=1e-4`、重复向量均无 `NaN/Inf`；一般输入梯度非零。
- `k>n`：`k=5, n=3` 时 clamp 路径 `Vol = 1.000e-06`、official 路径 `≤3.94e-8`（浮点误差内为 0）。
- 置换不变、单位向量体积范围 `[0,1]`（随机 5 向量实测 `[0.8067, 0.9184]`）、全等向量 `Vol=1.000e-06`。
- 损失：`τ=0.07` 可学习参数（梯度有限）、`label_smoothing=0.1` 生效（与 0.0 数值不同）、`default_targets(3, rank=2)=[6,7,8]`、对称体积矩阵时 `L_D2A == L_A2D`、`loss=½(D2A+A2D)`、`L_DAM`（BCE/可选 hard-negative）可导、`total = ½(...) + 0.1*L_DAM = 1.05`（单元数值）。
- R@K 协议：手算矩阵下 forward ranks `[0,1,0,0]` → `R@1=75.0`（分母 4 文本）；backward ranks `[0,0,1]`（多字幕取 min）→ `R@1=66.7`（分母 3 候选）；`-volume` 降序得到相同指标；错误方向（体积降序）得 `R@1=0.0`。
- 1−GRAM 统计：正交 T/V/A → `Vol=1`、`mean(1−GRAM)=0`；相同三元组 → `mean(1−GRAM)=1.0000`；chunked 与 unchunked 体积矩阵一致。

### 2) 特征 dump 钩子自测 — PASSED

命令：

```bash
python scripts/extract_feats.py --selftest > repro_outputs/extract_feats_selftest.log 2>&1
```

结果（退出码 0）：dummy 模型 `compute_loss=True` 输出被忽略；`compute_loss=False` 的 3 个 batch（每批 4 样本）分 2 片保存再合并，`samples=12`、`keys=[feat_a, feat_s, feat_t, feat_v]`、`dim_ok=True`、`norm_ok=True`，写出 `features.pt` 与 `meta.json`。仅验证 hook/分片/合并机制，未触及真实官方模型。

### 3) `eval_offline.py` 端到端 — 合成数据跑通（非论文指标）

用临时目录构造 7 个变体（40 样本、64 维合成特征，其中一个 `variant_name=gram_pretrained_tvas`）与 4 类 fig6 示例，运行：

```bash
python scripts/eval_offline.py --features-dir <tmp>/features --out-dir <tmp>/out --fig6-example <tmp>/fig6.pt
```

退出码 0；生成 `metrics.csv`、`fig3_points.csv`、`fig3_scatter.png`、`fig6_sketch.png`、`eval_status.json`、`LOG.md`。日志显示主目标校验可执行（合成值 `fwd R@1=7.5` vs 54.8 → FAIL，符合预期）、7 点图 3 有 ρ（合成值 0.7776）、图 6 标记 `generated_qualitative`。**该合成测试不保留为论文证据，无任何指标意义。**

### 4) 未执行项

- 官方 `run.py --mode testing`（16 条冒烟 / 1,000 条全量）：未执行。
- 官方特征导出（真实 checkpoint）：未执行。
- 图 3 多模型权重下载/导出：未执行（来源未确认）。
- `git init` / `git add` / `git commit` / `git push`：未执行（当前工作区无 `.git`，等用户确认）。

### 5) 备注

- README 快速推理示例仍不可用（缺 `utils/utils_for_fast_inference.py` 与示例素材），本次骨架未依赖它。
- 数据/配置的路径按 `/content/gram-repro`、`/content/data/msrvtt` 约定写入 colab/smoke 配置；路径不同时只改路径字段（见 `configs/gram/README.md`）。
- 已从官方源码核实的数据细节（字幕字段、8 帧采样、音频 fbank、mp3 过滤、测试缺失静默重采样）记录在 `COMPARABILITY_REPORT.md` §D，供后续同步回 `gram_workbuddy.md`。

## 2026-12-22 运行平台迁移：Google Colab + Drive → Kaggle Notebooks

- 起因：用户要求改用 Kaggle 免费 GPU。
- 文件变更：删除 `notebooks/colab_extract.ipynb`、`configs/gram/retrieval-msrvtt.colab.json`；新增 `notebooks/kaggle_run.ipynb`（24 单元格，含数据/权重定位与 `CUDA_VISIBLE_DEVICES=0`）、`configs/gram/retrieval-msrvtt.kaggle.json`、`.gitattributes`；更新 smoke 配置、`gram_workbuddy.md`（v3）、`code_artifact.md` 与 `repro_outputs/` 各文档。
- 路径：项目 `/kaggle/working/gram-repro`；官方仓库 `third_party/GRAM`（固定 commit）；数据只读 Dataset `/kaggle/input/msrvtt-test/{video_test,audio_test}`；权重 `/kaggle/input/gram-pretrained-5modalities/` 或 `/kaggle/temp/models/`；小特征 `/kaggle/working/gram_outputs/`；临时输出 `/kaggle/temp/runs/`。
- 另修正：Windows `core.autocrlf=true` 导致配置快照在检出时变 CRLF、SHA256 偏离官方；已恢复 LF 并加 `.gitattributes`（`configs/gram/**/*.json -text`），官方快照哈希复核为 `d4ffe6…` / `86e975…` / `7d7ad6…`。
- 仍为未运行状态：官方冒烟/全量/真实特征导出未执行；本地合成自测结果不变（73 checks PASSED）；本次迁移改动待用户确认后提交/推送。

## 2026-12-22 运行平台迁移：Kaggle → 腾讯云 Cloud Studio

- 起因：用户反馈 Kaggle 触发风控，要求改用腾讯云 Cloud Studio。
- 文件变更：删除 `notebooks/kaggle_run.ipynb`、`configs/gram/retrieval-msrvtt.kaggle.json`；新增 `notebooks/cloudstudio_run.ipynb`（24 单元格）与 `configs/gram/retrieval-msrvtt.cloudstudio.json`（仅改 6 个路径字段，SHA256 `90f06f6f…`）；更新 `configs/gram/smoke/retrieval-msrvtt.smoke16.json`（SHA256 `01a4d44a…`）、`configs/gram/README.md`、`gram_workbuddy.md`（v4）、`code_artifact.md`、`repro_outputs/*`、`requirements.txt` 注释与 `scripts/extract_feats.py` 用法说明。
- 路径约定：项目 `/workspace/gram-repro`；数据 `/workspace/data/msrvtt/{video_test,audio_test}`；权重 `/workspace/models/GRAM_pretrained_5modalities/`；小特征 `/workspace/gram_outputs/`；临时输出 `/workspace/runs/`；环境快照 `repro_outputs/cloudstudio_{nvidia_smi,pip_freeze,df}.*`。
- 平台约束：Cloud Studio AI 模板 GPU 工作空间为 Tesla T4 16GB（约 15GB 可用，8 核 32GB，仅 fp16）；免费额度/机时规则以控制台为准；任务结束必须停止/关机工作空间；Google Drive 在腾讯云机房通常不可直连，官方权重需本地下载后上传。
- 仍为未运行状态：Cloud Studio 冒烟/全量/真实特征导出未执行；本地合成自测结果不变（73 checks PASSED）；本次迁移改动待用户确认后提交/推送。

## 2026-12-22 运行平台迁移：腾讯云 Cloud Studio → 魔搭 ModelScope Notebook

- 起因：按用户要求把运行平台从腾讯云 Cloud Studio 切换为魔搭 ModelScope Notebook。
- 文件变更：删除 `notebooks/cloudstudio_run.ipynb`、`configs/gram/retrieval-msrvtt.cloudstudio.json`；新增 `notebooks/modelscope_run.ipynb`（24 单元格）与 `configs/gram/retrieval-msrvtt.modelscope.json`（仅改 6 个路径字段，SHA256 `a8458edc9200ed9dc0a2a87631a5d6d3e52bc08d8a644e90bc23bdf3609b09de`）；更新 `configs/gram/smoke/retrieval-msrvtt.smoke16.json`（SHA256 `2dbca2b97b9caab74297f1fc383dc33fae12c7b5ffd25e30877cf53f3ce8b3a1`）、`configs/gram/README.md`、`gram_workbuddy.md`（v5）、`code_artifact.md`、`README.md`、`repro_outputs/*`、`requirements.txt` 注释与 `scripts/extract_feats.py` 用法说明。
- 路径约定：项目 `/mnt/workspace/gram-repro`；官方仓库 `third_party/GRAM`（固定 commit `285f44ef…`）；数据 `/mnt/workspace/data/msrvtt/{video_test,audio_test}`；权重 `/mnt/workspace/models/GRAM_pretrained_5modalities/`；小特征 `/mnt/workspace/gram_outputs/`；临时输出 `/mnt/workspace/runs/`；环境快照 `repro_outputs/modelscope_{nvidia_smi,pip_freeze,df}.*`。
- 平台约束：ModelScope Notebook（底层阿里云 PAI-DSW）需绑定阿里云账号并实名认证；GPU 环境 NVIDIA A10 24GB、8 核 32GB；免费 GPU 初始额度约 36 小时（一次性）、单次运行上限 10 小时、空闲 1 小时自动关闭；持久化存储 100GB 挂载 `/mnt/workspace`；外网访问受限（含 HuggingFace，Google Drive 通常不可用），项目/数据/权重需经 WebIDE/JupyterLab 文件树上传；任务结束必须在「我的 Notebook」页面手动停止实例。
- 仍为未运行状态：ModelScope 冒烟/全量/真实特征导出未执行；本地合成自测结果不变（73 checks PASSED）；本次迁移改动待用户确认后提交/推送。
