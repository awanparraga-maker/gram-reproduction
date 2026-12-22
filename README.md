# gram-reproduction

GRAM（*Gramian Multimodal Representation Learning and Alignment*, Cicchetti et al., ICLR 2025）轻量级复现工程：**仅做官方推理与评测**（不训练），在 MSR-VTT 1,000 条测试样本上复现 T-VAS 零样本检索指标（T2V R@1 54.8 / V2T R@1 52.9，容差 ±0.5 个百分点），并在多模型变体特征齐全时复现图 3 的 Pearson ρ。

- 复现计划（v5，魔搭 ModelScope Notebook 版）：[`gram_workbuddy.md`](gram_workbuddy.md)
- 个人手动操作清单：[`code_artifact.md`](code_artifact.md)
- 云端调度笔记本：[`notebooks/modelscope_run.ipynb`](notebooks/modelscope_run.ipynb)（魔搭 ModelScope Notebook，GPU 环境 NVIDIA A10 24GB，持久化存储 `/mnt/workspace`）
- 可复制命令：[`repro_outputs/COMMANDS.md`](repro_outputs/COMMANDS.md)
- 状态摘要 / 偏差与可比性报告 / 科学变更登记：[`repro_outputs/SUMMARY.md`](repro_outputs/SUMMARY.md)、[`repro_outputs/COMPARABILITY_REPORT.md`](repro_outputs/COMPARABILITY_REPORT.md)、[`repro_outputs/SCIENTIFIC_CHANGELOG.md`](repro_outputs/SCIENTIFIC_CHANGELOG.md)

当前状态：代码骨架与本地合成数据自测（73 checks）已通过；官方冒烟、全量评测与真实特征导出**尚未运行**（`metric_matched=false`）。官方仓库固定为 `Giordano-Cicchetti/GRAM` @ `285f44efb1f00090e23ce86284a8b7fb4ff8a008`。
