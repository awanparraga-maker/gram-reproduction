# GRAM 轻量复现 — 状态摘要（scaffold 阶段）

日期：2026-12-21 ｜ 依据：`gram_workbuddy.md` v2 ｜ 官方 commit：`285f44efb1f00090e23ce86284a8b7fb4ff8a008`

## 结论状态

| 项目 | 状态 | 说明 |
| :--- | :--- | :--- |
| **C. 本地数学自测** | **PASSED** | `python scripts/test_local.py`：73 checks 全通过（合成数据；不是论文指标） |
| **A. 官方冒烟（16 条）** | **NOT RUN** | 需在 Colab + 官方环境 + checkpoint + MSR-VTT 测试视频/音频上执行 |
| **B. 主验收指标（T-VAS 零样本）** | **NOT EVALUATED / 未匹配** | 目标：T2V R@1 54.8、R@10 82.9；V2T R@1 52.9、R@10 82.9；容差 `|ΔR@1| <= 0.5 pp`。**尚未运行官方评测，`metric_matched=false`** |
| **图 3（7 变体 ρ）** | **NOT STARTED** | 单模型不可算 ρ；需 7 个变体特征；权重来源见 `COMPARABILITY_REPORT.md` §C/D |
| **图 6（定性示意）** | **NOT GENERATED** | 论文素材未公开，仅支持自选 4 段素材示意 |

> 只有官方全量评测达到容差才能写“指标复现成功”。当前**没有**任何论文指标结论。

## 已生成的代码骨架

- `src/gram_loss.py`：Gram 矩阵 / 体积（路径 1 clamp，自测用；路径 2 `volume_official` = `sqrt(abs(det))`，官方口径）、双向损失（可学习 `τ=0.07`、`label_smoothing=0.1`、`½(L_D2A+L_A2D)`）、`L_DAM` 接口与 `λ=0.1` 总损失。
- `src/metrics.py`：与官方 `evaluation_mm.py` 对齐的 R@K（体积升序 / 分数降序；forward 分母=文本数；backward 分母=候选数、多字幕 `min(rank)`；1 位小数百分数）；`1−GRAM` 统计；跨模型 Pearson ρ / 线性回归；图 3 散点、图 6 混淆矩阵绘制。
- `scripts/test_local.py`：§3.3 的 6 类断言 + 附加校验（73 checks）。
- `scripts/extract_feats.py`：仅做官方 `compute_loss=False` 输出的 forward hook 特征 dump（分片保存 / 合并 `features.pt` + `meta.json` + SHA256）；不重写前向/预处理。含 `--selftest`。
- `scripts/eval_offline.py`：本地 CPU 复核（`metrics.csv`、`fig3_points.csv`、`fig3_scatter.png`（7 点齐全才画）、`LOG.md`、`eval_status.json`；可选 `--fig6-example` 定性示意、`--official-log`）。
- `notebooks/colab_extract.ipynb`：Colab 调度：挂载 Drive → 官方仓库固定 commit → 环境快照 → 数据自检 + 16 条冒烟子集 → 官方 `run.py` 冒烟 → 官方全量 1,000 条 → 特征 dump。
- `configs/gram/`：官方快照（`official_snapshot/`）+ 仅改路径的 `retrieval-msrvtt.colab.json` + 冒烟用 `smoke/retrieval-msrvtt.smoke16.json`；来源与 SHA256 见 `configs/gram/README.md`。
- `requirements.txt`（官方 pin + 补充 pin）、`.gitignore`、`repro_outputs/` 证据包。

## 本地验证证据

- `repro_outputs/local_test_local.log`：73 checks 通过；`k=2` 在 `[1e-2, π/2]` 最大误差 `8.71e-7`；`θ=1e-3` 边界误差 `2.34e-5`（float32 量化，见 SC-004）；近共线 / 重复向量梯度有限；`(L_D2A+L_A2D)/2 + 0.1*L_DAM` 与手动公式一致；R@K 定向测试 `fwd R@1=75.0 / bwd R@1=66.7`（分母 4 vs 3、多字幕取 min）。
- `repro_outputs/extract_feats_selftest.log`：dummy 模型 hook 测试通过（12 样本、4 键、512 维、`dim_ok=norm_ok=True`、分片合并）。
- `scripts/eval_offline.py` 已用**合成** 7 变体特征跑通全流程（生成 csv/png/LOG/status）；合成结果（如 ρ=0.7776）**无任何论文意义**，临时目录已不保留。

## 运行顺序（下一步，见 `COMMANDS.md`）

1. 把本仓库推到 GitHub（需用户确认；当前工作区**尚未初始化 git 仓库**）。
2. Colab：打开 `notebooks/colab_extract.ipynb` → 准备 `/content/data/msrvtt/{video_test,audio_test}`（1,000 个 `<id>.mp4` 与 `<id>.mp3`）与 `/content/models/GRAM_pretrained_5modalities/` → 运行步骤 6/7/8。
3. 本地：下载 Drive `gram_outputs/gram_pretrained_tvas/features.pt` 到 `outputs/`，运行 `python scripts/eval_offline.py --features-dir outputs --out-dir outputs --tolerance 0.5`；按 `|ΔR@1| <= 0.5pp` 判定并把结果回填 `status.json`、`LOG.md`、`COMPARABILITY_REPORT.md`。
4. 图 3 另需 6 个变体权重与特征（见 `COMPARABILITY_REPORT.md` §C/D）；缺失不伪造。

## 阻塞 / 待用户确认项

1. 数据（MSR-VTT 测试视频/音频）与 checkpoint（官方 Drive 链接见 README/`COMPARABILITY_REPORT.md` §D-7）本地均无，需在 Colab 准备。
2. Colab 实际 Python/CUDA 可能与 `requirements.txt`（Python 3.9 / torch 2.0.1）不一致；需按 §5.1 建独立环境并记录实际 `pip freeze`（当前未测）。
3. 图 3 非 GRAM 变体权重来源（LanguageBind HF、VAST、VALOR）尚未确认/下载；缺则只出部分散点，不宣称 ρ。
4. 工作区无 `.git`，`git push` 尚未执行（等用户确认后再初始化/推送）。
5. 文档 §3.0/§4.1 的“待核实项”已由官方源码核实并记录在 `COMPARABILITY_REPORT.md` §D；是否同步更新 `gram_workbuddy.md` 待用户确认。
