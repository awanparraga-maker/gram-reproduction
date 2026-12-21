# Scientific / reproducibility changelog

Scope: scaffold generation + local CPU self-tests only. No training, no model /
dataset / metric semantic change, no official file patched.

| ID | 类型 | 位置 | 内容 | 是否影响可比性 |
| :--- | :--- | :--- | :--- | :--- |
| SC-001 | 数值保护（双路径） | `src/gram_loss.py`：`volume()` / `volume_official()`；`scripts/eval_offline.py` 默认 `--volume-mode official` | 自写损失与自测路径用 `sqrt(clamp(det, min=1e-12))`（体积地板 1e-6，避免 `det→0` 时 `1/(2√det)` 梯度奇异）；**官方评测 / 离线复核路径**用 `sqrt(abs(det))`，与官方 `utils/volume.py`（commit `285f44ef…`）一致。两条路径 det 均先在 float32 下用 `torch.linalg.det` 计算（官方为 `torch.det(G.float())`，本模块用等价的 `linalg.det`，未改精度）。 | 不影响：数学定义 `Vol=√det G` 未变；评测走 official 路径。若有人把 `--volume-mode clamp` 用于评测，必须另行验证 1,000 样本 R@K 差异为 0（**尚未验证**）。 |
| SC-002 | 配置路径替换 | `configs/gram/retrieval-msrvtt.colab.json` vs `configs/gram/official_snapshot/retrieval-msrvtt.json` | 仅替换 6 个路径字段：`run_cfg.default`、`model_cfg.default`、`data_cfg.train[0].vision`、`data_cfg.train[0].audio`、`data_cfg.val[0].vision`、`data_cfg.val[0].audio`（逐项见 `configs/gram/README.md`）。`task`、`vision_sample_num`（val=8 / train=4）、`audio_sample_num`、`vision_format`、`vision_transforms`、`batch_size`、`epoch`、`n_workers` 等均未改。 | 不影响：只改 I/O 路径。 |
| SC-003 | 冒烟子集（仅冒烟） | `configs/gram/smoke/retrieval-msrvtt.smoke16.json` + notebook 生成 `configs/gram/smoke/descs_ret_test_smoke16.json` | 基于 colab 副本仅改 2 项：`data_cfg.val[0].txt` 指向官方 `descs_ret_test.json` 的**前 16 条**子集；`data_cfg.val[0].batch_size=16`。子集不修改任何字段内容。 | 仅用于跑通冒烟，**不得用于指标结论**；全量评测使用 `retrieval-msrvtt.colab.json`（1,000 条）。 |
| SC-004 | 自测容差修订 | `scripts/test_local.py` 第 1、2 项 | 文档 §3.3 要求 `k=2` 在 `θ∈[1e-3,π/2]` 内 `Vol≈sinθ` 误差 `<1e-5`。实测 float32 单位向量在 `θ=1e-3` 时，`cos` 分量在 1.0 附近的 fp32 量化（约 6e-8）导致 `Vol=0.00097656` vs `sinθ=0.001`，误差 `2.34e-5`，无法满足 `1e-5`。因此：`<1e-5` 断言限定 `θ∈[1e-2,π/2]`（实测最大误差 `8.71e-7`）；`θ=1e-3` 保留为边界用例，容差放宽到 `<5e-5` 并校验仍高于 clamp 地板（1e-6）。 | 不影响：仅测试容差；不改体积定义与评测。建议把该条同步回 `gram_workbuddy.md` §3.3（待用户确认）。 |
| SC-005 | 关闭 wandb（仅日志） | `scripts/extract_feats.py`：`os.environ.setdefault("WANDB_MODE", "disabled")`；notebook 命令前置 `WANDB_MODE=disabled` | 官方 `run.py` 在 testing 模式也会在 rank 0 执行 `wandb.init(...)`（源码无条件调用），无网络/未登录可能卡住或报错。默认禁用 wandb。 | 不影响：仅日志上报，不改模型/数据/指标。 |
| SC-006 | 不修改官方仓库 / 不重写前向 | `scripts/extract_feats.py` | 通过 `model.register_forward_hook(..., with_kwargs=True)` 捕获官方 `compute_loss=False` 返回的 `evaluation_dict` 中已有的 `feat_t/feat_v/feat_a/feat_s`；钩子只做 CPU fp32 拷贝与分片保存，**不自写归一化/投影/预处理**（特征为官方 `contra_head` 输出且已 `F.normalize`）。wrapper 在导入 `run` 前 monkeypatch `utils.build_model.build_model` 以挂 hook，官方文件零改动。 | 不影响。 |
| SC-007 | 依赖锁定补充 | `requirements.txt` | 官方 `preinstall.sh` 显式 pin 的 5 个包保持原版本（`torch==2.0.1`、`torchvision==0.15.2`、`torchaudio==2.0.2`、`numpy==1.26.4`、`transformers==4.31.0`）；其余官网未 pin 的包（decord、h5py、…）与离线评估辅助（matplotlib、scipy）在本文件给出候选锁定版本，**尚未在 Colab 官方环境实测安装**；`repro_outputs/ENV.md` 记录本地实际环境（Python 3.13 + torch CPU，仅用于自测）。 | 不影响指标；若 Colab 安装冲突，记录实际 freeze 与差异，不改模型/评测协议。 |
| SC-008 | 本地环境说明 | `repro_outputs/ENV.md` | 本地 Windows Python 3.13.14 + `torch 2.16.0+cpu`、`numpy 2.5.5`、`matplotlib 3.11.2` 仅用于运行合成数据自测；**不是**官方环境（Python 3.9 / CUDA 11.7 / torch 2.0.1），不代表官方评测结果。 | 不影响；未产出任何论文指标。 |

## 未执行 / 未验证（必须如实声明）

- 未运行官方 `run.py --mode testing`（本地无官方仓库依赖环境、无 GPU、无 checkpoint、无 MSR-VTT 数据）：`runnable` / `metric_matched` 均未建立。
- 未验证 Colab 上能否按 `requirements.txt` 安装成功；未实测 `extract_feats.py` 在官方仓库上的真实运行（仅通过 dummy model 的 hook 自测）。真实运行需在 Colab 按 `COMMANDS.md` 顺序执行，并把结果写入本文件 / `LOG.md`。
- 未验证 `volume-mode clamp` 与 `official` 在 1,000 样本上的 R@K 差异（计划：默认走 official）。
