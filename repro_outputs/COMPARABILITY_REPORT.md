# Comparability report（可比性报告）

目标：`gram_workbuddy.md` v5（魔搭 ModelScope Notebook 版）的主验收 = MSR-VTT 测试 1,000 条、T-VAS 零样本检索：
- T2V R@1 = 54.8，R@10 = 82.9（论文 Table 1 p.8 / Table 8 p.21）
- V2T R@1 = 52.9，R@10 = 82.9（论文 Table 1 p.8 / Table 9 p.21）
- 判定：`|ΔR@1| <= 0.5` 个百分点（R@10 同容差记录为辅助）；未匹配不得写“指标复现成功”。

## A. 当前状态

| 项目 | 状态 | 说明 |
| :--- | :--- | :--- |
| 本地合成数据数学自测（判定 C） | PASSED | 73 checks，见 `local_test_local.log`；仅验证公式/边界/梯度/协议实现，不是论文指标 |
| 官方冒烟（16 条，判定 A） | NOT RUN | 需魔搭 ModelScope Notebook（GPU 环境 A10 24GB）+ 官方环境/兼容 venv + checkpoint + 数据 |
| 官方全量（1,000 条，判定 B） | NOT EVALUATED | `metric_matched = false`（尚未评估） |
| 图 3（7 变体 Pearson ρ） | NOT STARTED | 单模型不可算 ρ；需 7 个变体特征（来源见 §C 待确认项） |
| 图 6（定性示意） | NOT GENERATED | 论文示例素材未公开，仅支持自选 4 段素材示意 |

## B. 锁定协议（不得中途更改；更改必须登记 SC-00x）

| 项目 | 值 | 来源 |
| :--- | :--- | :--- |
| 运行平台 | 魔搭 ModelScope Notebook（GPU 环境 NVIDIA A10 24GB、8 核 32GB 内存；免费 GPU 初始额度约 36 小时、一次性；单次运行上限 10 小时、空闲 1 小时自动关闭；持久化存储 100GB 挂在 `/mnt/workspace`）；项目在 `/mnt/workspace/gram-repro` | 本仓库 v5（`SCIENTIFIC_CHANGELOG.md` SC-012） |
| 官方 commit | `285f44efb1f00090e23ce86284a8b7fb4ff8a008` | 官方仓库 `main`（2024-12-19） |
| 测试标注 | `descs_ret_test.json`，1,000 条，SHA256 `8326bea2dd95ae8426e32de572d1afc337effb7d4a1bd82255225f867201b276` | 官方仓库 `datasets/annotations/msrvtt/` |
| 测试配置 | `ret%tvas`、8 帧、单音频、batch 64、`crop_flip`、`video_rawvideo` | `retrieval-msrvtt.json` val 项 |
| 模型配置 | `contra_dim=512`、`evaclip01_giant`、`beats`、224、64-mel、1024、`itm_rerank_num=50`、`ret_bidirection_evaluation=false` | `default_model_cfg.json`、`default_run_cfg.json` |
| 体积计算（评测） | `sqrt(abs(det))`，det 在 float32 | 官方 `utils/volume.py`；本仓库 `volume_official` |
| 评分排序 | 体积升序（越小越好）；点积/ITM 降序 | 官方 `evaluation_mm.py`：`compute_metric_ret_area` / `compute_metric_ret` |
| R@K 分母 | forward = 文本条数；backward = 候选数，多描述取 `min(rank)` | 同上 |
| 主检查点 | Model Zoo `GRAM_pretrained_5modalities`（README 命名；对应测试列 TVAS、R@1 54.8） | README Model Zoo；命名疑似错位，按模态与 R@1 核对 |

## C. 已知偏差 / 限制 / 未公开事项

1. **ITM 评分变体未定**：官方同时输出 `volume_T2D / volume_D2T`（无重排）与 `volume_ITM_T2D / volume_ITM_D2T`（top-50 重排）。论文 54.8 / 52.9 对应哪一套需从 checkpoint 的 `log/` 或全量复跑日志确认，确认后固定写入本报告。
2. **图 3 横轴 rescale**：论文称 “rescale for visualization purposes”，公式未公开；离线复核使用原始 `1 − Vol`，只对 ρ（论文 0.923），不对横轴刻度。
3. **图 3 需 7 个变体**：LanguageBind（zs/ft）、VAST（zs/ft）、GRAM（zs/ft）、VALOR（ft）。非 GRAM 变体的权重来源/评测口径未最终确认（见 §D），缺失时只给部分散点，不宣称复现 ρ。
4. **图 6 示例素材未公开**：`assets/` 无示例视频/音频；只能自选 4 段素材画“定性示意（NOT paper Figure 6）”。
5. **官方 README 快速推理示例不可运行**：引用的 `utils/utils_for_fast_inference.py` 与 `assets/videos|audios` 不存在；实际入口 `run.py --mode testing`。
6. **论文自身小差异**：Table 1 的 T-VA T2V R@1 = 54.2，Table 4 的 T-VA 行为 54.1；引用以所对标表格为准。
7. **Model Zoo 命名疑似错位**：README `GRAM_pretrained_5modalities` 测试列写 `TVAS`、54.8；`GRAM_pretrained_4modalities` 写 `TVASD`、55.3。按论文 Table 4，54.8 ↔ T-V-A-S（4 个模态），55.3 ↔ 再加 depth（5 个模态）。选型按模态字符串 + 配置 + R@1，不按文件夹名。
8. **数值保护差异**：见 `SCIENTIFIC_CHANGELOG.md` SC-001（自写损失 clamp vs 官方 abs；评测默认用官方 abs 路径）。
9. **本地自测容差修订**：见 SC-004（float32 在 θ=1e-3 的量化误差 2.34e-5）。
10. **配置路径替换**：见 SC-002（仅 6 个路径字段，ModelScope 路径 `/mnt/workspace/...`；SHA256 记录在 `configs/gram/README.md`）。
11. **冒烟子集仅冒烟**：见 SC-003。

## D. 本次从官方源码（固定 commit）核实的事实（供代码/笔记本使用，待同步回文档）

以下均来自官方仓库固定 commit 的直接阅读，非猜测；`gram_workbuddy.md` §3.0/§4.1 仍写作“待核实”，建议确认后同步更新：

1. **字幕模态 S 来源**（`data/IndexAnno.py`）：读取 `anno['desc']` 作为 caption（字符串），`anno['subtitle']` 作为 `raw_subtitles`。
   官方 `datasets/annotations/msrvtt/descs_ret_test.json`（commit 固定）实测：1,000 条；键为 `video_id / desc / subtitle`；`desc` 全为字符串（每视频 1 条）；`subtitle` 1,000 条均存在，其中 762 条非空、238 条为空串 `""`；`video_id` 均 9 字符（如 `video9770`），无前缀冲突；SHA256 `8326bea2…`。
2. **视频读取/采样**（`data/vision_mapper.py`，`video_rawvideo`）：`cv2.VideoCapture`；要求 `total_frames >= vision_sample_num`（测试 8）；将帧号 `0..N-1` 用 `np.array_split` 分成 8 段，**测试取每段中间帧** `i[(len(i)+1)//2 - 1]`（确定性索引；读取失败时才用剩余帧随机补齐）；BGR→RGB；`/255`；eval transforms = `Resize(224)` → `CenterCrop(224)` → `Normalize(CLIP mean/std)`；`depth_pixels=None`（除非路径含 `MSRVTT_TODO`/`vast_TODO`）。
3. **音频预处理**（`data/audio_mapper.py`，`beats`）：按 `<audio>/<id>` → `<id>.wav` → `<id>.mp3` 查找；`librosa.load(sr=None)` 单声道读取，若 sr≠16000 用 torchaudio 重采样到 16k；`waveform*2**15`；Kaldi `fbank(num_mel_bins=64, sample_frequency=16000, frame_length=25, frame_shift=10)`；`(fbank - 15.41663)/(6.55582*2)`；零填充到 1024 整数倍；eval 取各段中间片（`audio_sample_num=1` → 1 片），返回形状 `[1, 1024, 64]`。
4. **`msrvtt_ret` 过滤条件**（`data/IndexAnno.py`）：`__init__` 只保留 `<audio_dir>/<video_id>.mp3` 存在的标注（不是 wav！）；缺 mp3 会导致样本被静默丢弃。
5. **测试时缺失样本的静默回退**（`data/IndexAnno.py`）：vision 读取为 `None` 时，训练与**测试**都会随机重采样另一条样本（代码注释写 “raise error when testing”，实际不是）；因此 run 前必须自检 1,000 个 `<id>.mp4` 与 `<id>.mp3` 是否齐全（notebook §4 已做）。
6. **评测指标函数**（`evaluation/evaluation_mm.py`）：`compute_metric_ret_area` 体积升序 / `compute_metric_ret` 分数降序；forward 分母 `len(ids_txt)`，backward 分母 `len(ids)` 且多描述 `min(rank)`；R@K 为百分数保留 1 位小数；`val_log` 键包含 `ret_area_forward`（`volume_T2D_*`）、`ret_area_back`（`volume_D2T_*`）、`ret_itm_area`（`volume_ITM_*`）等。
7. **Model Zoo 链接**（README @ commit）：`GRAM_pretrained_5modalities` → Drive 文件夹 `1T6IFymtJ8mKeO_amz9Kz1OFgHZEK6huz`；`GRAM_finetuned_MSRVTT` → `1CEpdfL2xAm15FlYbmNd4r5c8fqTKDy16`；其余见 README。

## E. 本地验证（非论文指标）

- `python scripts/test_local.py`：73 checks 全通过（见 `repro_outputs/local_test_local.log`）。
- `python scripts/extract_feats.py --selftest`：dummy 模型 hook 测试通过（12 样本、4 个特征键、分片合并、dim_ok/norm_ok=True；见 `extract_feats_selftest.log`）。
- `scripts/eval_offline.py` 用合成 7 变体特征跑通（仅验证脚本链路：metrics.csv / fig3_points.csv / fig3_scatter.png / fig6_sketch.png / LOG.md 均生成；**合成数据，非论文指标**）。

## F. Kaggle 平台适配（2026-12-22，已由 §G 取代）

- 主入口为 `notebooks/kaggle_run.ipynb`；配置文件 `configs/gram/retrieval-msrvtt.kaggle.json`（6 个路径字段改 `/kaggle/...`，其余与官方快照一致，SHA256 `fa08eef1…`）与冒烟配置 `configs/gram/smoke/retrieval-msrvtt.smoke16.json`（SHA256 `f282ecbf…`）。
- 数据：私有 Kaggle Dataset `msrvtt-test` 只读挂载到 `/kaggle/input/msrvtt-test/{video_test,audio_test}`（`<id>.mp4` / `<id>.mp3` 各 1,000）。只读挂载不影响官方 loader（评测只读取）。
- 权重：私有 Kaggle Dataset `gram-pretrained-5modalities` 挂载到 `/kaggle/input/gram-pretrained-5modalities/`（notebook §5 自动寻找含 `ckpt/` 的目录为 `MODEL_DIR`）；备选下载到 `/kaggle/temp/models/`。
- 产物：`/kaggle/working/gram_outputs/`（随 notebook 输出保存/下载，上限 20GB）；官方 `--output_dir` 用 `/kaggle/temp/runs/` 不写入输出。
- 单卡：命令前置 `CUDA_VISIBLE_DEVICES=0`（`GPU T4 x2` 时只占一张 GPU）；`WANDB_MODE=disabled` 保留。
- 环境：Kaggle 镜像 Python/torch/CUDA 与官方 pin（Python 3.9 / torch 2.0.1 / CUDA 11.7）可能不同；先存 `kaggle_nvidia_smi.txt` / `kaggle_pip_freeze.txt`，不直接覆盖系统包；冒烟/全量仍**未运行**，不改变任何论文指标结论。

## G. 腾讯云 Cloud Studio 平台适配（2026-12-22，历史，已由 §H 取代）

- 起因：Kaggle 触发风控无法继续使用，按用户要求改用腾讯云 Cloud Studio；历史记录见 §F 与 `SCIENTIFIC_CHANGELOG.md` SC-009（保留，不改写）。
- 主入口为 `notebooks/cloudstudio_run.ipynb`（替代 `notebooks/kaggle_run.ipynb`，已删除）；配置文件 `configs/gram/retrieval-msrvtt.cloudstudio.json`（6 个路径字段改 `/workspace/gram-repro` 与 `/workspace/data/msrvtt`，其余与官方快照逐字段一致，SHA256 `90f06f6f…`）与冒烟配置 `configs/gram/smoke/retrieval-msrvtt.smoke16.json`（SHA256 `01a4d44a…`）。
- 数据：MSR-VTT 测试集放工作空间 `/workspace/data/msrvtt/{video_test,audio_test}`（`<id>.mp4` / `<id>.mp3` 各 1,000；zip 上传后解压）。
- 权重：`/workspace/models/GRAM_pretrained_5modalities/`（含 `ckpt/` 与 `log/`）；Google Drive 在腾讯云机房通常无法直连，建议本地/可访问环境下载后上传。
- 产物：`/workspace/gram_outputs/`（工作空间持久化磁盘，约 8MB/模型，打包 zip 后从 IDE 文件树下载）；官方 `--output_dir` 与临时文件用 `/workspace/runs/`。
- 单卡：命令前置 `CUDA_VISIBLE_DEVICES=0`；`WANDB_MODE=disabled` 保留。
- 环境：Cloud Studio AI 模板 Python/torch/CUDA 通常新于官方 pin（Python 3.9 / torch 2.0.1 / CUDA 11.7）；先存 `cloudstudio_nvidia_smi.txt` / `cloudstudio_pip_freeze.txt` / `cloudstudio_df.txt`，不直接覆盖系统包；冒烟/全量仍**未运行**，不改变任何论文指标结论。
- 计费/额度：免费额度与机时规则以 Cloud Studio 控制台为准（历史活动为每月 1 万分钟，现行可能为资源包/每日额度/后付费）；任务结束必须停止/关机工作空间。

## H. 魔搭 ModelScope Notebook 平台适配（2026-12-22，当前）

- 起因：按用户要求把运行平台从腾讯云 Cloud Studio 切换为魔搭 ModelScope Notebook；历史记录见 §F/§G 与 `SCIENTIFIC_CHANGELOG.md` SC-009/SC-011（保留不改写）。
- 主入口为 `notebooks/modelscope_run.ipynb`（替代 `notebooks/cloudstudio_run.ipynb`，已删除）；配置文件 `configs/gram/retrieval-msrvtt.modelscope.json`（6 个路径字段改 `/mnt/workspace/gram-repro` 与 `/mnt/workspace/data/msrvtt`，其余与官方快照逐字段一致，SHA256 `a8458edc…`）与冒烟配置 `configs/gram/smoke/retrieval-msrvtt.smoke16.json`（SHA256 `2dbca2b9…`）。
- 平台：ModelScope Notebook 底层为阿里云 PAI-DSW；需登录魔搭账号并绑定阿里云账号（通常需实名认证，授权勾选全部选项）领取免费初始额度；GPU 环境 NVIDIA A10 24GB 显存、8 核 32GB 内存；新用户免费 GPU 初始额度约 36 小时（一次性、并非每月刷新，以页面倒计时为准）；CPU 环境长期免费；单次运行上限 10 小时、空闲超过 1 小时自动关闭；关闭浏览器不停止实例，任务结束必须在「我的 Notebook」页面点击**停止**。
- 持久化存储：`/mnt/workspace` 挂载 100GB 免费持久化存储（实例关闭后保留，无 SLA，长期无活动可能被清理；重要数据自行下载备份）。
- 数据：MSR-VTT 测试集放 `/mnt/workspace/data/msrvtt/{video_test,audio_test}`（`<id>.mp4` / `<id>.mp3` 各 1,000；zip 经 WebIDE/JupyterLab 文件树上传后解压）。
- 权重：`/mnt/workspace/models/GRAM_pretrained_5modalities/`（含 `ckpt/` 与 `log/`）；ModelScope Notebook 外网访问受限（官方说明含 HuggingFace 等，Google Drive 通常不可用），须本地/可访问环境下载后压缩上传。
- 产物：`/mnt/workspace/gram_outputs/`（100GB 持久化存储，约 8MB/模型，打包 zip 后从 WebIDE/JupyterLab 文件树下载）；官方 `--output_dir` 与临时文件用 `/mnt/workspace/runs/`。
- 单卡：命令前置 `CUDA_VISIBLE_DEVICES=0`；`WANDB_MODE=disabled` 保留。A10 支持 fp16/bf16，保持官方 `fp16=true / bf16=false`。
- 环境：ModelScope 镜像 Python/torch/CUDA 通常新于官方 pin（Python 3.9 / torch 2.0.1 / CUDA 11.7）；先存 `modelscope_nvidia_smi.txt` / `modelscope_pip_freeze.txt` / `modelscope_df.txt`，不直接覆盖系统包；冒烟/全量仍**未运行**，不改变任何论文指标结论。
