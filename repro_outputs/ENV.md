# ENV（环境记录）

## 本地（本次 scaffold / 自测环境；**不是**官方环境）

| 项目 | 值 |
| :--- | :--- |
| 日期 | 2026-12-21 |
| OS | Windows (win32)，工作区 `D:/Workbuddy_work/gram-repro` |
| Python | 3.13.14（`C:\Users\zihao Nie\.workbuddy\binaries\python\versions\3.13.12\python.exe`） |
| torch | `2.16.0+cpu`（本次为跑自测通过 pip 安装的 CPU wheel；官方环境要求 `torch==2.0.1`，与本机不同） |
| numpy | `2.5.5`（官方 pin 为 `1.26.4`） |
| matplotlib | `3.11.2`（仅 `eval_offline.py` 画图用） |
| scipy | 本地未安装（当前 `scripts/eval_offline.py` 用 numpy 实现 Pearson/回归，不 import scipy；`requirements.txt` 仍按计划列出 `scipy==1.13.1` 供官方环境可选） |
| GPU | 未使用；本地仅 CPU 跑合成数据自测与离线复核 |
| 完整本地 freeze | `repro_outputs/local_pip_freeze.txt` |
| git | 工作区当前**无 `.git` 仓库**（未 init / 未 push） |

本地自测结果文件：`repro_outputs/local_test_local.log`（73 checks PASSED）、`repro_outputs/extract_feats_selftest.log`（hook selftest PASSED）。

## 官方目标环境（尚未在本次运行中复现；来自官方仓库 `preinstall.sh` @ `285f44ef…`）

- Python 3.9、CUDA 11.7；
- `torch==2.0.1`、`torchvision==0.15.2`、`torchaudio==2.0.2`、`numpy==1.26.4`、`transformers==4.31.0`，其余见 `requirements.txt`（已锁定候选版本）；
- 运行平台：Google Colab 免费 T4（实测显存约 15GB、仅支持 fp16，不支持 bf16）；官方默认 `fp16=true / bf16=false`。
- 注意：Colab 当前默认 Python/CUDA 可能高于作者环境；不要在 Colab 系统环境直接 `pip install -r requirements.txt` 覆盖系统包，先建独立环境并记录差异。

## Colab 实际环境（待运行后填写）

- `nvidia-smi`：见 `repro_outputs/colab_nvidia_smi.txt`（notebook 运行后生成）
- `pip freeze`：见 `repro_outputs/colab_pip_freeze.txt`（notebook 运行后生成）
- 官方仓库 commit：`285f44efb1f00090e23ce86284a8b7fb4ff8a008`（notebook 断言 HEAD 一致）
- 数据：MSR-VTT 测试 1,000 条（标注 SHA256 `8326bea2…`；视频/音频校验值待运行后补充）
- 权重：`GRAM_pretrained_5modalities`（下载链接 `https://drive.google.com/drive/folders/1T6IFymtJ8mKeO_amz9Kz1OFgHZEK6huz`，SHA256 待运行后补充）
