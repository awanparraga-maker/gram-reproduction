# Commands（可复制）

魔搭 ModelScope Notebook 约定路径：
- 项目：`/mnt/workspace/gram-repro`
- 官方仓库：`/mnt/workspace/gram-repro/third_party/GRAM`（固定 commit `285f44efb1f00090e23ce86284a8b7fb4ff8a008`）
- 数据：`/mnt/workspace/data/msrvtt/{video_test,audio_test}`
- 权重：`/mnt/workspace/models/GRAM_pretrained_5modalities/`（notebook §5 自动定位含 `ckpt/` 的目录为 `MODEL_DIR`）
- 输出：`/mnt/workspace/gram_outputs/`；临时运行目录：`/mnt/workspace/runs/`
- 持久化：`/mnt/workspace`（100GB，实例关闭后保留）；单次运行上限 10 小时、空闲 1 小时自动关闭
- 所有官方命令前置 `CUDA_VISIBLE_DEVICES=0` 与 `WANDB_MODE=disabled`
- 使用完在 ModelScope「我的 Notebook」页面点击 **停止** 实例

## 0. 本地（已执行）

```bash
python scripts/test_local.py
python scripts/extract_feats.py --selftest

# 本地离线复核（需先把 ModelScope Notebook 下载的特征放到 outputs/）
python scripts/eval_offline.py --features-dir outputs --out-dir outputs --tolerance 0.5
# 可选：官方日志对照 / 图 6 定性示意
python scripts/eval_offline.py --features-dir outputs --out-dir outputs \
  --official-log outputs/official_full_eval.log --fig6-example outputs/fig6_example.pt
```

## 1. ModelScope Notebook 初始化（对应 notebook §1–§3）

```python
from pathlib import Path
PROJECT_DIR = Path("/mnt/workspace/gram-repro")
OFFICIAL_REPO = PROJECT_DIR / "third_party" / "GRAM"
# 若 PROJECT_DIR 不存在（外网受限时改用本地打 zip 上传解压）：
#   git clone https://github.com/awanparraga-maker/gram-reproduction.git /mnt/workspace/gram-repro
# 官方仓库固定 commit：
#   git clone https://github.com/Giordano-Cicchetti/GRAM.git third_party/GRAM
#   git -C third_party/GRAM checkout 285f44efb1f00090e23ce86284a8b7fb4ff8a008
```

环境快照（只记录，不覆盖系统包）：

```bash
nvidia-smi | tee /mnt/workspace/gram-repro/repro_outputs/modelscope_nvidia_smi.txt
python -m pip freeze > /mnt/workspace/gram-repro/repro_outputs/modelscope_pip_freeze.txt
df -h /mnt/workspace | tee /mnt/workspace/gram-repro/repro_outputs/modelscope_df.txt
du -sh /mnt/workspace | tee -a /mnt/workspace/gram-repro/repro_outputs/modelscope_df.txt
```

## 2. 数据自检 + 16 条冒烟子集（notebook §4）

- 标注：`third_party/GRAM/datasets/annotations/msrvtt/descs_ret_test.json`
  （1,000 条；SHA256 应为 `8326bea2dd95ae8426e32de572d1afc337effb7d4a1bd82255225f867201b276`）
- 视频：`/mnt/workspace/data/msrvtt/video_test/<video_id>.mp4`
- 音频：`/mnt/workspace/data/msrvtt/audio_test/<video_id>.mp3`（官方 `msrvtt_ret` 按 `.mp3` 过滤；缺一个少一条）
- 产出：`configs/gram/smoke/descs_ret_test_smoke16.json`（官方标注前 16 条）

数据/权重上传解压示例（通过 WebIDE/JupyterLab 文件树先上传 zip 到 `/mnt/workspace/`）：

```bash
mkdir -p /mnt/workspace/data/msrvtt /mnt/workspace/models
unzip -q /mnt/workspace/msrvtt-test.zip -d /mnt/workspace/data/msrvtt && rm -f /mnt/workspace/msrvtt-test.zip
unzip -q /mnt/workspace/gram-pretrained-5modalities.zip -d /mnt/workspace/models && rm -f /mnt/workspace/gram-pretrained-5modalities.zip
```

## 3. 官方冒烟（16 条，判定 A）

```bash
cd /mnt/workspace/gram-repro/third_party/GRAM && CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 ./run.py \
  --mode testing \
  --pretrain_dir <MODEL_DIR> \
  --config /mnt/workspace/gram-repro/configs/gram/smoke/retrieval-msrvtt.smoke16.json \
  --output_dir /mnt/workspace/runs/smoke16 2>&1 | tee /mnt/workspace/gram-repro/repro_outputs/modelscope_smoke16.log
```

## 4. 官方全量评测（1,000 条，判定 B 主验收）

```bash
cd /mnt/workspace/gram-repro/third_party/GRAM && CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 ./run.py \
  --mode testing \
  --pretrain_dir <MODEL_DIR> \
  --config /mnt/workspace/gram-repro/configs/gram/retrieval-msrvtt.modelscope.json \
  --output_dir /mnt/workspace/runs/full1000 2>&1 | tee /mnt/workspace/gram-repro/repro_outputs/modelscope_official_full_eval.log
```

跑完检查日志 `volume_T2D_r1 / volume_D2T_r1` 与 `volume_ITM_T2D_r1 / volume_ITM_D2T_r1`，确定 54.8/52.9 对应哪套并固定口径。

## 5. 导出特征（官方 compute_loss=False 输出上的 forward hook；不重写前向）

```bash
cd /mnt/workspace/gram-repro/third_party/GRAM && CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 \
  /mnt/workspace/gram-repro/scripts/extract_feats.py \
  --official-repo /mnt/workspace/gram-repro/third_party/GRAM \
  --out-dir /mnt/workspace/gram_outputs/gram_pretrained_tvas \
  --variant-name gram_pretrained_tvas --save-every 8 --expected-samples 1000 \
  --mode testing \
  --pretrain_dir <MODEL_DIR> \
  --config /mnt/workspace/gram-repro/configs/gram/retrieval-msrvtt.modelscope.json \
  --output_dir /mnt/workspace/runs/dump_feats 2>&1 | tee /mnt/workspace/gram-repro/repro_outputs/modelscope_dump_features.log
```

## 6. 打包下载（WebIDE/JupyterLab 文件树右键 Download）

```bash
cd /mnt/workspace && zip -r gram_feats.zip gram_outputs && zip -r gram_logs.zip gram-repro/repro_outputs && ls -lh gram_*.zip
```

下载后在 ModelScope「我的 Notebook」页面点击 **停止** 实例（关闭浏览器不会停止；单次运行上限 10 小时、空闲 1 小时自动关闭）。

## 7. 不要执行

- 不要训练（不跑 `--mode training`）；
- 不要修改官方仓库文件；不要改模型/数据/指标语义；
- 不要直接 `pip install -r requirements.txt` 覆盖 ModelScope 预装系统包；
- 不要把几 GB 权重或数据集提交到 Git；`/mnt/workspace` 共 100GB 持久化存储（`du -sh /mnt/workspace` 查看），上传压缩包解压后及时删 zip；
- 任务结束必须在「我的 Notebook」页面停止实例（关闭浏览器不释放 GPU）；
- 不要在工作空间里执行 `git push`（等用户确认）。
