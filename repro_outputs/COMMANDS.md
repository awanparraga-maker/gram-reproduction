# Commands（可复制）

## 0. 本地（已执行）

```bash
python scripts/test_local.py
python scripts/extract_feats.py --selftest

# 本地离线复核（需先把 Drive 下载的特征放到 outputs/）
python scripts/eval_offline.py --features-dir outputs --out-dir outputs --tolerance 0.5
# 可选：官方日志对照 / 图 6 定性示意
python scripts/eval_offline.py --features-dir outputs --out-dir outputs \
  --official-log outputs/official_full_eval.log --fig6-example outputs/fig6_example.pt
```

## 1. Colab 初始化（对应 notebook §1–§3）

```python
from google.colab import drive
drive.mount("/content/drive")
# PROJECT_DIR=/content/gram-repro（若不存在，先 git clone 你的 gram-repro 仓库）
# OFFICIAL_REPO=/content/gram-repro/third_party/GRAM
#   git clone https://github.com/Giordano-Cicchetti/GRAM.git third_party/GRAM
#   git -C third_party/GRAM checkout 285f44efb1f00090e23ce86284a8b7fb4ff8a008
```

环境快照（只记录，不覆盖系统包）：

```bash
nvidia-smi
python -m pip freeze > /content/gram-repro/repro_outputs/colab_pip_freeze.txt
```

## 2. 数据自检 + 16 条冒烟子集（notebook §4）

- 标注：`third_party/GRAM/datasets/annotations/msrvtt/descs_ret_test.json`
  （1,000 条；SHA256 应为 `8326bea2dd95ae8426e32de572d1afc337effb7d4a1bd82255225f867201b276`）
- 视频：`/content/data/msrvtt/video_test/<video_id>.mp4`
- 音频：`/content/data/msrvtt/audio_test/<video_id>.mp3`（官方 `msrvtt_ret` 按 `.mp3` 过滤；缺一个少一条）
- 产出：`configs/gram/smoke/descs_ret_test_smoke16.json`（官方标注前 16 条）

## 3. 官方冒烟（16 条，判定 A）

```bash
cd /content/gram-repro/third_party/GRAM && WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 ./run.py \
  --mode testing \
  --pretrain_dir /content/models/GRAM_pretrained_5modalities \
  --config /content/gram-repro/configs/gram/smoke/retrieval-msrvtt.smoke16.json \
  --output_dir /content/data/runs/smoke16 2>&1 | tee /content/gram-repro/repro_outputs/colab_smoke16.log
```

## 4. 官方全量评测（1,000 条，判定 B 主验收）

```bash
cd /content/gram-repro/third_party/GRAM && WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 ./run.py \
  --mode testing \
  --pretrain_dir /content/models/GRAM_pretrained_5modalities \
  --config /content/gram-repro/configs/gram/retrieval-msrvtt.colab.json \
  --output_dir /content/data/runs/full1000 2>&1 | tee /content/gram-repro/repro_outputs/colab_official_full_eval.log
```

跑完检查日志 `volume_T2D_r1 / volume_D2T_r1` 与 `volume_ITM_T2D_r1 / volume_ITM_D2T_r1`，确定 54.8/52.9 对应哪套并固定口径。

## 5. 导出特征（官方 compute_loss=False 输出上的 forward hook；不重写前向）

```bash
cd /content/gram-repro/third_party/GRAM && WANDB_MODE=disabled python -m torch.distributed.launch \
  --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 \
  /content/gram-repro/scripts/extract_feats.py \
  --official-repo /content/gram-repro/third_party/GRAM \
  --out-dir /content/drive/MyDrive/gram_outputs/gram_pretrained_tvas \
  --variant-name gram_pretrained_tvas --save-every 8 --expected-samples 1000 \
  --mode testing \
  --pretrain_dir /content/models/GRAM_pretrained_5modalities \
  --config /content/gram-repro/configs/gram/retrieval-msrvtt.colab.json \
  --output_dir /content/data/runs/dump_feats 2>&1 | tee /content/gram-repro/repro_outputs/colab_dump_features.log
```

## 6. 不要执行

- 不要训练（不跑 `--mode training`）；
- 不要修改官方仓库文件；不要改模型/数据/指标语义；
- 不要在未获用户确认前 `git push`（当前工作区尚无 `.git`）。
