# 训练来源与复现说明

这里的 `train_*.py` 是从原仓库 commit `8e82971` 复制的训练入口快照，用于说明本包三个权重的来源。它们依赖原仓库的数据生成器、辅助模块和 `runs/` 下的中间权重，**不能在只有 `historical_best/` 的情况下直接训练**；推理请使用 `../code/`。

## 权重来源链

### 1. encoder + 单头 attention 微调

原始链路从 `runs/rl_active/encoder/best.pt` 开始，先用 `train_screen_attn.py` 训练单头 attention，再解冻 encoder + head 微调：

```bash
python3 train_screen_attn_finetune.py --data-dir data_rl_pos_8v \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --attn-ckpt runs/screen_attn_pos_8v/attn_m0.1_best.pt \
  --out-dir runs/screen_attn_finetune_pos_8v \
  --unfreeze all --epochs 8 --batch 128 --lr 1e-4 --enc-lr 2e-5 \
  --mask-weight 0.1 --freeze-bn
```

输出 `runs/screen_attn_finetune_pos_8v/encoder_best.pt`（本包 `weights/encoder.pt`），best epoch 7。它是在 8 变体训练数据上继续微调 encoder + attention head 得到的。

### 2. 4-head Stage 1

冻结上一步 encoder，训练 4-head spatial attention：

```bash
python3 train_screen_attn_multihead.py --heads 2,4 --epochs 60 \
  --out-dir runs/screen_attn_multihead
```

输出 `runs/screen_attn_multihead/heads4_best.pt`。

### 3. 多样性二次训练：div_10

从 4-head checkpoint 继续训练 6 epoch，混入 10% 在线生成的多样性视图（出画、遮挡、布局/尺度变化）：

```bash
python3 train_screen_attn_incremental.py --out-dir runs/div_10 \
  --loss-mode inbatch --diverse-prob 0.10 --epochs 6 --lr 1e-4 \
  --init-head runs/screen_attn_multihead/heads4_best.pt
```

输出 `runs/div_10/heads_best.pt`（本包 `weights/stage1_head.pt`）。该模型是后续实验明确使用的默认 Stage 1，配固定重排器在常规 test 上为 top-1 0.9100。

说明：原仓库还有一个把 `div_10` 再单尺度续训 4 epoch 的 `runs/div10_cont4/heads_best.pt`，其 test top-1 为 0.9107（多 1 条查询），但属于未替换默认模型的后续变体；本包固定使用 `div_10`。

### 4. 16×16 多尺度重排器

先在 4-head cache 上训练基础多尺度重排器：

```bash
python3 train_screen_rerank_multiscale.py \
  --splits train,val,test --grid 16 --topk 20 --epochs 10 --batch 32 \
  --proj 64 --hidden 32 \
  --out-dir runs/screen_rerank_multiscale16 \
  --cache-dir runs/screen_rerank_multiscale16/cache
```

再从基础重排器 warm-start，使用 4-head Stage-1 cache 训练 3 epoch：

```bash
python3 train_screen_rerank_multiscale.py \
  --splits train,val,test --grid 16 --topk 20 --epochs 3 --batch 32 \
  --lr 2e-4 --num-heads 4 \
  --encoder-ckpt runs/screen_attn_finetune_pos_8v/encoder_best.pt \
  --attn-ckpt runs/screen_attn_multihead/heads4_best.pt \
  --init-ckpt runs/screen_rerank_multiscale16/best.pt \
  --out-dir runs/screen_rerank_multiscale16_h4_warm \
  --cache-dir runs/screen_rerank_multiscale16_h4/cache
```

输出 `runs/screen_rerank_multiscale16_h4_warm/best.pt`（本包 `weights/reranker.pt`），best epoch 1。

## 本包不包含的训练依赖

- `runs/rl_active/encoder/best.pt` 等上游 checkpoint；
- `data_rl_pos_8v`、`data/icons`、`data_color/icons` 等图像/查询数据；
- 训练脚本 import 的其它原仓库模块（数据生成、gallery 加载、训练辅助函数等）。

完整训练说明和所有实验记录以原仓库根目录 `README.md` 为准；根目录的 `runs/` 仍保留原始权重和评测产物，可用于追溯。
