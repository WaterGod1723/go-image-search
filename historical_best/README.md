# 历史最优图标检索模型（AHTR 实验之前）

本目录把项目在 AHTR 实验之前的实际默认最优管线固定下来：**冻结 icon encoder + 4-head 空间注意力 Stage 1 + 16×16 多尺度稠密重排器 Stage 2**。代码、权重和结果都和原 `runs/` 隔离，放在同一个目录里。

## 1. 选型结论

| 项目 | 取值 |
|---|---|
| 权重组合 | `encoder.pt` + `stage1_head.pt` + `reranker.pt` |
| 原始组合 | `runs/screen_attn_finetune_pos_8v/encoder_best.pt` + `runs/div_10/heads_best.pt` + `runs/screen_rerank_multiscale16_h4_warm/best.pt` |
| 测试集 top-1 | **0.9100**（1467 / 1612） |
| 测试集 top-5 / top-10 | **0.9715 / 0.9826** |
| 真实 15 张截图 | top-1 **14/15**，top-5 15/15，MRR 0.9500 |
| 推理候选数 | 100（Stage 1 取全局 top-100，Stage 2 重排） |

“最优”按项目的**实际采用状态 + 端到端常规测试集**确定：`div_10` 是后续实验明确使用的默认 Stage-1，配固定重排器后常规测试集 top-1 为 0.9100。项目里确有更高的单次数字，但没有被采用：

- `div10_cont4` 在 test 上是 0.9107（比本模型多 1 条查询），但它是对 `div_10` 再续训的测试变体，未替换默认模型；本目录按“已采用的默认最优”选 `div_10`，并在此记录该差异。
- 8-head Stage 1 端到端 test 为 0.9119，但 val 降到 0.9429、真实 15 张 top-5 从 15/15 降到 14/15，未采用。
- 候选集上下文重排 test 为 0.9119，但真实 15 张 top-1 降到 12/15，明显过拟合，未采用。
- `runs/pretrained_probe/fusion.json` 里的 0.9262/0.9324 属于缓存或 oracle 裁剪口径，不是可复现的端到端结果；本包不采用这些数字。

## 2. 目录

```text
historical_best/
├── README.md
├── config.json
├── manifest.json
├── requirements.txt
├── code/
│   ├── model.py                    # SmallIconCNN encoder
│   ├── screen_attn.py              # 4-head spatial attention head
│   ├── screen_rerank_heatmap.py    # ROI / heatmap geometry helpers
│   ├── screen_rerank_multiscale.py # 16x16 multi-scale dense reranker
│   ├── icon_utils.py               # icon preprocessing helpers
│   ├── pipeline.py                 # standalone loaders + inference pipeline
│   ├── infer.py                    # CLI retrieval demo
│   └── evaluate_benchmark.py       # reproduce val/test numbers
├── weights/
│   ├── encoder.pt
│   ├── stage1_head.pt
│   └── reranker.pt
├── results/
│   ├── test_metrics.json
│   ├── val_metrics.json
│   └── user15_top100.json
└── training/
    ├── README.md
    └── train_*.py                  # reference snapshots of training entrypoints
```

`weights/` 是原 checkpoint 的逐字节副本。`code/` 里的推理只依赖本目录的模型定义和 PyTorch/torchvision/NumPy/Pillow，不导入原仓库。

## 3. 模型结构

### 3.1 权重与参数量

| 组件 | 文件 | 参数 | 原始 checkpoint | 训练/选择信息 |
|---|---|---:|---|---|
| Icon encoder | `weights/encoder.pt` | 1,317,099 | `runs/screen_attn_finetune_pos_8v/encoder_best.pt` | 在 8v 数据上从 RL encoder + 单头 attention 微调 encoder+head，best epoch 7 |
| Stage 1 attention head | `weights/stage1_head.pt` | 313,860 | `runs/div_10/heads_best.pt` | 4 heads，从 `screen_attn_multihead/heads4_best.pt` 续训 6 epoch，diverse_prob=0.10 |
| Stage 2 dense reranker | `weights/reranker.pt` | 87,074 | `runs/screen_rerank_multiscale16_h4_warm/best.pt` | 16×16 多尺度，warm-start 3 epoch，best epoch 1 |
| **合计** | | **1,718,033** | | |

编码器是 `SmallIconCNN`（widths 32/64/128/256，`token_proj` 保留但推理只需要全局向量）。Stage 1 输入 128×128 查询，读取 stage-3 的 16×16×128 特征图；gallery 是 64×64 clean icon，读取 stage-3 的 8×8 特征图。

### 3.2 Stage 1：4-head spatial attention

- 3×3 conv（128→128）+ SiLU + 1×1 conv（128→4 logits）。
- 每个 head 在 16×16 上做 spatial softmax，得到 4 个 128 维 pooled 向量；拼接后 LayerNorm → Linear(512→256) → SiLU → Linear(256→128) → L2 normalize。
- 四个 head 的注意力图求平均，作为 Stage 2 的 query heatmap。
- 训练目标：冻结 encoder 的 listwise InfoNCE + mask attention loss 0.1 + head 多样性正则 0.01。`div_10` 额外混入 10% 的在合成多样性视图（出画/遮挡/布局变化等）。

### 3.3 Stage 2：16×16 multi-scale dense reranker

- Query（128×128）和 gallery（64×64）同时取 stage-3（128ch）与 stage-2（64ch），ROI 对齐到 16×16，拼成 192 通道。
- Query heatmap 先确定 ROI（质量 0.9、margin 0.25 个 feature cell）；stage-2 ROI 坐标乘 2。
- 共享 1×1 conv 把 192 通道投影到 64 通道。
- 对每个候选构造稠密配对特征：`q`、`g`、`|q-g|`、`q*g`、逐格 cosine、attention map；3×3 conv + GroupNorm + SiLU + 3×3 conv 输出 1 通道，按 attention 加权池化，再加可学习的 global cosine 残差。
- 重排只作用于 Stage 1 的 top-100 候选。

## 4. 评测结果

评测协议：`data_rl_pos_8v` 的 128×128 查询；gallery 为 mono test 439 + color test 367 = 806 个 clean icon；**候选数 100**；MRR 在 100 个候选内计算。`results/test_metrics.json` 和 `val_metrics.json` 是本包独立脚本重新跑出的结果。

| Split | 阶段 | n | top-1 | top-5 | top-10 | MRR | 候选召回 |
|---|---|---:|---:|---:|---:|---:|---:|
| val | global（Stage 1） | 1174 | 0.8807 | 0.9761 | 0.9830 | 0.9238 | 1.0000 |
| val | rerank（Stage 2） | 1174 | 0.9446 | 0.9872 | 0.9957 | 0.9652 | 1.0000 |
| test | global（Stage 1） | 1612 | 0.8201 | 0.9435 | 0.9659 | 0.8757 | 0.9994 |
| test | rerank（Stage 2） | 1612 | **0.9100** | **0.9715** | **0.9826** | **0.9377** | **0.9994** |

Test 分域：

| 域 | n | global top-1 | rerank top-1 | rerank top-5 | rerank MRR |
|---|---:|---:|---:|---:|---:|
| mono | 878 | 0.7369 | 0.8702 | 0.9522 | 0.9071 |
| color | 734 | 0.9196 | 0.9578 | 0.9946 | 0.9744 |

真实 15 张截图（整图输入，不裁剪，`results/user15_top100.json`）：top-1 14/15、top-5 15/15、top-10 15/15、MRR 0.9500。

与默认 4-head 配置的关系：`runs/screen_attn_multihead/heads4_best.pt` 配同一重排器是 test 0.9088；加入 10% 多样性合成数据的 `div_10` 提升到 0.9100。`div_10` 是本目录选择的历史最优默认模型。

## 5. 独立推理

```bash
cd historical_best
python3 code/infer.py \
  --gallery /path/to/clean_icons \
  --query /path/to/query.png \
  --topk 5 \
  --candidates 100
```

- `--gallery`：目录里的干净 icon 图片（png/jpg 等）；脚本按 `preprocess_pil` 归一化到 64×64。
- `--query`：单张图片或查询目录。不透明截图按 128×128 整图输入；透明/单通道 icon 归一化后居中放在 128×128 白底。
- `--candidates 100` 复现报告口径；如果只追求速度，可以减小到 20（原实验 top-20 的 test top-1 同为 0.9100）。
- `--device auto` 默认优先 MPS。

推理流程：

```text
query image
  → preprocess (128x128 screenshot or centered clean icon)
  → frozen SmallIconCNN (stage2 + stage3)
  → 4-head SpatialAttentionHead → query embedding + heatmap
  → global cosine top-100 gallery candidates
  → ROI-align stage3(128ch)+stage2(64ch) to 16x16
  → DenseHeatmapPairScorerMultiScale
  → reranked top-k
```

## 6. 复现评测与训练

本包**不含训练数据**。复现评测需要把 `--data-root` 指向原仓库（包含 `data/`、`data_color/`、`data_rl_pos_8v/`）：

```bash
cd historical_best
python3 code/evaluate_benchmark.py \
  --data-root .. \
  --split test \
  --candidates 100 \
  --out results/test_metrics.json
```

独立评测脚本会读取原始公开 splits，使用 `data/icons`（单色 mask）和 `data_color/icons`（RGBA 彩色 icon）构造 gallery，再评测 `data_rl_pos_8v/<split>.pt`。本包实测与原始 `runs/rr_old_top100_sweep.json` 的 `div10` 口径一致：test top-1 0.9100496；`runs/div_rerank_sweep_test.json` 在同配置（top-20）下也为 0.9100。

训练链路（参考 `training/README.md`，脚本为原仓库快照，依赖原仓库的数据与辅助模块，不能只靠本目录重新训练）：

1. `screen_attn_finetune_pos_8v/encoder_best.pt`：从 RL encoder 初始化，训练单头 attention 后解冻 encoder+head 微调 8 epoch。
2. `screen_attn_multihead/heads4_best.pt`：冻结 encoder，`train_screen_attn_multihead.py --heads 4 --epochs 60`。
3. `div_10/heads_best.pt`：从 4-head 初始化，`train_screen_attn_incremental.py` 6 epoch、`diverse_prob=0.10`、`lr=1e-4`。
4. `screen_rerank_multiscale16/best.pt`：`train_screen_rerank_multiscale.py` 10 epoch 基础多尺度重排器；再用 4-head cache warm-start 3 epoch，得到本包的 `reranker.pt`。

原始 checkpoint 和结果的完整说明见仓库根目录 [README.md](../README.md) 中 “GPT 架构建议消融”“进一步探索”“多样性合成数据”和“候选池扩展与多尺度 Stage 1” 等章节。原始权重在 `runs/`，未移走，便于回溯。

## 7. 口径与限制

- 本包固定的是 **AHTR 实验之前**的历史模型；不包含 `ahtr/` 里从零训练的 Cross-Attention/OT 架构，也不加载任何 AHTR 权重。
- test top-1 0.9100 是 1612 条 128×128 合成查询上的结果，真实截图只有 15 张；mono 仍是弱项（0.8702）。
- 0.9100 与 0.9107、0.9119 的差距只有 1–3 条查询，不能据此宣称统计显著；本包选择的是实际采用的默认配置，而不是单次 test 最大值。
- 输入分布按 64×64 clean icon gallery + 128×128 截图查询训练；高分辨率小图标、复杂 UI、多候选 ROI、saliency 裁剪不在本模型路径内，效果会下降。
- 目录里的 `training/` 只保存训练入口的源码快照和复现说明，不是独立的训练发行包；推理和评测由 `code/` 独立完成。
