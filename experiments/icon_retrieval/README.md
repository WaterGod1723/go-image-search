# Icon 相似变换检索原型

小规模验证：把 icon 编码成向量，使经过旋转、平移、缩放的 icon 向量仍然接近，支持按原图检索。

## 数据

- 来源：Lucide Icons（ISC License），用自带的 icon font 渲染成 64×64 灰度 mask，再用随机前景/背景色合成为 RGB。
- `prepare_data.py` 渲染 2522 个名字，按像素内容去重后得到 **2196 个唯一图标**（Lucide 含 326 个同图异名，如 `alert-circle` / `circle-alert`）。去重后才切分，避免同图跨 split 泄漏。
- 划分：train 1537 / val 220 / test 439（按图标，不按变换视图）。
- 原始字体与 license 在 `data/raw/lucide/`；mask 在 `data/icons/`；别名在 `data/aliases.json`。

## 模型与方法

- `model.py`：小 CNN（1.28M 参数），64×64 RGB → 256 维特征 → 128 维 L2 归一化 embedding。
- `augment.py` 支持 `--color-mode broad`（见下文“颜色增广重训”），默认仍为原始 8×8 调色板；基础增广在 MPS 上用 `affine_grid` + `grid_sample` 在线做随机旋转（360°）、缩放（0.85–1.10）、平移（归一化 ±0.08，约 ±4% 画布宽度；64px 下约 ±2.56px），每个视图独立随机前景/背景色。
- `train.py`：双视图 InfoNCE（batch 128 个 icon = 256 个视图，温度 0.1，AdamW，100 epochs）。
- `evaluate.py`：库为干净居中图标，查询为变换后的视图；两种 `sim`/`rot` 条件各生成 2 个查询视图/图标，共 878 个查询。
  - `clean`：恒等变换、中性黑白配色
  - `rot`：随机 360° 旋转、中性配色
  - `sim`：旋转 + 缩放 + 平移 + 随机前景/背景色
- `pixel_tta` baseline：逐像素灰度向量对比库中 24 个固定旋转版本取最大 cosine，作为非学习参考。

## 结果（test，best epoch 90）

| 方法 | 条件 | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|
| 小 CNN (proj) | clean | 1.000 | 1.000 | 1.000 |
| 小 CNN (proj) | rot | 0.984 | 1.000 | 0.991 |
| 小 CNN (proj) | sim | 0.984 | 1.000 | 0.991 |
| Pixel + TTA | clean | 1.000 | 1.000 | 1.000 |
| Pixel + TTA | rot | 1.000 | 1.000 | 1.000 |
| Pixel + TTA | sim | 0.592 | 0.748 | 0.664 |

- `sim` 条件下模型大幅优于像素 TTA（0.984 vs 0.592 R@1）。
- 剩余 R@1 错误（14/878）经检查大多是图标本身在旋转下不可区分（如 `rotate-cw` vs `rotate-ccw`、`arrow-down-up` vs `arrow-right-left`、`square-arrow-*` 系列），属于任务固有歧义。
- 训练时间：M1 Pro / 16GB / MPS，100 epochs 共约 139s（首轮含 MPS 预热 ~26s，之后约 1.1s/epoch）。

## 干扰元素探针（未训练干扰增广）

`probe_distractors.py` 用干净训练出的模型直接测试 `sim` 查询：

| 查询干扰 | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| 无（sim_clean） | 0.983 | 1.000 | 0.991 |
| 角落叠加一个 22px 随机图标（badge） | 0.487 | 0.751 | 0.609 |
| 随机位置 24×24 实心遮挡块 | 0.007 | 0.024 | 0.025 |

结论：全局 embedding 对额外元素/遮挡很敏感，遮挡会摧毁全局向量。下一步可加遮挡/干扰增广，并保留特征图做块级匹配 + 几何一致性精排。

## 多向量晚交互（≤1 万库的两阶段方案）

在同一个 backbone 上增加局部 token 分支（`model.py`，总参数 1.31M）：

- stage4 的 4×4×256 特征图经 1×1 卷积投影成 **16 个 128 维 L2 归一化 token**，同时保留原来的全局 128 维向量。
- `train_mv.py` 联合优化三个损失：
  1. 全局 InfoNCE（温度 0.1）
  2. 晚交互 MaxSim InfoNCE（全对 MaxSim，温度 0.07）
  3. token 对应监督：利用合成时已知的仿射变换，把 view0 的 4×4 token 中心映射到 view1，取所在网格的 token 作为正样本、其他 icon 的 token 作为负样本（温度 0.1）。最初只加 MaxSim 损失时局部特征学得很慢（val late R@1 ~40%），加入对应监督后才真正学会局部匹配；这里用离散网格目标避免了 MPS 不支持 `grid_sample` 反向传播的问题。
- 每个训练视图以概率 0.4 加干扰增广（`augment.py::add_random_distractor`）：10–22px 实心遮挡块，或 14–22px 的第二个随机图标，位置/颜色随机。
- 评估（`evaluate_mv.py`）：test 库 439 个图标，每个条件 2 个查询视图/图标共 878 个查询；对比全局头、全库 MaxSim（late）、以及全局 top-50 候选再晚交互重排（hybrid_top50）。

### 测试集 Recall@1（相同查询条件）

| 模型 | clean | rot | sim | sim + 随机图标 | sim + 24px 遮挡 |
|---|---|---|---|---|---|
| 全局向量（无干扰训练） | 1.000 | 0.989 | 0.983 | 0.487 | 0.007 |
| 全局向量 + 干扰增广 | 1.000 | 0.984 | 0.977 | 0.973 | 0.663 |
| 晚交互 + 干扰增广（全库 MaxSim） | 1.000 | 0.989 | 0.984 | 0.985 | 0.747 |
| 两阶段：全局 top-50 + 晚交互重排 | 1.000 | 0.989 | 0.984 | 0.985 | 0.748 |

- 干扰场景的主要提升来自干扰增广；在同样的干扰增广下，晚交互相对同模型全局头把“额外图标”从 0.969 提到 0.985、把“24px 遮挡”从 0.682 提到 0.747。
- top-50 两阶段重排与全库 MaxSim 几乎一致（439 库规模），生产可直接用两阶段。
- 按 1 万库估算：局部 token 存储 10000×16×128×4B ≈ 82MB（fp16 约 41MB）；top-50 重排每查询约 16×16×128×50 ≈ 1.6M 次乘加，成本可忽略。
- 训练时间（M1 Pro / 16GB / MPS）：晚交互模型 100 epochs 约 261s（首轮预热 ~34s，之后约 2s/epoch）；全局+干扰增广约 198s。
- 严格不重叠的侧边干扰（14–22px 随机图标，与主图标像素零重叠；`probe_side.py`）：原干净全局基线（干扰物来自训练集 / 未见 test 图标）R@1 分别降到 0.639 / 0.646，全局+干扰增广 0.978 / 0.976，晚交互 0.984 / 0.985（R@5 1.000）。换成训练中未见过的干扰图标（test 集图标、排除查询自身）后效果不变。
- 背景色压力测试（`probe_background.py`，晚交互两阶段 R@1）：训练分布内的 8 种浅色背景 0.984；换成未见的浅色/粉彩背景 0.861；未见浅灰背景 0.809；深色背景 + 浅色图标（反极性）0.002；黑底白图标 0.001；随机任意色背景 + 深色图标 0.026。模型对训练调色板之外的背景和反色主题明显敏感，说明仅靠固定 8×8 调色板不足以覆盖颜色变化。

### 颜色增广重训（broad 模式）

`augment.py::sample_broad_colors` 把原来的固定调色板换成逐样本、逐视图独立采样的配色：

- 背景：35% 亮色（0.70–1.00）、35% 暗色（0.02–0.28）、30% 任意 RGB（0–1）；
- 前景：按背景亮度自动选反极性（暗底配亮图标、亮底配暗图标），每个通道独立加随机色偏，保证亮度差至少约 0.2；
- 15% 的样本转为灰度；
- 干扰增广（遮挡块/第二个图标）的颜色同样按所在背景选高对比色。

训练命令增加 `--color-mode broad`，其它超参与 `late_corr` 相同（`--out-dir runs/late_corr_broad`，best epoch 90）。

测试集全局表（878 查询，R@1 / R@5）：

| 模型 | clean | rot | sim | sim + 随机图标 | sim + 24px 遮挡 |
|---|---|---|---|---|---|
| 晚交互（原调色板）late | 1.000 / 1.000 | 0.989 / 1.000 | 0.984 / 1.000 | 0.985 / 1.000 | 0.747 / 0.921 |
| 晚交互（broad）late | 1.000 / 1.000 | 0.994 / 1.000 | 0.990 / 1.000 | 0.987 / 1.000 | 0.710 / 0.875 |
| 晚交互（broad）hybrid top-50 | 1.000 / 1.000 | 0.994 / 1.000 | 0.990 / 1.000 | 0.987 / 1.000 | 0.712 / 0.882 |

- 颜色增广后常规指标持平或略升，24px 遮挡略降 0.037（约 32 个查询，属于波动范围，后续可用更高分辨率 token 改善）。
- 侧边干扰（`probe_side.py`）broad 晚交互：seen 0.990 / unseen 0.989 R@1，与训练集干扰图标无关，无回归。
- 背景压力测试（late/hybrid R@1）：broad 模型在未见粉彩背景 0.987、未见浅灰 0.989、深色主题 0.989、黑底白图标 0.991、随机任意背景+匹配高对比前景 0.986、随机灰度 0.986、broad 随机分布 0.990（均 R@5=1.000）；而“随机背景 + 固定深色前景”从 0.026 升到 0.656，“随机背景 + 固定浅色前景”从 0.002 升到 0.860——这两项约一半样本本身前景/背景亮度接近、图标几乎不可见，剩余错误主要来自这些低对比样本。对比原调色板模型（对应 0.861/0.809/0.002/0.001/0.016/0.166/0.205）提升明显。
- 全局头（`runs/global_aug_broad`）也受益：未见粉彩 0.972、浅灰 0.973、深色主题 0.979、黑底白图标 0.966、随机匹配 0.972、灰度 0.982、broad 0.979。
- 局限：当前只有 4×4 粗粒度 token（每格约 16px），24px 遮挡仍会破坏局部匹配；后续可尝试 8×8 更高分辨率 token 或更强的局部特征。

## 复现

```bash
python3 prepare_data.py

# v0：全局向量基线
python3 train.py --epochs 100 --eval-every 10 --out-dir runs/small_cnn
python3 evaluate.py --ckpt runs/small_cnn/best.pt --split test --baseline \
  --out runs/small_cnn/eval_test.json
python3 probe_distractors.py

# 多向量晚交互（含干扰增广 + token 对应监督）
python3 train_mv.py --epochs 100 --eval-every 10 --out-dir runs/late_corr
python3 evaluate_mv.py --ckpt runs/late_corr/best.pt --split test --topk 50 \
  --out runs/late_corr/eval_test.json

# 消融：全局向量 + 干扰增广
python3 train_mv.py --no-late --epochs 100 --eval-every 10 --out-dir runs/global_aug
python3 evaluate_mv.py --ckpt runs/global_aug/best.pt --split test \
  --out runs/global_aug/eval_test.json

# 颜色增广重训（broad 模式）
python3 train_mv.py --epochs 100 --eval-every 10 --color-mode broad \
  --out-dir runs/late_corr_broad
python3 evaluate_mv.py --ckpt runs/late_corr_broad/best.pt --split test --topk 50 \
  --out runs/late_corr_broad/eval_test.json
python3 train_mv.py --no-late --epochs 100 --eval-every 10 --color-mode broad \
  --out-dir runs/global_aug_broad

# 压力测试（会重新生成 side_distractor_eval.json / background_eval.json）
python3 probe_side.py
python3 probe_background.py
```

产物：`runs/small_cnn/`（v0 基线）、`runs/global_aug/`（全局+干扰增广）、`runs/late_corr/`（晚交互主模型）、`runs/late_corr_broad/`（颜色增广晚交互）、`runs/global_aug_broad/`（颜色增广全局），各自包含 `best.pt`、`history.json`、`train.log`、`eval_test.json`。

临时文件统一放在 `tmp/`，数据与产物都在当前目录内。
