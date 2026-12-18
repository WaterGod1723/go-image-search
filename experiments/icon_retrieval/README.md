# Icon 相似变换检索原型

小规模验证：把 icon 编码成向量，使经过旋转、平移、缩放的 icon 向量仍然接近，支持按原图检索。

## 数据

- 来源：Lucide Icons（ISC License），用自带的 icon font 渲染成 64×64 灰度 mask，再用随机前景/背景色合成为 RGB。
- `prepare_data.py` 渲染 2522 个名字，按像素内容去重后得到 **2196 个唯一图标**（Lucide 含 326 个同图异名，如 `alert-circle` / `circle-alert`）。去重后才切分，避免同图跨 split 泄漏。
- 划分：train 1537 / val 220 / test 439（按图标，不按变换视图）。
- 原始字体与 license 在 `data/raw/lucide/`；mask 在 `data/icons/`；别名在 `data/aliases.json`。
- 彩色图标：Twemoji 72×72 RGBA PNG，原始文件在 `data_color/raw/twemoji/72x72/`（图形 license 见同目录 `LICENSE-GRAPHICS`），规范化后的 64×64 彩色图标在 `data_color/icons/`，划分为 train 2935 / val 367 / test 367。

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

## 彩色图标训练（Twemoji 混合训练）

为了支持多色彩/填充型图标，额外引入 Twemoji 彩色图标（不使用自测的自定义目录；数据源为 `data_color/raw/twemoji/`，附 `LICENSE-GRAPHICS`）：

- 原始 3689 张 72×72 RGBA PNG，按内容和像素去重后得到 **3669 个唯一彩色图标**：train 2935 / val 367 / test 367，按图标切分不跨 split。
- 预处理（`prepare_color_data.py` + `icon_utils.py`）：保留 RGBA 原色，按 alpha 裁剪前景，最长边缩放到 44px，居中放到 64×64 画布；RGB 图无 alpha 时估计边框背景色并用颜色差生成 alpha。
- 训练（`train_color.py`）：单色 Lucide 仍走 `make_views`，彩色图标走 `augment.py::make_color_views`（预乘 alpha 后 warp，避免透明边缘发黑）。彩色图标背景随机为白/浅/深/任意 RGB，保留原色；每个视图同样有旋转/缩放/平移、10% 灰度、40% 干扰增广。两类图标混合在同一个对比 batch 中，联合优化全局 InfoNCE、MaxSim InfoNCE 和 token 对应监督。
- 训练配置：从零混合训练 80 epochs（`runs/color_mix`，best epoch 70），再做 15 epochs 50/50 均衡微调（`runs/color_mix_ft_balanced`，best epoch 15），最终模型为 **`runs/color_mix_ft_balanced/best.pt`**。

### 彩色测试集（367 个图标，734 个查询，hybrid top-50）

| 模型 / 输入 | clean | rot | sim（白底） | sim（随机背景色） |
|---|---|---|---|---|
| 旧 monochrome 模型 + 剪影输入（旧预处理） | 0.815 | 0.529 | - | 0.495* |
| 新混合模型 + 原色输入 | **1.000** | **0.995** | **0.990** | **0.985**（R@5 0.999） |

- 彩色图标主要是 Twemoji 风格插画，和 Lucide 线框图标差异很大；旧模型看到的是 alpha 剪影，sim 条件（旧评估器随机单色前景/背景）R@1 只有 0.495，加入彩图训练后随机背景 sim 提升到 0.985。
- 代价：同一模型在原有 Lucide 单色测试集上有所下降（hybrid R@1）：clean 1.000、rot 0.994、sim 0.959、sim+随机图标 0.941、sim+24px 遮挡 0.501；之前的纯单色 broad 模型对应 0.990 / 0.987 / 0.712。纯线框图库仍建议使用 `runs/late_corr_broad/best.pt`，Web 服务可通过 `--ckpt` 切换。
- 结果文件：`runs/color_mix_ft_balanced/eval_color_test.json`、`eval_mono_test.json`；旧剪影基线 `runs/color_mix/old_silhouette_color_test.json`。


## 截图查询：学习式图标区域提取

真实使用时的查询往往不是透明底的干净图标，而是带背景、底部文字说明、文件名或彩色卡片区域的截图。旧预处理把整张不透明截图都当成图标输入，因此在实际截图上几乎不可用。

这里没有沿用 Go 项目里的规则式前景/内容带切分，而是训练了一个学习式 saliency 网络：

- `screen_data.py`：仅用公开训练集（Lucide train 1537 + Twemoji train 2935）合成截图，共 13,416 张训练 / 1,174 张验证截图；
  - 随机背景（白/浅/深/红/任意色）、卡片区域、图标位置与缩放；
  - 中英文标签文字（多字体、深/浅/同色、1–2 行）；彩色图标随机加描边、单色图标随机加粗笔画；
  - 目标 mask 只包含图标本身，文字和背景都作为负样本，并额外对文字区域做假阳性惩罚。
- `saliency.py` / `train_saliency.py`：439,505 参数的轻量 U-Net（64×64 RGB → 64×64 mask），损失为 BCE + Dice + 文字区域假阳性惩罚；验证集 mask IoU 0.837、Dice 0.907。
- 推理时对不透明截图：预测 mask → 选择响应最强的连通区域簇（小幅膨胀合并相邻笔画）以丢弃孤立文字碎片 → 结合背景色清理封闭的同色背景区域 → 按 mask 裁剪并归一化到 64×64，再送入原检索模型。透明底的干净图标仍走原预处理，不受影响。
- 所有训练/验证截图都由公开 Lucide/Twemoji train/val 生成；自定义测试目录 `go-image-search/test_pngs` 和 `test_pngs_target` 只用于最终评估，未参与训练。

### 自定义测试集上的效果（仅评估，未训练）

图库：`go-image-search/test_pngs` 69 张图片（含 3 张大图干扰）；查询：`go-image-search/test_pngs_target` 的 15 张带背景/文字截图，每个查询按文件名 `FROM_<图标>.png` 计算 ground-truth。

| 查询预处理 | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| 原预处理（整张截图当图标） | 2/15 | 4/15 | 4/15 | 0.207 |
| 学习式 saliency 区域提取 | **15/15** | **15/15** | **15/15** | **1.000** |

- Web API 端到端（构建测试图库索引后，通过 `/api/search` 上传 15 张截图）同样为 15/15 top-1。
- 透明图标直接查询（如 `dashboard_76dp.png`、`fushixiebao.png`）仍为 top-1，分数 1.0；该路径完全复用旧预处理。

### MoE 样式专家消融

按之前讨论的 MoE 思路，在 stage4 后加入 2 个 rank=32 的低秩专家 adapter，router 根据全局池化特征软路由，专家输出零初始化（启动时等价原模型），训练时加入 expert usage 负载均衡损失（权重 0.02）。从 `runs/color_mix_ft_balanced/best.pt` 继续微调 20 epochs（50/50 mono/color 均衡 batch，lr 2e-4），参数从 1,314,593 增至 1,380,835。

测试集 hybrid R@1（R@5 见结果 JSON）：

| 模型 | mono sim | mono + 随机图标 | mono + 24px 遮挡 | color sim（随机背景） |
|---|---:|---:|---:|---:|
| `color_mix_ft_balanced`（默认） | 0.959 | 0.941 | 0.501 | 0.985 |
| `moe_style`（2 专家） | 0.964 | 0.943 | 0.516 | 0.981 |

MoE 只带来约 +0.005～+0.015 的单色指标提升，彩色随机背景略降 0.004，没有解决遮挡根因；因此默认模型保持 `runs/color_mix_ft_balanced/best.pt`，MoE 权重保留在 `runs/moe_style/best.pt` 供对比和 `--ckpt` 切换。Web 端已支持读取 MoE 权重。

另外尝试过“冻结原 backbone + 对整张截图做 4×4/8×8 注意力池化”的端到端查询头，在合成截图上只有约 20% 的验证 R@1，明显不如“先学区域 mask 再交给原编码器”，因此未采用。

结果文件：`runs/user_eval/results.json`（基线与 saliency）、`runs/user_eval/saliency_final.json`、`runs/moe_style/eval_*.json`、`runs/saliency_v2/`。

## 本地 Web Demo

```bash
python3 web_app.py --port 7860
# 打开 http://127.0.0.1:7860
```

- 默认使用 `runs/color_mix_ft_balanced/best.pt` 和 `runs/saliency_v2/best.pt`，启动时自动加载（MPS 可用时用 MPS）；可传 `--ckpt runs/moe_style/best.pt` 或 `runs/late_corr_broad/best.pt` 切换模型，`--no-saliency` 可关闭学习式截图区域提取。
- 页面输入本机目录路径即可构建索引，也可以点击“选择文件夹”打开系统目录选择窗口；支持递归扫描和 png/jpg/jpeg/webp/bmp/gif/ico/tif。
- 支持点击选择图片、拖拽图片，以及 Ctrl+V / ⌘V 直接粘贴截图或图标进行检索。
- 检索流程：查询图预处理为 64×64 图标 → 全局向量 top-50 粗召回 → 16 个局部 token 的 MaxSim 晚交互重排。
- 查询预处理：单通道 mask 文件渲染成深色图标 + 白色背景；彩色/RGBA 图标保留原色，按 alpha 裁剪居中；不透明截图用学习式 saliency 提取图标区域、去除文字/背景后再归一化。结果缩略图对彩色图直接显示原图，对单通道 mask 显示归一化后的深色图标。
- 索引保存在内存中，重启服务后需重新点击构建。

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

# 彩色图标混合训练（Twemoji，先确认 data_color/raw/twemoji/72x72 已就位）
python3 prepare_color_data.py
python3 train_color.py --epochs 80 --eval-every 10 --out-dir runs/color_mix
python3 train_color.py --init-ckpt runs/color_mix/best.pt --balanced-batches \
  --epochs 15 --lr 3e-4 --eval-every 5 --out-dir runs/color_mix_ft_balanced
python3 evaluate_color.py --ckpt runs/color_mix_ft_balanced/best.pt --split test \
  --out runs/color_mix_ft_balanced/eval_color_test.json
python3 evaluate_mv.py --ckpt runs/color_mix_ft_balanced/best.pt --split test \
  --topk 50 --out runs/color_mix_ft_balanced/eval_mono_test.json

# 压力测试（会重新生成 side_distractor_eval.json / background_eval.json）
python3 probe_side.py
python3 probe_background.py
```

产物：`runs/small_cnn/`（v0 基线）、`runs/global_aug/`（全局+干扰增广）、`runs/late_corr/`（晚交互主模型）、`runs/late_corr_broad/`（颜色增广晚交互）、`runs/global_aug_broad/`（颜色增广全局），各自包含 `best.pt`、`history.json`、`train.log`、`eval_test.json`。

临时文件统一放在 `tmp/`，数据与产物都在当前目录内。

### 截图区域提取 / MoE 复现

```bash
# 1. 生成合成截图训练数据并训练 saliency 网络（只用公开 train/val）
python3 screen_data.py --out data_screens_v2 --train-variants 3 --val-variants 2
python3 train_saliency.py --data data_screens_v2 --epochs 24 --batch 64 --eval-every 2 --out-dir runs/saliency_v2

# 2. 在用户自定义测试集上评估（只评估，不训练）
python3 evaluate_user.py --mode both --out runs/user_eval/results.json

# 3. MoE 样式专家微调
python3 train_color.py --init-ckpt runs/color_mix_ft_balanced/best.pt --balanced-batches \
  --epochs 20 --lr 2e-4 --eval-every 5 --moe-experts 2 --moe-rank 32 \
  --moe-lb-weight 0.02 --out-dir runs/moe_style
```

## 手工特征分支 + MLP 融合试验

验证“人工特征 → 小网络输出向量 → MLP 融合”的方向。三组手工特征在同一份 64×64 ROI crop / clean icon 上提取：

- HOG：576 维（梯度方向直方图）
- 颜色：134 维（前景颜色统计 + HSV 直方图；按 domain 门控）
- 轮廓几何：46 维（bbox、占空、径向环、投影）

每组特征接一个 1 隐层小 MLP 输出 128 维 L2 向量，再 concat 后经融合 MLP 输出 128 维检索向量。训练损失为 query→gallery / gallery→gallery InfoNCE，并为各分支加辅助 InfoNCE。只用 train 训练，按 val 选 checkpoint；test 与 15 张真实截图不参与训练，作为留出评估。

- `manual_features.py`：三组手工特征
- `manual_fusion.py`：分支网络与融合 MLP
- `precompute_manual_features.py`：缓存 train/val/test 特征
- `train_manual_fusion.py`：训练与 val 评估
- `eval_manual_fusion.py`：val/test 与 user15 最终评估

### 结果（单尺度 ROI，最终模型）

| 方法 | test global R@1/R@5 | test hybrid R@1/R@5 | user15 global | user15 hybrid |
|---|---:|---:|---:|---:|
| part-aware 基线 | 0.454 / 0.620 | 0.485 / 0.632 | 11/15 | 12/15 |
| 仅手工特征融合 | 0.550 / 0.697 | 0.611 / 0.734 | 7/15 | 12/15 |
| 手工特征 + part-aware 残差融合 | 0.597 / 0.723 | 0.608 / 0.734 | 10/15 | 12/15 |

- “仅手工特征融合”的 global 完全不用 part-aware 向量；hybrid 复用了冻结 part-aware 的局部 token 做重排。作为对照，它的 val global 为 0.580 / 0.766，val hybrid 为 0.638 / 0.804。
- “手工特征 + part-aware 残差融合”把冻结的 part-aware global 向量作为残差锚点；其 val global 为 0.633 / 0.795，val hybrid 为 0.646 / 0.800。
- 结论：在合成 val/test 上方向明显有效，单项/融合都超过了原 part-aware 基线的 global 与 hybrid 结果；但真实 15 张截图的 global 反而下降，hybrid top1 没有超过基线。说明手工特征对合成渲染分布很有效，对真实截图存在明显域偏移，暂不能替代真实场景下的学习式编码器。
- 复现：
  ```bash
  python3 precompute_manual_features.py
  python3 train_manual_fusion.py --out-dir runs/manual_fusion/manual_all --epochs 80
  python3 train_manual_fusion.py --use-base --rerank-mu 0.5 \
    --out-dir runs/manual_fusion/base_manual_rerank --epochs 60
  python3 eval_manual_fusion.py --ckpt runs/manual_fusion/manual_all/best.pt \
    --rerank-mu 1.0 --out runs/manual_fusion_eval/manual_rerank.json
  python3 eval_manual_fusion.py --ckpt runs/manual_fusion/base_manual_rerank/best.pt \
    --out runs/manual_fusion_eval/base_manual_rerank.json
  ```


## 主动裁剪的强化学习控制器试验

验证“冻结编码器 + RL 控制器决定看哪里/何时停”的方向。RL 不学习 embedding，只负责从当前视图中选择一个局部窗口继续放大，或选择 `stop`；检索本身由固定的图标编码器完成。

### 任务与数据

- 输入是 128×128 合成截图（图标 + 背景/卡片 + 标签文字），图标最长边约 22–51 px。
- 动作空间为 3×3 个半尺寸窗口（窗口中心在 1/4、1/2、3/4，连续两步相当于约 2× 放大）加 `stop`，最多 4 次决策（最后一步强制 `stop`）。
- 每一步状态包含当前 crop 的 embedding、当前 bbox、top-8 gallery 相似度、top1–top2 margin、历史最高 top1、剩余步数和上一步动作，用 GRU 聚合历史。
- 奖励：top1 正确 `+1.0`，top5 但不 top1 `+0.3`，错误 `-0.2`，每步 `-0.05`。
- 图标位置有两个版本：`data_rl`（图标大多在顶部居中，作为对照）和 `data_rl_pos`（图标位置随机，主实验）。
- 数据规模：train 8,944 / val 1,174 / test 1,612；gallery 4,472 / 587 / 806。均只来自公开 train/val/test 图标，不触碰用户的 15 张真实截图训练。

### 训练流程

1. `train_rl_encoder.py`：从 `runs/color_mix_ft_balanced/best.pt` 初始化，用截图中的随机 crop（带文字/背景、位置和缩放扰动）匹配 clean gallery icon，做 query→gallery 对称 InfoNCE。训练后冻结。
2. `train_rl_active.py`：先用真值 mask 构造 oracle 裁剪动作做行为克隆（BC），再用 PPO 优化策略。PPO 在合成环境中采样，不使用真实截图。
3. `eval_rl_user.py`：只做最终真实截图评估。

### 结果（主实验：`data_rl_pos`，随机图标位置）

先比较编码器本身（val，oracle GT crop）：

| 编码器 | full R@1/R@5 | oracle crop R@1/R@5 |
|---|---:|---:|
| 原 `color_mix_ft_balanced` | 0.016 / 0.039 | 0.413 / 0.560 |
| crop-to-icon 微调后 | 0.197 / 0.380 | 0.721 / 0.894 |

最终策略（test，1,612 查询）：

| 方法 | 平均裁剪数 | R@1 | R@5 | MRR |
|---|---:|---:|---:|---:|
| 整图直接检索 | 0 | 0.173 | 0.331 | 0.231 |
| 固定顶部单裁剪 | 1 | 0.134 | 0.225 | 0.169 |
| 固定 3×3 网格穷举（取最大相似度） | 9 | **0.601** | **0.781** | **0.671** |
| 真值框 oracle | 1 | 0.670 | 0.840 | 0.738 |
| BC 策略 | 2.44 | 0.483 | 0.669 | 0.556 |
| PPO 策略（best val） | 2.31 | 0.528 | 0.714 | 0.600 |

对应 val：BC `0.541 / 0.740`，PPO `0.582 / 0.778`，固定 9 宫格 `0.581 / 0.819`，oracle `0.721 / 0.894`。

图标固定在顶部的对照数据 `data_rl`（test）：整图 `0.312 / 0.538`，固定顶部单裁剪 `0.620 / 0.812`，固定 9 宫格 `0.661 / 0.842`，BC `0.585 / 0.749`，PPO `0.629 / 0.792`，oracle `0.673 / 0.833`。结论与主实验一致：PPO 能超过 BC 和单裁剪，但没有超过 9 宫格穷举。

### 真实 15 张截图留出评估

使用最终 PPO 策略（未用真实截图训练）：

| 方法 | top-1 | top-5 | MRR |
|---|---:|---:|---:|
| 整图 | 8/15 | 11/15 | 0.600 |
| 固定顶部单裁剪 | 8/15 | 13/15 | 0.672 |
| 固定 9 宫格 | **10/15** | **14/15** | **0.800** |
| RL 策略 | 7/15 | 11/15 | 0.572 |

RL 策略在真实截图上没有迁移优势，且比整图/固定网格更差。

### 结论

- 编码器预训练得到的收益最大：同一 val 上 oracle crop 从 `0.413` 提升到 `0.721`，说明“先让 crop 和 clean icon 对齐”比 RL 控制器本身更关键。
- RL 控制器确实学到了东西：PPO 相对 BC 在 test 上提升约 `+4.5` 个点，且优于固定单裁剪和整图。
- 但没有超过固定 9 宫格穷举：RL 用约 2.3 次裁剪达到 `0.528`，9 宫格用 9 次达到 `0.601`。如果 9 次裁剪的编码成本可以接受，简单穷举更稳、更强；RL 的收益主要体现为节省裁剪次数，而不是提高上限。
- 在真实截图上没有观察到收益，仍存在域偏移。当前证据不支持把 RL 作为主检索方案；若要继续，优先方向应是提高编码器的真实截图泛化，而不是把控制器做得更复杂。

### 复现

```bash
# 主实验数据（随机图标位置）；图标固定顶部版本去掉 --random-pos
python3 build_rl_data.py --out data_rl_pos --train-variants 2 --val-variants 2 \
  --test-variants 2 --icon-scale 0.55 --random-pos

# 阶段 1：crop-to-icon 编码器
python3 train_rl_encoder.py --init runs/color_mix_ft_balanced/best.pt \
  --out-dir runs/rl_active/encoder --epochs 6

# 阶段 2：BC + PPO
python3 train_rl_active.py --data-dir data_rl_pos \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --out-dir runs/rl_active/policy_pos2 \
  --bc-epochs 15 --ppo-iters 10 --ppo-queries 1024 --ppo-epochs 4

# 阶段 3：真实 15 张截图留出评估
python3 eval_rl_user.py --ckpt runs/rl_active/policy_pos2/best.pt \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --out runs/rl_active/user15_pos2.json
```

主要文件：`build_rl_data.py`、`rl_active.py`、`train_rl_encoder.py`、`train_rl_active.py`、`eval_rl_user.py`；结果在 `runs/rl_active/policy_pos2/eval.json`、`runs/rl_active/policy_pos2/best.pt`、`runs/rl_active/user15_pos2.json`。


## 全图空间注意力池化试验

验证“不裁剪图像，让模型自己学区域热力图并做全局加权”的方向。用一个冻结编码器读取整张 128px 截图，在 stage-3 的 16×16 特征图上学习 softmax 注意力，再按注意力权重池化得到 query embedding；clean icon 侧完全不动。

### 实现

- 输入：完整 128×128 合成截图，不裁剪、不重采样。
- 编码器：沿用 RL 试验中 crop-to-icon 微调后的编码器，冻结；`stem → stage1 → stage2 → stage3` 输出 16×16×128 特征图。
- 注意力头：`3×3 Conv(128→128) → SiLU → 1×1 Conv(128→1)`，对 256 个位置做 softmax，得到 16×16 热力图；加权求和后经 LayerNorm + MLP 投影到 128 维。
- 训练目标：query→gallery InfoNCE；mask 辅助组额外加 16×16 mask 分布的交叉熵，权重 0.1。推理不使用 mask。
- 对照：同样特征图、同样投影，只把注意力换成均匀均值池化（`mean`）。这样差异只来自池化方式。
- 只用 train 训练，按 val 选 checkpoint；test 与 15 张真实截图在最后才评估。

### 结果（主实验：`data_rl_pos`，图标随机位置，test 1,612 查询）

| 方法 | 平均裁剪数 | test R@1 | test R@5 | test MRR |
|---|---:|---:|---:|---:|
| 整图直接检索（原基线） | 0 | 0.173 | 0.331 | 0.231 |
| 固定 3×3 九宫格 | 9 | 0.601 | 0.781 | 0.671 |
| RL PPO 策略 | 2.31 | 0.528 | 0.714 | 0.600 |
| 全局均值池化头（同特征图、同投影） | 0 | 0.437 | 0.690 | 0.536 |
| 单头注意力，仅检索损失 | 0 | **0.705** | **0.894** | **0.782** |
| 单头注意力 + mask 辅助 | 0 | **0.713** | **0.901** | **0.789** |

对应 val：均值头 `0.538 / 0.817`，注意力纯检索 `0.802 / 0.938`，注意力 + mask `0.791 / 0.933`。加入 mask 辅助在 test top1 上只多约 0.8 个点，更多是让热力图更集中（见下）。均值对照另外延长训练到 150 epoch 检查过：val 最好只有 `0.491`，test `0.377`，没有缩小差距；表中采用按 val 选出的 60 epoch 版本。

注意力确实落在图标上：test 上图标区域只占约 `9.1%` 的 16×16 网格，但纯检索注意力的平均质量有 `83.9%` 落在图标区域（9.2× 提升），mask 辅助组为 `92.0%`（10.1×）。归一化熵从均匀分布的 `1.000` 降到 `0.584 / 0.554`。

![注意力热力图](runs/screen_attn_pos/heatmaps.png)

### 顶部居中对照（`data_rl`）

| 方法 | test R@1 | test R@5 | test MRR |
|---|---:|---:|---:|
| 固定九宫格 | 0.661 | 0.842 | — |
| RL PPO | 0.629 | 0.792 | — |
| 均值池化头 | 0.459 | 0.716 | 0.559 |
| 注意力纯检索 | **0.744** | **0.901** | **0.809** |
| 注意力 + mask 辅助 | 0.736 | 0.912 | 0.807 |

结论与随机位置主实验一致：注意力池化明显超过固定九宫格和 RL。

### 真实 15 张截图留出评估

使用在随机位置数据上训练的注意力头，不对真实截图训练：

| 方法 | top-1 | top-5 | MRR |
|---|---:|---:|---:|
| 整图 | 8/15 | 11/15 | 0.600 |
| 固定顶部单裁剪 | 8/15 | 13/15 | 0.672 |
| 固定九宫格 | **10/15** | **14/15** | **0.800** |
| RL 策略 | 7/15 | 11/15 | 0.572 |
| 注意力纯检索 | 9/15 | 13/15 | 0.702 |
| 注意力 + mask 辅助 | **10/15** | **14/15** | 0.789 |

真实截图只有 15 张，单张差异约 6.7 个点，不能据此判断显著优势；但至少没有出现 RL 那种明显退化，mask 辅助组在 top1/top5 上追平九宫格。用顶部居中数据训练的注意力头在真实截图上只有 `8/15` / `9/15`，说明在随机位置数据上训练更有利于真实迁移。

### 结论

- **这条路线有效，且比裁剪 RL 更适合当前任务**：不裁剪、不重采样、不跑 RL，单个 128px 前向加一个小头，test R@1 达到 `0.705`，比固定九宫格 `0.601` 高约 10.4 个点，比 RL `0.528` 高约 17.7 个点。
- 相比同特征图、同投影的均值池化头 `0.437`，注意力提升约 26.8 个点；热力图也确实集中在图标上，不只是全局特征的提升。
- mask 辅助主要让热力图更聚焦，检索 top1 提升有限（`0.705 → 0.713`）；如果真实数据没有 mask，纯检索损失已经足够启动。
- 仍需注意：合成数据上 test 与 val 的 gallery 大小不同（806 vs 587），所以 val `0.802` 到 test `0.705` 有下降；真实截图只有 15 张，结论要谨慎。后续优先做更高分辨率特征图、真实截图域适应和多峰注意力（图标可能不唯一），而不是回到复杂 RL。

### 复现

```bash
# 随机位置主实验
python3 train_screen_attn.py --data-dir data_rl_pos \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --out-dir runs/screen_attn_pos --epochs 60 --eval-every 5 \
  --configs attn:0.0,attn:0.1,mean:0.0

# 顶部居中对照
python3 train_screen_attn.py --data-dir data_rl \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --out-dir runs/screen_attn_center --epochs 60 --eval-every 5 \
  --configs attn:0.0,attn:0.1,mean:0.0

# 真实 15 张截图
python3 eval_screen_attn_user.py \
  --encoder-ckpt runs/rl_active/encoder/best.pt \
  --ckpts pure=runs/screen_attn_pos/attn_m0.0_best.pt,mask=runs/screen_attn_pos/attn_m0.1_best.pt,mean=runs/screen_attn_pos/mean_m0.0_best.pt \
  --out runs/screen_attn_pos/user15.json

# 热力图可视化
MPLCONFIGDIR=/tmp/mplconfig python3 visualize_screen_attn.py \
  --out runs/screen_attn_pos/heatmaps.png --indices 0,7,19,35
```

主要文件：`screen_attn.py`、`train_screen_attn.py`、`eval_screen_attn_user.py`、`visualize_screen_attn.py`；结果在 `runs/screen_attn_pos/eval.json`、`runs/screen_attn_center/eval.json`、`runs/screen_attn_pos/user15.json`、`runs/screen_attn_pos/heatmaps.png`。
