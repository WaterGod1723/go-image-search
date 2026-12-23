# Go-teacher → Python-student distillation

Goal: replace the Go `go-image-search` hand-crafted feature + MLP ranking engine
with a single compact Python neural encoder, using the Go engine as an offline
teacher and the large icon corpus in `/Users/pyj/code/py/icon-vec` as data.

## What is implemented

1. **Teacher data export** — `cmd/exportteacher/main.go`
   - Builds/loads a normal `nnengine` index on clean library icons.
   - Runs `Engine.Search` on generated screenshot queries and exports top-K
     `(candidate id, rankScore)` per query as JSONL.
2. **Screenshot query generation** — `distill/prepare_data.py`
   - Samples disjoint train/val/test icon sets from icon-vec's manifest
     (split by icon collection; 1200 / 300 / 500 icons).
   - Generates 3600 / 600 / 1200 Go-style screenshot queries (random flat
     background, rotation, scale, translation, H=320–560) with `cmd/gentest`.
3. **Canonicalization** — `distill/canon.py`
   - Python port of the teacher's preprocessing: flat-background estimation,
     foreground extraction (interior connected components), centroid +
     98th-percentile-radius normalization to a 64×64 premultiplied RGB+alpha
     sprite.
4. **Student network** — `distill/student_model.py`
   - Compact 5-conv CNN + MLP head, 128-d L2-normalized embedding.
   - 8-view rotation-group average pooling for rotation invariance.
5. **Distillation training** — `distill/train_student.py`
   - Listwise KL to the teacher's top-30 score distribution (temperature 0.12)
     + ground-truth cross-entropy (gt weight 0.25), with random small affine
     augmentation.
   - Checkpoint selected on the val split; test reported once at the end.
6. **Pure-Python inference** — `distill/query_student.py`
   - Indexes a directory of clean RGBA icons and answers top-K queries without
     Go at inference time.

## Reproduce

```bash
# 0) build Go tools
go build -o /tmp/gentest ./cmd/gentest
go build -o /tmp/exportteacher ./cmd/exportteacher

# 1) data + queries (uses icon-vec venv, hardlinks its sprites)
/Users/pyj/code/py/icon-vec/.venv/bin/python distill/prepare_data.py \
  --train-icons 1200 --val-icons 300 --test-icons 500 \
  --train-queries 3600 --val-queries 600 --test-queries 1200 --no-text

# 2) teacher rankings
for s in train val test; do
  /tmp/exportteacher -lib distill/work/$s/lib -index distill/work/$s/teacher.idx \
    -queries distill/work/$s/queries -manifest distill/work/$s/queries/manifest.json \
    -top 30 -weights weights.gob -out distill/work/$s/teacher.jsonl -workers 8
done

# 3) train student (MPS)
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 \
  /Users/pyj/code/py/icon-vec/.venv/bin/python distill/train_student.py \
  --steps 300 --batch 64 --width 32 --emb-dim 128 --rot-group 8 \
  --out distill/work/student_distill.pt

# 4) evaluate + query
PYTHONPATH=. /Users/pyj/code/py/icon-vec/.venv/bin/python distill/eval_student.py --split val
PYTHONPATH=. /Users/pyj/code/py/icon-vec/.venv/bin/python distill/eval_student.py --split test
PYTHONPATH=. /Users/pyj/code/py/icon-vec/.venv/bin/python distill/query_student.py \
  index -lib distill/work/test/lib -ckpt distill/work/student_distill.pt \
  -out distill/work/test/student.idx
PYTHONPATH=. /Users/pyj/code/py/icon-vec/.venv/bin/python distill/query_student.py \
  query -idx distill/work/test/student.idx -q input.png -top 5
```

## Results (validation-selected checkpoint, 300-step run)

| Split | Icons | Queries | Go teacher top-1 / top-5 | Student top-1 / top-5 | Student↔teacher top-1 agreement |
|---|---|---|---|---|---|
| val | 300 | 600 | 84.8% / 91.7% | 90.5% / 94.0% | 84.0% |
| test (held-out collections) | 500 | 1200 | 91.5% / 96.4% | **97.7% / 99.5%** | 90.2% |

The student exceeds teacher top-1 on both splits because the distillation
target mixes teacher soft labels with the true source-icon label (`gt_weight
0.25`), filtering part of the teacher's ranking errors while still learning its
relative similarity structure.

## Cross-domain sanity check (Go's original `test_pngs` dataset)

Using the same student without retraining: Go `test_set` (120 text/distractor
queries) top-1 = 93/120 (77.5%), Go real `test_pngs_target` (15 queries) top-1
= 6/15. This is expected: training queries here are clean-background,
no-interior-text, and use different icon collections. To fully replace the Go
engine, add text/distractor queries (ideally with teacher queries filtered for
consistency), enlarge the icon library, and retrain.

## Notes / next steps

- Distillation target uses teacher rankings on a fixed generated library
  (1200 icons). For production, scale train library/queries up (icon-vec has
  508k train icons) and optionally include teacher's sczl/canonical features
  as auxiliary targets.
- `distill/work/` is gitignored (regenerable, ~GBs).
- Current Python canonicalization is a close port of Go `extractQuery`;
  text-band subtraction / query normalization from `internal/imageproc/preprocess.go`
  is not yet ported, so text-heavy screenshots remain the main gap.

---

## Hard-query expansion experiment (`distill/work_hard`)

`distill/prepare_hard.py` extends the queries with four harder buckets:

| type | how generated |
|---|---|
| `text` | `cmd/gentest` default with edge text (some top/bottom/left/right) |
| `degraded` | downscale 0.22–0.55× + upscale, JPEG q35–85, blur σ0.4–1.8, noise σ2–10 |
| `distractor` | paste 1–3 other icons (0.12–0.28 canvas side, 35–80% opacity) outside target bbox |
| `crop` | crop 3–14% from a random canvas edge while keeping ≥70% of target bbox |

Counts: train 4100 (2000 clean + 600 each text/degraded/distractor + 300 crop),
val 950, test 1670.

Training command:

```bash
python distill/prepare_hard.py --force
for s in train val test; do
  /tmp/exportteacher -lib distill/work_hard/$s/lib -index distill/work/$s/teacher.idx \
    -queries distill/work_hard/$s/queries -manifest distill/work_hard/$s/queries/manifest.json \
    -top 30 -weights weights.gob -out distill/work_hard/$s/teacher.jsonl -workers 8
done
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 \
  /Users/pyj/code/py/icon-vec/.venv/bin/python distill/train_student.py \
  --work distill/work_hard --steps 300 --batch 64 --gt-weight 0.4 \
  --out distill/work_hard/student_hard.pt
```

Held-out hard test (1670 queries, 500 unseen icons):

| type | n | Go teacher top-1 / top-5 | student top-1 / top-5 |
|---|---|---|---|
| clean | 800 | 91.1% / 95.9% | 96.4% / 99.1% |
| text | 250 | 74.0% / 76.8% | **82.0% / 84.8%** |
| degraded | 250 | 86.8% / 93.2% | **93.6% / 98.8%** |
| distractor | 250 | 44.8% / 52.0% | **51.6% / 60.0%** |
| crop | 120 | 89.2% / 95.0% | 89.2% / 89.2% |
| **all** | 1670 | 80.8% / 86.0% | **86.6% / 90.4%** |

Clean-only test split retention: 97.7% -> 97.1% top-1 (top-5 99.5% -> 99.6%).

Cross-domain Go original data (no retraining on it): `test_set` 120 queries
top-1 92/120 (top-5 107/120); real `test_pngs_target` 15 queries top-1 5/15
(top-5 7/15). So text/distractor robustness improves on the synthetic hard
benchmark, but the tiny low-res real screenshots remain a domain gap
(query normalization/text-band removal and larger-scale training still needed).

---

## General-photo branch (hybrid retriever)

The icon student alone fails on natural photos (near random on real-photo crop
retrieval). Added a second Python branch using the frozen timm DINOv3-S/16
backbone already cached by icon-vec (224×224 generic resize + ImageNet
normalize, single forward, 384-d L2 embedding). `distill/hybrid_retriever.py`
builds a mixed index with `icon` and/or `photo` sub-indexes and routes each
image via `--domain auto` (transparent/flat-background heuristic) or explicit
`icon` / `photo`.

```bash
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
# real-photo index/query
python distill/hybrid_retriever.py index --lib distill/real_photos/gallery \
  --out distill/real_photos/hybrid.idx.pt --domain auto
python distill/hybrid_retriever.py query --idx distill/real_photos/hybrid.idx.pt \
  -q crop.png --top 5 --domain auto
# icon index/query (same API)
python distill/hybrid_retriever.py index --lib distill/work/test/lib \
  --out distill/work/test/hybrid.idx.pt --domain auto
```

Real-photo crop retrieval (96 Picsum photos, 288 crops; `distill/real_photo_eval.py`):

| crop frac | Go teacher top1/5 | icon student top1/5 | **DINOv3 photo branch top1/5** |
|---|---|---|---|
| 0.3 | 40.6% / 74.0% | 3.1% / 7.3% | **85.4% / 97.9%** |
| 0.5 | 64.6% / 92.7% | 0.0% / 6.2% | **89.6% / 100%** |
| 0.7 | 78.1% / 95.8% | 1.0% / 7.3% | **94.8% / 100%** |

Auto domain routing accuracy on local test sets: `photos` 100%, `photo crops`
99.0%, `go_icons` 100%, `go_real` 100%, `hard synthetic icon queries` 93.7%
(some degraded/non-flat-bg icons route to photo; use `--domain icon` for a
pure icon index/query when in doubt).

---

## Mixed-domain unified training (single embedding space)

Instead of routing between two independent encoders, we also trained a **single
shared head** on frozen DINOv3-S/16 global features from both domains:

- `distill/extract_mixed_features.py` caches 384-d DINOv3 features:
  - icons: canonical 224×224 RGB on white (1200 train gallery + 4100 hard train
    queries; 300/950 val; 500/1670 hard test; 500/1200 clean test);
  - real photos: 224×224 raw RGB (320 Picsum train photos + 960 crops;
    64/192 val; 96/288 test, seeds disjoint from training).
- `distill/train_mixed_head.py` jointly trains one MLP head `384→512→256`
  (L2-normalized 256-d shared space):
  - icon batch: listwise KD to Go teacher top-30 + ground-truth CE over full
    1200-icon gallery;
  - photo batch: crop → full-photo CE over full 320-photo gallery.
  - 600 steps takes ~2 s on MPS because only the small head is trained.
- Checkpoint: `distill/mixed_feats/mixed_head.pt`; metrics:
  `distill/mixed_feats/mixed_results.json`.

### Unified test results

| Benchmark | Metric | Result |
|---|---|---|
| icon hard test (1670 q, 500 unseen icons) | top1 / top5 | **89.6% / 98.0%** |
| icon clean test (1200 q) | top1 / top5 | **95.1% / 99.7%** |
| real-photo test (288 crops, 96 unseen photos) | top1 / top5 | **89.9% / 99.0%** |
| photo crops at 30% / 50% / 70% | top1 | 83.3% / 90.6% / 95.8% |
| mixed gallery (500 icons + 96 photos) icon queries | top1 / top5 | **89.6% / 98.0%** |
| mixed gallery photo queries | top1 / top5 | **87.5% / 97.9%** |
| mixed gallery domain purity of top-1 | icon / photo | 99.8% / 96.5% |

Usage (single-space mixed retriever):

```bash
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
python distill/mixed_retriever.py index --lib <dir> --out mixed.idx.pt --domain auto
python distill/mixed_retriever.py query --idx mixed.idx.pt -q query.png --top 5 --domain auto
```

`mixed_retriever.py` uses the same domain preprocessing as training: icon
branch canonicalizes to 224×224 on white; photo branch resizes raw RGB to
224×224; both then go through frozen DINOv3 + the shared mixed head.
