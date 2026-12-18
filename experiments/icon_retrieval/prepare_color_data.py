"""Prepare the colored (Twemoji) icon dataset and per-icon splits.

Renders/crops raw RGBA PNGs into canonical 64x64 RGBA icons, dedupes by pixel
content, and splits by icon (never by view) to avoid leakage.
"""

import hashlib
import json
import random
from pathlib import Path

from PIL import Image

from icon_utils import image_to_foreground, normalize_icon, rgba_to_pil

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data_color" / "raw" / "twemoji" / "72x72"
ICON_DIR = ROOT / "data_color" / "icons"
SPLIT_FILE = ROOT / "data_color" / "splits.json"
ALIAS_FILE = ROOT / "data_color" / "aliases.json"
SEED = 42


def main():
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    for old in ICON_DIR.glob("*.png"):
        old.unlink()
    files = sorted(RAW.glob("*.png"))
    seen = {}
    aliases = {}
    skipped = []
    names = []
    for path in files:
        try:
            with Image.open(path) as im:
                rgb, alpha = image_to_foreground(im)
            rgb64, a64 = normalize_icon(rgb, alpha)
            out = rgba_to_pil(rgb64, a64)
        except Exception as e:
            skipped.append((path.stem, str(e)))
            continue
        digest = hashlib.md5(out.tobytes()).hexdigest()
        if digest in seen:
            aliases.setdefault(seen[digest], []).append(path.stem)
            continue
        seen[digest] = path.stem
        out.save(ICON_DIR / f"{path.stem}.png")
        names.append(path.stem)

    rng = random.Random(SEED)
    rng.shuffle(names)
    n = len(names)
    n_val = int(round(n * 0.10))
    n_test = int(round(n * 0.10))
    n_train = n - n_val - n_test
    splits = {
        "train": sorted(names[:n_train]),
        "val": sorted(names[n_train:n_train + n_val]),
        "test": sorted(names[n_train + n_val:]),
    }
    SPLIT_FILE.write_text(json.dumps(splits, indent=2))
    ALIAS_FILE.write_text(json.dumps(aliases, indent=2))
    print(f"rendered={len(files)} unique={n} aliases={sum(len(v) for v in aliases.values())} "
          f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    if skipped:
        print("skipped:", skipped[:10])


if __name__ == "__main__":
    main()
