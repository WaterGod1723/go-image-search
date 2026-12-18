"""Render Lucide icon-font glyphs into 64x64 grayscale masks and make data splits.

Lucide ships many alias names that render to identical glyphs; we dedupe by
pixel content before splitting so no icon appears in more than one split.
"""

import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "lucide"
ICON_DIR = ROOT / "data" / "icons"
SPLIT_FILE = ROOT / "data" / "splits.json"

CANVAS = 64
FONT_SIZE = 44  # leaves room for rotation without clipping
SEED = 42


def render_icons():
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    for old in ICON_DIR.glob("*.png"):
        old.unlink()
    codepoints = json.loads((RAW / "codepoints.json").read_text())
    font = ImageFont.truetype(str(RAW / "lucide.ttf"), FONT_SIZE)

    rendered = []
    aliases = {}
    skipped = []
    seen = {}
    for name, code in codepoints.items():
        canvas = Image.new("L", (CANVAS, CANVAS), 0)
        draw = ImageDraw.Draw(canvas)
        ch = chr(code)
        bbox = draw.textbbox((0, 0), ch, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w <= 0 or h <= 0:
            skipped.append(name)
            continue
        x = (CANVAS - w) / 2 - bbox[0]
        y = (CANVAS - h) / 2 - bbox[1]
        draw.text((x, y), ch, font=font, fill=255)
        if canvas.getbbox() is None:
            skipped.append(name)
            continue
        digest = hashlib.md5(canvas.tobytes()).hexdigest()
        if digest in seen:
            aliases.setdefault(seen[digest], []).append(name)
            continue
        seen[digest] = name
        canvas.save(ICON_DIR / f"{name}.png")
        rendered.append(name)

    rendered.sort()
    rng = random.Random(SEED)
    rng.shuffle(rendered)
    n = len(rendered)
    n_val = int(round(n * 0.10))
    n_test = int(round(n * 0.20))
    n_train = n - n_val - n_test
    splits = {
        "train": sorted(rendered[:n_train]),
        "val": sorted(rendered[n_train:n_train + n_val]),
        "test": sorted(rendered[n_train + n_val:]),
    }
    SPLIT_FILE.write_text(json.dumps(splits, indent=2))
    (ROOT / "data" / "aliases.json").write_text(json.dumps(aliases, indent=2))
    print(f"rendered={len(codepoints) - len(skipped)} unique={n} aliases={sum(len(v) for v in aliases.values())} "
          f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    if skipped:
        print("skipped:", skipped[:10])


if __name__ == "__main__":
    render_icons()
