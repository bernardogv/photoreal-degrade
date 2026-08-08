#!/usr/bin/env python
"""Still-image degrade — phone-capture artifacts for a single frame.

Open question this exists to settle: realism-findings.md says film grain on STILLS reads vintage
and makes things worse. But phone-capture compression is a DIFFERENT signal from film grain —
JPEG macroblocking and sensor noise say "shot on a phone and uploaded", not "photograph as art
object". So this deliberately offers JPEG-only as its own tier, to separate the two effects.

Reuses sensor_noise / chromatic_aberration from degrade.py (same temporal-independence code,
trivially applied to a 1-frame stack).

Usage:
    python degrade_still.py in.png outdir/ [--seed 0]
  -> writes <stem>_a_jpeg.jpg, <stem>_b_light.jpg, <stem>_c_medium.jpg
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from degrade import chromatic_aberration, sensor_noise

# tier -> (noise_sigma, shadow_boost, ca_strength, jpeg_quality)
TIERS = {
    "a_jpeg":   (0.0, 0.0, 0.0000, 72),   # compression only — isolates the "upload" signal
    "b_light":  (2.0, 1.2, 0.0008, 80),   # faint sensor noise + CA, mild compression
    "c_medium": (4.0, 1.8, 0.0015, 68),   # the video "tiktok" preset's look, applied to a still
}


def degrade_still(img, sigma, boost, ca, seed=0):
    frames = np.asarray(img.convert("RGB"))[None, ...]
    if ca > 0:
        frames = chromatic_aberration(frames, strength=ca)
    if sigma > 0:
        frames = sensor_noise(frames, sigma=sigma, shadow_boost=boost, seed=seed)
    return Image.fromarray(frames[0])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    src = Path(args.input)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    img = Image.open(src)

    for tier, (sigma, boost, ca, q) in TIERS.items():
        res = degrade_still(img, sigma, boost, ca, seed=args.seed)
        dst = out / f"{src.stem}_{tier}.jpg"
        res.save(dst, "JPEG", quality=q, subsampling=2)  # 4:2:0, as a phone/upload would
        print(f"wrote {dst.name}  sigma={sigma} ca={ca} jpegq={q}  ({dst.stat().st_size//1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
