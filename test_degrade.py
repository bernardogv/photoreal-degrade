#!/usr/bin/env python
"""Runnable checks for the degrade pass.  Run:  python test_degrade.py

These guard the properties that make the effect work but are invisible if broken —
a static-noise, sine-shake, or rounded-away-CA regression still produces a plausible
looking video, it just stops fooling anyone.
"""
import sys

import numpy as np

from degrade import (
    PRESETS,
    _shift,
    chromatic_aberration,
    degrade,
    handheld_shake,
    sensor_noise,
)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


def flat(n=6, h=48, w=48, val=128):
    return np.full((n, h, w, 3), val, dtype=np.uint8)


print("sensor_noise")
frames = flat()
out = sensor_noise(frames, sigma=6.0, shadow_boost=0.0, seed=0)

# THE critical property: identical input frames must produce DIFFERENT output frames.
# If noise is drawn once and reused, this is the check that catches it.
check(
    "consecutive frames differ (noise redrawn per frame)",
    not np.array_equal(out[0], out[1]),
    "frame 0 == frame 1, noise is not temporally independent",
)

resid = out.astype(np.float32) - 128.0
r = np.corrcoef(resid[0].ravel(), resid[1].ravel())[0, 1]
check(
    "consecutive-frame noise is uncorrelated",
    abs(r) < 0.15,
    f"corr={r:.3f} (want ~0; high value means static/filter-like noise)",
)

check("noise actually applied", resid.std() > 1.0, f"std={resid.std():.2f}")

# Shadow weighting: darker regions must carry more noise than bright ones.
grad = np.zeros((4, 32, 32, 3), dtype=np.uint8)
grad[:, :, :16] = 10     # dark half
grad[:, :, 16:] = 245    # bright half
nz = sensor_noise(grad, sigma=5.0, shadow_boost=2.0, seed=1).astype(np.float32)
dark_std = (nz[:, :, :16] - 10).std()
bright_std = (nz[:, :, 16:] - 245).std()
check(
    "noise is stronger in shadows",
    dark_std > bright_std,
    f"dark={dark_std:.2f} bright={bright_std:.2f}",
)

print("handheld_shake")
_, pos = handheld_shake(flat(n=120), amplitude=2.5, seed=0)
check("shake is non-zero", np.abs(pos).max() > 0.5, f"max={np.abs(pos).max():.2f}")
check("shake stays bounded", np.abs(pos).max() <= 2.5 * 2 + 1e-6, f"max={np.abs(pos).max():.2f}")

# Jitter, not a smooth wobble: a random walk reverses direction often, a sine almost never.
d = np.diff(pos[:, 0])
sign_changes = int((np.sign(d[1:]) != np.sign(d[:-1])).sum())
check(
    "shake path is jittery, not sinusoidal",
    sign_changes > len(d) * 0.2,
    f"{sign_changes} reversals in {len(d)} steps (a sine gives ~2)",
)

# Different seeds must give different paths, or every clip shakes identically.
_, pos_b = handheld_shake(flat(n=120), amplitude=2.5, seed=99)
check("shake varies with seed", not np.allclose(pos, pos_b))

print("_shift")
img = np.zeros((16, 16, 3), dtype=np.uint8)
img[0, :] = 255
shifted = _shift(img, 0, 5)
check("shift replicates edges", (shifted[:6] == 255).all(), "top rows not replicated")
check(
    "shift does NOT wrap content",
    (shifted[-1] == 0).all(),
    "bright top row wrapped to the bottom — np.roll regression",
)

print("chromatic_aberration")
noise_img = (np.random.default_rng(3).random((2, 40, 40, 3)) * 255).astype(np.uint8)
ca = chromatic_aberration(noise_img, strength=0.02)
check("CA changes the image", not np.array_equal(ca, noise_img))
check("CA leaves green untouched", np.array_equal(ca[..., 1], noise_img[..., 1]))
check("CA is a no-op at strength 0", np.array_equal(chromatic_aberration(noise_img, 0.0), noise_img))

# REGRESSION: at the strength we actually ship, on the frame size we actually use, the
# displacement is ~0.5 px. Nearest-neighbour resampling rounds that to zero and the whole
# effect silently vanishes while every other check still passes. This is that guard.
big = (np.random.default_rng(11).random((2, 704, 480, 3)) * 255).astype(np.uint8)
ca_big = chromatic_aberration(big, strength=PRESETS["tiktok"][3])
changed = (ca_big != big).mean()
check(
    "CA is active at the shipped tiktok preset strength",
    not np.array_equal(ca_big, big),
    "sub-pixel displacement rounded away — nearest-neighbour regression",
)
check(
    "CA at preset strength touches a meaningful share of pixels",
    changed > 0.05,
    f"only {changed:.1%} of pixels changed",
)

print("degrade (full chain)")
src = (np.random.default_rng(7).random((8, 64, 48, 3)) * 255).astype(np.uint8)
out_frames, crf = degrade(src, preset="tiktok", seed=0)
check("frame count preserved", len(out_frames) == len(src), f"{len(out_frames)} vs {len(src)}")
check("output is uint8", out_frames.dtype == np.uint8, str(out_frames.dtype))
check(
    "dimensions are even (yuv420p needs it)",
    out_frames.shape[1] % 2 == 0 and out_frames.shape[2] % 2 == 0,
)
check("crf comes from the preset", crf == PRESETS["tiktok"][4])
check("all presets run", all(degrade(src, preset=p)[0].shape[0] == 8 for p in PRESETS))

print()
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
    sys.exit(1)
print("all checks passed")
