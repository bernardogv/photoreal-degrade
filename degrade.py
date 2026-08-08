#!/usr/bin/env python
"""Degrade pass — make generated video read as phone-captured footage.

Generated frames carry no evidence of capture: no sensor, no lens, no hand, no upload.
That absence is what reads as fake. This restores the fingerprints, in impact order:

  1. sensor noise      — fresh RNG every frame. Static noise reads as a dirty lens / filter.
  2. handheld shake    — jittery random walk. Smooth or sinusoidal motion reads as an effect.
  3. chromatic aberr.  — radial, grows toward the frame edges, which is how lenses actually fail.
  4. lossy re-encode   — macroblocking is evidence of an upload pipeline.

Deliberately NOT film grain / halation / vignette. Those signal "photograph as art object",
which implies intent, which implies staging — they read vintage and make things worse.
See notes: realism-findings.md, "film-emulation detour". The target is *forgettable*, not
damaged: overdo any knob here and a suspiciously clean video just becomes a suspiciously
broken one.

Usage:
    python degrade.py in.mp4 out.mp4 [--preset tiktok|light|heavy] [--fps 16] [--seed 0]
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# preset -> (shake_px, noise_sigma, shadow_boost, ca_strength, crf)
PRESETS = {
    "light": (1.2, 2.0, 1.2, 0.0008, 26),
    "tiktok": (2.5, 4.0, 1.8, 0.0015, 30),
    "heavy": (4.0, 7.0, 2.2, 0.0026, 34),
}


def ffmpeg_bin():
    """System ffmpeg if present, else the binary imageio-ffmpeg bundles."""
    from shutil import which

    found = which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def load_frames(path):
    """Return (N, H, W, 3) uint8. Animated webp/gif via PIL, everything else via ffmpeg."""
    path = Path(path)
    if path.suffix.lower() in (".webp", ".gif"):
        im = Image.open(path)
        out = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            out.append(np.asarray(im.convert("RGB")))
        return np.stack(out)

    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(path), f"{td}/f_%05d.png"],
            check=True,
        )
        files = sorted(Path(td).glob("f_*.png"))
        if not files:
            raise RuntimeError(f"no frames decoded from {path}")
        return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])


def _shift(img, dx, dy):
    """Integer shift with edge replication (np.roll would wrap content around the frame)."""
    h, w = img.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return img[ys][:, xs]


def handheld_shake(frames, amplitude=2.5, seed=0):
    """Jittery random walk with mean reversion. Returns (frames, positions).

    Velocity gets fresh noise each frame and position decays toward centre, so the path
    wanders without drifting off and never repeats — unlike a sine wobble, which the eye
    immediately reads as a video effect.
    """
    rng = np.random.default_rng(seed)
    n = len(frames)
    pos = np.zeros((n, 2))
    vel = np.zeros(2)
    cur = np.zeros(2)
    for i in range(n):
        vel = 0.55 * vel + rng.normal(0, amplitude * 0.55, 2)
        cur = np.clip(0.85 * cur + vel, -amplitude * 2, amplitude * 2)
        pos[i] = cur
    out = np.stack(
        [_shift(f, int(round(pos[i, 0])), int(round(pos[i, 1]))) for i, f in enumerate(frames)]
    )
    return out, pos


def _lerp_axis(img, coords, axis):
    """Linear resample of a float image along one axis at fractional `coords`.

    Bilinear (not nearest) is mandatory here: realistic chromatic aberration is a
    SUB-PIXEL displacement — ~0.5 px at the frame edge — and nearest-neighbour rounds
    that straight back to zero, silently turning the whole effect into a no-op.
    """
    n = img.shape[axis]
    lo = np.floor(coords).astype(int)
    frac = (coords - lo).astype(np.float32)
    hi = np.clip(lo + 1, 0, n - 1)
    lo = np.clip(lo, 0, n - 1)
    if axis == 0:
        a, b = img[lo], img[hi]
        w = frac.reshape(-1, 1, 1)
    else:
        a, b = img[:, lo], img[:, hi]
        w = frac.reshape(1, -1, 1)
    return a + (b - a) * w


def _radial_scale(img, scale):
    """Zoom about the centre by `scale` (>1 pushes outward), bilinear, returns float32."""
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    ys = cy + (np.arange(h) - cy) / scale
    xs = cx + (np.arange(w) - cx) / scale
    return _lerp_axis(_lerp_axis(f, ys, 0), xs, 1)


def chromatic_aberration(frames, strength=0.0015):
    """Push R outward and B inward — displacement grows with radius, as in a real lens."""
    if strength <= 0:
        return frames
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        g = f.astype(np.float32)
        g[..., 0] = _radial_scale(f, 1.0 + strength)[..., 0]
        g[..., 2] = _radial_scale(f, 1.0 - strength)[..., 2]
        out[i] = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return out


def sensor_noise(frames, sigma=4.0, shadow_boost=1.8, seed=0):
    """Gaussian noise, drawn fresh per frame, weighted toward shadows.

    The per-frame redraw is the whole point: temporally correlated noise reads as a filter
    overlay. The shadow weighting mirrors real sensors, where read noise dominates where
    there are fewest photons.
    """
    rng = np.random.default_rng(seed)
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        lum = f.mean(axis=2, keepdims=True) / 255.0
        gain = 1.0 + shadow_boost * (1.0 - lum)
        noisy = f.astype(np.float32) + rng.normal(0, sigma, f.shape) * gain
        out[i] = np.clip(noisy, 0, 255).astype(np.uint8)
    return out


def encode(frames, out_path, fps=16.0, crf=30):
    """Pipe raw frames to x264. A middling CRF is the point — blocking is upload evidence."""
    n, h, w = frames.shape[:3]
    cmd = [
        ffmpeg_bin(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    proc.stdin.write(frames.astype(np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")
    return out_path


def degrade(frames, preset="tiktok", seed=0, crop_pct=0.02):
    """Apply the full chain. Crops a little at the end to hide shake edge replication."""
    shake_px, sigma, boost, ca, crf = PRESETS[preset]
    frames, _pos = handheld_shake(frames, amplitude=shake_px, seed=seed)
    frames = chromatic_aberration(frames, strength=ca)
    frames = sensor_noise(frames, sigma=sigma, shadow_boost=boost, seed=seed + 1)
    if crop_pct > 0:
        h, w = frames.shape[1:3]
        dy, dx = int(h * crop_pct), int(w * crop_pct)
        frames = frames[:, dy : h - dy, dx : w - dx]
        frames = frames[:, : frames.shape[1] // 2 * 2, : frames.shape[2] // 2 * 2]
    return frames, crf


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--preset", default="tiktok", choices=sorted(PRESETS))
    ap.add_argument("--fps", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    frames = load_frames(args.input)
    print(f"loaded {len(frames)} frames {frames.shape[2]}x{frames.shape[1]}")
    frames, crf = degrade(frames, preset=args.preset, seed=args.seed)
    encode(frames, args.output, fps=args.fps, crf=crf)
    print(f"wrote {args.output}  preset={args.preset} crf={crf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
