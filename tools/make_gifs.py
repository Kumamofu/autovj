"""Render short animated GIFs of every scene for docs / chat preview.

    python tools/make_gifs.py [--seconds 2.5] [--size 480x270] [--out gifs]

Requires: imageio (+ optional imageio-ffmpeg). Uses the offline synth,
so it runs headless on CI without audio hardware.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import imageio.v2 as imageio
import moderngl as mgl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from autovj.audio import AudioEngine, SynthSource  # noqa: E402
from autovj.scenes import PALETTES, SCENES  # noqa: E402


def render_gif(scene_cls, palette_idx: int, seconds: float, w: int, h: int, fps: int, out_path: str) -> None:
    sr, bs = 44100, 1024
    block_dt = bs / sr
    step = max(1, round(block_dt * fps))  # render every `step`-th block
    frames = int(seconds * fps)

    ctx = mgl.create_standalone_context()
    color = ctx.texture((w, h), 4)
    fbo = ctx.framebuffer(color_attachments=[color])
    fbo.use()
    ctx.enable(mgl.BLEND)
    ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE)

    engine = AudioEngine(sr, bs)
    synth = SynthSource(sr, bs)
    scene = scene_cls(ctx, w, h)
    palette = PALETTES[palette_idx]

    writer = imageio.get_writer(out_path, mode="I", duration=1.0 / fps, loop=0)
    t = 0.0
    n = 0
    wrote = 0
    while wrote < frames:
        engine.push(synth.block())
        t += block_dt
        n += 1
        if n % step:
            continue
        f, b = engine.snapshot()
        ctx.viewport = (0, 0, w, h)
        ctx.clear(0.01, 0.01, 0.02, 1.0)
        scene.render(f, b, t, block_dt * step, palette)
        arr = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)
        writer.append_data(arr[::-1])  # GL origin is bottom-left
        wrote += 1
    writer.close()
    ctx.release()
    print(f"[gifs] {out_path} ({frames} frames @ {fps}fps, palette={palette[0]})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--size", default="480x270")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default="gifs")
    args = ap.parse_args()
    w, h = (int(v) for v in args.size.lower().split("x"))
    os.makedirs(args.out, exist_ok=True)

    jobs = [
        (SCENES[0], 0, "bars_neon"),
        (SCENES[1], 2, "scope_ice"),
        (SCENES[2], 1, "rings_fire"),
        (SCENES[3], 3, "kaleido_mono"),
    ]
    for scene_cls, pal, name in jobs:
        render_gif(scene_cls, pal, args.seconds, w, h, args.fps, os.path.join(args.out, f"{name}.gif"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
