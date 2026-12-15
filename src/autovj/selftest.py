"""Headless pipeline+render verification (no window, no audio hardware).

Feeds the synthetic groove through the full feature/beat pipeline and
renders every scene with a standalone GL context, saving PPM frames.

    python -m autovj --demo --selftest 400 --out out/
"""

from __future__ import annotations

import os

import numpy as np

import moderngl as mgl

from .audio import AudioEngine, SynthSource, BeatInfo
from .scenes import SCENES, PALETTES


def _save_ppm(path: str, data: bytes, w: int, h: int) -> None:
    with open(path, "wb") as fh:
        fh.write(f"P6\n{w} {h}\n255\n".encode())
        fh.write(data)


def _sanity(name: str, data: bytes) -> bool:
    """Automatic breakage check: black frame, flat/blank, blown-out.

    Uses max-brightness so legitimately sparse looks (thin scope lines,
    point clouds) aren't mistaken for a black frame.
    """
    a = np.frombuffer(data, np.uint8)
    mean = float(a.mean())
    std = float(a.std())
    mx = float(a.max())
    if mx < 24.0:
        print(f"[sanity] ANOMALY {name}: black frame (max={mx:.0f})")
        return False
    if mean > 246.0:
        print(f"[sanity] ANOMALY {name}: blown-out (mean={mean:.1f})")
        return False
    if std < 4.0:
        print(f"[sanity] ANOMALY {name}: flat/blank (std={std:.1f})")
        return False
    return True


def run_selftest(blocks: int, out_dir: str, width: int = 640, height: int = 360,
                 style=None) -> int:  # noqa: C901
    os.makedirs(out_dir, exist_ok=True)
    sr, bs = 44100, 1024
    engine = AudioEngine(sr, bs)
    synth = SynthSource(sr, bs)

    ctx = mgl.create_standalone_context()
    color = ctx.texture((width, height), 4)
    fbo = ctx.framebuffer(color_attachments=[color])
    fbo.use()
    ctx.enable(mgl.BLEND)
    ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE)

    if style is not None:
        classes = style.scene_classes()
        print(f"[selftest] style: {style.summary()}")
    else:
        classes = SCENES
    scenes = [SC(ctx, width, height) for SC in classes]
    print(f"[selftest] context: {ctx.info['GL_RENDERER']} / GL {ctx.info['GL_VERSION'][:12]}")

    shot_blocks = [int(blocks * f) for f in (0.35, 0.55, 0.75, 0.97)]
    t = 0.0
    beat_count = 0
    sanity_ok = True
    for n in range(blocks):
        engine.push(synth.block())
        f, b = engine.snapshot()
        t += bs / sr
        scene = scenes[n % len(scenes)]
        ctx.viewport = (0, 0, width, height)
        ctx.clear(0.01, 0.01, 0.02, 1.0)
        scene.render(f, b, t, bs / sr, PALETTES[0])
        if b.beat:
            beat_count += 1
        if n in shot_blocks:
            # capture every scene at this moment so docs show all looks
            for i, sc in enumerate(scenes):
                ctx.clear(0.01, 0.01, 0.02, 1.0)
                sc.render(f, b, t, bs / sr, PALETTES[0])
                data = fbo.read(components=3, alignment=1)
                sanity_ok &= _sanity(sc.name, data)
                # GL origin is bottom-left; flip so saved images read upright
                arr = np.frombuffer(data, np.uint8).reshape(height, width, 3)[::-1]
                path = os.path.join(out_dir, f"frame_{i}_{sc.name}.ppm")
                _save_ppm(path, arr.tobytes(), width, height)
                print(f"[selftest] wrote {path}")

    print(f"[selftest] blocks={blocks} beats={beat_count} bpm_est={engine.detector.bpm:.1f} (synth={synth.bpm})")
    ok = beat_count >= blocks * (bs / sr) and sanity_ok  # >= ~1 beat/s + no broken frames
    print("[selftest]", "PASS" if ok else "FAIL")
    ctx.release()
    return 0 if ok else 1
