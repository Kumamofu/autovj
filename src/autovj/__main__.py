"""autovj entry point.

Usage:
    autovj --list                     list input devices
    autovj                            use the default input device
    autovj --device 3                 capture from device index 3
    autovj --demo                     synthetic groove, no hardware needed
    autovj --fullscreen               start full screen
    autovj --demo --selftest 400 --out out/   headless render check
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autovj", description=__doc__)
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    ap.add_argument("--device", type=int, default=None, help="input device index")
    ap.add_argument("--blocksize", type=int, default=1024)
    ap.add_argument("--demo", action="store_true", help="use built-in synth instead of a device")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--scene-cadence", type=int, default=8, help="auto scene switch every N beats (0=off)")
    ap.add_argument("--selftest", type=int, default=0, metavar="BLOCKS", help="offline render N blocks and exit")
    ap.add_argument("--out", default="out", help="directory for selftest frames")
    args = ap.parse_args(argv)

    if args.list:
        from .audio import list_input_devices

        devs = list_input_devices()
        if not devs:
            print("no input devices found")
            return 1
        for d in devs:
            star = "*" if d["is_default"] else " "
            print(f"{star} [{d['index']:2d}] {d['name']}  ({d['rate']:.0f} Hz, {d['hostapi']})")
        return 0

    if args.selftest > 0:
        from .selftest import run_selftest

        return run_selftest(args.selftest, args.out, args.width, args.height)

    from .app import VJApp
    from .audio import MicSource, make_demo_engine

    if args.demo:
        engine, _ = make_demo_engine(blocksize=args.blocksize)
    else:
        try:
            engine = MicSource(args.device, args.blocksize)
        except Exception as exc:
            print(f"[autovj] could not open input device: {exc}")
            print("hint: run `autovj --list`, or try `autovj --demo`")
            return 2

    app = VJApp(
        engine,
        width=args.width,
        height=args.height,
        fullscreen=args.fullscreen,
        auto_scene_beats=args.scene_cadence,
    )
    print("[autovj] space=next scene  c=palette  f=fullscreen  q/esc=quit")
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
