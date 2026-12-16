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


def resolve_style(args) -> "StyleSpec | None":
    """--style-file > LLM (--llm ollama/openai/song) > mood engine > None(default)."""
    from .style import StyleSpec

    if args.style_file:
        import json

        with open(args.style_file, encoding="utf-8") as fh:
            spec = StyleSpec.from_json(json.load(fh), source="file")
        print(spec.summary())
        return spec

    prompt = args.prompt or (f"song: {args.song}" if args.song else None)
    if not prompt:
        return None

    if args.llm != "off":
        from .llm import compose

        provider = "song" if (args.llm == "ollama" and args.song) else args.llm
        spec = compose(prompt if not args.song else args.song, provider=provider, model=args.llm_model)
        if spec:
            print(spec.summary())
            return spec

    from .moods import style_from_moods

    spec = style_from_moods(prompt)
    if spec:
        print(spec.summary())
        return spec
    print(f"[style] no mood matched {prompt!r}; using default")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autovj", description=__doc__)
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    ap.add_argument("--device", type=int, default=None, help="input device index")
    ap.add_argument("--blocksize", type=int, default=1024)
    ap.add_argument("--demo", action="store_true", help="use built-in synth instead of a device")
    ap.add_argument("--file", metavar="PATH", help="analyze an audio file (wav/flac/ogg/mp3), looping")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--scene-cadence", type=int, default=8, help="auto scene switch every N beats (0=off)")
    ap.add_argument("--fade", type=float, default=0.6, metavar="SEC",
                    help="crossfade duration between scene switches (0 = hard cut)")
    ap.add_argument("--ndi", metavar="NAME", nargs="?", const="autovj", default=None,
                    help="broadcast frames over NDI (default name: autovj); needs autovj[ndi]")
    ap.add_argument("--ndi-fps", type=int, default=60, help="NDI send rate (default 60)")
    ap.add_argument("--ndi-probe", action="store_true", help="send a 2s test pattern and verify NDI loopback")
    ap.add_argument("--selftest", type=int, default=0, metavar="BLOCKS", help="offline render N blocks and exit")
    ap.add_argument("--out", default="out", help="directory for selftest frames")
    ap.add_argument("--prompt", help='mood keywords, e.g. --prompt "深夜ネオン街 雨"')
    ap.add_argument("--song", help='song title/artist; LLM infers the world, mood engine falls back')
    ap.add_argument("--style-file", help="load a StyleSpec JSON instead of generating one")
    ap.add_argument("--show-style", action="store_true", help="print the resolved style and exit")
    ap.add_argument("--llm", choices=["ollama", "openai", "off"], default="ollama",
                    help="style composer backend (default ollama; falls back to mood engine)")
    ap.add_argument("--llm-model", default=None, help="override LLM model name")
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

    if args.ndi_probe:
        from .ndiout import probe

        return 0 if probe() else 1

    style = resolve_style(args)
    if args.show_style:
        return 0

    if args.selftest > 0:
        from .selftest import run_selftest

        return run_selftest(args.selftest, args.out, args.width, args.height, style)

    from .app import VJApp
    from .audio import FileSource, MicSource, make_demo_engine

    if args.demo:
        engine, _ = make_demo_engine(blocksize=args.blocksize)
    elif args.file:
        try:
            engine = FileSource(args.file, args.blocksize)
        except Exception as exc:
            print(f"[autovj] could not decode {args.file!r}: {exc}")
            return 2
        print(f"[autovj] playing {args.file} (looping)")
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
        style=style,
        ndi_name=args.ndi,
        ndi_fps=args.ndi_fps,
        fade=args.fade,
    )
    print("[autovj] space=next scene  tab=next style  1-9=scene  "
          "c=palette  f=fullscreen  q/esc=quit")
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
