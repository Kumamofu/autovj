# autovj

Audio-reactive auto-VJ prototype. Pick an audio input device, and shapes,
colors and scenes react to the music in real time — no manual scene
programming, no presets to memorize. Point it at a microphone, a line-in,
or a system-audio loopback and it just VJs.

![screenshot](docs/screenshot.png)

## What it does

- **Device selection** — enumerate and capture from any input device
  (mic / line-in / virtual loopback), mono or stereo-downmixed.
- **Feature pipeline** — per-block FFT: log-spaced spectrum, low/mid/high
  band energies, RMS with auto gain, spectral centroid, spectral flux.
- **Beat detection** — adaptive median threshold on spectral flux with a
  refractory gate, plus a running BPM estimate (median inter-onset).
- **23 scenes** — mirrored spectrum bars, a circular oscilloscope, pulsing
  rings, an orbiting kaleidoscope, aurora/caustics/cloudscape/lava,
  sakura drift, soap bubbles, gearworks, a synthwave sunset, a kawaii
  set: **neko** (reactive cute-cat — blinks on a timer, pupils dilate on the
  beat, ears twitch with treble), **hearts** (drifting candy-heart field),
  **rainbow** (pastel arc with puffy clouds), **boba** (smiling bubble-tea
  cup with pearls that bounce on the beat); and an underground set:
  **lasers** (RGB laser fan over a neon grid floor), **glyph** (rotating
  chuuni magic circle with beat shockwave), **vhs** (cursed CRT smiley with
  chromatic split, tearing and a blinking REC dot), **danmaku** (niconico
  comment barrage with procedurally-drawn pseudo-kanji + 888888 bursts),
  **spellcard** (Touhou-style 《spell card name》 nameplate), **penlight**
  (wotagei penlight sea over a crowd silhouette), **mixcd** (handmade
  mixtape sleeve with tracklist that highlights on the beat).
  Scenes auto-switch every N beats (or on `Space`), colors ride the
  spectral centroid through selectable palettes, and every onset fires a
  global pulse that pumps size/brightness everywhere.
- **4K-ready** — renders at native framebuffer resolution (Retina/4K/6K), no
  internal downscaling; feed OBS or a projector directly and let the encoder
  decide quality.
- **Headless self-test with automatic breakage checks** — runs the whole
  pipeline offline against a built-in synthetic 128 BPM groove, captures every
  scene, and fails on black/flat/blown-out frames — no eyeballing required.
- **Desktop GUI (v1.3)** — double-click `autovj.app`, pick source/prompt/NDI,
  press 再生. No commands required; the exact CLI command is always shown and
  copyable, so the GUI doubles as a manual. Build it with `pyinstaller
  --windowed --name autovj --collect-all sounddevice --collect-all moderngl
  --collect-all glfw --collect-all NDIlib gui_entry.py` (or just run
  `autovj-gui` from the venv). Note: the freshly bundled app may ask the
  macOS firewall once before NDI discovery works — click 許可.

## Requirements

- Python ≥ 3.10
- OpenGL 3.3 core (any Mac since 2010, any Windows GPU driver)
- `numpy`, `sounddevice` (PortAudio), `moderngl`, `glfw` — all pulled in by pip

## Install

```bash
uv venv --python 3.12 && . .venv/bin/activate
uv pip install -e .
# or: python -m venv .venv && . .venv/bin/activate && pip install -e .
```

## Usage

```bash
autovj --list                    # list input devices
autovj                           # capture from the default input device
autovj --device 3                # capture from device index 3
autovj --demo                    # built-in synth groove, no hardware needed
autovj --file song.mp3           # react to an audio file (loops seamlessly)
autovj --fullscreen --scene-cadence 4
autovj --ndi                     # also broadcast frames over NDI (see below)
autovj --demo --selftest 400 --out out/   # headless render + beat-detection check
```

Hotkeys: `Space` crossfade to next scene · `1`–`9` jump straight to scene N ·
`Tab` hot-swap to a completely different mood preset (scenes, palette, speed,
cadence and strobe all change at once, crossfaded) · `C` next palette ·
`F` fullscreen · `Q`/`Esc` quit.
Scene switches (manual or beat-driven) crossfade over `--fade` seconds (default 0.6;
`--fade 0` restores hard cuts).

### NDI output — the clean OBS integration (v1.1)

```bash
uv pip install -e ".[ndi]"     # ndi-python ships arm64 mac wheels
autovj --demo --ndi             # broadcasts as "autovj"
autovj --ndi "club visuals"     # custom source name
autovj --ndi-probe              # 2 s test pattern + self-check of discovery/transport
```

In OBS (with the free [NDI plugin](https://obsproject.com/obs-ndi)) add an
**NDI Screen Capture Source** and pick `AUTOVJ (YOUR-HOST)`. Frames go out as
raw RGBA at native resolution — no window capture, no BlackHole, no
colorspace round-trip. Tune the send rate with `--ndi-fps` (default 60).

### Feeding it system audio (so it reacts to your playback)

- **macOS**: install [BlackHole](https://existential.audio/blackhole/) (2ch),
  set it as your playback output (or a Multi-Output Device), then
  `autovj --device <BlackHole index>`.
- **Windows**: enable "Listen to this device" on your output, or use a
  WASAPI loopback such as VB-Cable. Native loopback capture is on the
  roadmap (see below).
- **Linux**: PulseAudio/PipeWire `pavucontrol` monitor source.

## Prompt VJ (v1.0) — describe it or name the song, the show designs itself

Instead of hand-picking scenes, feed the system a **mood prompt** or a **song
title** and it composes a `StyleSpec` (scene order, palette, motion speed,
switch cadence, strobe intensity):

```bash
autovj --prompt "深夜ネオン街 雨" --demo          # offline bilingual mood engine
autovj --song "BUMP OF CHICKEN Heroine" --demo   # local LLM infers the song's world
autovj --show-style --llm ollama --prompt "雨上がり 朝 リセット"   # preview only
autovj --style-file my-show.json --demo          # hand-tuned / versioned styles
```

Two-layer composer, always degrades gracefully:
1. **LLM** (`--llm ollama|openai`) — asks for structured JSON: e.g. `Heroine`
   → *aurora, clouds, kaleido, rings · "dreamy hopeful ballad"*.
   - Ollama: `AUTOVJ_OLLAMA_URL` (default localhost:11434), `AUTOVJ_OLLAMA_MODEL` (default `gpt-oss:20b`)
   - Any OpenAI-compatible endpoint: `AUTOVJ_LLM_BASE_URL/_API_KEY/_MODEL`
2. **Mood engine** (`moods.py`) — offline JP/EN keyword scoring, used whenever
   the LLM is off/unreachable or returns junk. No network required for a full show.

Generated styles are plain JSON (`--style-file`), so a night's look is
diffable, reproducible and git-versionable.

## Architecture

```
input device / synth ──▶ AudioEngine.push(block)
                          ├─ FeatureExtractor  (FFT bands, flux, waveform)
                          └─ BeatDetector      (adaptive onset, BPM)
                                    │ snapshot (thread-safe)
renderer loop (glfw + moderngl, additive blend)
  ├─ SpectrumBars   ├─ Oscilloscope   ├─ PulseRings   └─ Kaleido
  beat pulse + auto scene cadence + centroid-driven hue
```

Adding a look = one `Scene` subclass in `src/autovj/scenes.py` added to
`SCENES`. Everything else (audio, beats, windows, palettes) is shared.

## Roadmap

- [x] Audio file input (`--file song.mp3`) — looping, realtime-paced
- [x] NDI output for LED walls and OBS (`--ndi`, `--ndi-probe`)
- [ ] Native loopback input (WASAPI loopback / ScreenCaptureKit / Pulse monitor)
- [ ] MIDI clock / Ableton Link sync out (drive lights and other VJs)
- [ ] Scene parameter mapping editor (drag a feature → a uniform)
- [ ] Spout / SyNDi output for LED walls
- [ ] Per-scene motion presets + palette automation curves
- [ ] Web remote (phone as a scene/palette controller over websocket)

## Development

```bash
python -m autovj --demo --selftest 400 --out out/   # exits non-zero on failure
```

The self-test drives 400 synth blocks through the real pipeline and
renders every scene into offscreen FBOs; it writes PPM frames you can
convert with `sips`/ImageMagick and eyeball.

## License

MIT — see [LICENSE](LICENSE).
