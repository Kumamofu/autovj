# autovj

Audio-reactive auto-VJ prototype. Pick an audio input device, and shapes,
colors and scenes react to the music in real time — no manual scene
programming, no presets to memorize. Point it at a microphone, a line-in,
or a system-audio loopback and it just VJs.

![screenshot](docs/screenshot.png)

Animated previews (offline-rendered from the built-in synth):

![bars](docs/gifs/bars_neon.gif) ![scope](docs/gifs/scope_ice.gif)
![rings](docs/gifs/rings_fire.gif) ![kaleido](docs/gifs/kaleido_mono.gif)

## What it does

- **Device selection** — enumerate and capture from any input device
  (mic / line-in / virtual loopback), mono or stereo-downmixed.
- **Feature pipeline** — per-block FFT: log-spaced spectrum, low/mid/high
  band energies, RMS with auto gain, spectral centroid, spectral flux.
- **Beat detection** — adaptive median threshold on spectral flux with a
  refractory gate, plus a running BPM estimate (median inter-onset).
- **4 scenes** — mirrored spectrum bars, a circular oscilloscope,
  pulsing concentric rings, and an orbiting kaleidoscope point cloud.
  Scenes auto-switch every N beats (or on `Space`), colors ride the
  spectral centroid through selectable palettes, and every onset fires a
  global pulse that pumps size/brightness everywhere.
- **Headless self-test** — the whole pipeline runs offline against a
  built-in synthetic 128 BPM groove, so CI (and your laptop) can verify
  it without any audio hardware.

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
autovj --fullscreen --scene-cadence 4
autovj --demo --selftest 400 --out out/   # headless render + beat-detection check
```

Hotkeys: `Space` next scene · `C` next palette · `F` fullscreen · `Q`/`Esc` quit.

### Feeding it system audio (so it reacts to your playback)

- **macOS**: install [BlackHole](https://existential.audio/blackhole/) (2ch),
  set it as your playback output (or a Multi-Output Device), then
  `autovj --device <BlackHole index>`.
- **Windows**: enable "Listen to this device" on your output, or use a
  WASAPI loopback such as VB-Cable. Native loopback capture is on the
  roadmap (see below).
- **Linux**: PulseAudio/PipeWire `pavucontrol` monitor source.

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

- [ ] Native loopback input (WASAPI loopback / ScreenCaptureKit / Pulse monitor)
- [ ] MIDI clock / Ableton Link sync out (drive lights and other VJs)
- [ ] Scene parameter mapping editor (drag a feature → a uniform)
- [ ] Spout / SyNDi / NDI output for LED walls and OBS
- [ ] Audio file / stream input (`--file song.mp3`)
- [ ] Per-scene motion presets + palette automation curves
- [ ] Web remote (phone as a scene/palette controller over websocket)

## Development

```bash
python -m autovj --demo --selftest 400 --out out/   # exits non-zero on failure
python tools/make_gifs.py                           # animated GIF previews (needs imageio)
```

The self-test drives 400 synth blocks through the real pipeline and
renders every scene into offscreen FBOs; it writes PPM frames you can
convert with `sips`/ImageMagick and eyeball.

## License

MIT — see [LICENSE](LICENSE).
