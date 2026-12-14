"""glfw window + render loop."""

from __future__ import annotations

import time
from typing import Optional

import glfw
import moderngl as mgl

from .audio import AudioEngine
from .scenes import PALETTES, SCENES, Scene


class VJApp:
    def __init__(
        self,
        engine: AudioEngine,
        width: int = 1280,
        height: int = 720,
        fullscreen: bool = False,
        auto_scene_beats: int = 8,
        no_blank: bool = True,
    ):
        self.engine = engine
        self.width, self.height = width, height
        self.fullscreen = fullscreen
        self.auto_scene_beats = auto_scene_beats
        self.no_blank = no_blank
        self.running = True
        self._scene_idx = 0
        self._palette_idx = 0
        self._scenes: list[Scene] = []
        self._last_switch = 0
        self._fps = 0.0
        self._ctx: Optional[mgl.Context] = None

    # ---- setup --------------------------------------------------------
    def _init_window(self) -> None:
        if not glfw.init():
            raise RuntimeError("glfw.init failed")
        if self.no_blank:
            try:
                glfw.swap_control(0)  # disable vsync wait; we pace ourselves
            except Exception:
                pass
        mode = glfw.get_video_mode(glfw.get_primary_monitor()) if self.fullscreen else None
        if mode:
            w, h = mode.resolution
            self.width, self.height = int(w), int(h)
        self.window = self._create(mode)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not create GLFW window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_framebuffer_size_callback(self.window, self._on_resize)
        glfw.set_key_callback(self.window, self._on_key)
        self._ctx = mgl.create_context()
        self._ctx.info  # force context check
        self._scenes = [SC(  # noqa: N806
            self._ctx, *self._framebuffer_size()
        ) for SC in SCENES]

    def _create(self, mode):  # noqa: ANN001, ANN202
        hints = [
            glfw.CONTEXT_RELEASE_BEHAVIOR, glfw.NORELEASE,
        ]
        glfw.window_hints(hints)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        glfw.window_hint(glfw.context_version_major, 3)
        glfw.window_hint(glfw.context_version_minor, 3)
        try:
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        except AttributeError:  # older glfw bindings
            pass
        monitor = mode.monitor if mode else None
        w, h = (self.width, self.height)
        return glfw.create_window(w, h, "autovj", monitor, None)

    def _framebuffer_size(self) -> tuple[int, int]:
        w, h = glfw.get_framebuffer_size(self.window)
        return max(w, 2), max(h, 2)

    def _on_resize(self, _win, w: int, h: int) -> None:  # noqa: ANN001
        self.width, self.height = max(w, 2), max(h, 2)
        for s in self._scenes:
            s.resize(self.width, self.height)

    def _on_key(self, _win, key, _sc, action, _mod) -> None:  # noqa: ANN001
        if action != glfw.PRESS and action != glfw.REPEAT:
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            self.running = False
        elif key == glfw.KEY_SPACE:
            self._scene_idx = (self._scene_idx + 1) % len(SCENES)
            self._last_switch = self.engine.beat_count
        elif key == glfw.KEY_C:
            self._palette_idx = (self._palette_idx + 1) % len(PALETTES)
        elif key == glfw.KEY_F:
            self._toggle_fullscreen()

    def _toggle_fullscreen(self) -> None:
        if glfw.get_window_monitor(self.window):
            glfw.set_window_monitor(self.window, None, 60, 60, self.width, self.height, 60)
            glfw.show_window(self.window)
        else:
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            w, h = mode.resolution
            glfw.set_window_monitor(self.window, monitor, 0, 0, int(w), int(h), mode.refresh_rate)

    # ---- main loop ----------------------------------------------------
    def run(self) -> None:
        self._init_window()
        ctx = self._ctx
        assert ctx is not None
        ctx.enable(mgl.BLEND)
        ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE)  # additive glow

        try:
            self.engine.start()
        except Exception as exc:  # audio device failed -> keep window, show why
            print(f"[autovj] audio start failed: {exc}")

        prev = glfw.get_time()
        frames = 0
        fps_clock = prev
        while self.running and not glfw.window_should_close(self.window):
            glfw.poll_events()
            now = glfw.get_time()
            dt = min(now - prev, 0.05)
            prev = now

            f, b = self.engine.snapshot()

            # auto scene switch on beat cadence
            if self.auto_scene_beats and b.beats_since_scene - self._last_switch >= self.auto_scene_beats:
                self._scene_idx = (self._scene_idx + 1) % len(SCENES)
                self._last_switch = b.beats_since_scene

            w, h = self._framebuffer_size()
            ctx.viewport = (0, 0, w, h)
            ctx.clear(0.01, 0.01, 0.02, 1.0)
            scene = self._scenes[self._scene_idx]
            if (w, h) != (scene.width, scene.height):
                scene.resize(w, h)
            scene.render(f, b, now, dt, PALETTES[self._palette_idx])

            glfw.swap_buffers(self.window)

            frames += 1
            if now - fps_clock > 1.0:
                self._fps = frames / (now - fps_clock)
                frames = 0
                fps_clock = now
                glfw.set_window_title(
                    self.window,
                    f"autovj | {scene.name} | {PALETTES[self._palette_idx][0]} | "
                    f"{self._fps:4.0f}fps | rms {f.rms:.2f} | bpm {b.bpm:3.0f}",
                )

        self.engine.stop()
        glfw.terminate()
