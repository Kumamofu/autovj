"""glfw window + render loop."""

from __future__ import annotations

import time
from typing import Optional

import glfw
import moderngl as mgl

from .audio import AudioEngine
from .compositor import Crossfade, OffscreenPair
from .scenes import PALETTES, SCENES, Scene
from .style import StyleSpec


class VJApp:
    def __init__(
        self,
        engine: AudioEngine,
        width: int = 1280,
        height: int = 720,
        fullscreen: bool = False,
        auto_scene_beats: int = 8,
        no_blank: bool = True,
        style: StyleSpec | None = None,
        ndi_name: str | None = None,
        ndi_fps: int = 60,
        fade: float = 0.6,
    ):
        self.style = style or StyleSpec()
        self.engine = engine
        self.width, self.height = width, height
        self.fullscreen = fullscreen
        self.auto_scene_beats = self.style.cadence if style else auto_scene_beats
        self.no_blank = no_blank
        self.ndi_name = ndi_name
        self.ndi_fps = ndi_fps
        self.fade = fade
        self._fade_prev: Optional[Scene] = None
        self._fade_left = 0.0
        self._fade_req = False
        self._jump_to: Optional[int] = None
        self._scenes_cache: dict[str, list] = {}
        self._mood_names: list[str] = []
        self._mood_pos = 0
        self.running = True
        self._order = list(range(len(SCENES)))
        self._scene_idx = 0
        self._palette_idx = 0
        self._scenes: list[Scene] = []
        self._last_switch = 0
        self._fps = 0.0
        self._ctx: Optional[mgl.Context] = None
        self._strobe_prg = None

    # ---- setup --------------------------------------------------------
    def _init_window(self) -> None:
        if not glfw.init():
            raise RuntimeError("glfw.init failed")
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
        ) for SC in self.style.scene_classes()]
        self._scenes_cache[self.style.name] = self._scenes
        # strobe overlay (beat flash), reused every frame
        self._strobe_prg = self._ctx.program(
            vertex_shader="""
                #version 330
                void main(){
                    vec2 p[3] = vec2[3](vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
                    gl_Position = vec4(p[gl_VertexID], 0.0, 1.0);
                }""",
            fragment_shader="""
                #version 330
                uniform float u_alpha;
                out vec4 frag_color;
                void main(){ frag_color = vec4(1.0, 1.0, 1.0, u_alpha); }""",
        )
        self._strobe_vao = self._ctx.vertex_array(self._strobe_prg, [])
        self._xfade = Crossfade(self._ctx)
        self._offscreens = OffscreenPair(self._ctx)
        # cache the window's default FBO before anything else is bound
        self._default_fb = self._ctx.detect_framebuffer()

    def _create(self, mode):  # noqa: ANN001, ANN202
        try:
            glfw.window_hint(glfw.CONTEXT_RELEASE_BEHAVIOR, glfw.RELEASE_BEHAVIOR_NONE)
        except AttributeError:  # older glfw bindings
            pass
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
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

    # ---- live style / scene switching -----------------------------------
    def _build_scenes(self, style: StyleSpec) -> list:
        """Instantiate a style's scene set once, then reuse the cache."""
        cached = self._scenes_cache.get(style.name)
        if cached is None:
            cached = [SC(self._ctx, self.width, self.height)
                      for SC in style.scene_classes()]
            self._scenes_cache[style.name] = cached
        return cached

    def apply_style(self, style: StyleSpec) -> None:
        """Hot-swap the whole look: scenes, palette, speed, cadence, strobe.

        The outgoing scene crossfades into the first scene of the new style.
        """
        if self._scenes and self.fade > 0:
            self._fade_prev = self._scenes[self._scene_idx % len(self._scenes)]
            self._fade_left = self.fade
        self.style = style
        self.auto_scene_beats = style.cadence
        self._scenes = self._build_scenes(style)
        self._scene_idx = 0
        self._last_switch = self.engine.beat_count
        print(f"[autovj] style -> {style.summary()}")

    def cycle_style(self) -> None:
        """Jump to a completely different mood preset (Tab)."""
        from .moods import MOODS, style_from_mood

        if not self._mood_names:
            self._mood_names = [n for n in MOODS if n != self.style.name]
        if not self._mood_names:
            return
        self.apply_style(style_from_mood(
            self._mood_names[self._mood_pos % len(self._mood_names)]))
        self._mood_pos += 1

    def _on_key(self, _win, key, _sc, action, _mod) -> None:  # noqa: ANN001
        if action != glfw.PRESS and action != glfw.REPEAT:
            return
        if key in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            self.running = False
        elif key == glfw.KEY_SPACE:
            self._fade_req = True  # crossfade to next scene in the render loop
        elif key == glfw.KEY_TAB:
            self.cycle_style()
        elif glfw.KEY_1 <= key <= glfw.KEY_9 and self._scenes:
            self._jump_to = key - glfw.KEY_1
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

    def _render_fade(self, ctx, scene, f, b, ts, dt, palette, w, h) -> None:  # noqa: ANN001, ANN003
        """Render the outgoing+incoming scenes to offscreen targets and
        composite them with an eased mix (smooth crossfade)."""
        prev = self._fade_prev
        assert prev is not None
        if (w, h) != (prev.width, prev.height):
            prev.resize(w, h)
        fbA, fbB = self._offscreens.ensure(w, h)
        # NOTE: moderngl on Metal silently no-ops `ctx.framebuffer = fb` —
        # always bind with fb.use().
        fbA.use()
        ctx.viewport = (0, 0, w, h)
        ctx.clear(0.01, 0.01, 0.02, 1.0)
        prev.render(f, b, ts, dt, palette)
        fbB.use()
        ctx.viewport = (0, 0, w, h)
        ctx.clear(0.01, 0.01, 0.02, 1.0)
        scene.render(f, b, ts, dt, palette)
        self._default_fb.use()
        ctx.viewport = (0, 0, w, h)
        ctx.disable(mgl.BLEND)
        alpha = 1.0 - max(self._fade_left, 0.0) / max(self.fade, 1e-6)
        self._xfade.mix(fbA.color_attachments[0], fbB.color_attachments[0], alpha)
        ctx.enable(mgl.BLEND)
        ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE)
        self._fade_left -= dt
        if self._fade_left <= 0:
            self._fade_prev = None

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

        self._ndi = None
        if self.ndi_name:
            try:
                from .ndiout import NdiSender

                self._ndi = NdiSender(name=self.ndi_name, fps=self.ndi_fps)
                print(f"[ndi] broadcasting as \"{self.ndi_name}\" — add an NDI source in OBS")
            except Exception as exc:
                print(f"[ndi] output disabled: {exc}")
        ndi_clock = 0.0

        prev = glfw.get_time()
        frames = 0
        fps_clock = prev
        while self.running and not glfw.window_should_close(self.window):
            glfw.poll_events()
            now = glfw.get_time()
            dt = min(now - prev, 0.05)
            prev = now

            f, b = self.engine.snapshot()

            n_scenes = len(self._scenes)
            # direct scene jump (1-9): crossfade to scene N of the current set
            if self._jump_to is not None:
                target = self._jump_to % max(n_scenes, 1)
                self._jump_to = None
                if n_scenes and target != self._scene_idx % n_scenes:
                    if self.fade > 0:
                        self._fade_prev = self._scenes[self._scene_idx % n_scenes]
                        self._fade_left = self.fade
                    self._scene_idx = target
                    self._last_switch = self.engine.beat_count
            # scene switch request (Space or beat cadence) -> start crossfade
            if self.auto_scene_beats and n_scenes and \
                    b.beats_since_scene - self._last_switch >= self.auto_scene_beats:
                self._last_switch = b.beats_since_scene
                self._fade_req = True
            if self._fade_req and n_scenes:
                self._fade_req = False
                if self.fade > 0:
                    self._fade_prev = self._scenes[self._scene_idx % n_scenes]
                    self._fade_left = self.fade
                self._scene_idx = (self._scene_idx + 1) % n_scenes
                self._last_switch = self.engine.beat_count

            w, h = self._framebuffer_size()
            ctx.viewport = (0, 0, w, h)
            scene = self._scenes[self._scene_idx % n_scenes] if n_scenes else None
            if scene is None:
                break
            if (w, h) != (scene.width, scene.height):
                scene.resize(w, h)
            ts = now * self.style.speed
            palette = self.style.palette(PALETTES[self._palette_idx])

            if self._fade_prev is not None:
                try:
                    self._render_fade(ctx, scene, f, b, ts, dt, palette, w, h)
                except Exception as exc:  # a broken fade must never kill the show
                    print(f"[autovj] crossfade disabled: {exc}")
                    self._fade_prev = None
                    self.fade = 0.0
                    ctx.viewport = (0, 0, w, h)
                    ctx.clear(0.01, 0.01, 0.02, 1.0)
                    scene.render(f, b, ts, dt, palette)
            else:
                ctx.clear(0.01, 0.01, 0.02, 1.0)
                scene.render(f, b, ts, dt, palette)
            if self.style.strobe > 0 and b.pulse > 0.05:
                self._strobe_prg["u_alpha"].value = self.style.strobe * b.pulse * b.pulse
                self._strobe_vao.render(mgl.TRIANGLES, 3)

            if self._ndi is not None and now - ndi_clock >= 1.0 / max(self.ndi_fps, 1):
                try:
                    self._ndi.send_rgba(w, h, ctx.read())
                    ndi_clock = now
                except Exception as exc:  # never let streaming kill the show
                    print(f"[ndi] send failed, output disabled: {exc}")
                    self._ndi.close()
                    self._ndi = None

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
        if self._ndi is not None:
            self._ndi.close()
        glfw.terminate()
