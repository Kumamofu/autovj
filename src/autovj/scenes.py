"""Visual scenes. Each scene maps AudioFeatures -> geometry/colors.

Scenes are intentionally tiny classes so new looks can be dropped in:
subclass ``Scene``, implement ``render``, add it to ``SCENES``.
"""

from __future__ import annotations

import math

import numpy as np

import moderngl as mgl

# ---------------------------------------------------------------- helpers


def hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    h = h % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f % 1))
    return [  # type: ignore[return-value]
        (v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)
    ][i % 6]


PALETTES: list[tuple[str, float, float]] = [
    ("neon", 0.85, 0.55),      # saturated, hue offset 0.55 (cyan/magenta)
    ("fire", 0.90, 0.02),      # red/orange
    ("ice", 0.75, 0.58),       # blue/cyan
    ("mono", 0.08, 0.0),       # near-white strobe
]

VERT_HEAD = """
#version 330
uniform float u_aspect;
vec2 fix(vec2 p) { return vec2(p.x * u_aspect, p.y); }
"""

FRAG_SOLID = """
#version 330
in vec3 v_color;
out vec4 frag_color;
void main() { frag_color = vec4(v_color, 1.0); }
"""


class Scene:
    name = "base"

    def __init__(self, ctx: mgl.context, width: int, height: int):
        self.ctx = ctx
        self.width, self.height = width, height

    @property
    def aspect(self) -> float:
        return self.height / max(self.width, 1) if self.width >= self.height else self.width / max(self.height, 1)

    def render(self, f, b, t: float, dt: float, palette: tuple[str, float, float]) -> None:  # noqa: E741
        raise NotImplementedError

    def resize(self, w: int, h: int) -> None:
        self.width, self.height = w, h


# ---------------------------------------------------------------- bars


VERT_BARS = (
    VERT_HEAD
    + """
in vec2 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    gl_Position = vec4(fix(in_pos), 0.0, 1.0);
    v_color = in_color;
}
"""
)


class SpectrumBars(Scene):
    """64 log-spaced spectrum bars mirrored left/right, hue rides centroid."""

    name = "bars"
    N = 64

    def __init__(self, ctx, w, h):  # noqa: ANN001
        super().__init__(ctx, w, h)
        # 6 vertices per bar (2 triangles), each vertex = pos(2f) + color(3f)
        self._data = np.zeros((self.N, 6, 5), np.float32)
        self._buf = ctx.buffer(self._data.tobytes())
        prog = ctx.program(vertex_shader=VERT_BARS, fragment_shader=FRAG_SOLID)
        self._prog = prog
        self._vao = ctx.vertex_array(prog, [(self._buf, "2f 3f", "in_pos", "in_color")])

    def render(self, f, b, t, dt, palette):  # noqa: E741
        spec = f.spectrum
        n = self.N
        base = -0.92
        bar_w = 1.84 / n * 0.72
        hue0 = palette[2]
        sat = palette[1]
        pulse = b.pulse
        d = self._data
        for i in range(n):
            mag = float(spec[i]) ** 1.4
            hgt = 0.04 + mag * 1.5 + pulse * 0.10 * f.bands[0]
            x = -0.92 + 1.84 * (i + 0.5) / n
            hue = hue0 + 0.35 * f.centroid + 0.5 * (i / n)
            col = hsv_to_rgb(hue, sat, min(1.0, 0.25 + mag * 1.2 + pulse * 0.35))
            x0, x1 = x - bar_w / 2, x + bar_w / 2
            y1 = base + hgt
            v = d[i]
            v[0] = (x0, base, *col)
            v[1] = (x1, base, *col)
            v[2] = (x0, y1, *col)
            v[3] = (x0, y1, *col)
            v[4] = (x1, base, *col)
            v[5] = (x1, y1, *col)
        self._buf.write(d.tobytes())
        self._prog["u_aspect"].value = self.aspect
        self._vao.render(mgl.TRIANGLES)


# ---------------------------------------------------------------- scope


VERT_SCOPE = (
    VERT_HEAD
    + """
in float in_amp;
uniform float u_base;
uniform float u_gain;
uniform float u_spin;
out vec3 v_color;
uniform vec3 u_color;
void main() {
    float a = (float(gl_VertexID) / 256.0) * 6.2831853 + u_spin;
    float r = u_base + in_amp * u_gain;
    gl_Position = vec4(fix(vec2(cos(a), sin(a)) * r), 0.0, 1.0);
    v_color = u_color;
}
"""
)


class Oscilloscope(Scene):
    """Waveform wrapped into a breathing ring; two counter-rotating copies."""

    name = "scope"

    def __init__(self, ctx, w, h):  # noqa: ANN001
        super().__init__(ctx, w, h)
        self._arr = np.zeros(256, np.float32)
        self._buf = ctx.buffer(self._arr.tobytes())
        prog = ctx.program(vertex_shader=VERT_SCOPE, fragment_shader=FRAG_SOLID)
        self._prog = prog
        self._vao = ctx.vertex_array(prog, [(self._buf, "1f", "in_amp")])

    def render(self, f, b, t, dt, palette):  # noqa: E741
        self._buf.write(np.ascontiguousarray(f.waveform, dtype=np.float32).tobytes())
        prog = self._prog
        prog["u_aspect"].value = self.aspect
        base = 0.42 + 0.10 * f.bands[0] + 0.06 * b.pulse
        gain = 0.22 + 0.25 * f.rms
        hue0 = palette[2]
        for k, (spin, hue_off) in enumerate(((t * 0.15, 0.0), (-t * 0.21, 0.5))):
            prog["u_spin"].value = spin
            prog["u_base"].value = base * (1.0 - 0.25 * k)
            prog["u_gain"].value = gain
            c = hsv_to_rgb(hue0 + 0.25 * f.centroid + hue_off, palette[1], 0.5 + 0.5 * f.rms + 0.3 * b.pulse)
            prog["u_color"].value = c
            self._vao.render(mgl.LINE_STRIP)


# ---------------------------------------------------------------- rings


VERT_RINGS = (
    VERT_HEAD
    + """
in vec3 in_circ;  // cos, sin, angle
uniform float u_radius;
uniform float u_wob;
uniform float u_t;
out vec3 v_color;
uniform vec3 u_color;
void main() {
    float r = u_radius + u_wob * sin(5.0 * in_circ.z + u_t * 3.0);
    gl_Position = vec4(fix(in_circ.xy * r), 0.0, 1.0);
    v_color = u_color;
}
"""
)


class PulseRings(Scene):
    """Concentric rings; bass pumps radius, treble wobbles the outline."""

    name = "rings"
    STEPS = 128

    def __init__(self, ctx, w, h):  # noqa: ANN001
        super().__init__(ctx, w, h)
        a = np.linspace(0, 2 * np.pi, self.STEPS, endpoint=False)
        circ = np.stack([np.cos(a), np.sin(a), a], axis=1).astype(np.float32)
        self._buf = ctx.buffer(circ.tobytes())
        prog = ctx.program(vertex_shader=VERT_RINGS, fragment_shader=FRAG_SOLID)
        self._prog = prog
        self._vao = ctx.vertex_array(prog, [(self._buf, "3f", "in_circ")])

    def render(self, f, b, t, dt, palette):  # noqa: E741
        prog = self._prog
        prog["u_aspect"].value = self.aspect
        prog["u_t"].value = t
        hue0 = palette[2]
        for i in range(7):
            r = 0.10 + 0.11 * i + 0.16 * f.bands[0] * math.exp(-0.35 * i) + 0.05 * b.pulse
            prog["u_radius"].value = r
            prog["u_wob"].value = 0.008 + 0.05 * f.bands[2] + 0.04 * b.pulse
            c = hsv_to_rgb(hue0 + 0.06 * i + 0.3 * f.centroid, palette[1], 0.35 + 0.55 * f.bands[1 % (i + 1)] + 0.2 * b.pulse)
            prog["u_color"].value = c
            self._vao.render(mgl.LINE_LOOP)


# ---------------------------------------------------------------- kaleido


VERT_KALEIDO = """
#version 330
uniform float u_aspect;
uniform float u_t;
uniform float u_energy;
uniform float u_hue;
uniform float u_pulse;
uniform float u_sat;
in vec3 in_seed;  // angle0, radius0, phase
out vec3 v_color;
vec3 hsv2rgb(vec3 c) {
    vec3 rgb = clamp(abs(mod(c.x * 6.0 + vec3(0.,4.,2.), 6.) - 3.) - 1., 0., 1.);
    return c.z * mix(vec3(1.), rgb, c.y);
}
void main() {
    float ang = in_seed.x + u_t * (0.15 + u_energy * 1.2) + sin(u_t * 0.7 + in_seed.z) * 0.35;
    float wob = 0.06 * sin(u_t * 2.2 + in_seed.z * 6.28);
    float r = in_seed.y * (0.55 + 0.35 * sin(u_t * 1.1 + in_seed.z * 6.28)) + wob + u_pulse * 0.18;
    vec2 p = vec2(cos(ang), sin(ang)) * r;
    gl_Position = vec4(vec2(p.x * u_aspect, p.y), 0.0, 1.0);
    gl_PointSize = 2.0 + 6.0 * u_pulse * in_seed.y + 4.0 * u_energy;
    v_color = hsv2rgb(vec3(u_hue + 0.25 * in_seed.y, u_sat, 0.55 + 0.45 * u_energy));
}
"""


class Kaleido(Scene):
    """Orbiting point cloud; energy drives speed, beats drive size."""

    name = "kaleido"
    COUNT = 3000

    def __init__(self, ctx, w, h):  # noqa: ANN001
        super().__init__(ctx, w, h)
        rng = np.random.default_rng(7)
        seeds = np.stack(
            [rng.uniform(0, 2 * np.pi, self.COUNT), rng.uniform(0.1, 1.0, self.COUNT), rng.random(self.COUNT)],
            axis=1,
        ).astype(np.float32)
        self._buf = ctx.buffer(seeds.tobytes())
        prog = ctx.program(vertex_shader=VERT_KALEIDO, fragment_shader=FRAG_SOLID)
        self._prog = prog
        self._vao = ctx.vertex_array(prog, [(self._buf, "3f", "in_seed")])

    def render(self, f, b, t, dt, palette):  # noqa: E741
        prog = self._prog
        prog["u_aspect"].value = self.aspect
        prog["u_t"].value = t
        prog["u_energy"].value = 0.3 * f.rms + 0.4 * float(np.mean(f.bands)) + 0.3 * b.pulse
        prog["u_hue"].value = palette[2] + 0.4 * f.centroid + 0.02 * b.beats_since_scene
        prog["u_pulse"].value = b.pulse
        prog["u_sat"].value = palette[1]
        self._vao.render(mgl.POINTS)


SCENES = [SpectrumBars, Oscilloscope, PulseRings, Kaleido]
