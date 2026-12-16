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

# ================================================================ shader scenes
# Fullscreen-fragment "natural world" looks built on fBm domain warping:
# infinite, never-looping procedural motion. Audio drives flow speed, glow,
# hue and beat flashes through shared uniforms.

VERT_FULL = """
#version 330
out vec2 v_uv;
void main() {
    vec2 p[3] = vec2[3](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0));
    vec2 q = p[gl_VertexID];
    gl_Position = vec4(q, 0.0, 1.0);
    v_uv = (q + 1.0) * 0.5;
}
"""

FRAG_HEAD = """
#version 330
in vec2 v_uv;
out vec4 frag_color;
uniform float u_time, u_aspect, u_energy, u_bass, u_high, u_centroid, u_pulse, u_hue, u_sat;

float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i), b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0)), d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
    float s = 0.0, a = 0.5;
    mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int i = 0; i < 6; i++) { s += a * noise(p); p = m * p; a *= 0.5; }
    return s;
}
vec3 hsv2rgb(vec3 c) {
    vec3 rgb = clamp(abs(mod(c.x * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    return c.z * mix(vec3(1.0), rgb, c.y);
}
"""


class ShaderScene(Scene):
    """Base: fullscreen triangle, shared audio uniforms."""

    frag_src = FRAG_HEAD + "void main(){ frag_color = vec4(1.0,0.0,1.0,1.0); }"
    name = "shader"

    def __init__(self, ctx, w, h):  # noqa: ANN001
        super().__init__(ctx, w, h)
        self._prog = ctx.program(vertex_shader=VERT_FULL, fragment_shader=self.frag_src)
        self._vao = ctx.vertex_array(self._prog, [])
        self._u = {}
        for k in ("u_time", "u_aspect", "u_energy", "u_bass", "u_high", "u_centroid", "u_pulse", "u_hue", "u_sat"):
            try:  # compilers strip uniforms a given shader doesn't reference
                self._u[k] = self._prog[k]
            except KeyError:
                pass

    def render(self, f, b, t, dt, palette):  # noqa: E741
        vals = {
            "u_time": t,
            "u_aspect": self.width / max(self.height, 1),
            "u_energy": float(f.rms),
            "u_bass": float(f.bands[0]),
            "u_high": float(f.bands[2]),
            "u_centroid": float(f.centroid),
            "u_pulse": float(b.pulse),
            "u_hue": palette[2],
            "u_sat": palette[1],
        }
        for k, v in vals.items():
            u = self._u.get(k)
            if u is not None:
                u.value = v
        self._vao.render(mgl.TRIANGLES, 3)


FRAG_AURORA = (
    FRAG_HEAD
    + """
float star_field(vec2 uv) {
    vec2 g = floor(uv * 320.0);
    float h = hash(g);
    if (h < 0.996) return 0.0;
    return (0.4 + 0.6 * sin(u_time * (2.0 + h * 6.0) + h * 40.0)) * (0.3 + 0.9 * u_high);
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time * (0.5 + 1.3 * u_bass + 0.5 * u_pulse);
    vec2 q = uv * vec2(2.2, 1.5);
    float w = fbm(q * 0.7 + vec2(t * 0.03, -t * 0.02));
    float aur = 0.0;
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        float y = q.y - (0.15 + 0.20 * fi)
                + 0.30 * fbm(q * 1.25 + vec2(0.0, t * 0.08) + w * 1.4 + fi * 3.7);
        float band = exp(-y * y * (9.0 - 2.0 * fi));
        float curtain = fbm(vec2(q.x * (2.6 + fi) + t * (0.3 + 0.2 * fi), y * 2.2 - t * 0.15));
        aur += band * (0.25 + 1.0 * curtain);
    }
    vec3 sky = mix(vec3(0.005, 0.008, 0.03), vec3(0.02, 0.0, 0.06), v_uv.y);
    vec3 tint = hsv2rgb(vec3(0.25 + 0.18 * u_centroid + 0.10 * w, max(u_sat, 0.5), 1.0));
    vec3 col = sky + aur * tint * (0.35 + 0.55 * u_energy + 0.6 * u_pulse);
    col += star_field(v_uv) * vec3(0.9, 0.95, 1.0);
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_CAUSTICS = (
    FRAG_HEAD
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time * (0.35 + 0.9 * u_energy + 0.8 * u_bass);
    vec2 p = uv * (2.6 + 0.9 * u_pulse);
    float c = 0.0;
    for (int i = 0; i < 3; i++) {
        float fi = float(i) + 1.0;
        vec2 r = p * fi * 1.55;
        r += vec2(t * (0.5 + 0.2 * fi), sin(t * 0.4 + fi) * (0.5 + u_bass));
        float n = fbm(r + vec2(fbm(r + vec2(1.7, t * 0.2)), fbm(r - vec2(3.1, t * 0.15))));
        float k = clamp(1.0 - abs(n - 0.5) * 2.8, 0.0, 1.0);
        c += pow(k, 10.0) / fi;
    }
    vec3 deep = mix(vec3(0.0, 0.02, 0.07), vec3(0.0, 0.09, 0.15), v_uv.y);
    vec3 glow = hsv2rgb(vec3(0.48 + 0.12 * u_centroid, min(u_sat + 0.2, 0.75), 1.0));
    vec3 col = deep + c * (0.5 + 1.2 * u_energy) * glow;
    col += u_pulse * 0.12 * glow;
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_CLOUDS = (
    FRAG_HEAD
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time * (0.25 + 0.8 * u_energy);
    vec2 p = vec2(uv.x * 1.5 + t * 0.03, uv.y * 1.1 - t * 0.012);
    float d = fbm(p * 1.4 + vec2(fbm(p * 2.1 + t * 0.02), fbm(p * 1.8 - t * 0.015)) * 1.4);
    float clouds = smoothstep(0.32, 0.72 - 0.12 * u_bass, d * (0.95 + 0.25 * u_bass));
    vec2 sunp = vec2(-0.45 + 0.9 * u_centroid, 0.42);
    float sd = length((uv - sunp) * vec2(0.8, 1.2));
    float sun = exp(-sd * 3.2) * (0.5 + 0.5 * u_energy);
    vec3 sun_col = hsv2rgb(vec3(0.10, 0.55, 1.0));  // sun stays warm
    vec3 sky = mix(vec3(0.02, 0.05, 0.12), vec3(0.10, 0.16, 0.30), pow(v_uv.y, 0.8));
    sky += sun * sun_col * 0.9;
    vec3 cloud_col = mix(vec3(0.25, 0.27, 0.32), vec3(0.85, 0.82, 0.78), v_uv.y)
                   + sun * sun_col * 0.6;
    vec3 col = mix(sky, cloud_col, clouds);
    col += u_pulse * 0.10 * sun_col;
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_LAVA = (
    FRAG_HEAD
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time * (0.10 + 0.5 * u_bass + 0.4 * u_pulse);
    vec2 p = uv * (1.7 + 0.5 * u_pulse);
    float w1 = fbm(p * 1.1 + vec2(t * 0.20, -t * 0.10));
    float w2 = fbm(p * 1.4 + vec2(-t * 0.14, t * 0.18));
    float n = fbm(p + vec2(w1, w2) * 1.9 - vec2(0.0, t * 0.10));
    float crust = smoothstep(0.40, 0.60, n);
    float hot = pow(1.0 - crust, 3.0);
    float shimmer = 0.7 + 0.6 * fbm(p * 4.0 - t);
    vec3 col = mix(hsv2rgb(vec3(0.02 + 0.03 * n, 0.9, 0.40 * shimmer + 0.5 * u_energy)),
                   vec3(0.02, 0.01, 0.01), crust);
    col += hot * hsv2rgb(vec3(0.03, 0.95, 1.0)) * (0.6 + 1.4 * u_energy + 1.6 * u_pulse);
    frag_color = vec4(col, 1.0);
}
"""
)


class Aurora(ShaderScene):
    name = "aurora"
    frag_src = FRAG_AURORA


class OceanCaustics(ShaderScene):
    name = "caustics"
    frag_src = FRAG_CAUSTICS


class Cloudscape(ShaderScene):
    name = "clouds"
    frag_src = FRAG_CLOUDS


class MoltenLava(ShaderScene):
    name = "lava"
    frag_src = FRAG_LAVA


# ---- concrete/cute/industrial looks -----------------------------------

FRAG_SAKURA = (
    FRAG_HEAD
    + """
float sdEllipse(vec2 p, vec2 ab) {
    vec2 q = p / ab;
    float k0 = length(q);
    float k1 = length(p / (ab * ab));
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}
float petal(vec2 p) {
    float d = sdEllipse(p, vec2(0.16, 0.24));
    d = max(d, -(length(p - vec2(0.0, 0.30)) - 0.10));  // notched tip
    return smoothstep(0.015, -0.015, d);
}
vec3 layer(vec2 uv, float cells, float speed, float size, float dim) {
    float drift = u_time * speed * (0.5 + u_energy) + u_pulse * 0.15;
    vec2 g = uv * cells;
    g.y += drift;
    g.x += sin(uv.y * 3.0 + u_time * 0.4) * 0.8;  // wind sway
    vec2 id = floor(g);
    vec2 f = fract(g) - 0.5;
    float h = hash(id);
    float spin = u_time * (1.5 + 4.0 * u_bass + u_pulse * 6.0) + h * 6.28;
    float ca = cos(spin), sa = sin(spin);
    vec2 p = mat2(ca, -sa, sa, ca) * f;
    p += (vec2(hash(id + 3.7), hash(id + 9.1)) - 0.5) * 0.55;
    float m = petal(p / max(size, 0.15)) * step(0.55, h);
    vec3 col = hsv2rgb(vec3(0.93 + 0.05 * h, 0.45 + 0.25 * h, dim));
    return m * col;
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    vec3 sky = mix(vec3(0.10, 0.05, 0.10), vec3(0.28, 0.16, 0.24), v_uv.y)
             + 0.05 * hsv2rgb(vec3(u_hue, 0.3, 1.0)) * u_energy;
    vec3 col = sky;
    col += layer(uv, 4.0, 0.30, 0.80, 0.35) * 0.6;   // far, small dim
    col += layer(uv, 2.6, 0.45, 1.10, 0.65) * 0.8;
    col += layer(uv, 1.7, 0.65, 1.40, 0.95);          // near
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_BUBBLES = (
    FRAG_HEAD
    + """
vec3 layer(vec2 uv, float cells, float speed) {
    float rise = u_time * speed * (0.4 + 1.2 * u_energy);
    vec2 g = uv * cells;
    g.y -= rise;
    vec2 id = floor(g);
    vec2 f = fract(g) - 0.5;
    float h = hash(id);
    if (h < 0.35) return vec3(0.0);
    vec2 c = (vec2(hash(id + 1.3), hash(id + 5.7)) - 0.5) * 0.45;
    c.x += sin(u_time * (0.6 + h) + h * 9.0) * 0.05;
    float d = length(f - c);
    float r = 0.12 + 0.14 * hash(id + 8.2);
    // burst on recent beats: ring expands and fades
    float burst = u_pulse * step(h, 0.5) * smoothstep(0.05, 0.35, d) * (1.0 - u_pulse);
    float edge = smoothstep(0.03, 0.0, abs(d - r));
    float fill = smoothstep(r, r * 0.2, d) * 0.25;
    float rimHue = atan(f.y - c.y, f.x - c.x) * 0.16 + u_centroid * 0.3;
    vec3 irid = hsv2rgb(vec3(0.85 + rimHue, 0.55, 1.0));
    float hi = smoothstep(0.045, 0.0, length(f - c - vec2(-r * 0.35, r * 0.35)));
    return (edge * irid + fill * irid * 0.4 + hi * vec3(1.0)) + burst * irid * 0.8;
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    vec3 bg = mix(vec3(0.06, 0.02, 0.10), vec3(0.02, 0.10, 0.16), v_uv.y + 0.2 * u_bass);
    bg += 0.10 * hsv2rgb(vec3(u_hue + 0.55, 0.5, 1.0)) * (0.4 + u_energy);
    vec3 col = bg;
    col += layer(uv, 3.5, 0.18) * 0.55;
    col += layer(uv, 2.2, 0.30) * 0.8;
    col += layer(uv, 1.4, 0.45) * 1.0;
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_GEARS = (
    FRAG_HEAD
    + """
float gear(vec2 p, float R, float w, float teeth, float rot) {
    float a = atan(p.y, p.x) + rot;
    float r = length(p);
    float tooth = step(0.0, cos(a * teeth)) * w * 0.9;
    float d1 = r - (R + tooth);
    float d2 = (R - w * 2.4) - r;
    float hub = r - R * 0.22;
    float spokes = min(abs(fract(a / 6.2831853 * 4.0 + 0.125) - 0.5) * R * 1.4 - R * 0.05, 1.0);
    float body = min(max(d1, d2), max(hub, spokes));
    return smoothstep(0.012, -0.012, body);
}
float gearGlow(vec2 p, float R, float teeth, float rot) {
    float a = atan(p.y, p.x) + rot;
    return smoothstep(0.10, 0.0, abs(cos(a * teeth))) * smoothstep(0.06, 0.0, abs(length(p) - R));
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float spin = u_time * (0.5 + 1.4 * u_bass + 1.2 * u_pulse) + 2.0 * fbm(uv + u_time * 0.02);
    vec3 smoke = vec3(0.02, 0.02, 0.025)
               + 0.05 * vec3(0.6, 0.5, 0.45) * fbm(uv * 2.0 + vec2(0.0, u_time * 0.05));
    vec3 col = smoke;
    vec3 steel = vec3(0.30, 0.32, 0.36);
    vec3 hotc = hsv2rgb(vec3(0.055, 0.95, 1.0));
    // three meshing gears: speed scales inverse to teeth count
    float g1 = gear(uv - vec2(-0.42, 0.14), 0.30, 0.030, 12.0,  spin * 1.0);
    float g2 = gear(uv - vec2(0.06, -0.10), 0.22, 0.028,  9.0, -spin * 12.0 / 9.0 + 0.26);
    float g3 = gear(uv - vec2(0.44, 0.22), 0.16, 0.026,  7.0,  spin * 12.0 / 7.0 + 0.4);
    col = mix(col, steel * (0.55 + 0.6 * fbm(uv * 6.0)), max(max(g1, g2), g3));
    // tooth-tip glow + beat sparks at mesh points
    float glow = gearGlow(uv - vec2(-0.42, 0.14), 0.30, 12.0,  spin * 1.0)
               + gearGlow(uv - vec2(0.06, -0.10), 0.22,  9.0, -spin * 12.0 / 9.0 + 0.26)
               + gearGlow(uv - vec2(0.44, 0.22),  0.16,  7.0,  spin * 12.0 / 7.0 + 0.4);
    col += glow * hotc * (0.15 + 1.3 * u_energy + 2.2 * u_pulse);
    vec2 mesh1 = mix(vec2(-0.42, 0.14), vec2(0.06, -0.10), 0.56);
    vec2 mesh2 = mix(vec2(0.06, -0.10), vec2(0.44, 0.22), 0.56);
    float spark = exp(-length(uv - mesh1) * 26.0) + exp(-length(uv - mesh2) * 26.0);
    col += spark * hotc * (0.15 + u_pulse * 1.6 + u_bass * 0.5);
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_SYNTHWAVE = (
    FRAG_HEAD
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float horizon = -0.12;
    float scroll = u_time * (0.8 + 2.5 * u_energy) + u_pulse * 1.5;

    // floor grid
    vec3 col;
    if (uv.y < horizon) {
        float z = 0.5 / max(horizon - uv.y, 0.004) * 0.16 + 1.0;
        vec2 g = vec2(uv.x * z * 2.2, z * 1.5 + scroll);
        float lw = 0.035 / z;
        float vl = smoothstep(lw, 0.0, abs(fract(g.x) - 0.5) * 0.5);
        float hl = smoothstep(0.012, 0.0, abs(fract(g.y) - 0.5) * 0.5);
        vec3 neon = hsv2rgb(vec3(u_hue + 0.85, 0.85, 1.0));
        col = mix(vec3(0.015, 0.0, 0.03), neon, max(vl, hl) * (0.5 + 0.5 * u_energy));
        col += neon * exp(-z * 0.30) * 0.20;           // distance haze
        col = mix(vec3(0.05, 0.0, 0.09), col, clamp(z * 0.5, 0.0, 1.0));  // horizon fade
    } else {
        // sky + sun + ridge silhouettes
        vec2 sunp = vec2(0.0, 0.16);
        float d = length((uv - sunp) * vec2(0.85, 1.0));
        float R = 0.26 + 0.02 * u_pulse;
        float sun = smoothstep(R, R - 0.006, d);
        float stripes = step(0.42, fract(uv.y * (14.0 + 6.0 * u_bass)));
        sun *= mix(1.0, stripes, smoothstep(-0.06, 0.28, uv.y));
        float t = clamp((uv.y - sunp.y + R) / (2.0 * R), 0.0, 1.0);
        vec3 sunCol = mix(hsv2rgb(vec3(0.92, 0.9, 1.0)), hsv2rgb(vec3(0.12, 0.85, 1.0)), t);
        vec3 sky = mix(vec3(0.10, 0.01, 0.14), vec3(0.02, 0.0, 0.06), pow(v_uv.y, 1.2));
        col = sky;
        float st = step(0.9955, hash(floor(v_uv * 260.0))) * (0.4 + 0.6 * sin(u_time * 3.0 + hash(floor(v_uv * 260.0)) * 40.0));
        col += st * (0.3 + u_high);
        col = mix(col, sky * 0.2, clamp(d - R, 0.0, 1.0) * 0.0);
        col += exp(-d * 6.0) * sunCol * (0.25 + 0.4 * u_energy + 0.6 * u_pulse);
        col = mix(col, sunCol * (1.0 + 0.5 * u_pulse), sun);
        // ridge lines
        float ridge = fbm(vec2(uv.x * 2.2, 3.7)) * 0.13 + fbm(vec2(uv.x * 6.0, 8.1)) * 0.05;
        float m1 = smoothstep(ridge + 0.005, ridge - 0.005, uv.y - horizon);
        col = mix(col, vec3(0.01, 0.0, 0.02), m1);
        col += (1.0 - smoothstep(0.0, 0.02, abs(uv.y - horizon - ridge))) * hsv2rgb(vec3(u_hue + 0.5, 0.8, 1.0)) * 0.35 * u_energy;
    }
    frag_color = vec4(col, 1.0);
}
"""
)


FRAG_NEKO = (
    FRAG_HEAD
    + """
float sdC(vec2 p, float r){ return length(p) - r; }
float sdSeg(vec2 p, vec2 a, vec2 b){
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
// smooth-min union
float smin(float a, float b, float k){
    float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}
// signed half-plane (positive on left of a->b)
float halfp(vec2 p, vec2 a, vec2 b){
    vec2 e = b - a;
    return (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / max(length(e), 1e-5);
}
// winding-independent signed-ish triangle
float tri(vec2 p, vec2 a, vec2 b, vec2 c){
    float e1 = halfp(p, a, b), e2 = halfp(p, b, c), e3 = halfp(p, c, a);
    bool in1 = e1 <= 0.0 && e2 <= 0.0 && e3 <= 0.0;
    bool in2 = e1 >= 0.0 && e2 >= 0.0 && e3 >= 0.0;
    float mag = max(abs(e1), max(abs(e2), abs(e3)));
    return (in1 || in2) ? -mag : mag;
}
float paw(vec2 p, float s){
    // one pad + three toes, scaled
    float d = sdC(p - vec2(0.0, -0.34), 0.34) ;
    d = min(d, sdC(p - vec2(-0.52, 0.34), 0.20));
    d = min(d, sdC(p - vec2(0.0, 0.52), 0.20));
    d = min(d, sdC(p - vec2(0.52, 0.34), 0.20));
    return d * s;
}
void main(){
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass, energy = u_energy;

    // ---------- pastel background with drifting paw prints ----------
    vec3 bg = hsv2rgb(vec3(u_hue + 0.02 * sin(t * 0.15), 0.28 * u_sat, 0.93));
    bg += 0.06 * vec3(1.0, 0.6, 0.8) * (0.5 + 0.5 * sin(uv.y * 3.0 + t));
    vec2 gp = uv * 1.7 + vec2(t * 0.05, t * 0.11);
    vec2 cell = floor(gp), q = fract(gp) - 0.5;
    float r = hash(cell);
    float rot = r * 6.2831;
    vec2 qr = vec2(cos(rot) * q.x - sin(rot) * q.y, sin(rot) * q.x + cos(rot) * q.y);
    float pd = paw(qr * 1.4, 0.9);
    float pawm = smoothstep(0.02, -0.02, pd) * step(0.60, r) * 0.30;
    bg = mix(bg, hsv2rgb(vec3(u_hue, 0.55 * u_sat, 0.85)), pawm);

    // ---------- the cat ----------
    float bob = 0.015 * sin(t * 1.6) + 0.02 * pulse;
    vec2 p = uv - vec2(0.0, bob - 0.02);
    float sq = 1.0 + 0.05 * pulse;                       // beat squash
    vec2 ph = vec2(p.x / sqrt(sq), p.y * sqrt(sq));      // volume-ish
    float head = sdC(ph, 0.315);

    // ears (triangular cat ears, twitching with treble)
    float tw = 0.10 * u_high * sin(t * 9.0);
    vec2 e1 = p - vec2(-0.185, 0.235), e2 = p - vec2(0.185, 0.235);
    float a1 = -0.18 - tw, a2 = 0.18 + tw;
    vec2 e1r = vec2(cos(a1) * e1.x - sin(a1) * e1.y, sin(a1) * e1.x + cos(a1) * e1.y);
    vec2 e2r = vec2(cos(a2) * e2.x - sin(a2) * e2.y, sin(a2) * e2.x + cos(a2) * e2.y);
    // filled triangles (signed)
    float ear1 = tri(e1r, vec2(-0.145, -0.115), vec2(0.145, -0.115), vec2(0.03, 0.155));
    float ear2 = tri(e2r, vec2(-0.145, -0.115), vec2(0.145, -0.115), vec2(-0.03, 0.155));
    float earIn1 = tri(e1r, vec2(-0.082, -0.06), vec2(0.082, -0.06), vec2(0.015, 0.075));
    float earIn2 = tri(e2r, vec2(-0.082, -0.06), vec2(0.082, -0.06), vec2(-0.015, 0.075));

    float body = sdC((p - vec2(0.0, -0.74)) * vec2(0.78, 1.0), 0.44);
    float furSDF = smin(head, smin(ear1, ear2, 0.04), 0.02);
    furSDF = smin(furSDF, body, 0.12);

    float fur = smoothstep(0.006, -0.006, furSDF);
    vec3 furCol = mix(vec3(1.0), hsv2rgb(vec3(u_hue, 0.22 * u_sat, 1.0)), 0.28);
    vec3 col = bg;
    col = mix(col, furCol, fur);
    // ear insides only where fur
    float earIn = smoothstep(0.004, -0.004, min(earIn1, earIn2));
    col = mix(col, vec3(1.0, 0.62, 0.72), earIn * fur);

    // eyes: big, blink every ~2.8s, pupils dilate on pulse
    float blink = mix(0.10, 1.0, 1.0 - step(0.90, fract(t * 0.36 + 0.13)));
    vec2 pe = p - vec2(p.x < 0.0 ? -0.125 : 0.125, 0.03);
    float eyeOpen = smoothstep(0.004, -0.004,
        (length(vec2(pe.x, pe.y / blink)) - 0.075));
    col = mix(col, vec3(0.10, 0.07, 0.09), eyeOpen * fur);
    float pupR = 0.030 + 0.020 * pulse + 0.010 * bass;
    float pup = smoothstep(0.003, -0.003, length(pe * vec2(1.15, 1.0 / max(blink, 0.12))) - pupR);
    col = mix(col, hsv2rgb(vec3(u_hue, 0.75, 0.55)), pup * eyeOpen * fur);
    float shine = smoothstep(0.003, -0.003, length(pe - vec2(0.018, 0.022 * blink)) - 0.011);
    col = mix(col, vec3(1.0), shine * eyeOpen * fur);

    // nose (small pink triangle) + w-shaped mouth BELOW the nose
    float nose = smoothstep(0.004, -0.004,
        tri(p, vec2(-0.028, -0.050), vec2(0.028, -0.050), vec2(0.0, -0.018)));
    col = mix(col, vec3(1.0, 0.45, 0.55), clamp(nose, 0.0, 1.0) * fur);
    float mouthRing = min(
        abs(sdC(p - vec2(-0.040, -0.075), 0.040)) - 0.007,
        abs(sdC(p - vec2(0.040, -0.075), 0.040)) - 0.007);
    float mouthMask = smoothstep(0.004, -0.004, mouthRing) * step(p.y, -0.072) * fur;
    col = mix(col, vec3(0.35, 0.22, 0.25), mouthMask);

    // whiskers rooted at the muzzle beside the w-mouth, fanning over the cheek
    float wf = 0.006 + 0.002 * u_high;
    float w = 9.9;
    for (int i = 0; i < 3; i++) {
        float yy = -0.040 - 0.032 * float(i) + 0.005 * sin(t * 7.0) * u_high;
        w = min(w, sdSeg(p, vec2(0.055, yy), vec2(0.40, yy - 0.05 + 0.035 * float(i))));
        w = min(w, sdSeg(p, vec2(-0.055, yy), vec2(-0.40, yy - 0.05 + 0.035 * float(i))));
    }
    col = mix(col, vec3(0.28, 0.20, 0.23), smoothstep(wf, wf * 0.5, w));

    // blush
    float blush = smoothstep(0.055, 0.0, length((p - vec2(-0.20, -0.06)) * vec2(1.0, 0.7)))
                + smoothstep(0.055, 0.0, length((p - vec2(0.20, -0.06)) * vec2(1.0, 0.7)));
    col = mix(col, vec3(1.0, 0.55, 0.65), clamp(blush, 0.0, 1.0) * 0.35 * fur);

    // sparkles float up on energy
    vec2 sp = uv * 3.0 + vec2(0.0, -t * 0.6);
    vec2 sc = floor(sp);
    float sr = hash(sc);
    vec2 sm = fract(sp) - 0.5;
    float tw2 = fract(t * 0.8 + sr);
    float star = step(0.88, sr) * smoothstep(0.0, 0.35, sin(tw2 * 3.1416))
               * smoothstep(0.10 + 0.15 * energy, 0.0, length(sm));
    col += star * vec3(1.0, 0.9, 0.6);

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


class NekoCute(ShaderScene):
    name = "neko"
    frag_src = FRAG_NEKO


FRAG_HEARTS = (
    FRAG_HEAD
    + """
float heart_f(vec2 p) {
    // implicit heart (x^2+y^2-1)^3 - x^2 y^3: lobes up, tip down.
    // manual cube: pow() with a negative base is UB in GLSL (seam artifacts).
    float b = p.x * p.x + p.y * p.y - 1.0;
    return b * b * b - p.x * p.x * p.y * p.y * p.y;
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;

    // ---------- pastel gradient sky (locked candy pastels, no mud) ----------
    vec3 bg = mix(vec3(1.0, 0.87, 0.92), vec3(0.80, 0.91, 1.0), pow(v_uv.y, 0.8));
    bg = mix(bg, hsv2rgb(vec3(u_hue, 0.30 * u_sat, 0.98)), 0.15);
    bg += 0.04 * vec3(1.0, 0.7, 0.85) * sin(uv.y * 2.5 - t * 0.6);

    // ---------- drifting heart field (brick grid) ----------
    vec2 gp = uv * 3.4 + vec2(0.0, t * (0.18 + 0.5 * u_energy));
    gp.x += 0.5 * mod(floor(gp.y), 2.0);
    vec2 cell = floor(gp), q = fract(gp) - 0.5;
    float r = hash(cell);
    float rot = (r - 0.5) * 0.7 + 0.22 * sin(t * (1.2 + r) + r * 20.0);
    float sw = 0.10 * bass * sin(t * 5.0 + r * 12.0);
    q = mat2(cos(rot + sw), -sin(rot + sw), sin(rot + sw), cos(rot + sw)) * q;
    float s = 0.30 + 0.14 * r + 0.16 * pulse * (0.4 + 0.6 * r);
    float f = heart_f(q / max(s, 0.02));
    float w = fwidth(f) + 1e-4;
    float hm = 1.0 - smoothstep(-w, w, f);
    // two-tone candy hearts: locked pink/cherry + cream (palette only tints bg)
    vec3 hcol = (r < 0.55)
        ? hsv2rgb(vec3(0.92 + 0.05 * r, 0.52 + 0.22 * r, 0.98))
        : vec3(1.0, 0.93, 0.88);
    vec3 col = mix(bg, hcol, hm);
    // white glint dot on each lobe
    float glint = smoothstep(0.045, 0.0, length((q - vec2(-0.075, 0.10) * s)) / max(s, 0.02) - 0.16);
    col = mix(col, vec3(1.0), glint * hm * 0.85);

    // ---------- sparkle stars on energy ----------
    vec2 sp = uv * 2.1 + vec2(0.35, -0.2) + vec2(t * 0.07, -t * 0.45);
    vec2 sc = floor(sp);
    float sr = hash(sc + 31.0);
    vec2 sm = fract(sp) - 0.5;
    float twk = sin(fract(t * 0.7 + sr) * 3.1416);
    float d4 = abs(sm.x) + abs(sm.y);
    float star = step(0.86, sr) * twk * smoothstep(0.10 + 0.3 * twk, 0.0, d4)
               * (0.3 + 0.9 * u_energy);
    col += star * vec3(1.0, 0.92, 0.65);

    // beat bloom from center
    col += pulse * 0.06 * hsv2rgb(vec3(u_hue, 0.5, 1.0));
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_RAINBOW = (
    FRAG_HEAD
    + """
float puff(vec2 p) {
    // fluffy cloud silhouette: a few merged circles
    float d = length(p - vec2(-0.52, -0.02)) - 0.34;
    d = min(d, length(p - vec2(-0.08, 0.16)) - 0.42);
    d = min(d, length(p - vec2(0.40, 0.00)) - 0.34);
    d = min(d, length(p - vec2(0.05, -0.16)) - 0.30);
    return d;
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse;
    // pastel sky: cream near horizon, powder blue up top
    vec3 col = mix(vec3(1.0, 0.93, 0.88), vec3(0.72, 0.87, 1.0), pow(v_uv.y, 0.9));

    // ---------- rainbow arc (locked ROYG-BIV hues; palette drives sat only) ----------
    vec2 c = vec2(0.0, -0.72 - 0.06 * u_bass);
    float r = length(uv - c) * (1.0 + 0.015 * sin(atan(uv.y - c.y, uv.x) * 6.0 + t * 0.8)
                                * (0.4 + u_bass));
    float inner = 0.78, outer = 1.22 + 0.05 * pulse;
    float bandm = smoothstep(0.03, 0.0, abs(r - (inner + outer) * 0.5) - (outer - inner) * 0.5);
    float k = clamp((r - inner) / (outer - inner), 0.0, 1.0);  // 0=violet(inner) 1=red(outer)
    // ROYGBIV mapping: red outer, violet inner (locked hues)
    float h = (1.0 - k) * 0.78;
    vec3 rcol = hsv2rgb(vec3(h, 0.55 * max(u_sat, 0.55), 1.0));
    col = mix(col, rcol, bandm);

    // shine sweep across the arc
    float ang = atan(uv.y - c.y, uv.x);
    float sweep = smoothstep(0.5, 0.0, abs(fract(ang * 0.159 - t * 0.08) - 0.5) * 2.0);
    col = mix(col, vec3(1.0), bandm * sweep * (0.25 + 0.45 * u_high + 0.5 * pulse));

    // ---------- clouds at the arc feet ----------
    float puffScale = 1.0 + 0.10 * pulse;
    float c1 = puff((uv - vec2(-1.02, -0.52)) / puffScale);
    float c2 = puff((vec2(1.0, 1.0) * (uv - vec2(1.02, -0.52))) / puffScale);
    float cmask = max(smoothstep(0.03, -0.03, c1), smoothstep(0.03, -0.03, c2));
    float cshade = max(smoothstep(0.10, -0.10, c1), smoothstep(0.10, -0.10, c2));
    col = mix(col, vec3(0.93, 0.93, 0.98), cshade);  // soft shadow halo
    col = mix(col, vec3(1.0), cmask);                // bright white puffs
    // small drifting puffs in the sky
    vec2 dp = vec2(uv.x * 1.4 - t * 0.05, uv.y * 2.6);
    vec2 dcell = floor(dp);
    float dr = hash(dcell + 7.0);
    vec2 dq = fract(dp) - 0.5;
    float small = smoothstep(0.05, 0.0, puff(dq * 3.4) + 0.55) * step(0.62, dr);
    col = mix(col, vec3(1.0), small * 0.85);

    // sparkles
    vec2 sp = uv * 3.2 + vec2(0.0, -t * 0.5);
    vec2 sc = floor(sp);
    float sr = hash(sc + 3.0);
    vec2 sm = fract(sp) - 0.5;
    float star = step(0.90, sr) * sin(fract(t * 0.9 + sr) * 3.1416)
               * smoothstep(0.12, 0.0, length(sm)) * (0.4 + u_energy);
    col += star * vec3(1.0, 0.95, 0.7);
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_BOBA = (
    FRAG_HEAD
    + """
float sdC(vec2 p, float r) { return length(p) - r; }
float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 d = abs(p) - b + r;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}
float sdSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}
float pearl(vec2 p, vec2 c, float r) {
    return sdC(p - c, r);
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;

    // ---------- pastel polka-dot backdrop ----------
    vec3 col = mix(vec3(1.0, 0.95, 0.90), hsv2rgb(vec3(u_hue + 0.45, 0.18 * u_sat, 1.0)), v_uv.y);
    vec2 gp = uv * 3.0 + vec2(0.12 * sin(t * 0.3), t * 0.04);
    gp.x += 0.5 * mod(floor(gp.y), 2.0);
    float dr = hash(floor(gp) + 11.0);
    float dotm = smoothstep(0.16, 0.12, length(fract(gp) - 0.5)) * step(0.5, dr) * 0.35;
    col = mix(col, hsv2rgb(vec3(u_hue, 0.35 * u_sat, 0.98)), dotm);

    // ---------- cup (tapered rounded rect, scaled to fit frame) ----------
    vec2 p = (uv - vec2(0.0, 0.02 * sin(t * 1.4) + 0.03 * pulse)) * 1.7;
    float taper = mix(0.80, 1.0, smoothstep(-0.55, 0.45, p.y));
    vec2 pt = vec2(p.x / taper, p.y);
    float cup = sdRoundRect(pt, vec2(0.34, 0.52), 0.07);
    float cupIn = smoothstep(0.005, -0.005, cup);
    // drink surface well below the face, bobs with bass
    float surf = -0.22 + 0.05 * sin(t * 1.8) * bass;
    // ---------- milk tea fill (milk top / tea bottom) ----------
    vec3 tea = vec3(0.74, 0.50, 0.32);   // locked milk-tea caramel
    vec3 milk = vec3(1.0, 0.97, 0.90);   // milk cap on top
    vec3 drink = mix(tea, milk, smoothstep(surf - 0.05, surf + 0.05, p.y));
    // boba pearls bouncing on the beat, pooled in the tea
    float pearls = 9.9;
    for (int i = 0; i < 12; i++) {
        float fi = float(i);
        float px = -0.27 + 0.05 * fi + 0.02 * sin(fi * 12.0);
        float seed = fract(sin(fi * 91.7) * 43758.5);
        float bounce = abs(sin(t * (3.0 + 2.0 * seed) + fi)) * pulse * (0.04 + 0.07 * seed);
        vec2 pc = vec2(px, -0.46 + 0.06 * fract(fi * 0.37) + bounce - 0.02 * bass * sin(fi));
        pearls = min(pearls, pearl(pt, pc, 0.052 + 0.010 * seed));
    }
    float pearlM = smoothstep(0.004, -0.004, pearls) * step(p.y, surf + 0.02) * cupIn;
    vec3 dcol = mix(drink, vec3(0.20, 0.11, 0.10), pearlM);
    // pearl shine
    float pshine = smoothstep(0.004, -0.004, pearls + 0.030) * step(p.y, surf + 0.02) * cupIn;
    dcol = mix(dcol, vec3(0.52, 0.38, 0.34), pshine * 0.6);
    col = mix(col, dcol, cupIn);
    // cup outline + left-side plastic highlight
    float outline = smoothstep(0.016, 0.006, abs(cup));
    col = mix(col, vec3(0.55, 0.38, 0.32), outline);
    float hi = smoothstep(0.045, 0.0, abs(pt.x + 0.24)) * cupIn * step(p.y, 0.30);
    col = mix(col, vec3(1.0), hi * 0.28);

    // ---------- dome lid + rim (only above the cup mouth) ----------
    float lid = max(sdC((p - vec2(0.0, 0.50)) * vec2(0.94, 2.6), 0.34), 0.42 - p.y);
    float rim = sdRoundRect(p - vec2(0.0, 0.44), vec2(0.375, 0.035), 0.028);
    float lidM = max(smoothstep(0.005, -0.005, lid), smoothstep(0.005, -0.005, rim));
    col = mix(col, hsv2rgb(vec3(u_hue, 0.40 * u_sat, 1.0)), lidM);

    // ---------- straw (striped pink), kept clear of the face ----------
    float straw = sdSeg(p, vec2(0.17, -0.12), vec2(0.42, 0.86));
    float strawM = smoothstep(0.046, 0.040, straw);
    float along = dot(p - vec2(0.17, -0.12), normalize(vec2(0.25, 0.98)));
    float stripe = step(0.5, fract(along * 7.0 - t * (0.6 + 1.6 * u_energy)));
    vec3 strawCol = mix(vec3(1.0, 0.55, 0.68), vec3(1.0, 0.92, 0.95), stripe);
    col = mix(col, strawCol, strawM);

    // ---------- kawaii face on the milk band ----------
    // happy closed eyes: upper arc of a ring (n-shape)
    float eye = 9.9;
    for (int i = 0; i < 2; i++) {
        float sx = (i == 0) ? -0.15 : 0.15;
        float e = abs(sdC(p - vec2(sx, 0.02), 0.055)) - 0.010;
        eye = min(eye, e + max(-(p.y - 0.02), 0.0) * 3.0);
    }
    float eyeM = smoothstep(0.008, -0.008, eye) * cupIn;
    col = mix(col, vec3(0.30, 0.18, 0.16), eyeM);
    // open smile (upper half of an ellipse)
    float mouth = sdC((p - vec2(0.0, -0.07)) * vec2(1.0, 1.5), 0.048);
    float mouthM = smoothstep(0.005, -0.005, mouth) * step(-0.07, p.y) * cupIn;
    col = mix(col, vec3(0.30, 0.18, 0.16), mouthM);
    // blush
    float blush = smoothstep(0.05, 0.0, length((p - vec2(-0.25, 0.0)) * vec2(1.0, 0.62)))
                + smoothstep(0.05, 0.0, length((p - vec2(0.25, 0.0)) * vec2(1.0, 0.62)));
    col = mix(col, vec3(1.0, 0.55, 0.62), clamp(blush, 0.0, 1.0) * 0.4 * cupIn);

    // ---------- sparkles + hearts floating up ----------
    vec2 sp = uv * 2.6 + vec2(0.0, -t * 0.55);
    vec2 sc = floor(sp);
    float sr = hash(sc + 17.0);
    vec2 sm = fract(sp) - 0.5;
    float star = step(0.87, sr) * sin(fract(t * 0.8 + sr) * 3.1416)
               * smoothstep(0.11, 0.0, abs(sm.x) + abs(sm.y)) * (0.4 + u_energy);
    col += star * vec3(1.0, 0.9, 0.7);
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


class HeartsDrift(ShaderScene):
    name = "hearts"
    frag_src = FRAG_HEARTS


class RainbowPastel(ShaderScene):
    name = "rainbow"
    frag_src = FRAG_RAINBOW


class BobaKawaii(ShaderScene):
    name = "boba"
    frag_src = FRAG_BOBA


FRAG_LASERS = (
    FRAG_HEAD
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;
    float horizon = -0.08;
    vec3 col = vec3(0.015, 0.008, 0.03);  // dark stage
    float beatq = floor(t * 2.0);

    // ---------- laser fan from overhead emitters ----------
    for (int i = 0; i < 6; i++) {
        float fi = float(i);
        vec2 e = vec2(-1.35 + 0.54 * fi, 0.48);
        float seed = hash(vec2(fi, beatq));
        float a0 = mix(-2.55, -0.6, seed);                 // aim down, re-rolled each beat
        float swing = sin(t * (1.1 + 0.5 * hash(vec2(fi, 7.0))) + fi * 2.1);
        float a = a0 + swing * (0.30 + 0.65 * bass + 0.5 * pulse);
        vec2 dir = vec2(sin(a), -cos(a));
        vec2 vp = uv - e;
        float along = dot(vp, dir);
        float d = length(vp - dir * max(along, 0.0));
        float beam = 0.003 / (d + 0.010);
        beam *= step(0.0, along) * (0.35 + 0.65 * exp(-length(vp) * 0.55));
        // locked laser primaries: red / green / blue
        vec3 lc = (mod(fi, 3.0) < 0.5) ? vec3(1.0, 0.07, 0.12)
                : (mod(fi, 3.0) < 1.5) ? vec3(0.10, 1.0, 0.25)
                : vec3(0.15, 0.35, 1.0);
        col += beam * lc * (0.30 + 0.85 * pulse + 0.4 * u_energy);
        col += lc * 0.5 * smoothstep(0.022, 0.006, length(uv - e));
    }

    // ---------- perspective grid floor (branchless; derivatives stay uniform) ----------
    float y = horizon - uv.y;              // >0 on the floor
    float ys = max(y, 1e-4);
    float xw = uv.x / ys;
    float zline = abs(fract(0.45 / ys - t * (1.5 + 3.0 * u_energy)) - 0.5);
    float xline = abs(fract(xw * 0.28) - 0.5);
    float gw = fwidth(0.45 / ys) + fwidth(xw * 0.28) + 1e-4;
    // thin neon lines (sharp falloff, fwidth-antialiased near the horizon)
    float az = 1.0 - 2.0 * zline, ax = 1.0 - 2.0 * xline;
    float aa = clamp(0.5 + gw * 60.0, 1.5, 14.0);
    float grid = pow(max(az, 0.0), aa) + pow(max(ax, 0.0), aa);
    float floorMask = step(0.0, y);
    float fade = exp(-max(y, 0.0) * 2.4) * floorMask;
    vec3 gc = mix(vec3(0.10, 0.9, 0.9), vec3(0.9, 0.15, 0.7),
                  0.5 + 0.5 * sin(xw * 0.15 + t * 0.4));
    col += grid * fade * gc * (0.35 + 0.5 * u_energy + 0.6 * pulse) * 0.7;
    // haze band at the horizon
    float haze = exp(-max(y, 0.0) * 6.0) * (0.35 + 0.5 * fbm(vec2(uv.x * 3.0 + t * 0.15, y * 4.0)));
    col += haze * vec3(0.5, 0.25, 0.8) * (0.25 + 0.6 * bass) * floorMask;

    // drifting smoke in the beam zone
    float smoke = fbm(vec2(uv.x * 1.4 + t * 0.06, uv.y * 2.0 - t * 0.04));
    col += smoke * vec3(0.10, 0.06, 0.16) * 0.35 * smoothstep(horizon, 0.6, uv.y);
    // beat strobe
    col += pulse * 0.10;
    col = 1.0 - exp(-max(col, vec3(0.0)) * 1.25);  // filmic rolloff: glows keep hue
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_GLYPH = (
    FRAG_HEAD
    + """
float neon(vec2 p, float r, float w) {
    return w / (abs(length(p) - r) + w);
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;
    vec3 col = vec3(0.02, 0.012, 0.035);
    // vignette haze
    col += vec3(0.05, 0.02, 0.08) * (1.0 - length(uv) * 0.7);
    float glow = 0.45 + 0.75 * u_energy + 1.1 * pulse;
    float hue = mix(0.52, 0.85, 0.5 + 0.5 * sin(u_hue * 6.2831));  // cyan<->magenta band
    vec3 cA = hsv2rgb(vec3(hue, 0.85, 1.0));
    vec3 cB = hsv2rgb(vec3(fract(hue + 0.32), 0.85, 1.0));
    float pop = 1.0 + 0.10 * pulse + 0.04 * bass * sin(t * 7.0);
    vec2 p = uv / pop;
    float a = atan(p.y, p.x);

    // outer dashed ring
    float dash = step(0.55, fract(a * 5.73 + t * 0.25));  // 36 dashes
    col += neon(p, 0.44, 0.004) * dash * cA * glow;
    // thin double rings
    col += neon(p, 0.40, 0.0025) * cB * glow * 0.8;
    col += neon(p, 0.385, 0.0025) * cB * glow * 0.8;
    // tick ring
    float ticks = step(0.72, fract(a * 11.46 - t * 0.5));  // 72 ticks
    float tickBand = smoothstep(0.012, 0.0, abs(length(p) - 0.32));
    col += tickBand * ticks * cA * glow;
    // hexagram (two counter-rotating triangles)
    for (int i = 0; i < 2; i++) {
        float fi = float(i);
        float rot = t * (0.18 + 0.3 * fi) * (1.0 + 2.0 * u_high) + fi * 1.0472;
        float tri = 9.9;
        for (int s = 0; s < 3; s++) {
            float aa = rot + 6.2831 * float(s) / 3.0;
            vec2 v0 = 0.26 * vec2(cos(aa), sin(aa));
            vec2 v1 = 0.26 * vec2(cos(aa + 2.0944), sin(aa + 2.0944));
            vec2 ba = v1 - v0, pa = p - v0;
            float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
            tri = min(tri, length(pa - ba * h));
        }
        col += (0.006 / (tri + 0.006)) * mix(cA, cB, fi) * glow;
    }
    // inner rune squares
    float squares = step(0.6, fract(a * 1.910 + t * 0.8)) * smoothstep(0.03, 0.0, abs(length(p) - 0.16));
    col += squares * cB * glow;
    // core
    float core = 0.02 + 0.045 * pulse;
    col += cA * (0.06 / (length(p) + 0.06)) * (0.5 + 1.6 * pulse);
    col += vec3(1.0) * smoothstep(core, core * 0.4, length(p)) * (0.6 + 0.8 * pulse);
    // shockwave riding the pulse decay
    float ringR = mix(0.75, 0.10, clamp(pulse, 0.0, 1.0));
    col += neon(p, ringR, 0.010) * cB * pulse * 0.8;
    // rising sparks
    vec2 sp = uv * 2.2 + vec2(0.0, -t * 0.8);
    vec2 sc = floor(sp);
    float sr = hash(sc + 5.0);
    vec2 sm = fract(sp) - 0.5;
    col += step(0.90, sr) * smoothstep(0.06, 0.0, length(sm))
         * (0.3 + 0.7 * sin(fract(t + sr) * 6.2831)) * cA * 0.8;
    // high-frequency flicker
    col *= 0.92 + 0.14 * u_high * sin(t * 37.0);
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_VHS = (
    FRAG_HEAD
    + """
float smiley(vec2 uv) {
    // neon outline smiley: head ring, dot eyes, big D grin (peak-normalized)
    float g = 0.020 / (abs(length(uv) - 0.30) + 0.014);
    g += 0.010 / (abs(length(uv - vec2(-0.11, 0.09)) - 0.035) + 0.014)
       + 0.010 / (abs(length(uv - vec2(0.11, 0.09)) - 0.035) + 0.014);
    float grin = 0.010 / (abs(length((uv - vec2(0.0, -0.02)) * vec2(1.0, 0.85)) - 0.16) + 0.014);
    g += grin * step(uv.y, -0.02);  // keep lower arc -> D-shaped smile
    return g;
}
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;

    // horizontal tearing on beat: row-quantized x-shifts
    float row = floor(uv.y * 46.0);
    float rq = floor(t * 9.0);
    float tearR = hash(vec2(row, rq));
    float tear = step(0.93, tearR) * (hash(vec2(row + 3.0, rq)) - 0.5);
    float shift = tear * (0.10 + 0.35 * pulse + 0.10 * bass);
    vec2 u2 = uv + vec2(shift, 0.0);

    // chromatic-split content sampling
    float ab = 0.004 + 0.012 * u_high + 0.010 * pulse;
    float gR = smiley(u2 + vec2(ab, 0.0));
    float gG = smiley(u2);
    float gB = smiley(u2 - vec2(ab, 0.0));
    vec3 col = vec3(0.025, 0.015, 0.04);
    col += vec3(gR, gG, gB) * vec3(1.0, 0.98, 0.55) * (0.45 + 0.5 * u_energy);

    // dim scrolling checker underlay
    float ck = mod(floor(u2.x * 7.0 + t * 0.8) + floor(u2.y * 7.0 + t * 0.35), 2.0);
    col += ck * vec3(0.045, 0.03, 0.06) * (0.5 + bass);

    // tape static
    float stat = hash(floor((u2 + t) * vec2(240.0, 190.0)));
    col += stat * 0.06 * (1.0 + 3.0 * u_high);
    // tracking bands rolling vertically
    float roll = fract(uv.y * 0.5 + t * 0.12);
    col += smoothstep(0.06, 0.0, abs(roll - 0.5) - 0.02) * 0.05;

    // scanlines + vignette
    col *= 0.72 + 0.28 * sin(uv.y * 480.0);
    col *= 1.05 - 0.5 * dot(uv, uv) * 0.55;
    // camcorder UI: corner brackets + blinking REC dot
    vec2 e = abs(uv) - vec2(u_aspect * 0.5 - 0.045, 0.5 - 0.045);
    float bracket = step(0.0, max(e.x, e.y))
                  * (smoothstep(0.018, 0.0, abs(e.x)) + smoothstep(0.018, 0.0, abs(e.y)));
    col += clamp(bracket, 0.0, 1.0) * 0.5;
    vec2 rec = uv - vec2(u_aspect * 0.5 - 0.10, 0.5 - 0.075);
    col += vec3(1.0, 0.10, 0.12) * smoothstep(0.028, 0.010, length(rec))
         * step(0.5, fract(t * 0.8));
    col += pulse * 0.10;
    col = 1.0 - exp(-max(col, vec3(0.0)) * 1.5);  // neon rolloff, no white blobs
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


class LaserCage(ShaderScene):
    name = "lasers"
    frag_src = FRAG_LASERS


class ChuuniGlyph(ShaderScene):
    name = "glyph"
    frag_src = FRAG_GLYPH


class VhsHaunt(ShaderScene):
    name = "vhs"
    frag_src = FRAG_VHS


GLYPH_LIB = """
float sdSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}
float sdBox(vec2 p, vec2 b) {
    vec2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}
// procedural kanji-ish glyph: hash-selected strokes laid out on a grid in
// an em-square. Thin, stroke-per-row -> reads as distant Japanese text.
float glyph(vec2 p, float seed) {
    float d = 1.0;
    for (int i = 0; i < 6; i++) {
        float fi = float(i);
        float h = hash(vec2(seed + 3.7 * fi, seed * 1.31 - fi));
        if (h < 0.42) {  // horizontal stroke, row i
            float yy = -0.34 + 0.68 * (fi + hash(vec2(seed, fi + 17.0))) / 6.0;
            float xa = -0.42 + 0.25 * hash(vec2(seed, fi + 19.0));
            float xb = 0.42 - 0.25 * hash(vec2(seed, fi + 23.0));
            d = min(d, max(abs(p.y - yy), max(p.x - xb, xa - p.x)));
        } else if (h < 0.76) {  // vertical stroke, column i
            float xx = -0.34 + 0.68 * (fi + hash(vec2(seed, fi + 29.0))) / 6.0;
            float ya = -0.42 + 0.25 * hash(vec2(seed, fi + 31.0));
            float yb = 0.42 - 0.25 * hash(vec2(seed, fi + 37.0));
            d = min(d, max(abs(p.x - xx), max(p.y - yb, ya - p.y)));
        } else {  // dot
            vec2 c = (vec2(hash(vec2(seed, fi + 41.0)),
                           hash(vec2(seed, fi + 43.0))) - 0.5) * 0.7;
            d = min(d, length(p - c) - 0.05);
        }
    }
    return d;
}
float shape8(vec2 p) {
    float r1 = abs(length(p - vec2(0.0, 0.24)) - 0.21);
    float r2 = abs(length(p - vec2(0.0, -0.25)) - 0.16);
    return min(r1, r2) - 0.05;
}
float shapeW(vec2 p) {
    float d = sdSeg(p, vec2(-0.36, 0.32), vec2(-0.14, -0.30));
    d = min(d, sdSeg(p, vec2(-0.14, -0.30), vec2(0.06, 0.28)));
    d = min(d, sdSeg(p, vec2(0.06, 0.28), vec2(0.34, -0.30)));
    return d - 0.05;
}
"""


FRAG_DANMAKU = (
    FRAG_HEAD
    + GLYPH_LIB
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;
    // dark hall: black up top, faint stage glow at the bottom
    vec3 col = mix(vec3(0.010, 0.010, 0.018), vec3(0.045, 0.035, 0.075),
                   pow(1.0 - v_uv.y, 1.6) * (0.5 + bass));
    col += (0.03 / (length((uv - vec2(0.0, 0.55)) * vec2(1.0, 2.2)) + 0.25))
         * vec3(0.7, 0.5, 0.9) * (0.10 + 0.22 * u_energy);

    float hot = clamp(0.35 + 1.3 * u_energy, 0.25, 1.0);
    for (int i = 0; i < 6; i++) {
        float fi = float(i);
        float yl = -0.42 + fi * 0.17;
        float lane = hash(vec2(fi, 3.0));
        float sc = 0.058 + 0.05 * lane;
        float sp = 0.10 + 0.14 * hash(vec2(fi, 9.0));
        sp *= 0.75 + 1.1 * u_energy + 0.5 * pulse;
        vec2 p = (uv - vec2(0.0, yl)) / sc;
        p.x += t * sp / sc;
        vec2 c = vec2(floor(p.x), 0.0);
        float gseed = hash(vec2(c.x * 0.37 + fi * 7.3, fi));
        if (gseed > 0.84) continue;  // word gap
        float d;
        vec3 tc = vec3(0.95);
        float hueSel = hash(vec2(fi, 5.0));
        if (hueSel < 0.12) tc = vec3(1.0, 0.55, 0.75);   // idol pink
        else if (hueSel < 0.24) tc = vec3(0.45, 0.95, 1.0);  // cyan
        else if (hueSel < 0.30) tc = vec3(1.0, 0.85, 0.35);  // gold
        float kind = hash(vec2(fi, 13.0));
        if (kind < 0.15) {
            d = shape8(fract(p.x) - 0.5 + vec2(0.0, p.y));
            tc = vec3(1.0, 0.85, 0.35);
        } else {
            d = glyph(fract(p.x) - 0.5 + vec2(0.0, p.y), gseed * 97.0);
        }
        float m = smoothstep(0.05, 0.012, d)
                * smoothstep(sc * 1.4, sc * 0.85, abs(uv.y - yl));
        float a = step(gseed, hot) * 0.9;
        // new comments flash on the beat
        a *= 0.75 + 0.6 * pulse * step(0.5, hash(vec2(c.x, floor(t * 2.0))));
        col = mix(col, tc, clamp(m * a, 0.0, 1.0));
    }

    // center 888888 burst on the beat
    vec2 pc = uv / 0.11;
    float e8 = 1.0;
    for (int k = 0; k < 6; k++) {
        vec2 q = pc - vec2(float(k) - 2.5, 0.0);
        e8 = min(e8, shape8(q));
    }
    col += vec3(1.0, 0.85, 0.35) * smoothstep(0.1, -0.1, e8) * step(0.55, pulse) * 0.9;
    // w cluster near the top
    vec2 pw = (uv - vec2(0.52, 0.30)) / 0.05;
    float wsh = 1.0;
    for (int k = 0; k < 3; k++) {
        wsh = min(wsh, shapeW(pw - vec2(float(k) * 0.95 - 0.95, 0.0)));
    }
    col += vec3(1.0) * smoothstep(0.1, -0.1, wsh) * step(0.35, bass) * 0.55;

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_SPELLCARD = (
    FRAG_HEAD
    + GLYPH_LIB
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse;
    float bt = floor(t);
    float local = fract(t);

    // ---------- crimson card backdrop ----------
    float r = length(uv);
    vec3 col = mix(vec3(0.13, 0.015, 0.04), vec3(0.015, 0.0, 0.01), smoothstep(0.2, 0.9, r));
    float a0 = atan(uv.y, uv.x);
    col += step(0.7, fract(a0 * 1.91 + t * 0.04)) * 0.020;  // slow dark rays
    // flying card streak (section marker)
    float cx = 2.3 - 2.9 * fract(t * 0.11);
    float card = sdBox((uv - vec2(cx, -0.40)) * vec2(1.0, 1.0), vec2(0.30, 0.06));
    col = mix(col, vec3(0.22, 0.02, 0.06), smoothstep(0.01, -0.01, card));
    col += vec3(1.0, 0.8, 0.7) * smoothstep(0.0, -0.02, card) * 0.25;
    float cg = glyph((uv - vec2(cx + 0.12, -0.40)) * 9.0, 42.0);
    col += vec3(1.0) * smoothstep(0.06, 0.02, cg) * smoothstep(0.01, -0.01, card + 0.02) * 0.7;

    // ---------- the spell card title ----------
    float pop = 1.0 + 0.07 * pulse;
    vec2 p = uv / pop;
    float appear = smoothstep(0.0, 0.22, local);
    float jit = step(0.8, hash(vec2(bt, floor(uv.y * 90.0)))) * 0.012;
    p.x += jit;

    // 《 》: double chevron per side, sized to hug the title
    float bk = 9.9;
    for (int s = 0; s < 2; s++) {
        float sx = (s == 0) ? 1.0 : -1.0;
        bk = min(bk, sdSeg(p, sx * vec2(0.46, 0.30), sx * vec2(0.30, 0.02)));
        bk = min(bk, sdSeg(p, sx * vec2(0.30, 0.02), sx * vec2(0.46, -0.26)));
        bk = min(bk, sdSeg(p, sx * vec2(0.41, 0.22), sx * vec2(0.28, 0.02)));
        bk = min(bk, sdSeg(p, sx * vec2(0.28, 0.02), sx * vec2(0.41, -0.18)));
    }
    col += vec3(1.0) * smoothstep(0.012, 0.004, bk) * appear;

    // main title: 4 glyphs, rerolled every second
    vec2 g1 = (p - vec2(0.0, 0.04)) / 0.19;
    vec2 q1 = vec2(g1.x - floor(g1.x) - 0.5, g1.y - 0.5);
    float d1 = glyph(q1, hash(vec2(floor(g1.x) * 0.617, bt)) * 131.0);
    float inx = step(abs(p.x), 0.44);
    col += vec3(1.0) * smoothstep(0.06, 0.018, d1) * inx * appear;

    // furigana: tiny glyphs above the title
    vec2 g2 = (p - vec2(0.0, 0.27)) / 0.075;
    vec2 q2 = vec2(g2.x - floor(g2.x) - 0.5, g2.y - 0.5);
    float d2 = glyph(q2, hash(vec2(floor(g2.x) * 0.41 + 9.0, bt)) * 211.0);
    col += vec3(1.0, 0.85, 0.85) * smoothstep(0.08, 0.03, d2)
         * step(abs(p.x), 0.32) * appear * 0.6;

    // subtitle line below
    vec2 g3 = (p - vec2(0.0, -0.24)) / 0.12;
    vec2 q3 = vec2(g3.x - floor(g3.x) - 0.5, g3.y - 0.5);
    float d3 = glyph(q3, hash(vec2(floor(g3.x) * 0.233 + 5.0, bt * 0.5)) * 317.0);
    col += vec3(0.95, 0.75, 0.75) * smoothstep(0.07, 0.02, d3)
         * step(abs(p.x), 0.50) * appear * 0.85;

    // crimson rim, beat pulse
    col += vec3(0.9, 0.15, 0.25) * (0.004 / (abs(r - 0.52) + 0.004)) * (0.25 + 0.9 * pulse);
    col *= 1.05 - 0.6 * smoothstep(0.5, 1.1, r);  // vignette
    col *= 0.96 + 0.06 * hash(floor(uv * 300.0) + floor(t * 24.0));  // grain
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_PENLIGHT = (
    FRAG_HEAD
    + GLYPH_LIB
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse, bass = u_bass;
    // hall dark, stage glow from above
    vec3 col = mix(vec3(0.008, 0.008, 0.016), vec3(0.03, 0.025, 0.05),
                   pow(1.0 - v_uv.y, 1.8) + 0.35 * bass);
    col += (0.05 / (length((uv - vec2(0.0, 0.7)) * vec2(1.0, 1.6)) + 0.35))
         * vec3(0.6, 0.45, 0.9) * (0.12 + 0.3 * u_energy);

    // ---------- penlight sea, four depth rows ----------
    for (int row = 0; row < 4; row++) {
        float fr = float(row);
        float yb = -0.12 - fr * 0.085;
        float sc = 1.0 - fr * 0.14;
        for (int col_i = 0; col_i < 14; col_i++) {
            float fc = float(col_i);
            vec2 seedv = vec2(fc + 1.7, fr * 13.0 + 2.0);
            float x0 = (-1.45 + 0.225 * fc + 0.07 * hash(seedv)) * 1.18;
            float sway = 0.35 * sin(t * 2.2 + fc * 0.9 + fr * 2.1);
            sway += 0.25 * pulse * sin(fc * 3.0 + fr);
            vec2 base = vec2(x0 * sc, yb);
            vec2 top = base + vec2(sway * 0.11, (0.11 + 0.03 * hash(seedv + 4.0)) * sc)
                     + vec2(0.0, pulse * 0.035 * hash(seedv + 8.0));
            float shaft = sdSeg(uv, base, top) - 0.005 * sc;
            col = mix(col, vec3(0.10), smoothstep(0.0, -0.003, shaft));
            // tip glow: solid colors or rainbow-mode
            float mode = hash(seedv + 21.0);
            vec3 pc = hsv2rgb(vec3(0.9, 0.6, 1.0));
            if (mode < 0.2) pc = vec3(1.0, 0.5, 0.7);
            else if (mode < 0.4) pc = vec3(0.4, 0.95, 1.0);
            else if (mode < 0.5) pc = vec3(1.0, 0.85, 0.35);
            else if (mode < 0.6) pc = vec3(0.6, 1.0, 0.5);
            else pc = hsv2rgb(vec3(fract(t * 0.45 + hash(seedv + 33.0)), 0.85, 1.0));
            float tip = length(uv - top);
            float br = (0.8 + 1.2 * pulse) * sc;
            col += pc * 0.0045 / (tip + 0.020) * br;
            col += pc * smoothstep(0.010 * sc, 0.004, tip) * br;
        }
    }

    // ---------- crowd silhouette ----------
    vec2 sp = vec2(uv.x * 7.0, 0.0);
    float ci = floor(sp.x);
    float hx = (fract(sp.x) - 0.5) * 0.20;
    float head = length(vec2(hx, (uv.y + 0.295 + 0.03 * hash(vec2(ci, 1.0))) * 2.4)) - 0.38;
    float shoulders = uv.y - (-0.40 + 0.03 * hash(vec2(ci, 2.0)));
    float sil = min(head, shoulders);
    float jump = pulse * 0.02 * hash(vec2(ci, 3.0));
    sil = smoothstep(0.004, -0.004, sil + jump);
    col = mix(col, vec3(0.005), sil * 0.92);

    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


FRAG_MIXCD = (
    FRAG_HEAD
    + GLYPH_LIB
    + """
void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_aspect, 1.0);
    float t = u_time, pulse = u_pulse;
    // ---------- paper jacket ----------
    vec2 sp = (uv - vec2(0.02, 0.0)) * vec2(1.35, 1.0);  // slight crop like a sleeve
    vec3 paper = mix(vec3(0.94, 0.93, 0.90), vec3(0.80, 0.78, 0.73),
                     0.4 + 0.6 * fbm(uv * 2.2 + 3.0));
    vec3 col = paper * (0.96 + 0.04 * sin(uv.y * 40.0));
    col *= 0.92 + 0.10 * fbm(uv * 6.0 - t * 0.05);  // grain

    // ---------- diagonal magenta tape + marker title ----------
    float ta = -0.35;
    vec2 tp = vec2(cos(ta) * uv.x + sin(ta) * uv.y,
                   -sin(ta) * uv.x + cos(ta) * uv.y);
    float tape = smoothstep(0.055, 0.05, abs(tp.y - 0.30));
    col = mix(col, vec3(0.92, 0.15, 0.55), tape * 0.9);
    // marker title: small glyph run along the tape
    vec2 tg0 = (tp - vec2(-0.30, 0.30)) / 0.075;
    vec2 tgc = vec2(tg0.x - floor(tg0.x) - 0.5, tg0.y - 0.5);
    float tg = glyph(tgc, hash(vec2(floor(tg0.x) * 1.7, 66.0)) * 151.0);
    col = mix(col, vec3(0.05), smoothstep(0.06, 0.02, tg)
            * step(abs(tg0.y), 0.6) * tape);

    // ---------- tracklist sheet ----------
    float sheet = sdBox(uv - vec2(0.0, -0.14), vec2(0.44, 0.30));
    col = mix(col, vec3(0.98, 0.97, 0.95), smoothstep(0.01, -0.01, sheet));
    float bt = floor(t * 0.5);
    // highlight band sweeping the rows on the beat
    float row = floor((0.14 - uv.y) * 7.0);
    float act = step(2.5, mod(bt + row, 6.0));
    col = mix(col, vec3(1.0, 0.85, 0.2), act * smoothstep(0.01, -0.01, sheet)
                * step(0.4, pulse) * 0.65);
    for (int i = 0; i < 6; i++) {
        float fi = float(i);
        float ry = 0.0 - fi * 0.088;
        // track number: two small squares
        col = mix(col, vec3(0.1), smoothstep(0.004, 0.0,
                abs(sdBox(uv - vec2(-0.37, ry), vec2(0.008, 0.011)))));
        col = mix(col, vec3(0.1), smoothstep(0.004, 0.0,
                abs(sdBox(uv - vec2(-0.345, ry), vec2(0.008, 0.011)))));
        // glyph text run + trailing duration
        vec2 q = (uv - vec2(-0.05, ry)) / 0.042;
        vec2 qc = vec2(q.x - floor(q.x) - 0.5, q.y - 0.5);
        float d = glyph(qc, hash(vec2(floor(q.x) * 0.71 + fi * 3.1, bt)) * 151.0);
        float inRun = step(abs(uv.x + 0.05), 0.26 + 0.2 * hash(vec2(fi, 7.0)));
        col = mix(col, vec3(0.08), smoothstep(0.055, 0.015, d)
                * step(abs(uv.y - ry), 0.020) * inRun);
        float dur = 0.008 / (abs(uv.x - 0.34) + 0.003) * step(abs(uv.y - ry), 0.012);
        col += vec3(0.1) * min(dur, 1.0) * 0.5;
    }
    // side label + price tag
    float tag = sdBox(uv - vec2(0.34, 0.34), vec2(0.11, 0.06));
    col = mix(col, vec3(1.0, 0.35, 0.2), smoothstep(0.01, -0.01, tag));
    float tgg = glyph((uv - vec2(0.34, 0.34)) * 9.0, 88.0);
    col = mix(col, vec3(1.0), smoothstep(0.06, 0.02, tgg) * smoothstep(0.01, -0.01, tag));

    // beat jitter + tape wear
    col = mix(col, 1.0 - col, pulse * 0.10);
    col = mix(col, vec3(1.0), smoothstep(0.008, 0.0, abs(uv.y - 0.05 - 0.3 * hash(vec2(bt, 0.5))))
            * 0.25 * step(0.7, hash(vec2(bt, 1.5))));  // tape wrinkle flash
    frag_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""
)


class DanmakuStorm(ShaderScene):
    name = "danmaku"
    frag_src = FRAG_DANMAKU


class SpellCard(ShaderScene):
    name = "spellcard"
    frag_src = FRAG_SPELLCARD


class PenlightSea(ShaderScene):
    name = "penlight"
    frag_src = FRAG_PENLIGHT


class MixcdJacket(ShaderScene):
    name = "mixcd"
    frag_src = FRAG_MIXCD


class SakuraDrift(ShaderScene):
    name = "sakura"
    frag_src = FRAG_SAKURA


class SoapBubbles(ShaderScene):
    name = "bubbles"
    frag_src = FRAG_BUBBLES


class Gearworks(ShaderScene):
    name = "gears"
    frag_src = FRAG_GEARS


class SynthwaveSunset(ShaderScene):
    name = "synthwave"
    frag_src = FRAG_SYNTHWAVE


SCENES = SCENES + [Aurora, OceanCaustics, Cloudscape, MoltenLava,
                   SakuraDrift, SoapBubbles, Gearworks, SynthwaveSunset,
                   NekoCute, HeartsDrift, RainbowPastel, BobaKawaii,
                   LaserCage, ChuuniGlyph, VhsHaunt,
                   DanmakuStorm, SpellCard, PenlightSea, MixcdJacket]
