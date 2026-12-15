"""Crossfade compositor: mix two offscreen scene renders.

Used by the windowed app for smooth scene transitions (hard cuts look
amateur on a wall). The math is headless-testable with a standalone GL
context — see ``mix`` semantics below.
"""

from __future__ import annotations

import moderngl as mgl

_VS = """
#version 330
out vec2 v_uv;
void main(){
    vec2 p[3] = vec2[3](vec2(-1.,-1.), vec2(3.,-1.), vec2(-1.,3.));
    vec2 q = p[gl_VertexID];
    v_uv = q * 0.5 + 0.5;
    gl_Position = vec4(q, 0.0, 1.0);
}"""

_FS = """
#version 330
in vec2 v_uv;
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform float u_mix;
out vec4 frag_color;
void main(){
    frag_color = mix(texture(u_a, v_uv), texture(u_b, v_uv), u_mix);
}"""


class Crossfade:
    """Full-screen two-texture mixer rendered to the active framebuffer.

    ``mix(tex_a, tex_b, alpha)`` with alpha 0 == pure A, 1 == pure B.
    Draw with blending disabled (opaque result); caller re-enables after.
    """

    def __init__(self, ctx: mgl.Context):
        self.ctx = ctx
        self._prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self._prog["u_a"].value = 0
        self._prog["u_b"].value = 1
        self._vao = ctx.vertex_array(self._prog, [])

    def mix(self, tex_a: mgl.Texture, tex_b: mgl.Texture, alpha: float) -> None:
        alpha = 0.0 if alpha != alpha else min(max(alpha, 0.0), 1.0)  # NaN-safe
        # smoothstep easing for a natural VJ fade
        t = alpha * alpha * (3.0 - 2.0 * alpha)
        self._prog["u_mix"].value = float(t)
        tex_a.use(0)
        tex_b.use(1)
        self._vao.render(mgl.TRIANGLES, 3)


class OffscreenPair:
    """Two render targets at the same size, recreated on resize."""

    def __init__(self, ctx: mgl.Context):
        self.ctx = ctx
        self.size = (0, 0)
        self.fbos: list[mgl.Framebuffer] = []

    def ensure(self, width: int, height: int) -> list[mgl.Framebuffer]:
        if self.size != (width, height) or not self.fbos:
            for fb in self.fbos:
                fb.release()
            self.fbos = [
                self.ctx.framebuffer(color_attachments=[self.ctx.texture((width, height), 4)])
                for _ in range(2)
            ]
            self.size = (width, height)
        return self.fbos

    def release(self) -> None:
        for fb in self.fbos:
            try:
                fb.release()
            except Exception:
                pass
        self.fbos = []
