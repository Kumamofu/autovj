"""NDI output (optional extra: ``pip install 'autovj[ndi]'``).

Sends every rendered frame as a network video source. In OBS add an
**NDI Screen Capture Source** (free NDI Tools plugin) and pick
``AUTOVJ (YOUR-HOST)`` — no window capture, no BlackHole, no colorspace
round-trip: raw RGBA frames over the LAN.

The import of ``NDIlib`` is deferred so the core package keeps working
without the NDI runtime installed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class NdiSender:
    """Thin wrapper around the ndi-python low-level send API."""

    def __init__(self, name: str = "autovj", fps: int = 60):
        try:
            import NDIlib as ndi
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "NDI output needs the optional dependency: "
                "pip install 'autovj[ndi]'"
            ) from exc
        self._ndi = ndi
        settings = ndi.SendCreate()
        settings.ndi_name = name
        self._sender = ndi.send_create(settings)
        if self._sender is None:  # pragma: no cover
            raise RuntimeError("NDI send_create failed (runtime not available?)")
        self._frame = ndi.VideoFrameV2()
        self._frame.FourCC = ndi.FOURCC_VIDEO_TYPE_RGBA
        self._frame.frame_format_type = ndi.FRAME_FORMAT_TYPE_PROGRESSIVE
        self._frame.frame_rate_N = fps
        self._frame.frame_rate_D = 1
        self._frame.picture_aspect_ratio = 0.0  # square pixels
        self._frame.timecode = ndi.SEND_TIMECODE_SYNTHESIZE
        self.name = name

    def send_rgba(self, width: int, height: int, buffer: bytes) -> None:
        """Send one RGBA8 frame read back from the GL framebuffer.

        GL rows arrive bottom-up; NDI expects top-down, so flip here.
        """
        ndi = self._ndi
        arr = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
        f = self._frame
        f.xres, f.yres = width, height
        f.line_stride_in_bytes = width * 4
        f.timestamp = -100  # NDIlib_send_timecode_synthesize
        f.data = np.ascontiguousarray(arr[::-1])
        ndi.send_send_video_async_v2(self._sender, f)

    @property
    def connections(self) -> int:
        return self._ndi.send_get_no_connections(self._sender, 0)

    def close(self) -> None:
        try:
            self._ndi.send_destroy(self._sender)
        except Exception:  # pragma: no cover - best effort teardown
            pass


def probe(frames: int = 120, width: int = 640, height: int = 360, fps: int = 60) -> bool:
    """Send a moving gradient for ~2 s and report loopback health.

    Discovers the stream through NDI Find and receives it back on this
    machine, so a True return proves discovery + transport both work.
    """
    import time

    try:
        import NDIlib as ndi
    except ImportError:
        print("[ndi] NDIlib not installed: pip install 'autovj[ndi]'")
        return False

    sender = NdiSender(name="autovj-probe", fps=fps)
    find = ndi.find_create_v2()
    ndi.find_wait_for_sources(find, 3000)
    target = None
    for _ in range(20):
        for src in ndi.find_get_current_sources(find) or []:
            if "autovj-probe" in str(src.ndi_name):
                target = src
                break
        if target:
            break
        time.sleep(0.2)
    print(f"[ndi] discovered: {target.ndi_name if target else 'NOT FOUND'}")
    if target is None:
        sender.close()
        ndi.find_destroy(find)
        return False

    receiver = ndi.recv_create_v3()
    ndi.recv_connect(receiver, target)

    y, x = np.mgrid[0:height, 0:width].astype(np.uint8)
    base = np.dstack([x, y, np.full((height, width), 128, np.uint8),
                      np.full((height, width), 255, np.uint8)])
    got: Optional[int] = 0
    for i in range(frames):
        buf = np.roll(base, i, axis=1).tobytes()
        sender.send_rgba(width, height, buf)
        time.sleep(0.008)
        res = ndi.recv_capture_v2(receiver, 4, True, False, False)
        if res is not None:
            ftype, video = res[0], res[1]
            if ftype == ndi.FRAME_TYPE_VIDEO and video is not None:
                got += 1
                ndi.recv_free_video_v2(receiver, video)
    print(f"[ndi] loopback: {got}/{frames} video frames received back")
    ndi.find_destroy(find)
    ndi.recv_destroy(receiver)
    sender.close()
    return bool(got)
