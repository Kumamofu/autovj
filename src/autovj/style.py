"""StyleSpec: the resolved visual identity of a session.

A style is produced by one of three sources (in resolution order):
a JSON file (``--style-file``), an LLM composer (``--llm``), or the
offline mood-keyword engine (``moods.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .scenes import SCENES

VALID_SCENES = [cls.name for cls in SCENES]


@dataclass
class StyleSpec:
    name: str = "neon"
    scenes: list[str] = field(default_factory=list)  # ordered; empty = all scenes
    hue: float | None = None      # None = per-scene/palette default
    sat: float | None = None
    speed: float = 1.0            # global time scale for motion
    cadence: int = 8              # beats between auto scene switches (0 = manual)
    strobe: float = 0.0           # per-beat white flash intensity 0..1
    description: str = ""
    source: str = "default"       # default | moods | llm | file

    def clamp(self) -> "StyleSpec":
        self.scenes = [s for s in dict.fromkeys(self.scenes) if s in VALID_SCENES]
        self.speed = min(3.0, max(0.2, float(self.speed)))
        self.cadence = max(0, min(32, int(self.cadence)))
        self.strobe = min(1.0, max(0.0, float(self.strobe)))
        if self.hue is not None:
            self.hue = float(self.hue) % 1.0
        if self.sat is not None:
            self.sat = min(1.0, max(0.0, float(self.sat)))
        return self

    def scene_classes(self):
        names = self.scenes or VALID_SCENES
        by_name = {cls.name: cls for cls in SCENES}
        return [by_name[n] for n in names]

    def palette(self, base: tuple[str, float, float]) -> tuple[str, float, float]:
        sat = base[1] if self.sat is None else self.sat
        hue = base[2] if self.hue is None else self.hue
        return (self.name, sat, hue)

    @classmethod
    def from_json(cls, obj: dict, source: str = "llm") -> "StyleSpec":
        scenes = obj.get("scenes") or []
        if isinstance(scenes, str):
            scenes = [scenes]
        return cls(
            name=str(obj.get("name", "llm-style"))[:32],
            scenes=[str(s) for s in scenes],
            hue=obj.get("hue"),
            sat=obj.get("sat"),
            speed=float(obj.get("speed", 1.0)),
            cadence=int(obj.get("cadence", 8)),
            strobe=float(obj.get("strobe", 0.0)),
            description=str(obj.get("description", ""))[:160],
            source=source,
        ).clamp()

    def summary(self) -> str:
        sc = ",".join(self.scenes) if self.scenes else "all"
        return (
            f"[style:{self.source}] {self.name} | scenes={sc} | "
            f"hue={'—' if self.hue is None else f'{self.hue:.2f}'} "
            f"sat={'—' if self.sat is None else f'{self.sat:.2f}'} "
            f"speed={self.speed:.2f} cadence={self.cadence} strobe={self.strobe:.2f}"
            + (f" | {self.description}" if self.description else "")
        )
