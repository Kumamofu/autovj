"""Offline mood engine: keyword/alias matching -> StyleSpec.

No network, no model — a bilingual (JP/EN) alias table scored against the
prompt. Top matches are merged into one style. This is both the fallback
and the fast path; the LLM composer is only an upgrade on top of it.
"""

from __future__ import annotations

from .style import StyleSpec

# name: triggers, scenes(prioritized), hue/sat/speed/cadence/strobe suggestions
MOODS: dict[str, dict] = {
    "neon-city": dict(triggers=["neon", "city", "urban", "tokyo", "night", "midnight", "street",
                                 "ネオン", "街", "都会", "夜", "深夜", "渋谷", "歌舞伎町", "秋葉原", "アキバ"],
                      scenes=["synthwave", "lasers", "bars", "kaleido"], hue=0.85, speed=1.2, cadence=6),
    "rain-mood": dict(triggers=["rain", "rainy", "drizzle", "wet", "amap", "雨", "しずく", "梅雨"],
                      scenes=["caustics", "clouds", "scope", "aurora"], hue=0.55, sat=0.5, speed=0.8, cadence=10),
    "ocean": dict(triggers=["ocean", "sea", "wave", "water", "underwater", "beach", "海", "波", "水", "夏休み"],
                  scenes=["caustics", "bubbles", "clouds", "scope"], hue=0.50, speed=0.8, cadence=10),
    "fireworks": dict(triggers=["firework", "fireworks", "festival", "summer", "花火", "祭", "縁日"],
                      scenes=["kaleido", "bubbles", "bars", "sakura"], hue=0.05, speed=1.5, cadence=4, strobe=0.3),
    "sakura-spring": dict(triggers=["sakura", "cherry", "spring", "bloom", "桜", "春", "卒業", "入学"],
                          scenes=["sakura", "bubbles", "clouds", "aurora"], hue=0.93, sat=0.4, speed=0.9, cadence=8),
    "cute": dict(triggers=["cute", "kawaii", "pastel", "idol", "magical", "girl", "pop",
                           "neko", "boba", "bubble tea", "rainbow",
                           "可愛い", "かわいい", "推し", "アイドル", "魔法", "ピンク", "お菓",
                           "猫", "タピオカ", "虹", "ハート"],
                scenes=["neko", "hearts", "boba", "rainbow", "penlight", "bubbles", "sakura", "kaleido"],
                hue=0.9, sat=0.45, speed=1.0, cadence=8),
    "club": dict(triggers=["club", "techno", "house", "edm", "rave", "dance", "drop", "アニクラ",
                           "クラブ", "ダンス", "爆音", "フェス"],
                scenes=["lasers", "bars", "glyph", "kaleido", "vhs", "synthwave"],
                hue=0.75, speed=1.6, cadence=4, strobe=0.45),
    "underground": dict(triggers=["underground", "dark club", "otaku", "chuuni", "glitch", "vhs",
                                   "retrowave", "サブカル", "オタク", "中二", "裏", "地下", "廃"],
                        scenes=["danmaku", "spellcard", "vhs", "glyph", "penlight", "lasers"],
                        hue=0.82, sat=0.85, speed=1.3, cadence=4, strobe=0.3),
    "rock": dict(triggers=["rock", "punk", "metal", "guitar", "band", "live", "ロック", "バンド", "ライヴ", "LIVE"],
                 scenes=["lava", "gears", "bars", "kaleido"], hue=0.02, speed=1.4, cadence=4, strobe=0.35),
    "industrial": dict(triggers=["industrial", "machine", "factory", "gear", "steam", "robot", "mecha",
                                 "工業", "機械", "工場", "機関", "ロボ", "鋼"],
                       scenes=["gears", "lava", "bars", "scope"], hue=0.08, sat=0.7, speed=1.1, cadence=8),
    "space": dict(triggers=["space", "star", "cosmos", "galaxy", "warp", "universe",
                            "宇宙", "星", "銀河", "夜空", "流星"],
                  scenes=["aurora", "kaleido", "caustics", "synthwave"], hue=0.65, speed=0.9, cadence=10),
    "nature": dict(triggers=["nature", "forest", "mountain", "field", "green", "morning",
                             "自然", "森", "山", "緑", "朝", "田舎"],
                   scenes=["clouds", "sakura", "aurora", "caustics"], hue=0.30, sat=0.5, speed=0.7, cadence=12),
    "winter": dict(triggers=["winter", "snow", "ice", "frozen", "xmas", "christmas",
                             "冬", "雪", "氷", "クリスマス"],
                   scenes=["aurora", "bubbles", "clouds", "scope"], hue=0.55, sat=0.35, speed=0.7, cadence=10),
    "lofi": dict(triggers=["lofi", "lo-fi", "chill", "study", "sleep", "calm", "sunset", "cafe",
                           "ぼんやり", "作業用", "寝る前", "夕暮れ", "穏やか"],
                 scenes=["clouds", "caustics", "aurora", "scope"], hue=0.08, sat=0.35, speed=0.5, cadence=16),
    "synthwave": dict(triggers=["synthwave", "retro", "80s", "vaporwave", "outrun", "miami",
                                "レトロ", "80年代", "バイブス"],
                      scenes=["synthwave", "kaleido", "bars", "gears"], hue=0.88, speed=1.2, cadence=6),
    "horror": dict(triggers=["horror", "dark", "ghost", "haunt", "zombie", "abyss",
                             "ホラー", "暗", "呪", "廃墟", "魔"],
                   scenes=["lava", "aurora", "caustics", "gears"], hue=0.0, sat=0.8, speed=0.9, cadence=6, strobe=0.2),
    "celebrate": dict(triggers=["party", "celebrate", "birthday", "wedding", "happy", "congrats",
                                "お祝い", "祝い", "パーティー", "誕生日", "記念"],
                      scenes=["bubbles", "sakura", "kaleido", "bars"], hue=0.12, speed=1.3, cadence=6, strobe=0.2),
}


def style_from_mood(name: str) -> StyleSpec:
    """Build a single-mood StyleSpec (used for live preset cycling)."""
    m = MOODS[name]
    return StyleSpec(
        name=name,
        scenes=list(m.get("scenes", [])),
        hue=m.get("hue"),
        sat=m.get("sat"),
        speed=m.get("speed", 1.0),
        cadence=m.get("cadence", 8),
        strobe=m.get("strobe", 0.0),
        description=f"preset {name}",
        source="moods",
    ).clamp()


def _score(text: str, triggers: list[str]) -> float:
    s = 0.0
    for t in triggers:
        if t and t.lower() in text:
            s += 1.0 + len(t) / 40.0  # longer aliases = more specific
    return s


def style_from_moods(prompt: str) -> StyleSpec | None:
    """Merge top-matching moods into one StyleSpec; None if nothing matched."""
    text = prompt.lower()
    scored = sorted((( _score(text, m["triggers"]), name) for name, m in MOODS.items()), reverse=True)
    top = [(sc, name) for sc, name in scored if sc > 0][:3]
    if not top:
        return None

    wsum = sum(s for s, _ in top) or 1.0
    scenes: list[str] = []
    hue = sat = speed = 0.0
    cadence = 99
    strobe = 0.0
    names = []
    for s, name in top:
        m = MOODS[name]
        w = s / wsum
        names.append(name)
        for sc in m.get("scenes", []):
            if sc not in scenes:
                scenes.append(sc)
        hue += m.get("hue", 0.5) * w
        sat += m.get("sat", 0.8) * w
        speed += m.get("speed", 1.0) * w
        cadence = min(cadence, m.get("cadence", 8))
        strobe = max(strobe, m.get("strobe", 0.0))

    return StyleSpec(
        name="+".join(names),
        scenes=scenes[:8],
        hue=hue,
        sat=sat,
        speed=speed,
        cadence=cadence,
        strobe=strobe,
        description=f"mood match: {', '.join(names)}",
        source="moods",
    ).clamp()
