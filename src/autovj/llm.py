"""LLM style composer: prompt (or song title) -> StyleSpec JSON.

Providers (no SDK deps, plain HTTP):
* ``ollama``  — local Ollama at $AUTOVJ_OLLAMA_URL (default localhost:11434)
* ``openai``  — any OpenAI-compatible chat endpoint via
                $AUTOVJ_LLM_BASE_URL + $AUTOVJ_LLM_API_KEY + $AUTOVJ_LLM_MODEL

Every failure (offline, timeout, malformed JSON, invalid scenes) returns
None so callers can fall back to the offline mood engine.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .style import VALID_SCENES, StyleSpec

SYSTEM_TMPL = """You are the style composer for autovj, an audio-reactive VJ engine.
Given a mood prompt or a song (title/artist), output ONLY a JSON object describing the visual style:
{
  "name": "short-kebab-name",
  "scenes": ["...", ...],            // ordered subset of valid scenes below
  "hue": 0.0-1.0,                    // base hue
  "sat": 0.0-1.0,                    // saturation
  "speed": 0.2-3.0,                  // motion energy
  "cadence": 2-16,                   // beats between scene switches
  "strobe": 0.0-1.0,                 // beat flash intensity
  "description": "one short sentence why"
}
Valid scenes: __SCENE_LIST__
Scene meanings:
bars=mirror spectrum bars, scope=circular oscilloscope, rings=pulse rings,
kaleido=particle kaleidoscope, aurora=aurora+stars, caustics=underwater light net,
clouds=drifting cloudscape+sun, lava=molten rock, sakura=falling cherry petals,
bubbles=iridescent soap bubbles, gears=industrial meshing gears, synthwave=retro sun+grid floor.
Reflect the song's world/temporality/lyrics mood if you know it. Answer JSON only."""


def _system_prompt() -> str:
    return SYSTEM_TMPL.replace("__SCENE_LIST__", ", ".join(VALID_SCENES))


def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _post(url: str, payload: dict, timeout: float, headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _ask_ollama(prompt: str, model: str | None, timeout: float) -> str:
    base = os.environ.get("AUTOVJ_OLLAMA_URL", "http://localhost:11434")
    model = model or os.environ.get("AUTOVJ_OLLAMA_MODEL", "gpt-oss:20b")
    data = _post(
        f"{base}/api/chat",
        {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.8},
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": prompt},
            ],
        },
        timeout,
    )
    return data.get("message", {}).get("content", "")


def _ask_openai(prompt: str, model: str | None, timeout: float) -> str:
    base = os.environ.get("AUTOVJ_LLM_BASE_URL", "").rstrip("/")
    key = os.environ.get("AUTOVJ_LLM_API_KEY", "")
    model = model or os.environ.get("AUTOVJ_LLM_MODEL", "gpt-4o-mini")
    if not base:
        raise RuntimeError("AUTOVJ_LLM_BASE_URL not set")
    data = _post(
        f"{base}/chat/completions",
        {
            "model": model,
            "temperature": 0.8,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": prompt},
            ],
        },
        timeout,
        headers={"Authorization": f"Bearer {key}"} if key else None,
    )
    return data["choices"][0]["message"]["content"]


def compose(prompt: str, provider: str = "ollama", model: str | None = None,
            timeout: float = 40.0) -> StyleSpec | None:
    """Ask an LLM for a style. Returns None on any failure (caller falls back)."""
    if provider == "song":  # convenience alias: ollama backend, song framing
        provider = "ollama"
        prompt = f"This is a song the VJ will play: {prompt}"
    try:
        if provider == "ollama":
            content = _ask_ollama(prompt, model, timeout)
        elif provider == "openai":
            content = _ask_openai(prompt, model, timeout)
        else:
            return None
        obj = _extract_json(content)
        if not obj:
            return None
        spec = StyleSpec.from_json(obj, source=f"llm:{provider}")
        if not spec.scenes:
            return None
        return spec
    except Exception as exc:  # offline/timeout/HTTP error -> fallback
        print(f"[llm] {provider} composer failed ({type(exc).__name__}: {exc}); falling back to mood engine")
        return None
