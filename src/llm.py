"""Tiny Groq client. Reads the API key from .env (never hardcoded)."""
import json
import os
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent


def _key() -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = (os.environ.get("GROQ_API_KEY") or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("No API key. Put GROQ_API_KEY=gsk_... in .env")
    return key


def ask(prompt: str, temperature: float = 0.2) -> str:
    """Send one prompt to Groq, return the text reply."""
    model = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {_key()}"},
        json={"model": model,
              "messages": [{"role": "user", "content": prompt}],
              "temperature": temperature},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def ask_json(prompt: str, temperature: float = 0.2):
    """Ask Groq and parse a JSON array/object out of the reply."""
    text = ask(prompt, temperature)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min((i for i in (text.find("["), text.find("{")) if i != -1), default=0)
        end = max(text.rfind("]"), text.rfind("}"))
        return json.loads(text[start:end + 1])
