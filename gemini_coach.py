"""
gemini_coach.py — Gemini Vision pose coaching + scene analysis via the free Google AI Studio API.

Sends camera frames to Gemini Flash for two purposes:
  1. analyze_frame()  — Returns a concise pose coaching tip (max 12 words).
  2. analyze_scene()  — Returns a JSON dict describing the scene
                        {"scene": "beach", "people": "couple", "vibe": "romantic"}
                        Used to dynamically pick pose categories for the carousel.

A shared 5-second cooldown between coaching calls keeps usage within the free-tier
15 RPM limit.  Scene analysis uses a separate, lower-frequency cooldown (10 s).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# ── Pose coaching ──────────────────────────────────────────────────────────────
_COACHING_PROMPT = (
    "You are an expert photography pose coach. "
    "Analyze this camera frame and provide ONE concise pose tip (max 12 words). "
    "Focus on body angle, head tilt, hand placement, posture, or expression. "
    "Be specific and actionable. "
    "Examples: 'Tilt chin down slightly for a flattering angle', "
    "'Relax your shoulders, they look tense', 'Great pose! Hold still.' "
    "If the pose looks good, say so. "
    "Do NOT mention image quality, lighting, or camera settings."
)

# ── Scene analysis ─────────────────────────────────────────────────────────────
_SCENE_PROMPT = (
    "Analyze this camera frame and respond ONLY with a JSON object on one line. "
    "Identify: the background scene, number of people, and overall vibe. "
    'Use this exact format: {"scene": "<scene>", "people": "<solo|couple|group>", "vibe": "<vibe>"} '
    "Scene examples: beach, park, mountains, urban street, indoor home, studio, cafe, forest, rooftop, sunset field. "
    "Vibe examples: romantic, fun, casual, professional, adventurous, elegant, moody. "
    "If no people are visible, still classify the scene. "
    "Return ONLY the JSON, nothing else."
)

_COACHING_COOLDOWN = 5.0    # seconds between coaching tips
_SCENE_COOLDOWN    = 10.0   # seconds between scene analyses


class GeminiCoach:
    """Wraps the Gemini Flash model for real-time pose coaching and scene analysis.

    Parameters
    ----------
    api_key : str
        A valid API key from Google AI Studio (https://aistudio.google.com).
    """

    def __init__(self, api_key: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._coaching_last: float = 0.0
        self._scene_last: float = 0.0
        self._coaching_lock = asyncio.Lock()
        self._scene_lock    = asyncio.Lock()
        logger.info("GeminiCoach initialised (model: gemini-flash-latest)")

    # ── Public API ──────────────────────────────────────────────────────────────

    async def analyze_frame(self, frame_bytes: bytes) -> str | None:
        """Send a JPEG frame to Gemini and return a one-line coaching tip.

        Returns ``None`` if the cooldown has not elapsed, or if the API call fails.
        """
        async with self._coaching_lock:
            now = time.monotonic()
            if now - self._coaching_last < _COACHING_COOLDOWN:
                return None
            self._coaching_last = now

        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, self._call_gemini, frame_bytes, _COACHING_PROMPT
            )
        except Exception:
            logger.exception("Gemini coaching call failed")
            return None

    async def analyze_scene(self, frame_bytes: bytes) -> dict | None:
        """Analyze the scene in the camera frame and return a context dict.

        Returns a dict like::

            {"scene": "beach", "people": "couple", "vibe": "romantic"}

        or ``None`` if the cooldown has not elapsed / the API call fails.
        """
        async with self._scene_lock:
            now = time.monotonic()
            if now - self._scene_last < _SCENE_COOLDOWN:
                return None
            self._scene_last = now

        try:
            loop = asyncio.get_running_loop()
            raw = await loop.run_in_executor(
                None, self._call_gemini, frame_bytes, _SCENE_PROMPT
            )
            if not raw:
                return None
            # Strip markdown fences if present
            raw = raw.strip().strip("```json").strip("```").strip()
            ctx = json.loads(raw)
            logger.info("Scene context: %s", ctx)
            return ctx
        except (json.JSONDecodeError, Exception):
            logger.exception("Scene analysis failed")
            return None

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _call_gemini(self, frame_bytes: bytes, prompt: str) -> str | None:
        """Synchronous Gemini call (intended to run in a thread executor)."""
        image_part = types.Part.from_bytes(
            data=frame_bytes,
            mime_type="image/jpeg",
        )
        response = self._client.models.generate_content(
            model="gemini-flash-latest",
            contents=[prompt, image_part],
        )
        text = response.text.strip() if response.text else None
        if text:
            logger.debug("Gemini response: %s", text)
        return text
