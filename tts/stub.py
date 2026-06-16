"""Placeholder TTS provider (TTS_PROVIDER=stub): synthesizes nothing.

The ready local TTS implementation is tts/sbv2.py (Style-Bert-VITS2). Set
TTS_PROVIDER=sbv2 in .env to enable it: the pipeline then synthesizes a WAV per
sentence and writes it next to the translated text (see cot/pipeline.py).
"""
from __future__ import annotations

from typing import Optional


class StubTTS:
    name = "stub"
    enabled = False
    ext = ".wav"
    mime = "audio/wav"

    def synthesize(self, text_ja: str, out_path: str,
                   voice: Optional[str] = None, *,
                   style: Optional[str] = None,
                   model_name: Optional[str] = None,
                   style_weight: Optional[float] = None,
                   sdp_ratio: Optional[float] = None) -> Optional[str]:
        return None


def get_tts(provider: str):
    if provider == "stub":
        return StubTTS()
    if provider == "sbv2":
        from tts.sbv2 import StyleBertVITS2TTS
        return StyleBertVITS2TTS()
    raise ValueError(f"unknown TTS provider: {provider} (supported: stub | sbv2)")
