"""TTS provider abstraction. Adding a new implementation (e.g. tts/sbv2.py wiring up
Style-Bert-VITS2) is enough to plug it in; the pipeline and the output writer need no changes."""
from __future__ import annotations

from typing import Optional, Protocol


class TTSProvider(Protocol):
    name: str
    enabled: bool        # when False the pipeline skips synthesis (used by the stub placeholder)
    ext: str             # output file extension, e.g. ".wav"
    mime: str            # MIME type for upload, e.g. "audio/wav"

    def synthesize(self, text_ja: str, out_path: str,
                   voice: Optional[str] = None, *,
                   style: Optional[str] = None,
                   model_name: Optional[str] = None,
                   style_weight: Optional[float] = None,
                   sdp_ratio: Optional[float] = None) -> Optional[str]:
        """Synthesize Japanese into audio, write it to out_path, and return the path; return None when not enabled.
        style=emotion, model_name=voice, style_weight=emotion intensity, sdp_ratio=intonation/variation,
        passed in by the caller per role (narration/dialogue); when None, each implementation uses its own defaults."""
        ...
