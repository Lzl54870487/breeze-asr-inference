"""Breeze ASR 25 inference via faster-whisper."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

CT2_MODEL_ID = "SoybeanMilk/faster-whisper-Breeze-ASR-25"


def clean_transcript(text: str) -> str:
    """Trim whitespace and drop empty lines without inserting spaces in Chinese."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()


class AsrEngine:
    """Lazy Breeze ASR 25 wrapper with CUDA -> CPU fallback."""

    def __init__(
        self,
        compute_type: str = "float16",
        cpu_threads: int = 4,
        beam_size: int = 5,
        language: str = "zh",
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> None:
        """Configure inference without loading the model immediately.

        Args:
            compute_type: ``float16``, ``int8_float16`` or ``int8``.
            cpu_threads: Threads used by the CPU fallback.
            beam_size: Beam-search width passed to faster-whisper.
            language: Whisper language code.
            initial_prompt: Optional domain/context prompt.
            hotwords: Optional space-separated domain terms.

        Raises:
            ValueError: If an argument is outside its supported range.
        """
        if compute_type not in {"float16", "int8_float16", "int8"}:
            raise ValueError(f"不支援的 compute_type：{compute_type}")
        if cpu_threads < 1:
            raise ValueError("cpu_threads 必須大於 0")
        if beam_size < 1:
            raise ValueError("beam_size 必須大於 0")

        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.language = language
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords
        self._model = None

    @property
    def loaded(self) -> bool:
        """Return whether the underlying Whisper model is loaded."""
        return self._model is not None

    def load(self) -> Any:
        """Load Breeze ASR 25, falling back from CUDA to CPU if necessary.

        Returns:
            The loaded faster-whisper model.
        """
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "缺少 faster-whisper，請先執行 `pixi install` 或 `pip install -e .`。"
            ) from exc

        try:
            self._model = WhisperModel(
                CT2_MODEL_ID,
                device="cuda",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        except Exception as exc:
            print(f"  CUDA 無法使用（{exc}），回退至 CPU (int8)", file=sys.stderr)
            self._model = WhisperModel(
                CT2_MODEL_ID,
                device="cpu",
                compute_type="int8",
                cpu_threads=self.cpu_threads,
            )
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe mono audio with Breeze ASR 25.

        Args:
            audio: 16 kHz (or model-compatible) float32 samples.

        Returns:
            Cleaned transcript text; empty input returns an empty string.
        """
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""

        model = self.load()
        options = {}
        if self.initial_prompt:
            options["initial_prompt"] = self.initial_prompt
        if self.hotwords:
            options["hotwords"] = self.hotwords

        segments, _info = model.transcribe(
            samples,
            beam_size=self.beam_size,
            language=self.language,
            condition_on_previous_text=False,
            **options,
        )
        return clean_transcript("".join(segment.text for segment in segments))
