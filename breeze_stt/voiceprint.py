"""Multi-user speaker enrollment and 1:N verification."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DATA_DIR = Path.home() / ".breeze_stt"
DEFAULT_USERS_FILE = "users.json"
SCHEMA_VERSION = 1


def normalize_embedding(embedding: Iterable[float]) -> np.ndarray:
    """Return an L2-normalized float32 embedding.

    Args:
        embedding: Raw speaker embedding values.

    Returns:
        A unit-length float32 vector.

    Raises:
        ValueError: If the embedding is empty or has zero norm.
    """
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if vector.size == 0 or norm <= 0:
        raise ValueError("聲紋 embedding 為空或長度為 0")
    return vector / norm


class SpeakerVerifier:
    """Wrapper around sherpa-onnx speaker embedding extraction."""

    def __init__(self, model_path: Path, num_threads: int = 1) -> None:
        """Load a sherpa-onnx speaker embedding model.

        Args:
            model_path: Path to the ONNX embedding model.
            num_threads: Inference threads.

        Raises:
            FileNotFoundError: If the model file is missing.
            RuntimeError: If sherpa-onnx is unavailable or the config is invalid.
        """
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("缺少 sherpa-onnx，請先執行 `pixi install`。") from exc

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到聲紋模型：{model_path}")

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=num_threads,
            provider="cpu",
        )
        if not config.validate():
            raise RuntimeError(f"聲紋模型設定無效：{model_path}")
        self._extractor: Any = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.dim = int(self._extractor.dim)

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Compute a normalized speaker embedding from mono audio.

        Args:
            samples: Audio samples.
            sample_rate: Sample rate in Hz.

        Returns:
            A unit-length speaker embedding.

        Raises:
            ValueError: If the audio is empty.
            RuntimeError: If the audio is too short for the model.
        """
        samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise ValueError("音訊為空，無法計算聲紋")

        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, samples)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise RuntimeError("音訊長度不足，無法計算聲紋")
        return normalize_embedding(self._extractor.compute(stream))


class UserStore:
    """JSON-backed user voiceprint store."""

    def __init__(self, path: Path | None = None) -> None:
        """Load or create a JSON-backed user store.

        Args:
            path: Optional store path; defaults to ``~/.breeze_stt/users.json``.
        """
        self.path = Path(path) if path else DEFAULT_DATA_DIR / DEFAULT_USERS_FILE
        self._data: dict[str, Any] = {"version": SCHEMA_VERSION, "users": {}}
        self.load()

    def load(self) -> None:
        """Load users from disk.

        Raises:
            ValueError: If the JSON schema is invalid.
        """
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if (
            not isinstance(data, dict)
            or data.get("version") != SCHEMA_VERSION
            or not isinstance(data.get("users"), dict)
        ):
            raise ValueError(f"使用者資料格式錯誤：{self.path}")
        self._data = data

    def save(self) -> None:
        """Atomically write the user store to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self._data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, self.path)

    @property
    def users(self) -> dict[str, Any]:
        """Return the raw user records keyed by user name."""
        return self._data["users"]

    def add(
        self,
        user: str,
        embeddings: Iterable[Iterable[float]],
        threshold: float = 0.6,
        keyword: str | None = None,
    ) -> None:
        """Add or replace a user's voiceprint records.

        Args:
            user: User name.
            embeddings: One or more raw embeddings.
            threshold: Per-user verification threshold.
            keyword: Wake word key associated with this user.

        Raises:
            ValueError: If the user name, embeddings, or threshold is invalid.
        """
        user = user.strip()
        if not user:
            raise ValueError("使用者名稱不能為空")

        normalized = [normalize_embedding(item).tolist() for item in embeddings]
        if not normalized:
            raise ValueError("至少需要一個聲紋 embedding")
        dimensions = {len(item) for item in normalized}
        if len(dimensions) != 1:
            raise ValueError("同一使用者的 embedding 維度不一致")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold 必須在 0 到 1 之間")

        now = datetime.now(timezone.utc).isoformat()
        existing = self._data["users"].get(user)
        self._data["users"][user] = {
            "embeddings": normalized,
            "threshold": float(threshold),
            "keyword": keyword,
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
        }
        self.save()

    def remove(self, user: str) -> bool:
        """Remove a user, returning whether it existed."""
        if user not in self._data["users"]:
            return False
        del self._data["users"][user]
        self.save()
        return True

    def scores(self, embedding: np.ndarray) -> dict[str, float]:
        """Return the best cosine score for each enrolled user."""
        vector = normalize_embedding(embedding)
        result: dict[str, float] = {}
        for user, record in self._data["users"].items():
            vectors = [normalize_embedding(item) for item in record.get("embeddings", [])]
            if not vectors:
                continue
            result[user] = max(float(np.dot(vector, item)) for item in vectors)
        return result

    def identify(
        self,
        embedding: np.ndarray,
        threshold: float | None = None,
        margin: float = 0.1,
    ) -> tuple[str | None, float, dict[str, float]]:
        """Return the best user when score and margin checks pass.

        ``threshold=None`` uses the best candidate's stored threshold; this
        lets each enrolled user keep an individually calibrated value.
        """
        scores = self.scores(embedding)
        if not scores:
            return None, 0.0, {}

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_user, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        if threshold is None:
            effective_threshold = float(self._data["users"][best_user].get("threshold", 0.6))
        else:
            effective_threshold = float(threshold)
        accepted = best_score >= effective_threshold and (
            len(ranked) == 1 or best_score - second_score >= margin
        )
        return (best_user if accepted else None), best_score, scores
