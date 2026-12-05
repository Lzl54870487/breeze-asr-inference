"""Keyword spotting and model management for the wake-word mode."""

from __future__ import annotations

import os
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

KWS_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2"
)
KWS_DIR_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
KWS_ARCHIVE_NAME = "kws-zh-en-3m.tar.bz2"
SPEAKER_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)
SPEAKER_MODEL_NAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def _default_models_dir() -> Path:
    configured = os.environ.get("BREEZE_STT_MODELS_DIR")
    if configured:
        return Path(configured).expanduser()
    local = Path.cwd() / "models"
    if local.is_dir():
        return local
    return Path.home() / ".cache" / "breeze_stt" / "models"


DEFAULT_MODELS_DIR = _default_models_dir()
DEFAULT_DATA_DIR = Path(
    os.environ.get("BREEZE_STT_DATA_DIR", Path.home() / ".breeze_stt")
).expanduser()


@dataclass(frozen=True)
class WakeWord:
    """A wake phrase and its tokenized KWS representation.

    Attributes:
        key: Stable CLI/config key.
        tokens: Space-separated KWS tokens.
        tag: Keyword tag emitted by sherpa-onnx.
        display: Human-readable phrase.
    """

    key: str
    tokens: str
    tag: str
    display: str


WAKE_WORDS: dict[str, WakeWord] = {
    "hey_breeze": WakeWord(
        key="hey_breeze",
        tokens="HH EY1 B R IY1 Z",
        tag="HEY_BREEZE",
        display="Hey Breeze",
    ),
    "ni_hao_xiaobu": WakeWord(
        key="ni_hao_xiaobu",
        tokens="n ǐ h ǎo x iǎo b ù",
        tag="NI_HAO_XIAOBU",
        display="你好小布",
    ),
    "xiao_jiang": WakeWord(
        key="xiao_jiang",
        tokens="x iǎo j iǎng x iǎo j iǎng",
        tag="XIAO_JIANG",
        display="小蔣小蔣",
    ),
}
DEFAULT_KEYWORD = "hey_breeze"


@dataclass(frozen=True)
class ModelPaths:
    """Resolved model locations.

    Attributes:
        kws_dir: Directory containing the KWS model files.
        speaker_model: Path to the speaker embedding ONNX model.
    """

    kws_dir: Path
    speaker_model: Path


def _download(url: str, destination: Path, minimum_bytes: int) -> None:
    if destination.exists() and destination.stat().st_size >= minimum_bytes:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    print(f"下載模型：{url}", file=sys.stderr)
    print(f"  -> {destination}", file=sys.stderr)

    request = urllib.request.Request(url, headers={"User-Agent": "breeze-stt/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            received = 0
            last_report = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    received += len(chunk)
                    if received - last_report >= 5 * 1024 * 1024:
                        last_report = received
                        if total:
                            percent = received * 100 / total
                            print(
                                f"  已下載 {received / 1048576:.1f}MB"
                                f" / {total / 1048576:.1f}MB ({percent:.0f}%)",
                                file=sys.stderr,
                            )
                        else:
                            print(
                                f"  已下載 {received / 1048576:.1f}MB",
                                file=sys.stderr,
                            )
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"下載失敗：{url}（{exc}）") from exc

    if temporary.stat().st_size < minimum_bytes:
        size = temporary.stat().st_size
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"下載不完整：{destination.name} 只有 {size} bytes")
    temporary.replace(destination)


def _safe_extract(bundle: tarfile.TarFile, destination: Path) -> None:
    """Extract a model archive while rejecting paths outside ``destination``."""
    root = destination.resolve()
    for member in bundle.getmembers():
        target = (destination / member.name).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError(f"模型壓縮檔包含不安全路徑：{member.name}")
        if not (member.isfile() or member.isdir()):
            raise RuntimeError(f"模型壓縮檔包含不支援的項目：{member.name}")
    try:
        bundle.extractall(destination, filter="data")
    except TypeError:  # Python 3.10/3.11 without tar extraction filters.
        bundle.extractall(destination)


class ModelManager:
    """Own model locations and download only what a command needs."""

    def __init__(self, models_dir: Path | None = None) -> None:
        """Create a model manager rooted at ``models_dir``."""
        self.models_dir = Path(models_dir).expanduser() if models_dir else DEFAULT_MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def kws_dir(self) -> Path:
        """Return the expected KWS model directory."""
        return self.models_dir / KWS_DIR_NAME

    @property
    def speaker_model(self) -> Path:
        """Return the expected speaker embedding model path."""
        return self.models_dir / SPEAKER_MODEL_NAME

    def _required_kws_files(self) -> list[Path]:
        return [
            self.kws_dir / "tokens.txt",
            self.kws_dir / "encoder-epoch-13-avg-2-chunk-8-left-64.int8.onnx",
            self.kws_dir / "decoder-epoch-13-avg-2-chunk-8-left-64.onnx",
            self.kws_dir / "joiner-epoch-13-avg-2-chunk-8-left-64.int8.onnx",
        ]

    def ensure_kws(self) -> Path:
        """Download and return the KWS model directory if necessary."""
        required = self._required_kws_files()
        if all(path.is_file() for path in required):
            return self.kws_dir

        archive = self.models_dir / KWS_ARCHIVE_NAME
        _download(KWS_URL, archive, minimum_bytes=20 * 1024 * 1024)
        print("解壓縮 KWS 模型...", file=sys.stderr)
        try:
            with tarfile.open(archive, "r:bz2") as bundle:
                _safe_extract(bundle, self.models_dir)
        except (tarfile.TarError, OSError) as exc:
            raise RuntimeError(f"KWS 模型解壓縮失敗：{exc}") from exc
        archive.unlink(missing_ok=True)

        if not all(path.is_file() for path in required):
            raise RuntimeError("KWS 模型解壓縮後仍缺少必要檔案，請刪除 models/ 後重試。")
        return self.kws_dir

    def ensure_speaker(self) -> Path:
        """Download and return the speaker embedding model if necessary."""
        _download(SPEAKER_URL, self.speaker_model, minimum_bytes=10 * 1024 * 1024)
        return self.speaker_model

    def ensure_all(self) -> ModelPaths:
        """Return both KWS and speaker model paths, downloading as needed."""
        return ModelPaths(
            kws_dir=self.ensure_kws(),
            speaker_model=self.ensure_speaker(),
        )


def ensure_models(models_dir: Path | None = None) -> ModelPaths:
    """Backward-compatible helper that ensures both models exist."""
    return ModelManager(models_dir).ensure_all()


def write_keyword_file(data_dir: Path, keyword: str) -> Path:
    """Write the selected wake word to ``data_dir/keywords.txt``.

    Args:
        data_dir: Directory for generated runtime files.
        keyword: Key from :data:`WAKE_WORDS`.

    Returns:
        Path to the generated keyword file.

    Raises:
        ValueError: If ``keyword`` is unknown.
    """
    if keyword not in WAKE_WORDS:
        raise ValueError(f"不支援的喚醒詞：{keyword}")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "keywords.txt"
    word = WAKE_WORDS[keyword]
    path.write_text(f"{word.tokens} @{word.tag}\n", encoding="utf-8")
    return path


class WakeWordEngine:
    """Streaming sherpa-onnx keyword spotter."""

    def __init__(
        self,
        *,
        model_paths: ModelPaths | None = None,
        models_dir: Path | None = None,
        data_dir: Path | None = None,
        keyword: str = DEFAULT_KEYWORD,
        num_threads: int = 1,
    ) -> None:
        """Create a streaming keyword spotter.

        Args:
            model_paths: Optional resolved model paths.
            models_dir: Optional model directory if ``model_paths`` is omitted.
            data_dir: Directory for the generated keyword file.
            keyword: Wake word key.
            num_threads: KWS inference threads.

        Raises:
            RuntimeError: If sherpa-onnx is unavailable.
            ValueError: If the keyword or thread count is invalid.
        """
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("缺少 sherpa-onnx，請先執行 `pixi install`。") from exc

        if keyword not in WAKE_WORDS:
            raise ValueError(f"不支援的喚醒詞：{keyword}")
        if num_threads < 1:
            raise ValueError("num_threads 必須大於 0")

        paths = model_paths or ensure_models(models_dir)
        self.keyword = keyword
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        keywords_file = write_keyword_file(self.data_dir, keyword)

        self._spotter: Any = sherpa_onnx.KeywordSpotter(
            tokens=str(paths.kws_dir / "tokens.txt"),
            encoder=str(paths.kws_dir / "encoder-epoch-13-avg-2-chunk-8-left-64.int8.onnx"),
            decoder=str(paths.kws_dir / "decoder-epoch-13-avg-2-chunk-8-left-64.onnx"),
            joiner=str(paths.kws_dir / "joiner-epoch-13-avg-2-chunk-8-left-64.int8.onnx"),
            num_threads=num_threads,
            keywords_file=str(keywords_file),
            provider="cpu",
        )
        self._stream: Any = None

    def reset(self) -> None:
        """Discard the current KWS stream state."""
        if self._stream is not None:
            self._spotter.reset_stream(self._stream)
            self._stream = None

    def accept(self, samples: np.ndarray, sample_rate: int = 16000) -> str:
        """Feed audio and return a detected keyword, or an empty string."""
        if self._stream is None:
            self._stream = self._spotter.create_stream()

        samples = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        self._stream.accept_waveform(sample_rate, samples)

        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            result = self._spotter.get_result(self._stream)
            if result:
                self._spotter.reset_stream(self._stream)
                self._stream = None
                return result
        return ""
