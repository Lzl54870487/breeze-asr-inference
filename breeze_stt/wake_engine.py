"""Keyword spotting and model management for the wake-word mode."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tarfile
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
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
CUSTOM_WAKE_WORDS_FILE = "wake_words.json"
WAKE_WORDS_SCHEMA_VERSION = 1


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


def tokenize_wake_word(text: str) -> str:
    """Convert Chinese text to the pinyin-like tokens used by the KWS model.

    Args:
        text: Chinese wake phrase, such as ``小愛小愛``.

    Returns:
        Space-separated initials and tone-marked finals.

    Raises:
        RuntimeError: If pypinyin is unavailable.
        ValueError: If the text does not contain usable syllables.
    """
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise RuntimeError("缺少 pypinyin，請先執行 `pixi install`。") from exc

    normalized = "".join(text.split())
    initials = lazy_pinyin(normalized, style=Style.INITIALS, strict=False)
    finals = lazy_pinyin(normalized, style=Style.FINALS_TONE, strict=False)
    tokens: list[str] = []
    for initial, final in zip(initials, finals, strict=True):
        if initial:
            tokens.append(initial)
        if final:
            tokens.append(final)
    if not tokens:
        raise ValueError("無法從喚醒詞文字產生音素")
    return " ".join(tokens)


def validate_wake_tokens(tokens: str, tokens_path: Path) -> None:
    """Reject tokens that are not present in the KWS model vocabulary.

    Args:
        tokens: Space-separated KWS tokens.
        tokens_path: Path to the model's ``tokens.txt``.

    Raises:
        FileNotFoundError: If ``tokens_path`` does not exist.
        ValueError: If any token is outside the model vocabulary.
    """
    if not tokens_path.is_file():
        raise FileNotFoundError(f"找不到 KWS token 表：{tokens_path}")
    allowed = {
        line.split()[0]
        for line in tokens_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    unknown = sorted({token for token in tokens.split() if token not in allowed})
    if unknown:
        raise ValueError(f"KWS 模型不支援這些 token：{', '.join(unknown)}")


def _slugify_wake_word(text: str) -> str:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise RuntimeError("缺少 pypinyin，請先執行 `pixi install`。") from exc

    syllables = lazy_pinyin(text, style=Style.NORMAL, strict=False)
    slug = "_".join(syllables).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    if slug:
        return slug
    return "custom_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _normalize_wake_key(key: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
    if not normalized:
        raise ValueError("喚醒詞 key 不能為空")
    return normalized


class WakeWordStore:
    """Persist user-defined wake words alongside the built-in phrases."""

    def __init__(self, path: Path | None = None) -> None:
        """Load a custom wake-word store from disk.

        Args:
            path: Optional JSON path; defaults to ``~/.breeze_stt/wake_words.json``.
        """
        self.path = Path(path) if path else DEFAULT_DATA_DIR / CUSTOM_WAKE_WORDS_FILE
        self._words: dict[str, WakeWord] = {}
        self._load()

    @property
    def words(self) -> dict[str, WakeWord]:
        """Return only custom wake words."""
        return dict(self._words)

    def all(self) -> dict[str, WakeWord]:
        """Return built-in and custom wake words together."""
        return {**WAKE_WORDS, **self._words}

    def add(
        self,
        display: str,
        *,
        tokens: str | None = None,
        key: str | None = None,
        tokens_path: Path | None = None,
    ) -> WakeWord:
        """Add a custom wake word and persist it.

        Args:
            display: Human-readable wake phrase.
            tokens: Optional manually supplied KWS tokens.
            key: Optional stable key; otherwise derived from pinyin.
            tokens_path: Optional model token list used for validation.

        Returns:
            The newly created wake word.

        Raises:
            ValueError: If the phrase, key, or tokens are invalid.
        """
        display = display.strip()
        if not display:
            raise ValueError("喚醒詞文字不能為空")

        if key is not None:
            word_key = _normalize_wake_key(key)
            if word_key in WAKE_WORDS or word_key in self._words:
                raise ValueError(f"喚醒詞 key 已存在：{word_key}")
        else:
            word_key = _slugify_wake_word(display)
            if word_key in WAKE_WORDS:
                raise ValueError(f"喚醒詞 key 與內建詞衝突：{word_key}；可用 --key 指定其他 key")
            if word_key in self._words:
                if self._words[word_key].display == display:
                    raise ValueError(f"喚醒詞已存在：{display}")
                word_key = f"{word_key}_{hashlib.sha1(display.encode('utf-8')).hexdigest()[:6]}"
                if word_key in self._words:
                    raise ValueError(f"喚醒詞已存在：{display}")

        token_text = " ".join((tokens or tokenize_wake_word(display)).split())
        if not token_text:
            raise ValueError("喚醒詞 token 不能為空")
        if tokens_path is not None:
            validate_wake_tokens(token_text, tokens_path)

        word = WakeWord(
            key=word_key,
            tokens=token_text,
            tag=f"CUSTOM_{word_key.upper()}",
            display=display,
        )
        self._words[word_key] = word
        self._save()
        return word

    def remove(self, key: str) -> bool:
        """Remove a custom wake word, returning whether it existed."""
        if key in WAKE_WORDS or key not in self._words:
            return False
        del self._words[key]
        self._save()
        return True

    def _load(self) -> None:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if (
            not isinstance(data, dict)
            or data.get("version") != WAKE_WORDS_SCHEMA_VERSION
            or not isinstance(data.get("words"), dict)
        ):
            raise ValueError(f"喚醒詞資料格式錯誤：{self.path}")

        words: dict[str, WakeWord] = {}
        for key, raw in data["words"].items():
            if not isinstance(key, str) or not isinstance(raw, dict):
                raise ValueError(f"喚醒詞資料格式錯誤：{self.path}")
            if key != _normalize_wake_key(key):
                raise ValueError(f"自訂喚醒詞 key 格式錯誤：{key}")
            if key in WAKE_WORDS:
                raise ValueError(f"自訂喚醒詞不可覆蓋內建詞：{key}")
            tokens = raw.get("tokens")
            tag = raw.get("tag")
            display = raw.get("display")
            if (
                not isinstance(tokens, str)
                or not tokens
                or not isinstance(tag, str)
                or not tag
                or not isinstance(display, str)
                or not display
            ):
                raise ValueError(f"喚醒詞資料格式錯誤：{self.path}")
            if tag != f"CUSTOM_{key.upper()}":
                raise ValueError(f"自訂喚醒詞 tag 格式錯誤：{tag}")
            words[key] = WakeWord(key=key, tokens=tokens, tag=tag, display=display)
        self._words = words

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        payload = {
            "version": WAKE_WORDS_SCHEMA_VERSION,
            "words": {key: asdict(word) for key, word in self._words.items()},
        }
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, self.path)


def load_wake_words(data_dir: Path | None = None) -> dict[str, WakeWord]:
    """Load built-in and custom wake words for a data directory."""
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    return WakeWordStore(root / CUSTOM_WAKE_WORDS_FILE).all()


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


def write_keyword_file(
    data_dir: Path,
    keywords: str | WakeWord | Sequence[WakeWord],
) -> Path:
    """Write one or more wake words to ``data_dir/keywords.txt``.

    Args:
        data_dir: Directory for generated runtime files.
        keywords: Key from :data:`WAKE_WORDS`, a wake word, or several wake words.

    Returns:
        Path to the generated keyword file.

    Raises:
        ValueError: If ``keyword`` is unknown.
    """
    if isinstance(keywords, str):
        if keywords not in WAKE_WORDS:
            raise ValueError(f"不支援的喚醒詞：{keywords}")
        selected = [WAKE_WORDS[keywords]]
    elif isinstance(keywords, WakeWord):
        selected = [keywords]
    else:
        selected = list(keywords)
    if not selected:
        raise ValueError("至少需要一個喚醒詞")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "keywords.txt"
    path.write_text(
        "".join(f"{word.tokens} @{word.tag}\n" for word in selected),
        encoding="utf-8",
    )
    return path


def _kws_model_path(
    kws_dir: Path,
    component: str,
    chunk_size: int,
    precision: str,
) -> Path:
    suffix = ".int8.onnx" if precision == "int8" and component != "decoder" else ".onnx"
    path = kws_dir / (f"{component}-epoch-13-avg-2-chunk-{chunk_size}-left-64{suffix}")
    if not path.is_file():
        raise FileNotFoundError(f"找不到 KWS {component} 模型：{path}")
    return path


class WakeWordEngine:
    """Streaming sherpa-onnx keyword spotter."""

    def __init__(
        self,
        *,
        model_paths: ModelPaths | None = None,
        models_dir: Path | None = None,
        data_dir: Path | None = None,
        keyword: str | None = None,
        keywords: Sequence[WakeWord] | None = None,
        words: Mapping[str, WakeWord] | None = None,
        num_threads: int = 1,
        chunk_size: int = 8,
        precision: str = "int8",
        max_active_paths: int = 4,
        keywords_score: float = 1.0,
        keywords_threshold: float = 0.25,
        num_trailing_blanks: int = 1,
    ) -> None:
        """Create a streaming keyword spotter.

        Args:
            model_paths: Optional resolved model paths.
            models_dir: Optional model directory if ``model_paths`` is omitted.
            data_dir: Directory for the generated keyword file.
            keyword: Single wake word key.
            keywords: Optional explicit wake words to listen for simultaneously.
            words: Optional built-in/custom wake-word mapping.
            num_threads: KWS inference threads.
            chunk_size: KWS chunk size, either 8 or 16.
            precision: ``int8`` or ``fp32`` encoder/joiner precision.
            max_active_paths: Beam width used by the keyword decoder.
            keywords_score: Keyword boosting score.
            keywords_threshold: Keyword acceptance threshold.
            num_trailing_blanks: Trailing blank frames before accepting a keyword.

        Raises:
            RuntimeError: If sherpa-onnx is unavailable.
            ValueError: If a keyword or decoder parameter is invalid.
            FileNotFoundError: If a selected model variant is missing.
        """
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError("缺少 sherpa-onnx，請先執行 `pixi install`。") from exc

        if num_threads < 1:
            raise ValueError("num_threads 必須大於 0")
        if chunk_size not in {8, 16}:
            raise ValueError("chunk_size 必須是 8 或 16")
        if precision not in {"int8", "fp32"}:
            raise ValueError("precision 必須是 int8 或 fp32")
        if max_active_paths < 1:
            raise ValueError("max_active_paths 必須大於 0")
        if keywords_score <= 0:
            raise ValueError("keywords_score 必須大於 0")
        if not 0.0 <= keywords_threshold <= 1.0:
            raise ValueError("keywords_threshold 必須在 0 到 1 之間")
        if num_trailing_blanks < 0:
            raise ValueError("num_trailing_blanks 不能小於 0")

        paths = model_paths or ensure_models(models_dir)
        word_map = words or WAKE_WORDS
        if keywords is not None:
            selected = list(keywords)
        elif keyword is not None:
            if keyword not in word_map:
                raise ValueError(f"不支援的喚醒詞：{keyword}")
            selected = [word_map[keyword]]
        else:
            selected = [word_map[DEFAULT_KEYWORD]]
        if not selected:
            raise ValueError("至少需要一個喚醒詞")

        for word in selected:
            validate_wake_tokens(word.tokens, paths.kws_dir / "tokens.txt")

        self.keywords = tuple(selected)
        self.keyword = (
            selected[0].key if len(selected) == 1 else ",".join(word.key for word in selected)
        )
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        keywords_file = write_keyword_file(self.data_dir, selected)
        encoder = _kws_model_path(paths.kws_dir, "encoder", chunk_size, precision)
        decoder = _kws_model_path(paths.kws_dir, "decoder", chunk_size, precision)
        joiner = _kws_model_path(paths.kws_dir, "joiner", chunk_size, precision)

        self._spotter: Any = sherpa_onnx.KeywordSpotter(
            tokens=str(paths.kws_dir / "tokens.txt"),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=num_threads,
            keywords_file=str(keywords_file),
            max_active_paths=max_active_paths,
            keywords_score=keywords_score,
            keywords_threshold=keywords_threshold,
            num_trailing_blanks=num_trailing_blanks,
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
