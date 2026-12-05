"""Reusable Breeze ASR 25, keyword spotting, and voiceprint toolkit."""

from __future__ import annotations

__version__ = "0.3.0"

from .ack import AckNotifier
from .asr import AsrEngine, clean_transcript
from .audio import (
    TARGET_SR,
    CommandRecorder,
    load_audio,
    record_audio,
    record_audio_interactive,
    resample,
    rms,
)
from .devices import AudioDevice, AudioDeviceError, AudioDeviceManager
from .enrollment import EnrollmentService
from .voiceprint import SpeakerVerifier, UserStore, normalize_embedding
from .wake_engine import (
    DEFAULT_DATA_DIR,
    DEFAULT_KEYWORD,
    DEFAULT_MODELS_DIR,
    WAKE_WORDS,
    ModelManager,
    ModelPaths,
    WakeWord,
    WakeWordEngine,
    ensure_models,
    write_keyword_file,
)
from .wake_session import WakeSession

__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_KEYWORD",
    "DEFAULT_MODELS_DIR",
    "TARGET_SR",
    "WAKE_WORDS",
    "AckNotifier",
    "AsrEngine",
    "AudioDevice",
    "AudioDeviceError",
    "AudioDeviceManager",
    "CommandRecorder",
    "EnrollmentService",
    "ModelManager",
    "ModelPaths",
    "SpeakerVerifier",
    "UserStore",
    "WakeSession",
    "WakeWord",
    "WakeWordEngine",
    "clean_transcript",
    "ensure_models",
    "load_audio",
    "normalize_embedding",
    "record_audio",
    "record_audio_interactive",
    "resample",
    "rms",
    "write_keyword_file",
]
