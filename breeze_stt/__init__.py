"""Reusable Breeze ASR 25, keyword spotting, and voiceprint toolkit."""

from __future__ import annotations

__version__ = "0.5.0"

from .ack import AckNotifier
from .asr import AsrEngine
from .audio import TARGET_SR, CommandRecorder, load_audio, record_audio, resample
from .devices import AudioDeviceManager
from .enrollment import EnrollmentService
from .voiceprint import SpeakerVerifier, UserStore
from .wake_engine import ModelManager, WakeWordEngine
from .wake_session import WakeSession

__all__ = [
    "TARGET_SR",
    "AckNotifier",
    "AsrEngine",
    "AudioDeviceManager",
    "CommandRecorder",
    "EnrollmentService",
    "ModelManager",
    "SpeakerVerifier",
    "UserStore",
    "WakeSession",
    "WakeWordEngine",
    "load_audio",
    "record_audio",
    "resample",
]
