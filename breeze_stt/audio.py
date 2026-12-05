"""Audio capture, decoding, resampling and simple endpointing helpers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .devices import AudioDeviceError, AudioDeviceManager

TARGET_SR = 16000


class AudioStreamError(RuntimeError):
    """Raised when no usable microphone input stream can be opened."""


def _sounddevice() -> Any:
    """Import PortAudio bindings only when microphone APIs are used."""
    import sounddevice

    return sounddevice


def _clean_name(name: str) -> str:
    return " ".join(str(name).split())


def list_devices() -> int:
    """Print available input devices and return their count."""
    manager = AudioDeviceManager.from_sounddevice()
    print("=== 可用的音訊輸入裝置 ===")
    if not manager.inputs:
        print("  （找不到輸入裝置，請確認麥克風已連接）")
    for device in manager.inputs:
        marker = " [預設]" if device.index == manager.default_input else ""
        print(
            f"  [{device.index}] {_clean_name(device.name)}{marker}"
            f" ({device.hostapi}, {device.max_input_channels}ch)"
        )
    print()
    return len(manager.inputs)


def select_device() -> int:
    """Prompt for a device by index, name, or role and return its index."""
    manager = AudioDeviceManager.from_sounddevice()
    while True:
        if list_devices() == 0:
            raise SystemExit("找不到可用的麥克風裝置。")
        try:
            raw = input(
                "請選擇裝置編號／名稱／laptop／headset（直接 Enter 使用預設裝置）: "
            ).strip()
        except EOFError:
            print()
            raise SystemExit("已取消裝置選擇。") from None

        try:
            return manager.resolve(raw).index
        except AudioDeviceError as exc:
            print(f"{exc}\n")
            continue


def get_input_samplerate(device: int | None = None) -> int:
    """Return the default input samplerate, falling back to 16 kHz."""
    sd = _sounddevice()
    try:
        info = sd.query_devices(device, "input")
        rate = round(float(info["default_samplerate"]))
        return rate if rate > 0 else TARGET_SR
    except (sd.PortAudioError, TypeError, ValueError):
        return TARGET_SR


def _input_samplerates(
    device: int | None,
    preferred: int = TARGET_SR,
) -> list[int]:
    rates = [preferred]
    default_rate = get_input_samplerate(device)
    if default_rate != preferred:
        rates.append(default_rate)
    return rates


class _ResampledInputStream:
    """Normalize reads from a device stream to the requested sample rate."""

    def __init__(
        self,
        stream: Any,
        source_samplerate: int,
        target_samplerate: int,
    ) -> None:
        """Wrap a stream and remember its source and target rates."""
        self._stream = stream
        self.source_samplerate = source_samplerate
        self.target_samplerate = target_samplerate

    def read(self, frames: int) -> tuple[np.ndarray, Any]:
        """Read approximately ``frames`` samples at the target rate."""
        source_frames = max(
            1,
            round(frames * self.source_samplerate / self.target_samplerate),
        )
        data, overflow = self._stream.read(source_frames)
        chunk = np.asarray(data, dtype=np.float32).reshape(-1)
        if self.source_samplerate != self.target_samplerate:
            chunk = resample(chunk, self.source_samplerate, self.target_samplerate)
        return chunk.reshape(-1, 1), overflow


@contextmanager
def open_input_stream(
    device: int | None = None,
    target_samplerate: int = TARGET_SR,
    block_seconds: float = 0.1,
) -> Iterator[_ResampledInputStream]:
    """Open a mono float32 input stream, falling back to the device rate.

    The yielded stream always returns samples at ``target_samplerate``. This
    keeps KWS, voiceprint and command recording on one common timeline while
    still supporting microphones that cannot open 16 kHz directly.

    Args:
        device: Optional sounddevice input index.
        target_samplerate: Sample rate expected by downstream processing.
        block_seconds: Requested block duration in seconds.

    Yields:
        A stream whose ``read()`` returns mono float32 samples at the target rate.

    Raises:
        ValueError: If a rate or block duration is invalid.
        AudioStreamError: If no input stream can be opened.
    """
    if target_samplerate <= 0:
        raise ValueError("target_samplerate 必須大於 0")
    if block_seconds <= 0:
        raise ValueError("block_seconds 必須大於 0")

    try:
        sd = _sounddevice()
    except OSError as exc:
        raise AudioStreamError(f"無法載入 PortAudio：{exc}") from exc
    last_error: Exception | None = None
    samplerates = _input_samplerates(device, target_samplerate)
    for position, samplerate in enumerate(samplerates):
        stack = ExitStack()
        try:
            stream = stack.enter_context(
                sd.InputStream(
                    samplerate=samplerate,
                    channels=1,
                    dtype="float32",
                    device=device,
                    blocksize=max(1, int(block_seconds * samplerate)),
                )
            )
        except sd.PortAudioError as exc:
            last_error = exc
            stack.close()
            if position + 1 < len(samplerates):
                print(f"  {samplerate} Hz 無法使用，改用裝置預設取樣率重試...")
            continue

        try:
            if samplerate != target_samplerate:
                print(
                    f"  使用裝置預設取樣率 {samplerate} Hz，即時重採樣至 {target_samplerate} Hz。"
                )
            yield _ResampledInputStream(stream, samplerate, target_samplerate)
        finally:
            stack.close()
        return

    raise AudioStreamError(f"無法開啟麥克風：{last_error}") from last_error


def record_audio(duration: float, device: int | None = None) -> np.ndarray:
    """Record a fixed number of seconds and resample to 16 kHz.

    Args:
        duration: Recording length in seconds.
        device: Optional sounddevice input index.

    Returns:
        Mono float32 samples resampled to 16 kHz.

    Raises:
        ValueError: If ``duration`` is not positive.
        RuntimeError: If no supported microphone stream can be opened.
    """
    sd = _sounddevice()
    if duration <= 0:
        raise ValueError("錄音秒數必須大於 0")

    last_error = None
    samplerates = _input_samplerates(device)
    for position, samplerate in enumerate(samplerates):
        try:
            print(f"開始錄音 {duration} 秒...（{samplerate} Hz，請說話）")
            frames = int(duration * samplerate)
            recording = sd.rec(
                frames,
                samplerate=samplerate,
                channels=1,
                dtype=np.float32,
                device=device,
            )
            sd.wait()
            print("錄音完成\n")
            return resample(recording.flatten(), samplerate)
        except sd.PortAudioError as exc:
            last_error = exc
            if position + 1 < len(samplerates):
                print(f"  {samplerate} Hz 無法使用，改用裝置預設取樣率重試...")

    raise RuntimeError(f"無法開啟麥克風：{last_error}") from last_error


def _record_interactive_at(samplerate: int, device: int | None) -> np.ndarray:
    sd = _sounddevice()
    chunks: list[np.ndarray] = []

    def callback(
        indata: Any,
        _frames: int,
        _time: Any,
        status: Any,
    ) -> None:
        if status:
            print(f"  [音訊警告] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    try:
        input("按 Enter 開始錄音...")
    except EOFError:
        raise RuntimeError("非互動環境無法使用按鍵錄音，請加上 --duration 指定秒數。") from None

    print(f"錄音中...（{samplerate} Hz，再按 Enter 結束）")
    with sd.InputStream(
        samplerate=samplerate,
        channels=1,
        dtype="float32",
        device=device,
        callback=callback,
    ):
        try:
            input()
        except EOFError:
            pass
    print()

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return resample(np.concatenate(chunks).flatten(), samplerate)


def record_audio_interactive(device: int | None = None) -> np.ndarray:
    """Record between two Enter presses and resample to 16 kHz."""
    sd = _sounddevice()
    last_error = None
    samplerates = _input_samplerates(device)
    for position, samplerate in enumerate(samplerates):
        try:
            return _record_interactive_at(samplerate, device)
        except sd.PortAudioError as exc:
            last_error = exc
            if position + 1 < len(samplerates):
                print(f"  {samplerate} Hz 無法使用，改用裝置預設取樣率重試...")

    raise RuntimeError(f"無法開啟麥克風：{last_error}") from last_error


def _lowpass_for_downsample(audio: np.ndarray, cutoff: float, taps: int = 31) -> np.ndarray:
    """Small windowed-sinc anti-alias filter for the fallback resampler."""
    if audio.size < taps:
        return audio
    positions = np.arange(taps, dtype=np.float64) - (taps - 1) / 2
    window = np.hamming(taps)
    kernel = np.sinc(2.0 * cutoff * positions) * window
    total = kernel.sum()
    if total == 0:
        return audio
    kernel /= total
    return np.convolve(audio, kernel.astype(np.float32), mode="same")


def resample(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample mono audio, applying a simple anti-alias filter on downsampling.

    Args:
        audio: Input samples.
        orig_sr: Original sample rate in Hz.
        target_sr: Target sample rate in Hz.

    Returns:
        Resampled float32 samples.

    Raises:
        ValueError: If either sample rate is not positive.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    if orig_sr == target_sr:
        return audio
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"無效的取樣率：{orig_sr} -> {target_sr}")

    if target_sr < orig_sr:
        audio = _lowpass_for_downsample(audio, 0.5 * target_sr / orig_sr)

    target_len = max(1, round(audio.size * target_sr / orig_sr))
    if audio.size == 1:
        return np.full(target_len, audio[0], dtype=np.float32)

    positions = np.linspace(0.0, audio.size - 1, target_len, dtype=np.float64)
    samples = np.arange(audio.size, dtype=np.float64)
    return np.interp(positions, samples, audio).astype(np.float32)


def rms(samples: np.ndarray) -> float:
    """Return the root-mean-square level of an audio array."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def _load_audio_ffmpeg(path: Path) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"無法解碼 {path.name}：soundfile 不支援此格式，且找不到 ffmpeg。"
            "請安裝 ffmpeg（pixi 環境已內建），或改用 wav/flac/mp3 檔案。"
        )

    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg 解碼失敗（{path.name}）：{detail or '未知錯誤'}")

    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"ffmpeg 解碼後沒有音訊資料：{path}")
    return audio


def load_audio(file_path: str | Path) -> np.ndarray:
    """Load an audio file as mono 16 kHz float32 samples.

    Uses soundfile first and falls back to ffmpeg for formats such as m4a/aac.

    Args:
        file_path: Path to an audio file.

    Returns:
        Mono float32 samples at 16 kHz.

    Raises:
        FileNotFoundError: If the path does not exist.
        RuntimeError: If neither soundfile nor ffmpeg can decode the file.
    """
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到音檔：{path}")

    try:
        audio, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError) as exc:
        print(f"  soundfile 無法解碼 {path.name}，改用 ffmpeg 解碼...")
        print(f"  （原因：{exc}）", file=sys.stderr)
        return _load_audio_ffmpeg(path)

    return resample(audio.mean(axis=1), samplerate)


class CommandRecorder:
    """Collect a command after a wake trigger and stop at a short pause."""

    def __init__(
        self,
        silence: float = 0.8,
        max_seconds: float = 10.0,
        wait_seconds: float = 3.0,
        threshold: float = 0.01,
        block_seconds: float = 0.1,
    ) -> None:
        """Configure command endpointing.

        Args:
            silence: Silence duration that ends the command.
            max_seconds: Maximum command length.
            wait_seconds: Maximum wait for speech to begin.
            threshold: RMS level treated as speech.
            block_seconds: Audio block size in seconds.

        Raises:
            ValueError: If a time parameter is not positive.
        """
        if silence <= 0 or max_seconds <= 0 or wait_seconds <= 0:
            raise ValueError("VAD 時間參數必須大於 0")
        self.silence = silence
        self.max_seconds = max_seconds
        self.wait_seconds = wait_seconds
        self.threshold = threshold
        self.block_seconds = block_seconds

    def record(
        self,
        stream: Any,
        initial: np.ndarray,
        sample_rate: int = TARGET_SR,
    ) -> tuple[np.ndarray, bool]:
        """Collect audio from ``stream`` until a pause or timeout.

        Args:
            stream: Object exposing ``read(block)`` like sounddevice streams.
            initial: Audio already buffered before the command.
            sample_rate: Stream sample rate in Hz.

        Returns:
            A tuple of collected samples and whether speech was detected.
        """
        block = max(1, int(self.block_seconds * sample_rate))
        frames = [np.asarray(initial, dtype=np.float32).reshape(-1)]
        silent_blocks = 0
        waited_blocks = 0
        spoke = False
        silence_limit = max(1, round(self.silence / self.block_seconds))
        max_blocks = max(1, round(self.max_seconds / self.block_seconds))
        wait_limit = max(1, round(self.wait_seconds / self.block_seconds))

        for _ in range(max_blocks):
            data, _overflow = stream.read(block)
            chunk = np.asarray(data, dtype=np.float32).reshape(-1)
            frames.append(chunk)
            level = rms(chunk)

            if level >= self.threshold:
                spoke = True
                silent_blocks = 0
            elif spoke:
                silent_blocks += 1
                if silent_blocks >= silence_limit:
                    break
            else:
                waited_blocks += 1
                if waited_blocks >= wait_limit:
                    break

        return np.concatenate(frames), spoke
