"""Always-on wake-word session: KWS -> speaker verification -> ASR."""

from __future__ import annotations

import secrets
import sys
import threading
from collections import deque
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .ack import AckNotifier
from .asr import AsrEngine
from .audio import TARGET_SR, AudioStreamError, CommandRecorder, open_input_stream
from .voiceprint import SpeakerVerifier, UserStore
from .wake_engine import WakeWord, WakeWordEngine

_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "○": "0",
    "洞": "0",
    "一": "1",
    "壹": "1",
    "二": "2",
    "貳": "2",
    "两": "2",
    "兩": "2",
    "三": "3",
    "參": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}


def normalize_digits(text: str) -> str:
    """Extract Arabic and Chinese digits from ASR text."""
    return "".join(
        _DIGIT_MAP.get(char, char) for char in text if char.isdigit() or char in _DIGIT_MAP
    )


class WakeSession:
    """Own the streaming loop and its per-trigger state."""

    def __init__(
        self,
        *,
        engine: WakeWordEngine,
        verifier: SpeakerVerifier,
        store: UserStore,
        asr: AsrEngine,
        wake_word: WakeWord | None = None,
        wake_words: Sequence[WakeWord] | None = None,
        device: int | None = None,
        threshold: float | None = None,
        margin: float = 0.1,
        silence: float = 0.8,
        max_command: float = 10.0,
        wait_command: float = 5.0,
        ack: AckNotifier | None = None,
        sample_rate: int = TARGET_SR,
        challenge: Literal["none", "digits"] = "none",
    ) -> None:
        """Configure an always-on wake session.

        Args:
            engine: Streaming keyword spotter.
            verifier: Speaker embedding extractor.
            store: Enrolled users and thresholds.
            asr: Lazy ASR engine.
            wake_word: Single wake word metadata (backward compatible).
            wake_words: Multiple wake words to accept simultaneously.
            device: Optional input device index.
            threshold: Optional global threshold override.
            margin: Minimum best-vs-second score gap.
            silence: Silence duration that ends a command.
            max_command: Maximum command duration.
            wait_command: Maximum wait for the command to start.
            ack: Wake acknowledgement notifier.
            sample_rate: Input sample rate in Hz.
            challenge: Optional replay mitigation mode.
        """
        selected = list(wake_words or ([wake_word] if wake_word else []))
        if not selected:
            raise ValueError("至少需要一個喚醒詞")
        if challenge not in {"none", "digits"}:
            raise ValueError(f"不支援的防重播模式：{challenge}")

        self.engine = engine
        self.verifier = verifier
        self.store = store
        self.asr = asr
        self.wake_words = tuple(selected)
        self.wake_word = selected[0]
        self._word_by_tag = {word.tag: word for word in self.wake_words}
        self.device = device
        self.threshold = threshold
        self.margin = margin
        self.sample_rate = sample_rate
        self.challenge = challenge
        self.ack = ack or AckNotifier("text")
        self.recorder = CommandRecorder(
            silence=silence,
            max_seconds=max_command,
            wait_seconds=wait_command,
        )
        self._asr_preload_thread: threading.Thread | None = None
        self._asr_preload_error: Exception | None = None

    def run(self) -> int:
        """Listen until interrupted and transcribe accepted commands.

        Returns:
            Process exit code: 0 on normal shutdown, 1 on device/setup errors.
        """
        if not self.store.users:
            print("尚未註冊任何使用者，請先執行 breeze-stt enroll USER。", file=sys.stderr)
            return 1

        block = max(1, int(0.1 * self.sample_rate))
        ring: deque[np.ndarray] = deque(maxlen=20)  # 2 seconds
        print("===== 喚醒詞模式 =====")
        print(f"喚醒詞：{', '.join(word.display for word in self.wake_words)}")
        print(f"已註冊使用者：{', '.join(sorted(self.store.users))}")
        print("持續監聽中，按 Ctrl+C 結束。\n")

        try:
            with open_input_stream(
                device=self.device,
                target_samplerate=self.sample_rate,
            ) as stream:
                while True:
                    data, _overflow = stream.read(block)
                    chunk = np.asarray(data, dtype=np.float32).reshape(-1)
                    ring.append(chunk)

                    hit = self.engine.accept(chunk, self.sample_rate)
                    if not hit:
                        continue

                    word = self._word_by_tag.get(hit)
                    display = word.display if word else hit
                    print(f"\n偵測到喚醒詞：{display}（{hit}）", flush=True)
                    pre_audio = np.concatenate(list(ring))
                    verify_audio = pre_audio[-int(1.5 * self.sample_rate) :]
                    if verify_audio.size < int(0.5 * self.sample_rate):
                        print("音訊太短，忽略。", file=sys.stderr)
                        self._reset(ring)
                        continue

                    try:
                        embedding = self.verifier.embed(verify_audio, self.sample_rate)
                    except (RuntimeError, ValueError) as exc:
                        print(f"聲紋計算失敗：{exc}", file=sys.stderr)
                        self._reset(ring)
                        continue

                    user, score, scores = self.store.identify(
                        embedding,
                        threshold=self.threshold,
                        margin=self.margin,
                    )
                    if user is None:
                        top = sorted(
                            scores.items(),
                            key=lambda item: item[1],
                            reverse=True,
                        )[:3]
                        detail = ", ".join(f"{name}={value:.3f}" for name, value in top)
                        print(
                            f"未通過聲紋驗證（最高分 {score:.3f}"
                            + (f"；{detail}" if detail else "")
                            + "），忽略。",
                            file=sys.stderr,
                        )
                        self._reset(ring)
                        continue

                    print(
                        f"使用者：{user}（相似度 {score:.3f}）",
                        flush=True,
                    )
                    print("在", flush=True)
                    if self.ack.mode != "text":
                        self.ack.notify("在")
                    self._start_asr_preload()
                    if self.challenge == "digits" and not self._run_challenge(stream):
                        self._reset(ring)
                        continue
                    asr_prefix = pre_audio[-int(0.5 * self.sample_rate) :]
                    audio, spoke = self.recorder.record(
                        stream,
                        asr_prefix,
                        self.sample_rate,
                    )
                    if not spoke:
                        print("沒有收到指令音訊。", file=sys.stderr)
                    else:
                        try:
                            self._wait_for_asr_preload()
                            if not self.asr.loaded:
                                print("載入 Breeze ASR 25...", file=sys.stderr)
                            text = self.asr.transcribe(audio)
                            print("\n=== 辨識結果 ===")
                            print(text)
                            print("================\n")
                        except Exception as exc:
                            print(f"錯誤：ASR 失敗：{exc}", file=sys.stderr)

                    self._reset(ring)
        except AudioStreamError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            print(
                "請確認麥克風未被其他程式占用，或先以 breeze-stt devices 檢查。",
                file=sys.stderr,
            )
            return 1
        return 0

    def _run_challenge(self, stream: Any) -> bool:
        code = "".join(secrets.choice("0123456789") for _ in range(4))
        print(
            f"防重播驗證：請依序說出 {' '.join(code)}",
            flush=True,
        )
        recorder = CommandRecorder(
            silence=0.6,
            max_seconds=5.0,
            wait_seconds=5.0,
        )
        audio, spoke = recorder.record(
            stream,
            np.zeros(0, dtype=np.float32),
            self.sample_rate,
        )
        if not spoke:
            print("防重播驗證失敗：沒有收到數字。", file=sys.stderr)
            return False

        try:
            self._wait_for_asr_preload()
            text = self.asr.transcribe(audio)
        except Exception as exc:
            print(f"防重播驗證失敗：{exc}", file=sys.stderr)
            return False

        digits = normalize_digits(text)
        if code not in digits:
            print(
                f"防重播驗證失敗（辨識：{text}）",
                file=sys.stderr,
            )
            return False
        print("防重播驗證通過，請說指令。", flush=True)
        return True

    def _start_asr_preload(self) -> None:
        if self.asr.loaded:
            return
        if self._asr_preload_thread is not None and self._asr_preload_thread.is_alive():
            return

        self._asr_preload_error = None

        def load() -> None:
            try:
                self.asr.load()
            except Exception as exc:  # ASR load errors are reported after command capture.
                self._asr_preload_error = exc

        self._asr_preload_thread = threading.Thread(
            target=load,
            name="breeze-stt-asr-preload",
            daemon=True,
        )
        self._asr_preload_thread.start()

    def _wait_for_asr_preload(self) -> None:
        thread = self._asr_preload_thread
        if thread is None:
            return
        thread.join()
        self._asr_preload_thread = None
        if self._asr_preload_error is not None:
            error = self._asr_preload_error
            self._asr_preload_error = None
            raise RuntimeError(f"ASR 模型載入失敗：{error}") from error

    def _reset(self, ring: deque[np.ndarray]) -> None:
        self.engine.reset()
        ring.clear()
