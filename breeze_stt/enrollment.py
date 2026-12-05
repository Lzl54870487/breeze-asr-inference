"""Interactive and file-based voiceprint enrollment."""

from __future__ import annotations

import sys

import numpy as np

from .audio import TARGET_SR, load_audio, record_audio, select_device
from .voiceprint import SpeakerVerifier, UserStore
from .wake_engine import WakeWord


def _pairwise_similarity(embeddings: list[np.ndarray]) -> list[float]:
    values = []
    for index, left in enumerate(embeddings):
        for right in embeddings[index + 1 :]:
            values.append(float(np.dot(left, right)))
    return values


class EnrollmentService:
    """Enroll one user from microphone recordings or existing files."""

    def __init__(
        self,
        *,
        verifier: SpeakerVerifier,
        store: UserStore,
        wake_word: WakeWord,
        count: int = 3,
        threshold: float = 0.6,
        device: int | None = None,
    ) -> None:
        """Configure an enrollment session.

        Args:
            verifier: Speaker embedding extractor.
            store: Destination user store.
            wake_word: Wake word associated with the user.
            count: Number of interactive recordings.
            threshold: Per-user verification threshold.
            device: Optional input device index for interactive enrollment.

        Raises:
            ValueError: If ``count`` or ``threshold`` is invalid.
        """
        if count < 2:
            raise ValueError("註冊次數至少為 2")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("門檻必須在 0 到 1 之間")
        self.verifier = verifier
        self.store = store
        self.wake_word = wake_word
        self.count = count
        self.threshold = threshold
        self.device = device

    def enroll(self, user: str, files: list[str] | None = None) -> int:
        """Enroll ``user`` from files or the microphone.

        Args:
            user: User name to create or replace.
            files: Optional existing audio files; otherwise record interactively.

        Returns:
            Process exit code: 0 on success, 1 on failure.
        """
        audios = self._load_files(files) if files else self._record()
        if audios is None:
            return 1

        try:
            embeddings = [self.verifier.embed(audio, TARGET_SR) for audio in audios]
        except (RuntimeError, ValueError) as exc:
            print(f"錯誤：無法計算聲紋：{exc}", file=sys.stderr)
            return 1

        similarities = _pairwise_similarity(embeddings)
        if similarities:
            print(
                "註冊音相似度："
                f"平均 {sum(similarities) / len(similarities):.3f}，"
                f"最低 {min(similarities):.3f}"
            )
            if min(similarities) < 0.5:
                print("警告：註冊音之間差異較大，建議在安靜環境重錄。")

        self.store.add(
            user,
            embeddings,
            threshold=self.threshold,
            keyword=self.wake_word.key,
        )
        print(f"已註冊使用者：{user}（{len(embeddings)} 個聲紋）")
        print(f"資料檔：{self.store.path}")
        return 0

    def _load_files(self, files: list[str]) -> list[np.ndarray] | None:
        if len(files) < 2:
            print("錯誤：至少需要 2 個註冊音檔。", file=sys.stderr)
            return None

        audios = []
        for path in files:
            try:
                audios.append(load_audio(path))
                print(f"  已載入 {path}")
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"錯誤：{exc}", file=sys.stderr)
                return None
        return audios

    def _record(self) -> list[np.ndarray] | None:
        if not sys.stdin.isatty():
            print(
                "錯誤：非互動環境無法錄音，請改用 breeze-stt enroll USER --files 指定音檔。",
                file=sys.stderr,
            )
            return None

        device = self.device if self.device is not None else select_device()
        audios = []
        for index in range(self.count):
            try:
                input(f"[{index + 1}/{self.count}] 按 Enter 後說「{self.wake_word.display}」...")
            except EOFError:
                print("已取消註冊。", file=sys.stderr)
                return None
            try:
                audios.append(record_audio(2.0, device=device))
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"錯誤：{exc}", file=sys.stderr)
                return None
        return audios
