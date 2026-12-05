"""Non-blocking wake-word acknowledgement for interactive testing."""

from __future__ import annotations

import sys
import threading
from typing import ClassVar


class AckNotifier:
    """Show ``在`` via a popup, terminal text, beep, or nothing."""

    MODES: ClassVar[frozenset[str]] = frozenset({"toast", "popup", "beep", "text", "none"})

    def __init__(
        self,
        mode: str = "toast",
        text: str = "在",
        duration_ms: int = 2200,
    ) -> None:
        """Configure how a wake acknowledgement is displayed.

        Args:
            mode: One of ``toast``, ``popup``, ``beep``, ``text`` or ``none``.
            text: Text shown by the toast or popup modes.
            duration_ms: Visible duration in milliseconds.

        Raises:
            ValueError: If ``mode`` is unknown or ``duration_ms`` is too short.
        """
        if mode not in self.MODES:
            raise ValueError(f"不支援的 acknowledgement 模式：{mode}")
        if duration_ms < 200:
            raise ValueError("acknowledgement 顯示時間至少 200ms")
        self.mode = mode
        self.text = text
        self.duration_ms = duration_ms
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def notify(self, text: str | None = None) -> None:
        """Show the acknowledgement without blocking the caller.

        Args:
            text: Optional override for the configured acknowledgement text.
        """
        message = text or self.text
        if self.mode == "none":
            return
        if self.mode == "text":
            print(message, flush=True)
            return
        if self.mode == "beep":
            self._beep()
            return

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._toast if self.mode == "toast" else self._popup,
                args=(message,),
                daemon=True,
            )
            self._thread.start()

    def _toast(self, message: str) -> None:
        """Small top-center text toast without a title bar."""
        try:
            import tkinter as tk

            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(bg="#1b5e20")
            width, height = 240, 100
            x = max(0, (root.winfo_screenwidth() - width) // 2)
            y = 80
            root.geometry(f"{width}x{height}+{x}+{y}")
            label = tk.Label(
                root,
                text=message,
                font=("Microsoft JhengHei", 32, "bold"),
                fg="#ffffff",
                bg="#1b5e20",
                highlightthickness=3,
                highlightbackground="#ffffff",
            )
            label.pack(expand=True, fill="both")
            root.lift()
            root.after(50, root.lift)
            root.after(self.duration_ms, root.destroy)
            root.mainloop()
        except Exception as exc:
            print(f"[ack] 無法顯示提示：{exc}", file=sys.stderr)
            self._beep()

    def _popup(self, message: str) -> None:
        try:
            import tkinter as tk

            root = tk.Tk()
            root.title("小蔣小蔣")
            root.attributes("-topmost", True)
            root.configure(bg="#111111")
            width, height = 300, 160
            x = (root.winfo_screenwidth() - width) // 2
            y = (root.winfo_screenheight() - height) // 2
            root.geometry(f"{width}x{height}+{x}+{y}")
            label = tk.Label(
                root,
                text=message,
                font=("Microsoft JhengHei", 42, "bold"),
                fg="#ffffff",
                bg="#111111",
            )
            label.pack(expand=True, fill="both")
            root.after(self.duration_ms, root.destroy)
            root.mainloop()
        except Exception as exc:
            print(f"[ack] 無法顯示彈窗：{exc}", file=sys.stderr)
            self._beep()

    @staticmethod
    def _beep() -> None:
        try:
            # Windows-only; the ignore keeps mypy green on Linux and Windows.
            from winsound import Beep  # type: ignore[attr-defined, unused-ignore]

            Beep(880, 160)
        except Exception:
            print("\a", end="", flush=True)
