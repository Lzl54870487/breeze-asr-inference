"""Breeze ASR 25 CLI: file/microphone ASR, wake word, and voiceprint users."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import Literal, cast

import numpy as np

if sys.platform == "win32":
    # conda 環境中的 Intel MKL 與 faster-whisper 使用的 LLVM OpenMP 會衝突。
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


_configure_stdio()

try:
    from .ack import AckNotifier
    from .asr import AsrEngine
    from .audio import (
        list_devices,
        load_audio,
        record_audio,
        record_audio_interactive,
        select_device,
    )
    from .devices import AudioDeviceError, AudioDeviceManager
    from .enrollment import EnrollmentService
    from .voiceprint import SpeakerVerifier, UserStore
    from .wake_engine import (
        CUSTOM_WAKE_WORDS_FILE,
        DEFAULT_DATA_DIR,
        DEFAULT_KEYWORD,
        DEFAULT_MODELS_DIR,
        WAKE_WORDS,
        ModelManager,
        WakeWord,
        WakeWordEngine,
        WakeWordStore,
        load_wake_words,
    )
    from .wake_session import WakeSession
except (ImportError, OSError) as exc:  # PortAudio 缺失時會是 OSError
    print(f"錯誤：無法載入必要套件：{exc}", file=sys.stderr)
    print("請先執行 `pixi install`，或參考 README 安裝系統音訊套件。", file=sys.stderr)
    raise SystemExit(1) from exc


class Timer:
    """Measure and print the duration of a code block."""

    def __init__(self, name: str) -> None:
        """Create a timer with a display name."""
        self.name = name

    def __enter__(self) -> Timer:
        """Start timing and return this timer."""
        self.start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        """Print elapsed time when the block completed successfully."""
        if exc_type is None:
            elapsed = time.perf_counter() - self.start
            print(f"  [{self.name}] {elapsed:.2f}s")
        return False


def _data_dir(args: argparse.Namespace) -> Path:
    return Path(args.data_dir).expanduser() if args.data_dir else DEFAULT_DATA_DIR


def _models_dir(args: argparse.Namespace) -> Path:
    return Path(args.models_dir).expanduser() if args.models_dir else DEFAULT_MODELS_DIR


def _resolve_keywords(
    args: argparse.Namespace,
    store: UserStore,
    words: dict[str, WakeWord],
) -> list[WakeWord] | None:
    if args.keyword:
        if args.keyword not in words:
            print(f"找不到喚醒詞：{args.keyword}", file=sys.stderr)
            return None
        return [words[args.keyword]]

    keys = sorted(
        {record.get("keyword") for record in store.users.values() if record.get("keyword")}
    )
    if not keys:
        return [words[DEFAULT_KEYWORD]]
    missing = [key for key in keys if key not in words]
    if missing:
        print(
            f"找不到已註冊使用者使用的喚醒詞：{', '.join(missing)}",
            file=sys.stderr,
        )
        return None
    return [words[key] for key in keys]


def _kws_settings(args: argparse.Namespace) -> tuple[int, str]:
    profile = getattr(args, "kws_profile", "balanced")
    chunk_size = getattr(args, "kws_chunk_size", None)
    if chunk_size is None:
        chunk_size = 16 if profile == "low-power" else 8
    precision = getattr(args, "kws_precision", None) or "int8"
    return chunk_size, precision


def run_users(args: argparse.Namespace) -> int:
    """Print enrolled voiceprint users."""
    data_dir = _data_dir(args)
    store = UserStore(data_dir / "users.json")
    words = load_wake_words(data_dir)
    if not store.users:
        print("尚未註冊任何使用者。")
        return 0

    print("=== 已註冊使用者 ===")
    print(f"{'使用者':<20} {'聲紋數':>6} {'門檻':>6} {'喚醒詞':<18} 更新時間")
    for name in sorted(store.users):
        record = store.users[name]
        keyword_key = record.get("keyword") or "-"
        keyword = words[keyword_key].display if keyword_key in words else keyword_key
        updated = (record.get("updated_at") or "")[:19].replace("T", " ")
        print(
            f"{name:<20} {len(record.get('embeddings', [])):>6}"
            f" {float(record.get('threshold', 0.6)):>6.2f}"
            f" {keyword:<18} {updated}"
        )
    print()
    print(f"資料檔：{store.path}")
    return 0


def run_delete_user(args: argparse.Namespace) -> int:
    """Delete one enrolled user."""
    store = UserStore(_data_dir(args) / "users.json")
    if store.remove(args.delete_user):
        print(f"已刪除使用者：{args.delete_user}")
        return 0
    print(f"找不到使用者：{args.delete_user}", file=sys.stderr)
    return 1


def run_enroll(args: argparse.Namespace) -> int:
    """Enroll a user from the microphone or provided audio files."""
    data_dir = _data_dir(args)
    words = load_wake_words(data_dir)
    keyword = args.keyword or DEFAULT_KEYWORD
    if keyword not in words:
        print(f"找不到喚醒詞：{keyword}", file=sys.stderr)
        return 1

    speaker_model = ModelManager(_models_dir(args)).ensure_speaker()
    verifier = SpeakerVerifier(
        speaker_model,
        num_threads=args.sv_threads,
    )
    threshold = args.threshold if args.threshold is not None else 0.6
    service = EnrollmentService(
        verifier=verifier,
        store=UserStore(data_dir / "users.json"),
        wake_word=words[keyword],
        count=args.enroll_count,
        threshold=threshold,
        device=args.device,
    )
    return service.enroll(args.enroll, args.enroll_files)


def run_wake(args: argparse.Namespace) -> int:
    """Run the always-on wake-word, voiceprint, and ASR session."""
    data_dir = _data_dir(args)
    store = UserStore(data_dir / "users.json")
    if not store.users:
        print("尚未註冊任何使用者，請先執行 breeze-stt enroll USER。", file=sys.stderr)
        return 1

    words = load_wake_words(data_dir)
    wake_words = _resolve_keywords(args, store, words)
    if wake_words is None:
        return 1

    models = ModelManager(_models_dir(args)).ensure_all()
    chunk_size, precision = _kws_settings(args)
    session = WakeSession(
        engine=WakeWordEngine(
            model_paths=models,
            data_dir=data_dir,
            keywords=wake_words,
            num_threads=args.kws_threads,
            chunk_size=chunk_size,
            precision=precision,
            max_active_paths=getattr(args, "kws_max_active_paths", 4),
            keywords_score=getattr(args, "kws_score", 1.0),
            keywords_threshold=getattr(args, "kws_threshold", 0.25),
            num_trailing_blanks=getattr(args, "kws_trailing_blanks", 1),
        ),
        verifier=SpeakerVerifier(
            models.speaker_model,
            num_threads=args.sv_threads,
        ),
        store=store,
        asr=AsrEngine(
            compute_type=args.compute_type,
            cpu_threads=args.asr_threads,
            beam_size=args.beam_size,
            initial_prompt=args.initial_prompt,
            hotwords=args.hotwords,
        ),
        wake_words=wake_words,
        device=args.device,
        threshold=args.threshold,
        margin=args.margin,
        silence=args.silence,
        max_command=args.max_command,
        wait_command=args.wait_command,
        ack=AckNotifier(args.ack),
        challenge=cast(
            Literal["none", "digits"],
            getattr(args, "challenge", "none"),
        ),
    )
    return session.run()


def run_keywords(args: argparse.Namespace) -> int:
    """List, add, or delete wake words."""
    data_dir = _data_dir(args)
    store = WakeWordStore(data_dir / CUSTOM_WAKE_WORDS_FILE)
    action = getattr(args, "keyword_action", "list")

    if action == "add":
        display = getattr(args, "keyword_text", None)
        if not display:
            print("錯誤：keywords add 需要喚醒詞文字。", file=sys.stderr)
            return 1
        tokens_path = ModelManager(_models_dir(args)).ensure_kws() / "tokens.txt"
        try:
            word = store.add(
                display,
                tokens=getattr(args, "keyword_tokens", None),
                key=getattr(args, "keyword_key", None),
                tokens_path=tokens_path,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            return 1
        print(f"已新增喚醒詞：{word.display}")
        print(f"key：{word.key}")
        print(f"tag：{word.tag}")
        print(f"tokens：{word.tokens}")
        return 0

    if action == "delete":
        key = getattr(args, "keyword_text", None)
        if not key:
            print("錯誤：keywords delete 需要喚醒詞 key。", file=sys.stderr)
            return 1
        if store.remove(key):
            print(f"已刪除喚醒詞：{key}")
            return 0
        print(f"找不到可刪除的自訂喚醒詞：{key}", file=sys.stderr)
        return 1

    print("=== 喚醒詞 ===")
    for key, word in sorted(store.all().items()):
        kind = "內建" if key in WAKE_WORDS else "自訂"
        print(f"{key:<28} {word.display:<18} {word.tag:<28} {kind}")
    print()
    print(f"資料檔：{store.path}")
    return 0


def _run_asr(audio: np.ndarray, args: argparse.Namespace) -> None:
    engine = AsrEngine(
        compute_type=args.compute_type,
        cpu_threads=args.asr_threads,
        beam_size=args.beam_size,
        initial_prompt=args.initial_prompt,
        hotwords=args.hotwords,
    )
    with Timer("載入模型"):
        engine.load()
    with Timer("模型推論"):
        text = engine.transcribe(audio)

    print("=== 辨識結果 ===")
    print(text)
    print("================")


def run_file(args: argparse.Namespace) -> int:
    """Transcribe one audio file."""
    try:
        with Timer("載入音檔"):
            audio = load_audio(args.file)
    except (OSError, RuntimeError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    if audio.size == 0:
        print("錯誤：音檔沒有音訊資料。", file=sys.stderr)
        return 1

    print("===== Breeze ASR 25 語音辨識 =====")
    _run_asr(audio, args)
    return 0


def run_microphone(args: argparse.Namespace) -> int:
    """Record from a microphone and transcribe it."""
    device = args.device if args.device is not None else select_device()
    try:
        if args.duration is not None:
            with Timer("錄音"):
                audio = record_audio(args.duration, device=device)
        else:
            with Timer("錄音"):
                audio = record_audio_interactive(device=device)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    if audio.size == 0:
        print("錯誤：沒有收到任何音訊，請確認麥克風權限與裝置是否正確。", file=sys.stderr)
        return 1

    print("===== Breeze ASR 25 語音辨識 =====")
    _run_asr(audio, args)
    return 0


def _build_legacy_parser() -> argparse.ArgumentParser:
    """Build the deprecated flat parser."""
    parser = argparse.ArgumentParser(description="Breeze ASR 25 - 麥克風／音檔語音辨識")
    parser.add_argument(
        "--duration", type=int, default=None, help="固定錄音秒數（未指定則以 Enter 控制開始/結束）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="輸入裝置：index、名稱片段、laptop、headset 或 default",
    )
    parser.add_argument("--list-devices", action="store_true", help="列出可用輸入裝置後結束")
    parser.add_argument("--file", type=str, default=None, help="直接辨識音檔（跳過錄音）")
    parser.add_argument(
        "--compute-type",
        type=str,
        default="float16",
        choices=["float16", "int8_float16", "int8"],
        help="模型推論精度（預設 float16；VRAM 不足可用 int8_float16）",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="ASR beam search 大小（預設 5）")
    parser.add_argument(
        "--initial-prompt", type=str, default=None, help="Whisper initial prompt（提示領域用詞）"
    )
    parser.add_argument(
        "--hotwords", type=str, default=None, help="Whisper hotwords（空白分隔的專有名詞）"
    )
    parser.add_argument(
        "--asr-threads", type=int, default=4, help="ASR CPU threads（CPU fallback 時使用，預設 4）"
    )
    parser.add_argument("--kws-threads", type=int, default=1, help="KWS 推論 threads（預設 1）")
    parser.add_argument("--sv-threads", type=int, default=1, help="聲紋推論 threads（預設 1）")
    parser.add_argument(
        "--wake", action="store_true", help="持續監聽喚醒詞，通過聲紋驗證後啟動 ASR"
    )
    parser.add_argument("--enroll", metavar="USER", default=None, help="註冊使用者聲紋")
    parser.add_argument(
        "--enroll-files",
        nargs="+",
        metavar="WAV",
        default=None,
        help="以現有音檔註冊（需搭配 --enroll）",
    )
    parser.add_argument("--enroll-count", type=int, default=3, help="互動註冊錄音次數（預設 3）")
    parser.add_argument("--users", action="store_true", help="列出已註冊使用者")
    parser.add_argument("--delete-user", metavar="USER", default=None, help="刪除已註冊使用者")
    parser.add_argument(
        "--keyword",
        default=None,
        help="喚醒詞（預設沿用註冊時的喚醒詞，否則 hey_breeze）",
    )
    parser.add_argument(
        "--threshold", type=float, default=None, help="聲紋門檻；未指定時使用每位使用者的註冊門檻"
    )
    parser.add_argument(
        "--margin", type=float, default=0.1, help="第一名與第二名的最小分數差（預設 0.1）"
    )
    parser.add_argument("--silence", type=float, default=0.8, help="指令結束的靜音秒數（預設 0.8）")
    parser.add_argument("--max-command", type=float, default=10.0, help="指令最長秒數（預設 10）")
    parser.add_argument(
        "--wait-command", type=float, default=5.0, help="喚醒後等待指令開始的秒數（預設 5）"
    )
    parser.add_argument(
        "--ack",
        choices=["toast", "popup", "beep", "text", "none"],
        default="toast",
        help="喚醒回應方式（預設 toast，上方中央顯示「在」）",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="使用者資料目錄（預設 ~/.breeze_stt）"
    )
    parser.add_argument("--models-dir", type=str, default=None, help="模型目錄（預設 ./models）")
    parser.set_defaults(
        challenge="none",
        kws_profile="balanced",
        kws_chunk_size=None,
        kws_precision=None,
        kws_score=1.0,
        kws_threshold=0.25,
        kws_max_active_paths=4,
        kws_trailing_blanks=1,
    )
    return parser


def _legacy_main(argv: list[str] | None = None) -> int:
    """Run the deprecated flat CLI for backward compatibility."""
    parser = _build_legacy_parser()
    args = parser.parse_args(argv)

    uses_microphone = bool(
        args.wake
        or args.enroll
        or (not args.file and not args.users and not args.delete_user and not args.list_devices)
    )
    mode_count = sum(
        bool(value) for value in (args.wake, args.enroll, args.users, args.delete_user)
    )
    if mode_count > 1:
        parser.error("--wake、--enroll、--users、--delete-user 只能擇一使用")
    if args.enroll_files and not args.enroll:
        parser.error("--enroll-files 必須搭配 --enroll")
    if args.file and (args.wake or args.enroll or args.users or args.delete_user):
        parser.error("--file 不能與喚醒詞／聲紋模式同時使用")
    if (args.wake or args.enroll) and args.duration is not None:
        parser.error("--duration 不適用於喚醒詞／註冊模式")
    if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold 必須在 0 到 1 之間")
    if not 0.0 <= args.margin <= 1.0:
        parser.error("--margin 必須在 0 到 1 之間")
    if args.enroll_count < 2:
        parser.error("--enroll-count 至少為 2")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration 必須大於 0")
    if args.file and (args.device is not None or args.duration is not None):
        parser.error("--file 不能與 --device 或 --duration 同時使用")
    if args.file and not Path(args.file).expanduser().is_file():
        parser.error(f"找不到音檔：{args.file}")
    if args.silence <= 0 or args.max_command <= 0:
        parser.error("--silence 與 --max-command 必須大於 0")
    if args.wait_command <= 0:
        parser.error("--wait-command 必須大於 0")
    if args.kws_threads < 1 or args.sv_threads < 1 or args.asr_threads < 1:
        parser.error("threads 參數必須大於 0")
    if args.beam_size < 1:
        parser.error("--beam-size 必須大於 0")

    if args.device is not None and uses_microphone:
        try:
            args.device = AudioDeviceManager.from_sounddevice().resolve(args.device).index
        except (AudioDeviceError, OSError) as exc:
            parser.error(str(exc))

    try:
        if args.list_devices:
            return 0 if list_devices() > 0 else 1
        if args.users:
            return run_users(args)
        if args.delete_user:
            return run_delete_user(args)
        if args.enroll:
            return run_enroll(args)
        if args.wake:
            return run_wake(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    # 無頭環境（非 TTY）且未指定參數時，自動使用裝置 0、錄音 30 秒。
    if not args.file and not sys.stdin.isatty() and args.device is None and args.duration is None:
        print("偵測到非互動環境，自動使用裝置 0、錄音 30 秒")
        args.device = 0
        args.duration = 30

    if args.file:
        return run_file(args)
    return run_microphone(args)


def _add_device_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="輸入裝置：index、名稱片段、laptop、headset 或 default",
    )


def _add_asr_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--compute-type",
        type=str,
        default="float16",
        choices=["float16", "int8_float16", "int8"],
        help="模型推論精度（預設 float16）",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="ASR beam search 大小")
    parser.add_argument("--initial-prompt", type=str, default=None, help="Whisper initial prompt")
    parser.add_argument("--hotwords", type=str, default=None, help="Whisper hotwords")
    parser.add_argument("--asr-threads", type=int, default=4, help="ASR CPU threads")


def _add_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=str, default=None, help="使用者資料目錄")
    parser.add_argument("--models-dir", type=str, default=None, help="模型目錄")


def build_parser() -> argparse.ArgumentParser:
    """Build the v0.4 subcommand parser."""
    parser = argparse.ArgumentParser(
        prog="breeze-stt",
        description="Breeze ASR 25、喚醒詞與聲紋工具",
    )
    parser.set_defaults(
        command="mic",
        duration=None,
        device=None,
        compute_type="float16",
        beam_size=5,
        initial_prompt=None,
        hotwords=None,
        asr_threads=4,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    mic = subparsers.add_parser("mic", help="麥克風錄音並轉錄")
    mic.add_argument("--duration", type=int, default=None, help="固定錄音秒數")
    _add_device_option(mic)
    _add_asr_options(mic)

    file_parser = subparsers.add_parser("file", help="轉錄音檔")
    file_parser.add_argument("file", metavar="PATH", help="音檔路徑")
    _add_asr_options(file_parser)

    wake = subparsers.add_parser("wake", help="always-on 喚醒詞")
    _add_device_option(wake)
    _add_asr_options(wake)
    _add_paths(wake)
    wake.add_argument("--kws-threads", type=int, default=1, help="KWS threads")
    wake.add_argument("--sv-threads", type=int, default=1, help="聲紋 threads")
    wake.add_argument(
        "--keyword",
        default=None,
        help="只監聽指定喚醒詞；預設同時監聽所有註冊使用者的喚醒詞",
    )
    wake.add_argument(
        "--challenge",
        choices=["none", "digits"],
        default="none",
        help="防重播驗證：digits 會在喚醒後要求隨機數字",
    )
    wake.add_argument(
        "--kws-profile",
        choices=["balanced", "low-power"],
        default="balanced",
        help="KWS 設定檔；low-power 使用 chunk-16",
    )
    wake.add_argument(
        "--kws-chunk-size",
        type=int,
        choices=[8, 16],
        default=None,
        help="覆寫 KWS chunk size",
    )
    wake.add_argument(
        "--kws-precision",
        choices=["int8", "fp32"],
        default=None,
        help="覆寫 KWS encoder/joiner 精度",
    )
    wake.add_argument("--kws-score", type=float, default=1.0, help="KWS keyword score")
    wake.add_argument(
        "--kws-threshold",
        type=float,
        default=0.25,
        help="KWS keyword threshold",
    )
    wake.add_argument(
        "--kws-max-active-paths",
        type=int,
        default=4,
        help="KWS decoder beam width",
    )
    wake.add_argument(
        "--kws-trailing-blanks",
        type=int,
        default=1,
        help="KWS trailing blank frames",
    )
    wake.add_argument("--threshold", type=float, default=None, help="聲紋門檻")
    wake.add_argument("--margin", type=float, default=0.1, help="第一名／第二名分數差")
    wake.add_argument("--silence", type=float, default=0.8, help="指令結束靜音秒數")
    wake.add_argument("--max-command", type=float, default=10.0, help="指令最長秒數")
    wake.add_argument("--wait-command", type=float, default=5.0, help="等待指令秒數")
    wake.add_argument(
        "--ack",
        choices=["toast", "popup", "beep", "text", "none"],
        default="toast",
        help="喚醒回應方式",
    )

    enroll = subparsers.add_parser("enroll", help="註冊使用者聲紋")
    enroll.add_argument("enroll", metavar="USER", help="使用者名稱")
    enroll.add_argument("--files", dest="enroll_files", nargs="+", default=None, help="註冊音檔")
    enroll.add_argument("--count", dest="enroll_count", type=int, default=3, help="互動錄音次數")
    enroll.add_argument("--threshold", type=float, default=None, help="聲紋門檻")
    enroll.add_argument(
        "--keyword",
        default=None,
        help="喚醒詞",
    )
    _add_device_option(enroll)
    enroll.add_argument("--sv-threads", type=int, default=1, help="聲紋 threads")
    _add_paths(enroll)

    users = subparsers.add_parser("users", help="列出或刪除使用者")
    users.add_argument("action", nargs="?", choices=["list", "delete"], default="list")
    users.add_argument("user", nargs="?", help="要刪除的使用者")
    users.add_argument("--data-dir", type=str, default=None, help="使用者資料目錄")

    keywords = subparsers.add_parser("keywords", help="列出、新增或刪除喚醒詞")
    keywords.add_argument(
        "keyword_action",
        metavar="ACTION",
        nargs="?",
        choices=["list", "add", "delete"],
        default="list",
        help="list（預設）、add 或 delete",
    )
    keywords.add_argument("keyword_text", nargs="?", help="喚醒詞文字或要刪除的 key")
    keywords.add_argument("--tokens", dest="keyword_tokens", help="手動指定 KWS token")
    keywords.add_argument("--key", dest="keyword_key", help="自訂喚醒詞 key")
    _add_paths(keywords)

    subparsers.add_parser("devices", help="列出音訊輸入裝置")
    return parser


def _resolve_device(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.device is None:
        return
    try:
        args.device = AudioDeviceManager.from_sounddevice().resolve(args.device).index
    except (AudioDeviceError, OSError) as exc:
        parser.error(str(exc))


def _validate_asr(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.beam_size < 1:
        parser.error("--beam-size 必須大於 0")
    if args.asr_threads < 1:
        parser.error("--asr-threads 必須大於 0")


def _validate_wake(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold 必須在 0 到 1 之間")
    if not 0.0 <= args.margin <= 1.0:
        parser.error("--margin 必須在 0 到 1 之間")
    if args.silence <= 0 or args.max_command <= 0 or args.wait_command <= 0:
        parser.error("時間參數必須大於 0")
    if args.kws_threads < 1 or args.sv_threads < 1:
        parser.error("threads 必須大於 0")
    if args.kws_score <= 0:
        parser.error("--kws-score 必須大於 0")
    if not 0.0 <= args.kws_threshold <= 1.0:
        parser.error("--kws-threshold 必須在 0 到 1 之間")
    if args.kws_max_active_paths < 1:
        parser.error("--kws-max-active-paths 必須大於 0")
    if args.kws_trailing_blanks < 0:
        parser.error("--kws-trailing-blanks 不能小於 0")


def _dispatch_v4(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    command = args.command or "mic"
    if command == "devices":
        return 0 if list_devices() > 0 else 1
    if command == "keywords":
        return run_keywords(args)
    if command == "users":
        if args.action == "delete":
            if not args.user:
                parser.error("users delete 需要使用者名稱")
            args.delete_user = args.user
            return run_delete_user(args)
        return run_users(args)
    if command in {"mic", "wake", "enroll"}:
        _resolve_device(parser, args)
    if command == "mic":
        _validate_asr(parser, args)
        if args.duration is not None and args.duration <= 0:
            parser.error("--duration 必須大於 0")
        return run_microphone(args)
    if command == "file":
        _validate_asr(parser, args)
        if not Path(args.file).expanduser().is_file():
            parser.error(f"找不到音檔：{args.file}")
        return run_file(args)
    if command == "enroll":
        if args.enroll_count < 2:
            parser.error("--count 至少為 2")
        if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
            parser.error("--threshold 必須在 0 到 1 之間")
        if args.sv_threads < 1:
            parser.error("--sv-threads 必須大於 0")
        return run_enroll(args)
    if command == "wake":
        _validate_asr(parser, args)
        _validate_wake(parser, args)
        return run_wake(args)
    parser.error(f"未知 command：{command}")
    return 2


def _is_legacy_invocation(argv: list[str]) -> bool:
    if not argv:
        return False
    first = argv[0]
    if first in {"-h", "--help"}:
        return False
    return first.startswith("-")


def main(argv: list[str] | None = None) -> int:
    """Dispatch a subcommand, with deprecated flat-flag compatibility."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if _is_legacy_invocation(arguments):
        print(
            "警告：舊版 flags 已 deprecated；請改用 "
            "breeze-stt mic/file/wake/enroll/users/devices。",
            file=sys.stderr,
        )
        return _legacy_main(arguments)
    parser = build_parser()
    args = parser.parse_args(arguments)
    try:
        return _dispatch_v4(parser, args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1


def run() -> int:
    """Console-script entry point with graceful Ctrl+C handling."""
    try:
        return main()
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(run())
