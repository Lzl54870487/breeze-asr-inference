"""Breeze ASR 25 離線語音辨識工具（faster-whisper / CTranslate2）。"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

if sys.platform == "win32":
    # conda 環境中的 Intel MKL 與 faster-whisper 使用的 LLVM OpenMP 會衝突。
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _configure_stdio():
    """避免 Windows cp950 或 Linux POSIX locale 造成中文輸出失敗。"""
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
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    from faster_whisper import WhisperModel
except (ImportError, OSError) as exc:  # PortAudio 缺失時會是 OSError
    print(f"錯誤：無法載入必要套件：{exc}", file=sys.stderr)
    print("請先執行 `pixi install`，或參考 README 安裝系統音訊套件。", file=sys.stderr)
    raise SystemExit(1)

CT2_MODEL_ID = "SoybeanMilk/faster-whisper-Breeze-ASR-25"
TARGET_SR = 16000


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            elapsed = time.perf_counter() - self.start
            print(f"  [{self.name}] {elapsed:.2f}s")
        return False


def _clean_name(name):
    """裝置名稱可能含換行或控制字元，輸出前壓成單行。"""
    return " ".join(str(name).split())


def list_devices():
    """列出輸入裝置，回傳可用輸入裝置數量。"""
    devices = sd.query_devices()
    try:
        default_input = sd.default.device[0]
    except (TypeError, IndexError):
        default_input = None

    inputs = [(i, dev) for i, dev in enumerate(devices) if dev["max_input_channels"] > 0]
    print("=== 可用的音訊輸入裝置 ===")
    if not inputs:
        print("  （找不到輸入裝置，請確認麥克風已連接）")
    for i, dev in inputs:
        marker = " [預設]" if i == default_input else ""
        print(f"  [{i}] {_clean_name(dev['name'])}{marker} (輸入頻道: {dev['max_input_channels']})")
    print()
    return len(inputs)


def select_device():
    while True:
        if list_devices() == 0:
            raise SystemExit("找不到可用的麥克風裝置。")
        try:
            raw = input("請選擇麥克風裝置編號（直接 Enter 使用預設裝置）: ").strip()
        except EOFError:
            print()
            raise SystemExit("已取消裝置選擇。") from None

        if not raw:
            try:
                default_input = sd.default.device[0]
            except (TypeError, IndexError):
                default_input = None
            if default_input is None or default_input < 0:
                print("沒有可用的預設裝置，請輸入編號。\n")
                continue
            return default_input

        try:
            index = int(raw)
            info = sd.query_devices(index)
        except ValueError:
            print("請輸入數字編號。\n")
            continue
        except sd.PortAudioError:
            print("裝置編號不存在，請重新輸入。\n")
            continue

        if info["max_input_channels"] <= 0:
            print("此裝置沒有輸入頻道，請重新選擇。\n")
            continue
        return index


def get_input_samplerate(device=None):
    """取得裝置預設輸入取樣率，失敗時回退 16 kHz。"""
    try:
        info = sd.query_devices(device, "input")
        rate = int(round(float(info["default_samplerate"])))
        return rate if rate > 0 else TARGET_SR
    except (sd.PortAudioError, TypeError, ValueError):
        return TARGET_SR


def _input_samplerates(device):
    """優先使用 16 kHz，失敗時改用裝置預設取樣率再重採樣。"""
    rates = [TARGET_SR]
    default_rate = get_input_samplerate(device)
    if default_rate != TARGET_SR:
        rates.append(default_rate)
    return rates


def record_audio(duration, device=None):
    if duration <= 0:
        raise ValueError("錄音秒數必須大於 0")

    samplerates = _input_samplerates(device)
    last_error = None
    for position, samplerate in enumerate(samplerates):
        try:
            print(f"開始錄音 {duration} 秒...（{samplerate} Hz，請說話）")
            frames = int(duration * samplerate)
            recording = sd.rec(
                frames, samplerate=samplerate, channels=1,
                dtype=np.float32, device=device,
            )
            sd.wait()
            print("錄音完成\n")
            return resample(recording.flatten(), samplerate)
        except sd.PortAudioError as exc:
            last_error = exc
            if position + 1 < len(samplerates):
                print(f"  {samplerate} Hz 無法使用，改用裝置預設取樣率重試...")

    raise last_error or RuntimeError("無法開啟麥克風")


def _record_interactive_at(samplerate, device):
    chunks = []

    def callback(indata, frames, _time, status):
        if status:
            print(f"  [音訊警告] {status}", file=sys.stderr)
        chunks.append(indata.copy())

    try:
        input("按 Enter 開始錄音...")
    except EOFError:
        raise RuntimeError(
            "非互動環境無法使用按鍵錄音，請加上 --duration 指定秒數。"
        ) from None
    print(f"錄音中...（{samplerate} Hz，再按 Enter 結束）")
    with sd.InputStream(
        samplerate=samplerate, channels=1, dtype="float32",
        device=device, callback=callback,
    ):
        try:
            input()
        except EOFError:
            pass
    print()

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return resample(np.concatenate(chunks).flatten(), samplerate)


def record_audio_interactive(device=None):
    samplerates = _input_samplerates(device)
    last_error = None
    for position, samplerate in enumerate(samplerates):
        try:
            return _record_interactive_at(samplerate, device)
        except sd.PortAudioError as exc:
            last_error = exc
            if position + 1 < len(samplerates):
                print(f"  {samplerate} Hz 無法使用，改用裝置預設取樣率重試...")

    raise last_error or RuntimeError("無法開啟麥克風")


def resample(audio, orig_sr, target_sr=TARGET_SR):
    audio = np.asarray(audio, dtype=np.float32).flatten()
    if audio.size == 0:
        return audio
    if orig_sr == target_sr:
        return audio
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"無效的取樣率：{orig_sr} -> {target_sr}")

    target_len = max(1, int(round(audio.size * target_sr / orig_sr)))
    if audio.size == 1:
        return np.full(target_len, audio[0], dtype=np.float32)

    positions = np.linspace(0.0, audio.size - 1, target_len, dtype=np.float64)
    samples = np.arange(audio.size, dtype=np.float64)
    return np.interp(positions, samples, audio).astype(np.float32)


def _load_audio_ffmpeg(path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"無法解碼 {path.name}：soundfile 不支援此格式，且找不到 ffmpeg。"
            "請安裝 ffmpeg（pixi 環境已內建），或改用 wav/flac/mp3 檔案。"
        )

    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(TARGET_SR),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg 解碼失敗（{path.name}）：{detail or '未知錯誤'}")

    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"ffmpeg 解碼後沒有音訊資料：{path}")
    return audio


def load_audio(file_path):
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到音檔：{path}")

    try:
        audio, samplerate = sf.read(str(path), dtype="float32", always_2d=True)
    except (RuntimeError, ValueError) as exc:
        print(f"  soundfile 無法解碼 {path.name}，改用 ffmpeg 解碼...")
        print(f"  （原因：{exc}）", file=sys.stderr)
        return _load_audio_ffmpeg(path)

    audio = audio.mean(axis=1)
    return resample(audio, samplerate)


def load_model(compute_type="float16"):
    try:
        return WhisperModel(CT2_MODEL_ID, device="cuda", compute_type=compute_type)
    except Exception as exc:
        print(f"  CUDA 無法使用（{exc}），回退至 CPU (int8)", file=sys.stderr)
        return WhisperModel(CT2_MODEL_ID, device="cpu", compute_type="int8")


def transcribe(model, audio):
    segments, _info = model.transcribe(audio, beam_size=5, language="zh")
    return "".join(segment.text for segment in segments)


def _data_dir(args):
    from wake_engine import DEFAULT_DATA_DIR

    return Path(args.data_dir).expanduser() if args.data_dir else DEFAULT_DATA_DIR


def _models_dir(args):
    from wake_engine import DEFAULT_MODELS_DIR

    return Path(args.models_dir).expanduser() if args.models_dir else DEFAULT_MODELS_DIR


def run_users(args):
    from voiceprint import UserStore

    store = UserStore(_data_dir(args) / "users.json")
    if not store.users:
        print("尚未註冊任何使用者。")
        return 0

    print("=== 已註冊使用者 ===")
    print(f"{'使用者':<20} {'聲紋數':>6} {'門檻':>6} {'喚醒詞':<18} 更新時間")
    for name in sorted(store.users):
        record = store.users[name]
        keyword = record.get("keyword") or "-"
        updated = (record.get("updated_at") or "")[:19].replace("T", " ")
        print(
            f"{name:<20} {len(record.get('embeddings', [])):>6}"
            f" {float(record.get('threshold', 0.6)):>6.2f} {keyword:<18} {updated}"
        )
    print()
    print(f"資料檔：{store.path}")
    return 0


def run_delete_user(args):
    from voiceprint import UserStore

    store = UserStore(_data_dir(args) / "users.json")
    if store.remove(args.delete_user):
        print(f"已刪除使用者：{args.delete_user}")
        return 0
    print(f"找不到使用者：{args.delete_user}", file=sys.stderr)
    return 1


def _pairwise_similarity(embeddings):
    vectors = [np.asarray(item, dtype=np.float32) for item in embeddings]
    values = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            values.append(float(np.dot(vectors[i], vectors[j])))
    return values


def run_enroll(args):
    from voiceprint import SpeakerVerifier, UserStore
    from wake_engine import DEFAULT_KEYWORD, WAKE_WORDS, ensure_models

    models = ensure_models(_models_dir(args))
    verifier = SpeakerVerifier(models.speaker_model)
    keyword = args.keyword or DEFAULT_KEYWORD
    display = WAKE_WORDS[keyword]["display"]

    audios = []
    if args.enroll_files:
        if len(args.enroll_files) < 2:
            print("錯誤：--enroll-files 至少需要 2 個音檔。", file=sys.stderr)
            return 1
        for path in args.enroll_files:
            try:
                audios.append(load_audio(path))
                print(f"  已載入 {path}")
            except (FileNotFoundError, RuntimeError) as exc:
                print(f"錯誤：{exc}", file=sys.stderr)
                return 1
    else:
        if not sys.stdin.isatty():
            print(
                "錯誤：非互動環境無法錄音，請改用 --enroll-files 指定音檔。",
                file=sys.stderr,
            )
            return 1
        device = args.device
        if device is None:
            device = select_device()
        for index in range(args.enroll_count):
            try:
                input(
                    f"[{index + 1}/{args.enroll_count}] 按 Enter 後說「{display}」..."
                )
            except EOFError:
                print("已取消註冊。", file=sys.stderr)
                return 1
            try:
                audios.append(record_audio(2.0, device=device))
            except (sd.PortAudioError, ValueError) as exc:
                print(f"錯誤：{exc}", file=sys.stderr)
                return 1

    try:
        embeddings = [verifier.embed(audio, TARGET_SR) for audio in audios]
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

    store = UserStore(_data_dir(args) / "users.json")
    store.add(
        args.enroll,
        embeddings,
        threshold=args.threshold,
        keyword=keyword,
    )
    print(f"已註冊使用者：{args.enroll}（{len(embeddings)} 個聲紋）")
    print(f"資料檔：{store.path}")
    return 0


def _rms(samples):
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def _capture_command(stream, initial, sample_rate=TARGET_SR, silence=0.8, max_seconds=10.0):
    """Collect audio after a trigger until the speaker pauses."""
    block = int(0.1 * sample_rate)
    frames = [np.asarray(initial, dtype=np.float32).reshape(-1)]
    silent_blocks = 0
    waited_blocks = 0
    speaking = False
    silence_limit = max(1, int(round(silence / 0.1)))
    max_blocks = max(1, int(round(max_seconds / 0.1)))

    for _ in range(max_blocks):
        data, _overflow = stream.read(block)
        chunk = np.asarray(data, dtype=np.float32).reshape(-1)
        frames.append(chunk)
        level = _rms(chunk)

        if level >= 0.01:
            speaking = True
            silent_blocks = 0
        elif speaking:
            silent_blocks += 1
            if silent_blocks >= silence_limit:
                break
        else:
            waited_blocks += 1
            if waited_blocks >= 30:
                break

    return np.concatenate(frames), speaking


def run_wake(args):
    from voiceprint import SpeakerVerifier, UserStore
    from wake_engine import DEFAULT_KEYWORD, WAKE_WORDS, WakeWordEngine, ensure_models

    data_dir = _data_dir(args)
    store = UserStore(data_dir / "users.json")
    if not store.users:
        print("尚未註冊任何使用者，請先執行 --enroll。", file=sys.stderr)
        return 1

    keyword = args.keyword
    if keyword is None:
        keywords = {
            record.get("keyword")
            for record in store.users.values()
            if record.get("keyword")
        }
        if len(keywords) == 1:
            keyword = next(iter(keywords))
        elif len(keywords) > 1:
            print(
                "已註冊使用者使用了不同的喚醒詞，請以 --keyword 指定。",
                file=sys.stderr,
            )
            return 1
        else:
            keyword = DEFAULT_KEYWORD

    models = ensure_models(_models_dir(args))
    engine = WakeWordEngine(
        models_dir=_models_dir(args),
        data_dir=data_dir,
        keyword=keyword,
    )
    verifier = SpeakerVerifier(models.speaker_model)
    display = WAKE_WORDS[keyword]["display"]

    ring = deque(maxlen=20)  # 20 x 100ms = 2 seconds
    block = int(0.1 * TARGET_SR)
    asr_model = None

    print("===== 喚醒詞模式 =====")
    print(f"喚醒詞：{display}")
    print(f"已註冊使用者：{', '.join(sorted(store.users))}")
    print("持續監聽中，按 Ctrl+C 結束。\n")

    try:
        with sd.InputStream(
            samplerate=TARGET_SR,
            channels=1,
            dtype="float32",
            device=args.device,
        ) as stream:
            while True:
                data, _overflow = stream.read(block)
                chunk = np.asarray(data, dtype=np.float32).reshape(-1)
                ring.append(chunk)

                hit = engine.accept(chunk)
                if not hit:
                    continue

                print(f"\n偵測到喚醒詞：{hit}", flush=True)
                pre_audio = np.concatenate(list(ring))
                verify_audio = pre_audio[-int(1.5 * TARGET_SR):]
                if verify_audio.size < int(0.5 * TARGET_SR):
                    print("音訊太短，忽略。", file=sys.stderr)
                    engine.reset()
                    ring.clear()
                    continue

                try:
                    embedding = verifier.embed(verify_audio, TARGET_SR)
                except (RuntimeError, ValueError) as exc:
                    print(f"聲紋計算失敗：{exc}", file=sys.stderr)
                    engine.reset()
                    ring.clear()
                    continue
                user, score, scores = store.identify(
                    embedding,
                    threshold=args.threshold,
                    margin=args.margin,
                )
                if user is None:
                    top = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:3]
                    detail = ", ".join(f"{name}={value:.3f}" for name, value in top)
                    print(
                        f"未通過聲紋驗證（最高分 {score:.3f}"
                        + (f"；{detail}" if detail else "")
                        + "），忽略。",
                        file=sys.stderr,
                    )
                    engine.reset()
                    ring.clear()
                    continue

                print(f"使用者：{user}（相似度 {score:.3f}）", flush=True)
                asr_prefix = pre_audio[-int(0.5 * TARGET_SR):]
                audio, spoke = _capture_command(
                    stream,
                    asr_prefix,
                    silence=args.silence,
                    max_seconds=args.max_command,
                )
                if not spoke:
                    print("沒有收到指令音訊。", file=sys.stderr)
                else:
                    try:
                        if asr_model is None:
                            print("載入 Breeze ASR 25...", file=sys.stderr)
                            asr_model = load_model(args.compute_type)
                        text = transcribe(asr_model, audio)
                        print("\n=== 辨識結果 ===")
                        print(text)
                        print("================\n")
                    except Exception as exc:
                        print(f"錯誤：ASR 失敗：{exc}", file=sys.stderr)

                engine.reset()
                ring.clear()
    except sd.PortAudioError as exc:
        print(f"錯誤：無法開啟麥克風：{exc}", file=sys.stderr)
        print("請確認裝置支援 16kHz，或先以 --list-devices 檢查。", file=sys.stderr)
        return 1


def build_parser():
    parser = argparse.ArgumentParser(description="Breeze ASR 25 - 麥克風／音檔語音辨識")
    parser.add_argument("--duration", type=int, default=None,
                        help="固定錄音秒數（未指定則以 Enter 控制開始/結束）")
    parser.add_argument("--device", type=int, default=None,
                        help="音訊輸入裝置編號（未指定則互動選擇）")
    parser.add_argument("--list-devices", action="store_true",
                        help="列出可用輸入裝置後結束")
    parser.add_argument("--file", type=str, default=None,
                        help="直接辨識音檔（跳過錄音）")
    parser.add_argument("--compute-type", type=str, default="float16",
                        choices=["float16", "int8_float16", "int8"],
                        help="模型推論精度（預設 float16；VRAM 不足可用 int8_float16）")
    parser.add_argument("--wake", action="store_true",
                        help="持續監聽喚醒詞，通過聲紋驗證後啟動 ASR")
    parser.add_argument("--enroll", metavar="USER", default=None,
                        help="註冊使用者聲紋")
    parser.add_argument("--enroll-files", nargs="+", metavar="WAV", default=None,
                        help="以現有音檔註冊（需搭配 --enroll）")
    parser.add_argument("--enroll-count", type=int, default=3,
                        help="互動註冊錄音次數（預設 3）")
    parser.add_argument("--users", action="store_true",
                        help="列出已註冊使用者")
    parser.add_argument("--delete-user", metavar="USER", default=None,
                        help="刪除已註冊使用者")
    parser.add_argument("--keyword", choices=["hey_breeze", "ni_hao_xiaobu"],
                        default=None,
                        help="喚醒詞（預設沿用註冊時的喚醒詞，否則 hey_breeze）")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="聲紋相似度門檻（預設 0.6）")
    parser.add_argument("--margin", type=float, default=0.1,
                        help="第一名與第二名的最小分數差（預設 0.1）")
    parser.add_argument("--silence", type=float, default=0.8,
                        help="指令結束的靜音秒數（預設 0.8）")
    parser.add_argument("--max-command", type=float, default=10.0,
                        help="指令最長秒數（預設 10）")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="使用者資料目錄（預設 ~/.breeze_stt）")
    parser.add_argument("--models-dir", type=str, default=None,
                        help="模型目錄（預設 ./models）")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    mode_count = sum(
        bool(value)
        for value in (args.wake, args.enroll, args.users, args.delete_user)
    )
    if mode_count > 1:
        parser.error("--wake、--enroll、--users、--delete-user 只能擇一使用")
    if args.enroll_files and not args.enroll:
        parser.error("--enroll-files 必須搭配 --enroll")
    if args.file and (args.wake or args.enroll or args.users or args.delete_user):
        parser.error("--file 不能與喚醒詞／聲紋模式同時使用")
    if not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold 必須在 0 到 1 之間")
    if not 0.0 <= args.margin <= 1.0:
        parser.error("--margin 必須在 0 到 1 之間")
    if args.enroll_count < 2:
        parser.error("--enroll-count 至少為 2")
    if args.silence <= 0 or args.max_command <= 0:
        parser.error("--silence 與 --max-command 必須大於 0")

    try:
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

    if args.list_devices:
        return 0 if list_devices() > 0 else 1

    if args.duration is not None and args.duration <= 0:
        parser.error("--duration 必須大於 0")
    if args.file and (args.device is not None or args.duration is not None):
        parser.error("--file 不能與 --device 或 --duration 同時使用")
    if args.file and not Path(args.file).expanduser().is_file():
        parser.error(f"找不到音檔：{args.file}")

    # 無頭環境（非 TTY）且未指定參數時，自動使用裝置 0、錄音 30 秒。
    if not args.file and not sys.stdin.isatty() and args.device is None and args.duration is None:
        print("偵測到非互動環境，自動使用裝置 0、錄音 30 秒")
        args.device = 0
        args.duration = 30

    print("===== Breeze ASR 25 語音辨識 (faster-whisper) =====")
    total_start = time.perf_counter()

    if args.file:
        try:
            with Timer("載入音檔"):
                audio = load_audio(args.file)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            return 1
    else:
        try:
            device = args.device if args.device is not None else select_device()
            if args.duration is not None:
                with Timer("錄音"):
                    audio = record_audio(args.duration, device=device)
            else:
                with Timer("錄音"):
                    audio = record_audio_interactive(device=device)
        except sd.PortAudioError as exc:
            print(f"錯誤：無法開啟音訊裝置：{exc}", file=sys.stderr)
            print("請確認麥克風已連接，並以 --list-devices 檢查裝置編號。", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            return 1
        except RuntimeError as exc:
            print(f"錯誤：{exc}", file=sys.stderr)
            return 1

    if audio.size == 0:
        print("錯誤：沒有收到任何音訊，請確認麥克風權限與裝置是否正確。", file=sys.stderr)
        return 1

    with Timer("載入模型"):
        model = load_model(args.compute_type)

    with Timer("模型推論"):
        text = transcribe(model, audio)

    total_elapsed = time.perf_counter() - total_start
    print("  ───────────────────────────")
    print(f"  總計: {total_elapsed:.2f}s\n")

    print("=== 辨識結果 ===")
    print(text)
    print("================")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消。", file=sys.stderr)
        raise SystemExit(130) from None
