"""Breeze ASR 25 離線語音辨識工具（faster-whisper / CTranslate2）。"""

import argparse
import os
import shutil
import subprocess
import sys
import time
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
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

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
