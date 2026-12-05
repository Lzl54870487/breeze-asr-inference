# Python API 使用方式

`breeze-stt` 是可直接安裝與引用的套件；CLI 只是其中一個入口。

## 安裝

```bash
pip install -e .
# 或
pixi run pip install -e .
```

安裝後可用：

```bash
breeze-stt --help
python -m breeze_stt --help
```

## ASR

```python
from breeze_stt import AsrEngine, load_audio

audio = load_audio("recording.wav")          # 16kHz mono float32
engine = AsrEngine(compute_type="float16")   # lazy load
text = engine.transcribe(audio)
print(text)
```

需要提示領域用詞時：

```python
engine = AsrEngine(
    initial_prompt="以下是台灣辦公室的會議記錄。",
    hotwords="Breeze ASR 25 小蔣 專案代號",
)
```

`AsrEngine` 會在第一次 `transcribe()` 時載入 Breeze ASR 25；CUDA 失敗會自動退回 CPU/int8。

## 聲紋註冊與比對

```python
from breeze_stt import ModelManager, SpeakerVerifier, UserStore, load_audio

paths = ModelManager().ensure_all()          # 缺少模型時自動下載
verifier = SpeakerVerifier(paths.speaker_model)
store = UserStore()

embedding = verifier.embed(load_audio("alice.wav"))
store.add("alice", [embedding], threshold=0.6, keyword="xiao_jiang")

user, score, all_scores = store.identify(embedding)
print(user, score, all_scores)
```

`UserStore` 預設位於 `~/.breeze_stt/users.json`，可用環境變數 `BREEZE_STT_DATA_DIR` 或傳入路徑覆寫。只儲存 normalized embedding，不儲存原始音檔。

## 音訊工具

```python
from breeze_stt import CommandRecorder, load_audio, record_audio, resample
from breeze_stt.audio import rms

audio = load_audio("48k_stereo.wav")         # 自動轉 16kHz mono
print(rms(audio))

mic = record_audio(3.0)                      # 錄 3 秒
resampled = resample(mic, 16000)
```

`CommandRecorder` 可供其他專案做「喚醒後收集指令、靜音停止」：

```python
from breeze_stt import CommandRecorder

recorder = CommandRecorder(silence=0.8, max_seconds=10.0)
audio, spoke = recorder.record(stream, initial_audio)
```

## 喚醒詞與回應

```python
from breeze_stt import AckNotifier, WakeWordEngine

engine = WakeWordEngine(keyword="xiao_jiang")
hit = engine.accept(frame, 16000)
if hit:
    AckNotifier("toast").notify("在")
```

`AckNotifier` 支援 `toast`、`popup`、`beep`、`text`、`none`。在非 Windows 平台，`beep` 會退回終端提示音。

## 模型與資料目錄

| 環境變數 | 用途 |
|---|---|
| `BREEZE_STT_MODELS_DIR` | KWS／聲紋模型目錄 |
| `BREEZE_STT_DATA_DIR` | 使用者聲紋與 keyword 檔目錄 |

裝置請用 `AudioDeviceManager` 解析，不要依賴固定 index：

```python
from breeze_stt import AudioDeviceManager

manager = AudioDeviceManager.from_sounddevice()
device = manager.resolve("laptop")
print(device.index, device.name, device.hostapi)
```

`resolve()` 支援 index、名稱片段、`laptop`、`headset`、`default`。

沒有設定時：

- 目前目錄有 `models/` → 使用它
- 否則模型放到 `~/.cache/breeze_stt/models`
- 使用者資料放到 `~/.breeze_stt`

## 低階 API

需要自訂流程時可直接組合：

- `ModelManager`
- `AudioDeviceManager`
- `open_input_stream`（`breeze_stt.audio`；自動處理裝置取樣率與 16kHz 正規化）
- `WakeWordStore`／`tokenize_wake_word`（`breeze_stt.wake_engine`；自訂喚醒詞）
- `WakeWordEngine`
- `SpeakerVerifier`
- `UserStore`
- `CommandRecorder`
- `AsrEngine`
- `WakeSession`

`WakeSession` 是現成的高階 always-on 流程；若你的專案已有自己的音訊來源，可以只使用前面的元件自行組裝。
