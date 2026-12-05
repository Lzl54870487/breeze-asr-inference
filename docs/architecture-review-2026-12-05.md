# 專案架構與程式維護審查

> 日期：2026-12-05  
> 範圍：`run.py`、KWS、聲紋、音訊處理、ASR、測試與文件  
> 狀態：已完成第一輪重構與驗證

---

## 1. 審查目標

- 降低 `run.py` 的耦合，讓 CLI、音訊、KWS、聲紋、ASR 各自獨立。
- 補強 Pythonic 風格與物件導向邊界。
- 在不改變使用行為的前提下改善推論設定與前後處理。
- 補齊單元測試與文件索引，方便後續維護。

---

## 2. 重構前的主要問題

| 問題 | 影響 |
|---|---|
| `run.py` 同時包含 CLI、錄音、重採樣、ffmpeg、ASR、KWS、聲紋與喚醒迴圈 | 難以測試、修改容易互相影響 |
| `ensure_models()` 一次下載所有模型 | 只註冊聲紋時也多下載 KWS |
| 喚醒詞與聲紋流程散落在函式中 | 狀態（ring buffer、cooldown）不易管理 |
| 只有固定 thread 數與固定 beam size | 無法依 Jetson / CPU 調效能 |
| 重採樣只用線性插值 | 降採樣時沒有 anti-alias，音質較差 |
| 缺少音訊、ASR、CLI 的單元測試 | 重構風險高 |

---

## 3. 重構後的模組

```text
pyproject.toml
run.py                    相容入口（python run.py）
breeze_stt/
  __init__.py             公開 API
  __main__.py             python -m breeze_stt
  cli.py                  CLI 解析與模式分派
  ack.py                  喚醒回應（「在」toast／popup／beep）
  audio.py                音訊裝置、錄音、重採樣、ffmpeg、CommandRecorder
  asr.py                  AsrEngine（lazy load、CUDA→CPU、轉錄後處理）
  devices.py              音訊裝置列舉、名稱／角色解析
  wake_engine.py          ModelManager、WakeWordStore、WakeWord、WakeWordEngine
  voiceprint.py           SpeakerVerifier、UserStore
  wake_session.py         WakeSession（always-on、pre-roll、聲紋、防重播、ASR）
  enrollment.py           EnrollmentService（互動與檔案註冊）
tests/                    audio / ASR / voiceprint / wake engine / CLI / ack
```

`pyproject.toml` 提供：

- `pip install -e .`
- `breeze-stt` console script
- `python -m breeze_stt`
- `from breeze_stt import AsrEngine, WakeSession, ...`

封裝驗證：

- `pip wheel . --no-deps` 成功產生 `breeze_stt-0.5.0-py3-none-any.whl`
- wheel 在暫存目錄中可獨立 `import breeze_stt`
- `python -m breeze_stt --help` 可在非專案目錄執行
- `sounddevice` 改成函式內延遲載入，沒有 PortAudio 時仍可 import 套件與使用 ASR API

### 物件邊界

| 類別 | 責任 |
|---|---|
| `AsrEngine` | 載入 Breeze ASR 25、CUDA/CPU fallback、轉錄與文字清理 |
| `WakeWordEngine` | 單一 KWS 串流與命中結果 |
| `WakeSession` | 喚醒後的狀態機：pre-roll → 聲紋 → 選用防重播 → 指令錄音 → ASR |
| `SpeakerVerifier` | 音訊 → 正規化聲紋 embedding |
| `UserStore` | 多用戶 JSON、正規化、1:N 搜尋、門檻與 margin |
| `EnrollmentService` | 註冊流程與品質檢查 |
| `ModelManager` | 模型路徑、按需下載、KWS/聲紋分開取得 |
| `CommandRecorder` | 喚醒後收集指令並在靜音時停止 |

---

## 4. 推論加速與資源調整

| 項目 | 調整 |
|---|---|
| KWS | 支援多關鍵詞、chunk-8／16、int8／fp32、score／threshold；`low-power` 使用 chunk-16 |
| 聲紋 | CAM++ 27MB、192 維；`--sv-threads` 可調 |
| ASR | `--beam-size`、`--asr-threads`、`--compute-type` 可調 |
| ASR 載入 | 通過聲紋後在背景載入，與指令錄音重疊；之後重用 |
| ASR 解碼 | `condition_on_previous_text=False`，降低短指令重複幻覺 |
| 模型下載 | 註冊只下載聲紋模型；喚醒模式才下載 KWS |
| 模型解壓 | 解壓前檢查成員路徑，拒絕 `../` 與非檔案／目錄項目 |

> 注意：Jetson 上的實際 RTF 與功耗仍需量測；目前數字是 Windows x86 的開發機數據。

---

## 5. 前處理與後處理

### 前處理

- 音訊統一轉為 16kHz 單聲道。
- 降採樣加入 windowed-sinc anti-alias fallback，減少線性插值的 aliasing。
- 檔案格式失敗時改用 ffmpeg 解碼。
- 錄音與喚醒串流優先使用 16kHz，失敗時退回裝置預設取樣率再即時重採樣。
- `CommandRecorder` 保留喚醒詞前 0.5 秒，並在靜音 0.8 秒後停止。

### 後處理

- `clean_transcript()` 去除多餘空白與空行，不插入會破壞中文的空格。
- `UserStore` 儲存正規化 embedding。
- 支援每位使用者獨立 threshold；`--threshold` 可全域覆寫。
- 1:N 比對同時檢查 threshold 與第一名/第二名 margin。

---

## 6. 測試

目前共有 70 個單元測試：

- `test_audio.py`：重採樣、RMS、音檔解碼、CommandRecorder
- `test_asr_engine.py`：文字清理、空音訊、參數驗證、prompt/hotwords
- `test_voiceprint.py`：註冊、辨識、margin、個人門檻、持久化
- `test_wake_engine.py`：keyword 檔（含 `xiao_jiang`）、模型路徑
- `test_run_cli.py`：CLI 預設值與新參數
- `test_ack.py`：喚醒回應模式與參數驗證
- `test_devices.py`：index、名稱、laptop／headset 與錯誤解析
- `test_docstrings.py`：module／public class／function／method docstring 檢查
- `test_wake_session.py`：喚醒流程、聲紋拒絕、空使用者
- `test_enrollment.py`：檔案／麥克風註冊
- `test_cli_dispatch.py`：CLI 分派與錯誤路徑

另外做過：

- 假麥克風串流 `Hey Breeze` → 聲紋 → ASR
- 假麥克風串流 `你好小布` → 聲紋 → ASR
- `breeze-stt file test.wav` 實際 Breeze ASR 推論
- `breeze-stt wake` 真實麥克風啟動與 Ctrl+C 結束

---

## 7. 尚未完成

- 在 Jetson Orin Nano 上量測 KWS/聲紋/ASR 的 RTF、CPU、RAM、功耗。
- 以真實台灣口音建立 5–10 人、多人、電視噪音的測試集。
- 將簡單能量 VAD 換成 Silero VAD 或 WebRTC VAD。
- anti-spoofing（重播攻擊）與資料庫加密。
- 模型下載 checksum 與 coverage badge。

---

## 8. 結論

這一輪把原本集中在 `run.py` 的流程拆成可測試的模組，並把 KWS、聲紋、ASR 的推論參數與前後處理明確化。功能與 CLI 行為保持相容；下一步應該以真實麥克風與 Jetson 量測取代目前 x86 的 PoC 數據。
