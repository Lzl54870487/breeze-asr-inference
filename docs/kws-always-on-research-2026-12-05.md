# 關鍵字喚醒（KWS）與 Always-On 語音架構調查報告

> 文件版本：1.0  
> 日期：2026-12-05  
> 專案：`STT_test` / breeze-asr-inference  
> 範圍：嵌入式 KWS 開源方案、always-on 架構、手機語音助理技術、Jetson 落地建議  
> 狀態：桌面研究與方案比較；尚未在 Jetson / ESP32 上實測

---

## 摘要

### 核心結論

1. **`sherpa-onnx` KWS 可以做到功能上的 always-on**：它支援串流解碼，可以持續餵入麥克風音訊並即時判斷關鍵詞。
2. **但它不是硬體級的 ultra-low-power always-on**：它跑在 Linux / CPU 上，靠 ONNX Runtime 持續推論；Jetson 的 SoC 仍必須保持清醒，功耗是數瓦等級，不是手機語音助理的 mW 等級。
3. **手機語音助理確實使用類似技術**：小型 KWS 神經網路 + 低功耗音訊 DSP / Always-On Processor / sensor hub。低功耗的關鍵是「硬體分區」，不是 ARM 指令集本身。
4. **Android 與 Apple 都是把 KWS 放在低功耗子系統**：
   - Android：`HotwordDetectionService`、`AlwaysOnHotwordDetector`、SoundTrigger HAL，支援 DSP 與非 DSP detector、硬體 trigger。
   - Apple：「Hey Siri」由 Always-On Processor（AOP）負責語音觸發；AOP 的「Always-On」指的是功能型態，不是真的永遠通電。
5. **Jetson Orin Nano 沒有手機式的 always-on 音訊島**：官方模組功耗檔位約 7–25W（依型號與模式），待機仍遠高於 MCU。若產品是插電設備，Jetson 單機跑 sherpa-onnx KWS 很合理；若是電池設備，應該加一顆低功耗衛星。
6. **建議的兩階段架構是正確的**：

   ```text
   KWS（always-on）→ 喚醒 → VAD 端點偵測 → ASR（Breeze ASR 25 via faster-whisper）
   ```

   這樣 Breeze ASR 25 不需要一直跑，只在喚醒後啟動。

### 建議方向

| 情境 | 建議 |
|---|---|
| 插電、Jetson 單機、中文／中英混合 | `sherpa-onnx` KWS（3M zh-en 模型）先做 PoC |
| 電池、低功耗、可加衛星 | ESP32-S3 + ESP-SR WakeNet（中文）或 microWakeWord（全開源英文） |
| 產品是 Android 手機／平板 | 研究 Android SoundTrigger / HotwordDetectionService + 廠商 DSP，不要用一般 App 長時間跑 KWS |
| 非 Espressif MCU、要求全開源 | TFLite Micro + DS-CNN／BC-ResNet 自行訓練 |
| 追求 sub-mW 等級 | 評估 Syntiant NDP、Knowles IA8201、Ambiq Apollo4 等 always-on 音訊晶片 |

### 兩輪調查的脈絡

- **第一輪**：盤點可在嵌入式系統部署的開源 KWS 方案，重點是模型大小、語言、授權、平台支援與自訂詞成本。
- **第二輪**：追問「sherpa-onnx KWS 能不能 always-on？」以及「手機語音助理為什麼能低功耗？」，重點從模型轉向硬體分區與系統架構。
- **合併結論**：模型選擇不是唯一問題；**KWS 要放在哪個運算域**，才是 always-on 功耗與產品形態的關鍵。

---

## 1. 問題定義

本專案目前已經有以 MediaTek Breeze ASR 25 為模型、faster-whisper（CTranslate2）為推論引擎的語音轉文字流程，支援：

- 麥克風按鍵錄音
- 固定秒數錄音
- 音檔辨識

下一個階段要加的是「關鍵字喚醒」：

1. 裝置平常安靜地聽。
2. 偵測到喚醒詞（例如「Hey Breeze」「你好小布」）後才啟動 ASR。
3. ASR 完成後回到監聽狀態。

這樣可以避免 Breeze ASR 25 一直佔用 GPU / CPU，也避免把一般對話全部轉成文字。

### 1.1 名詞釐清：Breeze ASR 25 vs faster-whisper

本專案有兩個容易混淆的名詞：

| 名稱 | 角色 | 說明 |
|---|---|---|
| MediaTek Breeze ASR 25 | **模型** | 聯發科 Research 以 Whisper-large-v2 為基礎，針對台灣國語與中英夾雜微調的 ASR 模型 |
| faster-whisper | **推論引擎** | SYSTRAN 的開源實作，使用 CTranslate2 載入轉換後的 Whisper 系列模型 |
| SoybeanMilk/faster-whisper-Breeze-ASR-25 | **模型轉換檔** | 把 Breeze ASR 25 轉成 CTranslate2 格式，供 faster-whisper 載入 |

所以：

- 我們的「主力模型」是 **Breeze ASR 25**。
- **faster-whisper 是執行這個模型的引擎**，不是模型本身。
- 它也不是 OpenAI Whisper；OpenAI Whisper 是 Breeze ASR 25 的基礎架構。

參考：

- <https://huggingface.co/MediaTek-Research/Breeze-ASR-25>
- <https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-25>
- <https://github.com/SYSTRAN/faster-whisper>

### 需要回答的問題

- KWS 能不能 always-on？
- 手機語音助理怎麼辦到的？
- Jetson 適不適合這樣做？
- 需不需要另外加低功耗硬體？
- 哪一個開源方案最適合本專案？

---

## 2. 技術分類

### 2.1 封閉詞彙 vs 開放詞彙

| 類型 | 說明 | 換喚醒詞 | 代表方案 |
|---|---|---|---|
| 封閉詞彙 KWS | 模型只認訓練時固定的幾個詞 | 需重新訓練或換模型 | ESP-SR WakeNet、多數 MCU KWS |
| 開放詞彙 KWS | 模型本質是小型 ASR，只解碼指定的詞 | 改關鍵詞檔即可，免重訓 | sherpa-onnx KWS |

對本專案來說，開放詞彙很重要：我們可以先用「Hey Breeze」測試，之後改成「你好小布」或產品名稱，不需要重新收集資料訓練。

### 2.2 Wake word vs command word

- **Wake word**：always-on、單一或少數詞、追求極低誤觸率。
- **Command word**：喚醒後才啟動，允許更大的詞彙與較高運算。
- ESP-SR 的 WakeNet 是 wake word；MultiNet 是 command recognition。

### 2.3 Streaming vs non-streaming

- **Streaming**：每 10–80ms 餵一小段音訊，模型維護內部狀態，適合 always-on。
- **Non-streaming**：一次吃完整段音訊，適合離線批次處理。

always-on 必須用 streaming 模型。

### 2.4 VAD / KWS / ASR 的分工

| 元件 | 功能 | 常見方案 |
|---|---|---|
| VAD | 判斷有沒有人說話 | Silero VAD、WebRTC VAD、ESP-SR VADNet |
| KWS | 判斷有沒有說出喚醒詞 | sherpa-onnx KWS、ESP-SR WakeNet、microWakeWord |
| ASR | 把語音轉成文字 | Breeze ASR 25（faster-whisper） |

三者不能互相取代。KWS 不會幫你判斷句子何時結束，VAD 也不會認得喚醒詞。

---

## 3. 開源方案盤點

以下資訊以 2026-12-05 的官方文件、GitHub、PyPI 為準。版本與數據可能隨時間變動。

### 3.1 sherpa-onnx KWS

- 專案：<https://github.com/k2-fsa/sherpa-onnx>
- 文件：<https://k2-fsa.github.io/sherpa/onnx/kws/index.html>
- 授權：Apache-2.0（程式與模型頁標示）
- 模型：
  - `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`（中英）
  - `sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01`（中文）
  - `sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`（英文）

**特性**

- 開放詞彙：改 keywords 檔即可換詞，不用重新訓練模型。
- 支援中英混合（zh-en 模型）。
- 中文關鍵詞可用 `cjkchar`、`cjkchar+bpe`、`full pinyin`、`partial pinyin` 等表示。
- 提供 Python / C API，支援 Linux、Windows、macOS、ARM64、Raspberry Pi、Android、iOS。
- PyPI 有 `manylinux aarch64` 與 `win_amd64` wheel，Jetson 可直接安裝。

**資源**

- 模型參數：3M
- 完整 fp32 壓縮檔：約 31MB
- int8 encoder：約 4.4MB
- decoder：約 743KB
- 執行時模型檔約 5–7MB（encoder + decoder + joiner + tokens）
- chunk 8：演算法延遲約 160ms
- chunk 16：演算法延遲約 320ms

**優點**

- 最適合「中文 / 中英混合 + 自訂詞 + Jetson」。
- 不需要每次換詞都重新訓練。
- 模型小，CPU 推論即可，不需要佔用 GPU。

**缺點 / 風險**

- zh-en 3M 模型是 2025-12 才發布，實戰資料還不多。
- 目前沒有官方針對台灣口音的準確率數據，必須自己測。
- 需要先做關鍵詞 token 轉換，設定比 openWakeWord 多一些步驟。
- 它是「小型 ASR + beam search」路線，誤觸率與 threshold 調校要花心思。

**適用**：Jetson / Linux / RPi / Android，尤其是中文與中英混合。

---

### 3.2 openWakeWord

- 專案：<https://github.com/dscripka/openWakeWord>
- 授權：Apache-2.0
- 預訓練模型：alexa、hey jarvis、hey mycroft、weather、timer 等

**特性**

- 以 80ms frame 串流推論，輸出 0–1 的分數。
- 共用 melspectrogram + speech embedding backbone，每個喚醒詞只加一個小分類器。
- 支援 ONNX Runtime、TFLite。
- 可選 Silero VAD、Speex 降噪。
- 單核 Raspberry Pi 3 可同時跑 15–20 個模型（官方說法）。

**資源**

- 共用 melspectrogram：約 1.07MB
- 共用 embedding model：約 1.30MB
- 每個喚醒詞：約 0.2–1.7MB
- 例如 alexa 約 835KB、hey jarvis 約 1.25MB

**準確率目標**

- false reject < 5%
- false accept < 0.5 次/小時

**限制**

- **官方預訓練模型只支援英文**。
- 中文需要自己用 TTS 合成資料訓練，沒有官方保證。
- 模型比 MCU 方案大，不適合 Cortex-M。

**適用**：Raspberry Pi / Jetson / Linux，英文喚醒詞。

---

### 3.3 microWakeWord

- 專案：<https://github.com/kahrendt/microWakeWord>
- 模型：<https://github.com/esphome/micro-wake-word-models>
- 授權：Apache-2.0

**特性**

- 專為 TensorFlow Lite for Microcontrollers 設計。
- 使用 16kHz、10ms stride、40 維特徵。
- 模型極小：v2 約 51–59KB，舊版約 113KB。
- 與 ESPHome / Home Assistant 生態整合。

**限制**

- README 明確標示 early release，訓練新模型對進階使用者仍很困難。
- 主要使用 Piper TTS 合成英文資料，英文為主。
- 中文自訂詞需要自己處理 TTS 與資料集。

**適用**：ESP32-S3、超低功耗、可接受自行訓練。

---

### 3.4 ESP-SR WakeNet

- 專案：<https://github.com/espressif/esp-sr>
- 文件：<https://docs.espressif.com/projects/esp-sr/en/latest/esp32s3/index.html>

**特性**

- 專為 ESP32 系列的低功耗 always-on 設計。
- WakeNet9 在 ESP32-S3：16KB RAM + 324KB PSRAM、3.0ms/frame（32ms frame）。
- WakeNet10：17KB RAM + 523KB PSRAM、7.1ms/frame。
- 官方測試（ESP32-S3-Korvo V4、WakeNet9 Alexa）：1m/3m 辨識率 94–98%，誤觸約 12 小時一次。
- 內建大量中文喚醒詞，例如「小愛同學」「嗨小歐」「你好小脈」「Hi 樂鑫」。
- WakeNet10 支援中、英、日、法、德、西、葡、俄。
- 有 AFE（AEC / NS / VAD），對實際產品很重要。

**授權注意**

- ESP-SR 使用 **ESPRESSIF MIT License**，開頭寫明「for use on all ESPRESSIF SYSTEMS products」。
- 這不是一般 OSI 認定的 open source；**只能免費用在 Espressif 晶片**。
- 模型多為預編譯二進位；自訂喚醒詞需走 Espressif 的 TTS 訓練流程，部分工具／服務不是完全開源。

**適用**：ESP32-S3 / C3 / C6 / P4，且可接受 Espressif 生態。

---

### 3.5 MCU 全開源路線

#### TFLite Micro micro_speech

- <https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/examples/micro_speech>
- 模型 < 20KB。
- 只有 4 個類別，屬於教學／PoC 等級。

#### google kws_streaming

- <https://github.com/google-research/google-research/tree/master/kws_streaming>
- Apache-2.0。
- 提供 DS-CNN、BC-ResNet、TC-ResNet、CRNN 等 streaming 模型。
- 可訓練後轉 TFLite，適合研究與自訂模型。
- 沒有現成中文喚醒詞。

#### ARM ML-KWS-for-MCU

- <https://github.com/ARM-software/ML-KWS-for-MCU>
- DS-CNN 模型檔案約 120KB / 582KB / 1.7MB。
- 最後更新 2019，適合當參考實作，不建議長期維護。

**適用**：超低功耗、非 Espressif MCU、團隊有能力做資料與訓練。

---

### 3.6 Vosk grammar

- 模型：<https://alphacephei.com/vosk/models>
- 中文 small 模型 `vosk-model-small-cn-0.22` 約 42MB，Apache-2.0。
- 可用 grammar 限制只辨識特定詞，當作「克難版 KWS」。
- 比 MCU 級 KWS 重很多，但在 RPi / Jetson 上很容易先跑起來。

**適用**：短期驗證、已有 Vosk 生態、可接受 42MB 模型與較高 CPU。

---

### 3.7 不建議或僅供比較

| 方案 | 原因 |
|---|---|
| Snowboy | 2021 後停更，GitHub 授權標示 NOASSERTION |
| Mycroft Precise | 2023 後幾乎停更 |
| Rhasspy / Raven | Rhasspy 主 repo 已 archived（2025-04） |
| Picovoice Porcupine | Repo 雖是 Apache-2.0，但 runtime 專有、需 AccessKey，商用授權要另外談 |
| Edge Impulse | 訓練與 EON 工具鏈是雲端／專有服務 |

---

## 4. 方案比較表

| 方案 | 定位 | 授權 | 語言 | 模型 / 記憶體 | 平台 | 自訂詞 | 評價 |
|---|---|---|---|---|---|---|---|
| sherpa-onnx KWS | 開放詞彙 KWS | Apache-2.0 | 中 / 英 | 3M；int8 約 5–7MB | Linux、ARM64、RPi、Android、iOS、Windows | 免重訓 | ★★★★★ |
| openWakeWord | Wake word | Apache-2.0 | 英文預訓練 | 共用約 2.4MB + 每詞 0.2–1.7MB | Linux x86/ARM64、RPi | TTS 訓練 | ★★★★☆ |
| microWakeWord | MCU Wake word | Apache-2.0 | 英文為主 | 51–113KB | ESP32-S3、TFLite Micro | Piper TTS 訓練 | ★★★★☆ |
| ESP-SR WakeNet | Wake word | Espressif 自訂 MIT 類 | 中 / 英 / 多語 | 16–20KB RAM + 324–523KB PSRAM | ESP32、S3、C3、C5、C6、P4 | 內建多組；自訂需 Espressif 流程 | ★★★★★（限 ESP） |
| TFLite Micro micro_speech | MCU 入門 | Apache-2.0 | 英文 4 類 | < 20KB | Cortex-M | 需自行訓練 | ★★☆☆☆ |
| google kws_streaming | 訓練框架 | Apache-2.0 | 自訂 | DS-CNN / BC-ResNet 等 | TFLite、MCU、手機 | 需自行訓練 | ★★★☆☆ |
| Vosk grammar | 語法限制 ASR | Apache-2.0 | 中文 42MB | 42MB+ | RPi、Android、Linux | grammar | ★★★☆☆ |

---

## 5. Always-On 的真正含義與手機架構

### 5.1 兩種 always-on

| 型態 | 做法 | 功耗 | 例子 |
|---|---|---|---|
| 軟體 always-on | 應用處理器保持清醒，持續跑 KWS | 高（W 級） | Jetson 上跑 sherpa-onnx |
| 硬體 always-on | 低功耗 DSP / AOP / sensor hub 持續跑 KWS，主 CPU 睡眠 | 低（mW–數百 mW 級） | 手機語音助理、NDP、ESP32 |

手機語音助理屬於第二種。Jetson 單機跑 KWS 屬於第一種。

### 5.2 Android 怎麼做

Android 從 Android 12（API 31）開始提供 `HotwordDetectionService`，AOSP 原始碼明確寫著：

- 這個 service 同時支援 **DSP 與非 DSP detector**。
- 系統可以透過 **hardware trigger** 或 VoiceInteractionService 請求偵測。
- 搭配 `createAlwaysOnHotwordDetector`、`AlwaysOnHotwordDetector`、SoundTrigger HAL。

原始碼：

- <https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/core/java/android/service/voice/HotwordDetectionService.java>

重點：

- 這是 **SystemApi**，主要由系統語音助理 / OEM 使用，不是一般第三方 App 隨便就能長時間掛在背景。
- 真正的低功耗通常由 OEM 的 DSP / sensor hub 實作；`HotwordDetectionService` 是可插拔的介面。
- 一般 App 若自己用麥克風跑 KWS，會遇到前景服務、麥克風權限、電池最佳化與隱私政策限制。

### 5.3 Apple 怎麼做

Apple 的「Hey Siri」語音觸發由 **Always-On Processor（AOP）** 這類低功耗協處理器負責。Asahi Linux 的硬體文件就直接寫：

> AOP is the "Always-On Processor", which alludes more to the kind of functionality it implements (e.g. the 'Hey Siri' voice trigger) than it alludes to the fact that it should be always on (it's not).

來源：

- <https://github.com/AsahiLinux/docs/blob/main/docs/hw/soc/aop.md>

這句話很重要：**「Always-On」是功能描述，不代表整個 SoC 永遠全速運作**。手機是把 KWS 放在一個很小的低功耗子系統，主應用處理器可以睡眠。

### 5.4 其他手機 / 晶片

- 手機 SoC 通常有低功耗音訊 DSP / sensor hub（例如 Qualcomm Hexagon、MediaTek audio DSP 等），負責語音觸發、感測器融合。
- 專用 always-on 語音晶片：
  - Syntiant NDP 系列：官方宣稱可做到 sub-milliwatt 等級的 far-field voice / wake-word detection。
  - Knowles IA8201：always-on audio DSP。
  - Ambiq Apollo4：Cortex-M4 / M55 超低功耗 MCU，可跑 TFLite Micro。
- 這些方案的共同點：KWS 模型很小、專用 SRAM、硬體週邊與電源管理一起設計。

### 5.5 為什麼「手機是 ARM」不代表 Jetson 可以低功耗

手機的 ARM 應用處理器在待機時會進入 sleep，語音喚醒由低功耗島處理。Jetson Orin Nano：

- CPU 是效能導向的 Cortex-A78AE，不是 always-on 微控制器。
- 沒有手機式、公開可用的低功耗音訊 DSP / AOP 路徑。
- 官方模組功耗檔位約 7–25W（依型號與模式），待機仍遠高於 MCU。

所以：

- **功能上**：Jetson 可以 24/7 跑 sherpa-onnx KWS。
- **功耗上**：這不是手機語音助理那種 always-on；整個 SoC 都醒著。

---

## 6. sherpa-onnx KWS 能否 always-on？

### 6.1 功能面：可以

`sherpa-onnx` 的 `KeywordSpotter` 是串流 API：

- 持續餵入 16kHz 音訊 frame。
- 模型維護內部狀態。
- 每收到一段音訊就回傳是否命中關鍵詞。

因此「一直聽、命中就喚醒」在功能上是成立的。

### 6.2 功耗面：不是 ultra-low-power

`sherpa-onnx` 本身不負責電源管理，也不會把 CPU 放到低功耗島。它需要：

- Linux / Android / iOS 等作業系統
- ONNX Runtime
- 持續的 CPU 排程

在 Jetson 上，模型推論本身可能只占一個 CPU 核心的一小部分，但：

- CPU 不能進入深層 sleep
- 記憶體控制器、音訊周邊、作業系統都保持運作
- 整體功耗由 SoC 主導，不是由 3M 模型主導

### 6.3 手機 vs Jetson vs MCU 對照

| 項目 | 手機語音助理 | Jetson 單機 | MCU / NDP 衛星 |
|---|---|---|---|
| 常駐運算 | AOP / DSP / sensor hub | Cortex-A CPU | Cortex-M / NDP |
| 模型 | 極小 KWS | sherpa 3M | 50KB–1MB |
| 待機功耗 | mW 級 | 數 W | 數十–數百 mW 或 sub-mW |
| ASR | 喚醒後裝置 / 雲端 | 喚醒後 Jetson | 喚醒後 Jetson |
| 開放程度 | 系統 / OEM | 完全 | 依方案 |
| 適合 | 手機產品 | 插電邊緣裝置 | 電池 / always-on 產品 |

### 6.4 結論

- 問「sherpa-onnx KWS 可不可以 always-on？」→ **可以，功能上可以。**
- 問「它是不是手機那種 ultra-low-power always-on？」→ **不是。**
- 問「要不要調查手機類似技術？」→ **要，但調查重點不是模型，而是硬體分區與低功耗子系統。**

---

## 7. 本專案可選架構

### 方案 A：Jetson 單機（最快落地）

```text
麥克風
  ↓
16kHz ring buffer（保留 1–1.5 秒）
  ↓
sherpa-onnx KWS（CPU，持續串流）
  ↓ 命中
VAD 判斷句子結束
  ↓
Breeze ASR 25（faster-whisper / GPU）
  ↓
文字
```

**優點**

- 不需要額外硬體。
- 沿用現有 Jetson 與 Breeze ASR。
- 開發最快。

**缺點**

- Jetson 必須一直醒著，功耗數瓦。
- 若產品是電池供電，不適合。

**適合**：插電的桌面裝置、邊緣盒子、開發驗證。

---

### 方案 B：ESP32-S3 衛星（最省電的實用方案）

```text
ESP32-S3（WakeNet / microWakeWord）
  ↓ GPIO / UART / Wi-Fi
Jetson（收到 trigger 才啟動 ASR）
```

**優點**

- always-on 由 ESP32-S3 負責，功耗遠低於 Jetson。
- 中文可用 ESP-SR 內建喚醒詞。
- 全開源可用 microWakeWord。

**缺點**

- 多一顆硬體、多一個通訊通道。
- ESP-SR 授權限 Espressif 晶片。
- microWakeWord 中文支援較弱。

**適合**：電池設備、長時間待機、產品化。

---

### 方案 C：MCU / NDP（最極致低功耗）

- Cortex-M4 / M7 + TFLite Micro + DS-CNN / BC-ResNet。
- 或 Syntiant NDP、Knowles IA8201 等專用 always-on 晶片。
- 需要自行訓練中文模型、量化、調 threshold。

**優點**：功耗最低、成本可壓低。  
**缺點**：工程量大、中文資料與模型要自己做、工具鏈可能專有。

**適合**：量大、電池供電、成本敏感的產品。

---

### 7.4 建議與決策樹

```text
產品需要電池 / 長時間待機嗎？
├─ 否（插電）
│   └─ Jetson + sherpa-onnx KWS（方案 A）
└─ 是
    ├─ 產品是 Android 手機 / 平板
    │   └─ 研究 SoundTrigger / HotwordDetectionService + 廠商 DSP
    ├─ 可以加一顆衛星
    │   ├─ 中文 → ESP32-S3 + ESP-SR
    │   └─ 全開源 / 英文 → ESP32-S3 + microWakeWord
    └─ 不能加衛星
        └─ MCU / NDP + 自訓 KWS（方案 C）
```

---

## 8. 系統設計要點

### 8.1 喚醒詞選擇

- 3–4 音節，避開日常高頻詞。
- 中文／中英混合要確認模型 token 與發音。
- 建議先測 2–3 個候選詞，不要一開始就定死。
- 例如：「Hey Breeze」「你好小布」「小布小布」。

### 8.2 音訊格式

- 16kHz、單聲道、float32 或 int16。
- frame 10–30ms。
- 保留 1–1.5 秒 pre-roll，避免喚醒詞本身被吃掉。

### 8.3 Ring buffer 與 pre-roll

喚醒詞通常出現在句子開頭。若偵測到才開始錄音，會漏掉「Hey Breeze」之後的第一個字。做法：

- 持續把音訊寫入 ring buffer。
- 偵測到喚醒詞時，把 buffer 中最近 1–1.5 秒一起送進 ASR。

### 8.4 VAD 端點偵測

- KWS 只負責「有沒有喚醒詞」。
- 喚醒後用 VAD 判斷使用者何時說完。
- 可用 Silero VAD、WebRTC VAD 或 ESP-SR VADNet。
- 建議靜音 0.6–1.0 秒後結束。

### 8.5 Debounce / cooldown

- 同一句話可能連續觸發多個 frame。
- 命中後進入 1–2 秒 cooldown。
- 避免 ASR 被重複啟動。

### 8.6 ASR 載入策略

| 策略 | 優點 | 缺點 |
|---|---|---|
| 一直載入 Breeze ASR 25 | 喚醒後反應最快 | 佔用 VRAM / RAM，待機功耗較高 |
| 喚醒後才載入 | 待機省資源 | 首次載入多 3–7 秒 |
| 預熱但閒置 | 平衡 | 需要記憶體管理 |

Jetson Orin Nano 4GB 建議用 `int8_float16`，並考慮喚醒後才載入 Breeze ASR 25。

### 8.7 Process 隔離

- KWS 與 ASR 分開 process。
- KWS 掛掉不影響 ASR，反之亦然。
- 用 systemd / supervisor 管理。
- KWS process 可設 CPU affinity，避免跟 ASR 搶資源。

### 8.8 AEC / NS

- 若裝置會播放聲音，必須做 echo cancellation，否則喇叭聲可能誤觸。
- ESP-SR 的 AFE 已包含 AEC / NS / VAD。
- Linux 路線可用 WebRTC AEC、Speex、Silero VAD 組合。

### 8.9 隱私與安全

- always-on 麥克風是敏感功能，產品必須清楚告知使用者。
- 音訊預設不落盤、不離開裝置。
- 若需要雲端 ASR，至少要讓使用者可關閉。

---

## 9. 驗證計畫

### 9.1 指標

| 指標 | 目標 |
|---|---|
| False reject rate | 固定 false accept ≤ 0.5 次/小時時，FRR < 5% |
| False accept / hour | 越低越好；至少量 2–5 小時負向音訊 |
| 喚醒延遲 | p50 / p95，包含 KWS 推論與 chunk 延遲 |
| CPU 占用 | 單核百分比 |
| 記憶體 | RAM / VRAM / PSRAM |
| 功耗 | Jetson 整機瓦數、ESP32-S3 整機瓦數 |

### 9.2 測試資料

- 正向：
  - 10 位以上說話者，每人 20 次以上。
  - 不同距離（0.5m / 1m / 3m）。
  - 安靜、電視、音樂、聊天、街道噪音。
  - 可用 BreezyVoice TTS 產生中文正向樣本。
- 負向：
  - 2–5 小時中文／英文電視、Podcast、音樂、聊天。
  - 這比正向資料更能暴露誤觸問題。
- 公開資料：
  - MLCommons MSWC 有 Chinese 子集（CC-BY 4.0）。
  - Google Speech Commands 可作英文對照。

### 9.3 測試矩陣

| 候選 | 平台 | 喚醒詞 | 備註 |
|---|---|---|---|
| sherpa-onnx KWS zh-en 3M | Jetson | Hey Breeze / 你好小布 | 首選 |
| sherpa-onnx KWS zh-en 3M | Jetson | 小布小布 | 中文測試 |
| ESP-SR WakeNet | ESP32-S3 | 內建中文詞 | 低功耗對照 |
| microWakeWord | ESP32-S3 | Hey Breeze | 全開源對照 |

### 9.4 量測工具

- Jetson：`tegrastats`、`jtop`、`pidstat`、`perf`
- Linux：`pidstat -p <pid> 1`、`top -H`
- 功耗：USB power meter、INA219 / INA260
- 延遲：在程式內打 timestamp，記錄「最後一個音框進入」到「KWS 回傳命中」

### 9.5 整合步驟

1. 下載 sherpa-onnx KWS 3M 模型（31MB tar）。
2. 用官方 `sherpa-onnx-keyword-spotter` 先跑 test_wavs，確認環境正常。
3. 產生自訂 keywords 檔（中文用 pinyin / cjkchar）。
4. 寫一個 streaming loop，接麥克風與 ring buffer。
5. 命中後用 VAD 切句，送 Breeze ASR 25（faster-whisper）。
6. 量測延遲、CPU、功耗、誤觸率。
7. 若功耗不可接受，再加 ESP32-S3 衛星。

---

## 10. 風險與待確認

| 風險 | 說明 | 緩解 |
|---|---|---|
| 台灣口音 | 中文 KWS 多以普通話／簡體語料訓練 | 自建台灣口音測試集 |
| 中英混合 | 模型設計支援，但實際效果未知 | 先測 2–3 個混合詞 |
| 誤觸 | 電視、音樂、聊天可能觸發 | 2–5 小時負向資料 + threshold 調校 |
| 模型新 | sherpa zh-en 3M 2025-12 才發布 | 先 PoC，不要直接量產 |
| ESP-SR 授權 | 只限 Espressif 晶片 | 若用 ESP32 可接受；否則改用 TFLite Micro |
| 自訂詞流程 | ESP-SR 自訂需 Espressif 流程 | 先確認工具與授權 |
| Jetson 功耗 | 待機數瓦 | 加衛星或接受插電 |
| Android 限制 | 一般 App 無法做系統級 always-on | 用 SoundTrigger / 系統助理權限 |
| AEC | 播放時可能誤觸 | 使用 AEC / NS 前端 |
| 模型檔版控 | 31MB 不應進 git | 用下載腳本 + checksum |

---

## 11. 最終建議

> 多用戶聲紋註冊與個人化喚醒的完整規劃，見 `docs/multi-user-voiceprint-plan-2026-12-05.md`。

### 短期（1–2 週）

1. 在 Jetson 上做 sherpa-onnx KWS PoC。
2. 測「Hey Breeze」「你好小布」「小布小布」三個詞。
3. 量測 CPU、延遲、誤觸率。
4. 整合 `--wake` 模式與 Breeze ASR 25。

### 中期（產品化）

- 若功耗可接受：Jetson 單機。
- 若要電池：ESP32-S3 + ESP-SR（中文）或 microWakeWord（全開源）。
- 若產品是 Android：研究 SoundTrigger / HotwordDetectionService。

### 不建議

- 不要用 Breeze ASR 25／faster-whisper 當 always-on KWS。
- 不要用一般 Android App 長時間背景跑麥克風 KWS。
- 不要在沒有量測的情況下假設 Jetson 可以「手機級省電」。

---

## 12. 參考資料

### KWS 方案

- sherpa-onnx：<https://github.com/k2-fsa/sherpa-onnx>
- sherpa-onnx KWS 文件：<https://k2-fsa.github.io/sherpa/onnx/kws/index.html>
- sherpa-onnx KWS 預訓練模型：<https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html>
- openWakeWord：<https://github.com/dscripka/openWakeWord>
- microWakeWord：<https://github.com/kahrendt/microWakeWord>
- microWakeWord 模型：<https://github.com/esphome/micro-wake-word-models>
- ESP-SR：<https://github.com/espressif/esp-sr>
- ESP-SR 資源報告：<https://docs.espressif.com/projects/esp-sr/en/latest/esp32s3/benchmark/README.html>
- TFLite Micro micro_speech：<https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/examples/micro_speech>
- google kws_streaming：<https://github.com/google-research/google-research/tree/master/kws_streaming>
- ARM ML-KWS-for-MCU：<https://github.com/ARM-software/ML-KWS-for-MCU>
- Vosk 模型：<https://alphacephei.com/vosk/models>

### 手機 / Always-On 架構

- Android HotwordDetectionService：<https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/core/java/android/service/voice/HotwordDetectionService.java>
- Android SoundTrigger（AOSP）：<https://android.googlesource.com/platform/frameworks/base/+/refs/heads/main/core/java/android/hardware/soundtrigger/>
- Apple AOP（Asahi Linux 文件）：<https://github.com/AsahiLinux/docs/blob/main/docs/hw/soc/aop.md>
- Syntiant NDP：<https://www.syntiant.com/>

### 資料集 / VAD

- MLCommons MSWC：<https://mlcommons.org/datasets/multilingual-spoken-words/>
- Silero VAD：<https://github.com/snakers4/silero-vad>

---

## 附錄 A：關鍵數據速查

| 方案 | 模型大小 | 記憶體 / 算力 | 延遲 | 平台 |
|---|---|---|---|---|
| sherpa-onnx KWS 3M | int8 encoder 4.4MB；fp32 tar 31MB | CPU；約 5–7MB 模型 | 160ms / 320ms chunk | Linux / ARM64 / Android / iOS |
| openWakeWord | 每詞 0.2–1.7MB + 共用 2.4MB | RPi3 單核可跑 15–20 詞 | 80ms frame | Linux / RPi |
| microWakeWord | 51–113KB | ESP32-S3 | 10ms stride | ESP32-S3 |
| ESP-SR WakeNet9 | 約 324KB PSRAM | 16KB RAM；3ms/32ms frame | 約 32ms frame | ESP32-S3 |
| ESP-SR WakeNet10 | 約 523KB PSRAM | 17KB RAM；7.1ms/32ms frame | 約 32ms frame | ESP32-S3 |
| TFLite Micro micro_speech | < 20KB | Cortex-M | 20ms stride | MCU |
| ARM DS-CNN | 120KB–1.7MB | Cortex-M4/M7 | 30ms frame | MCU |
| Vosk small cn | 42MB | RPi / Android | 即時 | Linux / Android |

---

## 附錄 B：目前 package 整合狀態

目前已實作為可安裝的 `breeze_stt` package：

- `breeze_stt.audio`：錄音、重採樣、ffmpeg 解碼、CommandRecorder
- `breeze_stt.asr`：Breeze ASR 25（faster-whisper）
- `breeze_stt.wake_engine`：sherpa-onnx KWS 與模型管理
- `breeze_stt.wake_session`：always-on 喚醒 → 聲紋 → ASR
- `breeze_stt.voiceprint`：多用戶聲紋
- `breeze_stt.cli`：`--wake`、`--enroll`、`--users`、`--file`

流程：

```text
--wake
  ├─ 開啟麥克風串流
  ├─ 初始化 sherpa-onnx KeywordSpotter
  ├─ ring buffer（1–1.5 秒）
  ├─ 每 80–160ms 推論
  ├─ 命中 → debounce → 收集到 VAD 靜音
  ├─ 呼叫 Breeze ASR 25（faster-whisper）
  └─ 回到監聽
```

實際程式結構：

```text
breeze_stt/wake_engine.py   # KWS 串流與模型管理
breeze_stt/wake_session.py  # ring buffer、trigger、聲紋、ASR
breeze_stt/cli.py           # CLI 入口
breeze_stt/asr.py           # Breeze ASR 25 封裝
```

模型檔建議放在 `models/`，並加入 `.gitignore`；用下載腳本與 checksum 管理，不要進版控。

---

## 附錄 C：查證聲明

- 本報告的 GitHub / PyPI / 官方文件數據查證於 2026-12-05。
- 模型大小、延遲、功耗為官方文件或 release 標示；實際表現依硬體、麥克風、環境而異。
- 尚未完成 Jetson / ESP32 的實機量測；建議下一步以本報告第 9 節的測試矩陣驗證。
