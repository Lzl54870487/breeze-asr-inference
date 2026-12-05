# breeze-asr-inference — Breeze ASR 25 語音辨識

基於聯發科 **Breeze ASR 25** 模型的離線語音辨識工具，支援 USB 麥克風即時收音與音檔辨識，使用 CTranslate2 推論引擎達到 GPU 加速。

---

## 環境需求

- **OS**：Windows 10 / 11，或 Ubuntu 22.04+（x86_64）
- **GPU**：NVIDIA GPU（CUDA 12.x + cuDNN 9），建議 VRAM 4GB 以上
- **Jetson**：Orin 系列需 JetPack 6.x；請使用 pip 安裝，並確認 CTranslate2 具備 CUDA 支援（見下方說明）
- **套件管理**：[pixi](https://pixi.sh)（Windows / Linux x86_64）
- **Git**：2.x

---

## 快速開始

```bash
# 安裝依賴
pixi install

# 執行語音辨識（互動模式：選麥克風 → 按 Enter 開始錄音 → 再按 Enter 結束）
pixi run python -m breeze_stt mic
# 或（相容舊指令）
pixi run python run.py
```

首次執行會自動從 HuggingFace 下載 Breeze ASR 25 的 CTranslate2 模型（約 3GB）。pixi 環境已內建 ffmpeg，可額外解碼 m4a／aac 等格式。

> 下列 `pixi run python run.py` 與 `pixi run python -m breeze_stt` 等價；`run.py` 只是相容入口。

> v0.4 起建議使用子命令：`mic`、`file`、`wake`、`enroll`、`users`、`devices`。舊版 flags 仍可用，但會顯示 deprecation warning。

### 安裝成 Python package

```bash
pip install -e .

breeze-stt --help
breeze-stt file recording.wav
```

也可以：

```bash
python -m breeze_stt --help
```

Python API：

```python
from breeze_stt import AsrEngine, load_audio

text = AsrEngine().transcribe(load_audio("recording.wav"))
print(text)
```

完整 API 請見 [`docs/python-api.md`](docs/python-api.md)。

開發規範與稽核結果請見 [`docs/coding-standards.md`](docs/coding-standards.md) 與 [`docs/code-audit-2026-12-06.md`](docs/code-audit-2026-12-06.md)。

---

## 使用方式

本專案提供七種操作模式，可依需求選擇。

| 指令 | 功能 |
|---|---|
| `breeze-stt mic` | 麥克風錄音（預設） |
| `breeze-stt file PATH` | 音檔轉錄 |
| `breeze-stt wake` | 喚醒詞模式 |
| `breeze-stt enroll USER` | 註冊聲紋 |
| `breeze-stt users` | 列出／刪除使用者 |
| `breeze-stt devices` | 列出輸入裝置 |

---

### 1. 按鍵控制錄音（無參數，預設模式）

適合**第一次使用**，程式會引導你選擇麥克風，按 Enter 控制開始與結束錄音。

```bash
pixi run python -m breeze_stt mic
```

**執行流程**：

1. 列出所有可用的音訊輸入裝置（含 index、host API、輸入頻道數）
2. 提示你輸入 index、名稱片段、`laptop` 或 `headset`
3. 按 **Enter** 開始錄音，再按 **Enter** 結束
4. 載入 Breeze ASR 25 模型（首次會從 HuggingFace 下載約 3GB）
5. 執行語音辨識
6. 輸出各環節計時與辨識結果

**範例**：

```
===== Breeze ASR 25 語音辨識 (faster-whisper) =====
=== 可用的音訊輸入裝置 ===
  [1] Headset (soundcore Liberty 4 NC) [預設] (MME, 1ch)
  [4] Microphone Array [預設] (MME, 6ch)
  [29] Headset (soundcore Liberty 4 NC) (Windows WASAPI, 1ch)

請選擇裝置編號／名稱／laptop／headset（直接 Enter 使用預設裝置）: laptop
按 Enter 開始錄音...
錄音中...（48000 Hz，再按 Enter 結束）

  [載入模型] 4.03s
  [模型推論] 0.99s
  ───────────────────────────
  總計: 5.03s

=== 辨識結果 ===
今天天氣真不錯
================
```

---

### 2. 列出音訊裝置（`devices`）

預先查看所有可用的麥克風裝置、host API 與 index，不執行辨識。

```bash
pixi run python -m breeze_stt devices
# 或
pixi run list-devices
```

**適合情境**：不確定裝置名稱時，先查看再搭配 `--device laptop`、`--device headset` 或名稱片段使用。

**範例**：

```
=== 可用的音訊輸入裝置 ===
  [4] Microphone Array (MME, 6ch)
  [29] Headset (soundcore Liberty 4 NC) (Windows WASAPI, 1ch)
```

---

### 3. 指定裝置錄音（`--device`）

已知裝置時，可用 index、名稱片段或角色（`laptop`／`headset`）直接指定麥克風。未指定 `--duration` 時為按鍵控制錄音，指定則為固定秒數。

```bash
pixi run python -m breeze_stt mic --device laptop           # 筆電麥克風，按鍵控制
pixi run python -m breeze_stt mic --device laptop --duration 30  # 固定 30 秒
```

**適合情境**：已確定要用哪支麥克風（例如 headset），不想每次都被提示選擇。

---

### 4. 自訂錄音長度（`--duration`）

指定固定秒數錄音。**未指定此參數時為按鍵控制模式**，指定後則在設定的秒數後自動停止。

```bash
# 按鍵控制（無 --duration，預設模式）
pixi run python -m breeze_stt mic

# 固定 5 秒（快速測試）
pixi run python -m breeze_stt mic --duration 5

# 固定 30 秒，指定裝置
pixi run python -m breeze_stt mic --device laptop --duration 30
```

**適合情境**：需要精確控制錄音長度，或希望自動停止不需手動操作。

---

### 5. 音檔直接辨識（`file`）

跳過麥克風錄音，直接辨識已存在的音檔。wav、flac、ogg、mp3 由 soundfile 直接解讀；m4a、aac 等 soundfile 不支援的格式會自動改用 ffmpeg 解碼（pixi 環境已內建 ffmpeg，pip 安裝則需先安裝系統 ffmpeg）。

```bash
pixi run python -m breeze_stt file your_audio.wav
pixi run python -m breeze_stt file recording.m4a
```

**執行流程**：

1. 讀取音檔 → 自動轉換為 16kHz 單聲道（若為立體聲則混合為單聲道）
2. 載入模型
3. 執行語音辨識
4. 輸出計時與結果

**適合情境**：已有錄好的音檔，或想批次處理現有錄音檔案。

**範例**：

```
===== Breeze ASR 25 語音辨識 (faster-whisper) =====
  [載入音檔] 0.01s
  [載入模型] 4.03s
  [模型推論] 0.99s
  ───────────────────────────
  總計: 5.03s

=== 辨識結果 ===
先去樓梯口再去廁所前面最後到飲水機
================
```

---

### 6. 喚醒詞 + 多用戶聲紋（`wake`）

持續監聽喚醒詞；偵測到後先用聲紋確認是哪一位已註冊使用者，通過後才啟動 Breeze ASR 25。若不同使用者註冊了不同喚醒詞，`wake` 會同時監聽所有已註冊的喚醒詞。

```bash
# 第一次使用：互動註冊；會自動下載 KWS 與聲紋模型（約 58MB）
pixi run python -m breeze_stt enroll alice

# 也可以用現有音檔註冊
pixi run python -m breeze_stt enroll alice --files a1.wav a2.wav a3.wav

# 查看已註冊使用者
pixi run python -m breeze_stt users

# 新增任意中文喚醒詞；會用 pypinyin 轉成模型音素
pixi run python -m breeze_stt keywords add "小愛小愛"
pixi run python -m breeze_stt keywords

# 用自訂喚醒詞註冊
pixi run python -m breeze_stt enroll alice --keyword xiao_ai_xiao_ai

# 啟動喚醒詞模式
pixi run python -m breeze_stt wake

# 只監聽指定喚醒詞
pixi run python -m breeze_stt enroll alice --keyword ni_hao_xiaobu
pixi run python -m breeze_stt wake --keyword ni_hao_xiaobu

# 低功耗 KWS：chunk-16，約快 30%，代價是多約 160ms 延遲
pixi run python -m breeze_stt wake --kws-profile low-power
# 或
pixi run wake-low-power

# 選用防重播驗證：喚醒後要求說出隨機 4 位數字
pixi run python -m breeze_stt wake --challenge digits
```

支援的喚醒詞：

| 參數 | 喚醒詞 |
|---|---|
| `hey_breeze`（預設） | Hey Breeze |
| `ni_hao_xiaobu` | 你好小布 |
| `xiao_jiang` | 小蔣小蔣 |
| 自訂 key | 例如 `xiao_ai_xiao_ai` → 小愛小愛 |

聲紋資料預設存在 `~/.breeze_stt/users.json`，自訂喚醒詞存在 `~/.breeze_stt/wake_words.json`；只儲存 embedding，不儲存原始音檔。模型會優先使用目前目錄的 `models/`；若不存在則使用 `~/.cache/breeze_stt/models`（可用 `--models-dir` 或 `BREEZE_STT_MODELS_DIR` 覆寫）。

> **注意**：聲紋不是高安全性的密碼。`--challenge digits` 是低成本的防重播措施，不是完整的 anti-spoofing；若需要對抗即時重播或合成語音，仍需 AASIST 類模型或第二因素驗證。

通過聲紋後預設會在螢幕上方中央顯示「在」toast 約 2.2 秒；可用 `--ack popup` 改成中央彈窗、`--ack text` 只輸出終端文字，或 `--ack none` 關閉提示。

KWS 模型選擇、chunk size／精度量測與帕雷托評估見 [`docs/kws-tuning-and-pareto-2026-12-06.md`](docs/kws-tuning-and-pareto-2026-12-06.md)。

---

### 效能調整

| 目標 | 設定 |
|---|---|
| 降低 VRAM | `--compute-type int8_float16` 或 `int8` |
| 降低 ASR 延遲 | 降低 `--beam-size`（例如 3，準確率可能略降） |
| 降低喚醒 CPU | `--kws-profile low-power`（chunk-16）；維持 `--kws-threads 1` |
| 聲紋加速 | `--sv-threads` 依 CPU 核心數調整 |
| 縮短首次喚醒延遲 | 通過聲紋後在背景預載 ASR，與指令錄音重疊 |
| 避免 ASR 常駐 | 預設不在待機時載入 Breeze ASR 25 |

### 提升辨識準確度

1. 先用 `--hotwords` / `--initial-prompt` 改善專有名詞與領域用詞，不需要重新訓練。
2. 如果仍不足，再評估 LoRA 微調；完整分析見 [`docs/asr-fine-tuning-plan-2026-12-06.md`](docs/asr-fine-tuning-plan-2026-12-06.md)。

---

### 參數參考

> 完整清單請用 `breeze-stt <command> --help`。舊版 flat flags 仍可用，但只作為相容層。

| 子命令 | 用途 |
|---|---|
| `mic` | 麥克風錄音並轉錄 |
| `file PATH` | 轉錄指定音檔 |
| `wake` | always-on KWS → 聲紋 → ASR |
| `enroll USER` | 互動或由音檔註冊聲紋 |
| `users` | 列出已註冊使用者 |
| `users delete USER` | 刪除已註冊使用者 |
| `keywords` | 列出、新增或刪除自訂喚醒詞 |
| `keywords add TEXT` | 以中文文字新增喚醒詞 |
| `keywords delete KEY` | 刪除自訂喚醒詞 |
| `devices` | 列出音訊輸入裝置 |

| 參數 | 適用子命令 | 預設值 | 說明 |
|---|---|---|---|
| `--duration` | `mic` | 無（按鍵模式） | 固定錄音秒數 |
| `--device` | `mic`、`wake`、`enroll` | 系統預設 | 裝置 index、名稱片段、`laptop`、`headset` 或 `default` |
| `--compute-type` | `mic`、`file`、`wake` | `float16` | 推論精度：`float16`／`int8_float16`／`int8` |
| `--beam-size` | `mic`、`file`、`wake` | `5` | ASR beam search 大小 |
| `--initial-prompt` | `mic`、`file`、`wake` | — | Whisper initial prompt |
| `--hotwords` | `mic`、`file`、`wake` | — | Whisper hotwords |
| `--asr-threads` | `mic`、`file`、`wake` | `4` | ASR CPU fallback threads |
| `--kws-threads` | `wake` | `1` | KWS 推論 threads |
| `--kws-profile` | `wake` | `balanced` | `balanced`（chunk-8）或 `low-power`（chunk-16） |
| `--kws-chunk-size` | `wake` | 依 profile | 手動指定 8 或 16 |
| `--kws-precision` | `wake` | `int8` | `int8` 或 `fp32` |
| `--kws-score` | `wake` | `1.0` | 關鍵詞 boosting 分數 |
| `--kws-threshold` | `wake` | `0.25` | 關鍵詞接受門檻 |
| `--kws-max-active-paths` | `wake` | `4` | 關鍵詞 decoder beam width |
| `--kws-trailing-blanks` | `wake` | `1` | 結尾 blank frame 數 |
| `--challenge` | `wake` | `none` | `digits` 啟用隨機數字防重播 |
| `--sv-threads` | `wake`、`enroll` | `1` | 聲紋推論 threads |
| `--keyword` | `wake`、`enroll` | 自動監聽所有註冊詞 | 指定時只監聽／註冊單一喚醒詞 key |
| `--threshold` | `wake`、`enroll` | 每人註冊門檻 | 聲紋相似度門檻 |
| `--margin` | `wake` | `0.1` | 第一名與第二名的分數差 |
| `--silence` | `wake` | `0.8` | 指令結束的靜音秒數 |
| `--max-command` | `wake` | `10` | 指令最長秒數 |
| `--wait-command` | `wake` | `5` | 喚醒後等待指令開始的秒數 |
| `--ack` | `wake` | `toast` | `toast`／`popup`／`beep`／`text`／`none` |
| `--data-dir` | `wake`、`enroll`、`users`、`keywords` | `~/.breeze_stt` | 使用者聲紋與自訂喚醒詞資料目錄 |
| `--models-dir` | `wake`、`enroll`、`keywords` | 自動 | KWS／聲紋模型目錄 |
| `--files` | `enroll` | — | 以現有音檔註冊（至少 2 個） |
| `--count` | `enroll` | `3` | 互動註冊錄音次數 |

> `file PATH` 使用位置參數，不接受 `--device`／`--duration`；音檔模式不需要麥克風。

> 建議使用 `breeze-stt mic --device laptop` 選筆電麥克風；不要依賴固定 index，因為 Windows 重開或藍牙重連後 index 會變。

---

## Linux / Jetson Orin Nano 部署

### 系統需求

| 項目 | 規格 |
|------|------|
| **OS** | Ubuntu 22.04+（x86_64）或 JetPack 6.x（Jetson Orin，ARM64） |
| **GPU** | NVIDIA GPU（CUDA 12.x + cuDNN 9），VRAM 4GB+ |
| **系統套件** | `portaudio19-dev`、`libsndfile1`、`ffmpeg`、`python3-venv` |

### 安裝方式

**選項 A：pixi（Windows / Linux x86_64）**

```bash
pixi install
pixi run python -m breeze_stt mic
```

> pixi 會一併安裝 portaudio、libsndfile 與 ffmpeg，不需要再以 `apt` 安裝這些套件。Jetson（linux-aarch64）不在 pixi 支援平台內，請使用選項 B。

**選項 B：pip + 系統依賴（含 Jetson）**

```bash
# 1. 系統依賴
sudo apt update
sudo apt install -y portaudio19-dev libsndfile1 ffmpeg python3-venv

# 2. Python 環境與套件
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-linux.txt

# 3. 執行
breeze-stt mic
# 或
python -m breeze_stt mic
```

或使用一鍵安裝腳本：

```bash
bash install_linux.sh
# 後續每次使用前: source .venv/bin/activate
```

### Jetson Orin Nano 注意事項

1. **CUDA 版本確認** — JetPack 6.x 內建 CUDA 12.x，CTranslate2 GPU 推論另需 cuDNN 9。安裝後可確認：

   ```bash
   python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"
   ```

   輸出 `0` 表示目前的 CTranslate2 不支援 CUDA（PyPI 的 aarch64 wheel 可能是 CPU-only）；需自行編譯含 CUDA 的 CTranslate2，或改用 NVIDIA Jetson 相容的 wheel。`AsrEngine` 偵測 CUDA 失敗時會自動退回 CPU／int8，但 1.5B 模型在 CPU 上會非常慢。

2. **compute_type 設定** — 預設 `float16`（需 ~3-4GB VRAM）。**Orin Nano 4GB 建議改用 `int8_float16`** 避免 OOM：

   ```bash
   python -m breeze_stt mic --compute-type int8_float16
   ```

   可用值：`float16`（最佳品質）、`int8_float16`（平衡）、`int8`（最省記憶體、CPU 推論適用）。

3. **麥克風權限** — 目前使用者需在 `audio` 群組（`sudo usermod -aG audio $USER`，重新登入後生效），或透過 PulseAudio／PipeWire 取得權限。可用 `arecord -l` 確認 ALSA 裝置，再以 `breeze-stt devices` 查看 sounddevice 索引。

4. **ARM64 wheel** — `faster-whisper` 依賴 `ctranslate2`，[PyPI](https://pypi.org/project/ctranslate2/) 雖有 aarch64 wheel，但 CUDA 支援視版本而定；若 `get_cuda_device_count()` 為 0，請參考 [CTranslate2 文件](https://github.com/OpenNMT/CTranslate2#building)自行編譯。

5. **首次下載** — 模型約 3GB，確認網路穩定或預先下載至 HuggingFace cache。

---

## 依賴說明

`pyproject.toml` 是 Python 依賴的來源；以下表格是 pixi／Linux 安裝時的對照。

### conda 依賴

| 套件 | 用途 |
|---|---|
| `python >=3.11,<3.13` | 執行環境 |
| `pip` | Python 套件安裝器 |
| `python-sounddevice >=0.5.1` | USB 麥克風音訊擷取（底層 portaudio） |
| `numpy >=1.26.0` | 音訊資料陣列處理與重採樣 |
| `ffmpeg >=6.1` | 音訊解碼後援（m4a／aac 等 soundfile 不支援的格式） |

### pip 依賴

| 套件 | 用途 |
|---|---|
| `faster-whisper >=1.1.0` | CTranslate2 推論引擎（含模型載入、特徵提取、解碼） |
| `pypinyin >=0.55.0` | 將中文自訂喚醒詞轉成 KWS 音素 token |
| `soundfile >=0.12.0` | 音檔讀取（支援 wav、flac、ogg、mp3 等格式） |
| `sherpa-onnx >=2.0.3` | KWS 與多用戶聲紋（speaker embedding） |

---

## 模型資訊

| 項目 | 內容 |
|---|---|
| **原始模型** | [MediaTek Research Breeze ASR 25](https://huggingface.co/MediaTek-Research/Breeze-ASR-25) |
| **基礎架構** | OpenAI Whisper-large-v2（1.5B 參數） |
| **推論格式** | CTranslate2（[SoybeanMilk/faster-whisper-Breeze-ASR-25](https://huggingface.co/SoybeanMilk/faster-whisper-Breeze-ASR-25)） |
| **量化精度** | FP16（可選 INT8） |
| **推論設備** | NVIDIA GPU（CUDA；無法使用時自動回退 CPU） |
| **授權** | Apache 2.0 |

> **名詞釐清**：Breeze ASR 25 是模型；faster-whisper 是載入 CTranslate2 轉換檔的推論引擎，不是另一個模型。

### 模型特色

- 針對**台灣國語口音**進行微調
- 強化**中英夾雜（Code-switching）**辨識，準確度提升 56%
- 強化時間戳記對齊，適合字幕生成
- 中文訓練資料完全使用合成語音（BreezyVoice TTS）

### 論文

> **A Self-Refining Framework for Enhancing ASR Using TTS-Synthesized Data**
>
> Cheng-Kang Chou\*, Chan-Jan Hsu\*, Ho-Lam Chung, Liang-Hsuan Tseng, Hsi-Chun Cheng, Yu-Kuan Fu, Kuan-Po Huang, Hung-yi Lee
>
> arXiv: 2506.11130（2025）
>
> https://arxiv.org/abs/2506.11130

---

## 效能

### 實測數據（RTX 3070 Ti, test.wav, 5.8 秒音檔）

| 環節 | 舊版（HF Transformers） | 新版（faster-whisper） | 加速倍數 |
|---|---|---|---|
| 載入音檔 | 0.02s | 0.01s | — |
| 載入模型 | 6.94s | 4.03s | 1.7x |
| **模型推論** | **16.33s** | **0.99s** | **16.5x** |
| 總計 | 23.31s | **5.03s** | **4.6x** |

### 加速原理說明

加速來自三個層面：

1. **CTranslate2 推論引擎** — 底層使用 C++ 實作，避免 Python 逐層執行的 overhead，並針對 Transformer 結構進行 kernel 融合與記憶體優化。

2. **FP16 半精度運算** — 模型權重儲存為 FP16（16-bit 浮點數），相較 FP32 減少 50% 記憶體頻寬需求，Volta 以上 GPU 有專用 Tensor Core 加速 FP16 運算。

3. **INT8 量化支援** — 若改用 `compute_type="int8_float16"` 可再提升約 30% 速度（本專案預設 FP16 以維持最佳辨識品質）。

---

## 實作細節

### 終端機編碼處理

Windows 終端機預設使用 cp950 編碼，部分音訊裝置名稱含特殊字元（如 `®`）會導致 `UnicodeEncodeError`；Linux 在 POSIX locale 下也有相同風險。CLI 啟動時會將 stdout／stderr 重新設定為 UTF-8（無法轉換的字元以替換方式輸出）：

```python
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
```

### OpenMP 衝突處理

`faster-whisper` 使用 LLVM OpenMP（`libomp.dll`），但 conda 環境中的 Intel MKL 使用 `libiomp5md.dll`，載入時會發生衝突。設定環境變數跳過此檢查：

```python
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
```

此變數僅影響 OpenMP 初始化檢查，不影響效能與正確性。

---

## 專案架構

```
breeze-asr-inference/
├── .git/                  # Git 版本控制
├── .gitattributes         # 統一換行格式（文字檔 LF、腳本 LF）
├── .gitignore             # 排除 .pixi/、.venv/、models/、__pycache__、*.wav、產出物等
├── .github/workflows/     # GitHub Actions（ruff／mypy／tests／coverage／wheel）
├── .pixi/                 # pixi 虛擬環境（自動產生，不納入版本控制）
├── install_linux.sh       # Linux 一鍵安裝腳本
├── LICENSE                # Apache 2.0 授權
├── pixi.toml              # 專案環境設定檔（支援 win-64 / linux-64）
├── pixi.lock              # 依賴鎖定檔（pixi 自動管理）
├── pyproject.toml         # Python package 設定（dependencies／console script）
├── README.md              # 本文件
├── requirements-linux.txt # Linux pip 依賴清單
├── run.py                 # 相容入口（等同 python -m breeze_stt）
├── breeze_stt/            # 可安裝／可引用的 Python package
│   ├── __init__.py        # 公開 API
│   ├── __main__.py        # python -m breeze_stt
│   ├── cli.py             # argparse 與模式分派
│   ├── ack.py             # 「在」toast／彈窗／嗶聲
│   ├── audio.py           # 音訊擷取、重採樣、ffmpeg、VAD
│   ├── asr.py             # Breeze ASR 25 / faster-whisper
│   ├── devices.py         # 音訊裝置列舉與名稱／角色解析
│   ├── enrollment.py      # 聲紋註冊
│   ├── voiceprint.py      # 聲紋 embedding、使用者資料庫
│   ├── wake_engine.py     # KWS、模型管理、喚醒詞
│   └── wake_session.py    # always-on 喚醒 → 聲紋 → ASR
├── docs/                  # 調查與設計文件
├── tests/                 # 單元測試
└── models/                # 自動下載的模型（不納入版控）
```

> `test.wav` 是本機測試用音檔，因含個人語音內容不納入版控；請以 `breeze-stt file PATH` 指定自己的音檔。

### Package 架構

```
python -m breeze_stt / breeze-stt（breeze_stt.cli）
├── users / users delete → UserStore
├── enroll → EnrollmentService + SpeakerVerifier
├── wake → WakeSession（KWS → 聲紋 → ASR）
└── file / mic → AsrEngine

breeze_stt.audio        → resample / CommandRecorder / ffmpeg fallback
breeze_stt.asr          → AsrEngine（lazy load、CUDA→CPU、clean transcript）
breeze_stt.wake_engine  → ModelManager / WakeWord / WakeWordEngine
breeze_stt.voiceprint   → SpeakerVerifier / UserStore
breeze_stt.wake_session → always-on 串流與 pre-roll
breeze_stt.enrollment   → 互動與檔案註冊
breeze_stt.ack          → AckNotifier
```

---

## 常見問題

### 執行程式後系統音量好像變大／變小？

程式本身沒有呼叫任何系統音量 API；只有 `--ack beep` 或彈窗失敗時會發出短嗶聲，不會調整音量。

藍牙耳機常見的原因是：

1. 開啟麥克風時，耳機從 A2DP（音樂）切到 HFP（通話）模式，音量與音質感受會改變。
2. Windows 的「通訊」功能會自動降低其他聲音，結束後恢復，聽起來像音量變大。
3. 耳機本身的 absolute volume／AGC。

可檢查：控制台 → 音效 → 通訊 → 選「不執行任何動作」。`--device headset` 會優先選 WASAPI 的耳機麥克風，但仍會觸發 HFP。

### 使用耳機麥克風時，聲音變悶、變模糊？

這是藍牙耳機切到 **HFP（Hands-Free Profile）** 的正常現象：A2DP 是高音質立體聲，HFP 麥克風模式是單聲道窄頻，所以聽感會變悶。

建議：

- 喚醒輸入改用筆電麥克風：`--device laptop`（會選 Intel Microphone Array）；耳機只負責播放，就能維持 A2DP。
- 換麥克風後，聲紋需要重新註冊；不同麥克風的 embedding 可能不相容（實測耳機麥克風約 0.55，筆電麥克風約 0.76）。
- 若一定要用耳機麥克風，就只能接受 HFP 的音質與音量變化。

### 找不到麥克風，或出現 `PortAudioError`

1. 先執行 `pixi run python -m breeze_stt devices` 確認裝置名稱。
2. Windows：設定 → 隱私權 → 麥克風 → 允許桌面應用程式存取麥克風。
3. Linux：確認使用者在 `audio` 群組，且 PulseAudio／PipeWire 正常運作。
4. 若出現 `PortAudio library not found`，請用 pixi 安裝環境，或安裝 `portaudio19-dev`。

### 出現「CUDA 無法使用，回退至 CPU」

代表 CTranslate2 無法初始化 CUDA。請確認：

- NVIDIA 驅動程式正常（`nvidia-smi`）
- CUDA 12.x 與 cuDNN 9 已安裝
- `python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"` 大於 0

CPU 模式仍可執行，但 1.5B 模型推論速度會明顯變慢。

### m4a／aac 音檔無法解碼

程式會自動改用 ffmpeg 解碼；若仍失敗，請確認 `ffmpeg -version` 可執行（pixi 環境已內建，pip 環境需 `sudo apt install ffmpeg`）。

### 麥克風不支援 16 kHz

錄音與喚醒串流都會先嘗試 16 kHz，失敗時自動改用裝置預設取樣率並即時重採樣，不需手動設定。

---

## 備份與還原

專案程式、規範、文件與專案簡介 PPTX 已備份到 GitHub。模型會自動下載，不進 Git；聲紋資料 `~/.breeze_stt/users.json` 含生物特徵，不會上 GitHub，設備還原前請自行私人備份。

完整還原步驟、模型目錄解析順序與跨目錄路徑注意事項見 [`docs/restore-and-path-dependencies.md`](docs/restore-and-path-dependencies.md)。

---

## 更新日誌

### 0.5.0（2026-12-06）

- 支援同時監聽多個已註冊喚醒詞。
- 新增 `keywords` 子命令，可用 pypinyin 即時新增中文喚醒詞。
- 新增 KWS chunk size／precision／score／threshold／beam 參數。
- 新增 `--kws-profile low-power` 與 `pixi run wake-low-power`。
- 新增 `--challenge digits` 隨機數字防重播驗證。
- 喚醒串流支援非 16kHz 麥克風自動重採樣。
- KWS 模型壓縮檔加入安全解壓檢查。
- 喚醒後在指令錄音期間背景預載 ASR。
- 公開版本升至 `0.5.0`。

### 0.4.0（2026-12-06）

- CLI 改為 `mic`／`file`／`wake`／`enroll`／`users`／`devices` 子命令。
- 精簡 top-level 公開 API。
- 補上 CI、coverage、wheel 與文件同步。

---

## Git 提交歷史

最新提交請執行 `git log --oneline --decorate`；本文件不維護靜態歷史清單。

---

## 授權

- **模型權重**：[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)（MediaTek Research Breeze ASR 25）
- **專案程式碼**：[Apache 2.0](LICENSE)
