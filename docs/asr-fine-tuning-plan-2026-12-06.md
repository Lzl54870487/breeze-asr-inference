# Breeze ASR 25 微調與 few-shot 評估

> 日期：2026-12-06  
> 模型：MediaTek Research Breeze ASR 25  
> 目的：確認是否可微調，並規劃提升辨識準確度的低成本與高成本路線

---

## 1. 結論

1. **可以微調。** Breeze ASR 25 是標準的 HuggingFace `WhisperForConditionalGeneration`，基於 `openai/whisper-large-v2`，約 1.5B 參數。
2. **目前 faster-whisper 使用的 CTranslate2 模型不能直接訓練。** 它是 inference-only 格式；要微調必須使用原始 HF 模型 `MediaTek-Research/Breeze-ASR-25`，訓練後再轉成 CTranslate2。
3. **官方沒有提供完整微調 script。** MediaTek 的 GitHub repo 主要是推論與範例；要用 HuggingFace Transformers + PEFT/自訂訓練迴圈。
4. **Few-shot 不是 Whisper 的原生能力。** 只用 10–30 句微調很容易過擬合，且可能讓一般辨識變差。
5. **低成本優先順序：**
   - 先用 `--hotwords` / `--initial-prompt` 改善專有名詞與領域用詞
   - 再用錯誤分析決定是否需要 LoRA 微調
   - 真要微調時，建議至少 1–5 小時的目標領域資料，而不是幾句 few-shot

---

## 2. 模型事實

| 項目 | 內容 |
|---|---|
| 模型架構 | Whisper-large-v2（encoder/decoder 各 32 層、d_model 1280） |
| 參數 | 約 1.5B |
| 語言 | 中文、英文、中英夾雜 |
| 訓練資料 | ODC Synth（中文合成）、CommonVoice17-EN、NTUML2021 等 |
| HF 格式 | `WhisperForConditionalGeneration` |
| 授權 | Apache-2.0 |
| Repo 內容 | `model.safetensors`、`optimizer.bin`、`scheduler.bin`、training states |

`optimizer.bin` 與 `scheduler.bin` 代表模型發布時保留了訓練狀態，對「繼續訓練」有幫助；但仍建議用自己的資料與干净的 optimizer state 重新開始。

---

## 3. 三種提升準確度的路線

### 路線 A：不訓練，使用 hotwords / initial prompt（已實作）

對專有名詞、產品名、人名、內部術語最有效，成本最低。

```bash
breeze-stt --file meeting.wav \
  --initial-prompt "以下是台灣辦公室的會議記錄。" \
  --hotwords "Breeze ASR 25 小蔣 專案代號"
```

已加入：

- `--hotwords`：faster-whisper 的 hotwords
- `--initial-prompt`：Whisper 的 initial prompt

適合：

- 專有名詞常錯
- 同音詞需要偏向特定詞彙
- 不想重新訓練模型

限制：

- 不是真正的模型微調
- 對口音、錄音品質、語法錯誤的改善有限
- hotwords 太長或太多可能增加幻覺

### 路線 B：LoRA / QLoRA 微調（建議的訓練路線）

凍結大部分 Whisper 權重，只訓練少量 adapter。

- 建議資料量：1–5 小時目標領域音檔（最少建議 30 分鐘以上，且要有獨立驗證集）
- 目標模組：`q_proj`、`v_proj`（必要時加到 `k_proj`、`o_proj`）
- 建議 r=8 或 16、lora_alpha=16/32、dropout=0.05
- 使用 gradient checkpointing、bf16/fp16
- 訓練後用 PEFT `merge_and_unload()` 合併 adapter
- 合併後再用 `ct2-transformers-converter` 轉 CTranslate2

硬體：

- RTX 3070 Ti Laptop 8GB：QLoRA/小 batch 有機會，但速度慢、容易 OOM
- 24GB GPU：較適合 Whisper-large LoRA
- 全參數微調：建議 40GB+ 或雲端 A100

### 路線 C：全參數微調

效果上限最高，但：

- 1.5B 參數 + optimizer states，記憶體需求高
- 需要較完整的資料與訓練經驗
- 較容易災難性遺忘

除非有大量領域資料與 GPU，否則不建議從這裡開始。

---

## 4. 為什麼不建議「真正 few-shot」

Whisper 不是 in-context few-shot ASR。用 10–30 句微調會遇到：

- 模型快速記住這幾句，對新句子沒有泛化
- 可能破壞原本的台灣華語／中英夾雜能力
- 驗證集太小，無法判斷是否真的變好
- 聲紋、麥克風、背景噪音的變異遠大於 few-shot 能吸收的範圍

比較實際的「few-shot 替代方案」：

1. hotwords / initial prompt（立即見效）
2. 用 LLM 對 ASR 輸出做術語校正
3. 收集 1–5 小時目標資料，LoRA 微調

---

## 5. 資料集規劃

### 格式

- 16kHz、單聲道
- 每段 1–30 秒（最長不超過 30 秒）
- 音檔 + 逐字稿
- 建議 JSONL：

```json
{"audio": "clips/0001.wav", "text": "今天天氣如何"}
```

### 切分

- train：70–80%
- validation：10–15%
- test：10–15%
- 以「講者」與「錄音場次」切分，避免同一段音訊洩漏

### 測試集

- 至少 200 句未參與訓練
- 包含：
  - 台灣華語
  - 中英夾雜
  - 專有名詞
  - 安靜 / 電視 / 音樂 / 遠場

### 合成資料

可用 BreezyVoice 產生領域句子（與 Breeze ASR 25 訓練資料一致），但：

- 合成資料不能完全取代真人錄音
- 建議真人：合成 = 1:1 或 1:2
- 保留真人驗證集

---

## 6. 訓練與轉檔流程

1. 載入原始 HF 模型：

   ```python
   from transformers import WhisperForConditionalGeneration, WhisperProcessor
   model = WhisperForConditionalGeneration.from_pretrained(
       "MediaTek-Research/Breeze-ASR-25"
   )
   processor = WhisperProcessor.from_pretrained(
       "MediaTek-Research/Breeze-ASR-25"
   )
   ```

2. 建立 Dataset、feature extractor、tokenizer、collator。
3. 設定 LoRA（PEFT）與 Trainer。
4. 訓練並以 CER/WER 選最佳 checkpoint。
5. `merge_and_unload()` 合併 adapter。
6. 轉 CTranslate2：

   ```bash
   ct2-transformers-converter \
     --model ./merged-breeze \
     --output_dir ./breeze-ct2-finetuned \
     --quantization int8_float16 \
     --copy_files tokenizer.json preprocessor_config.json
   ```

7. 用 `faster-whisper` 載入並做 A/B 測試。

---

## 7. 評估指標

- CER（中文）與 WER（英文）
- 專有名詞正確率
- 中英夾雜句正確率
- 即時率 RTF / 延遲
- 在不同麥克風（筆電 mic / 耳機 mic）的表現

每次實驗只改一個變因，保留 baseline。

---

## 8. 建議順序

1. 收集目前錯誤案例（至少 100 句）。
2. 先用 `--hotwords` / `--initial-prompt` 看能改善多少。
3. 若仍不足，建立 1–5 小時資料集。
4. 用 LoRA 微調，並保留原始模型作為 fallback。
5. 轉成 CTranslate2，於 Jetson 實測。

---

## 9. 目前專案已加入的支援

- `AsrEngine(initial_prompt=..., hotwords=...)`
- CLI `--initial-prompt` / `--hotwords`
- 筆電麥克風可用環境變數固定：

  ```bash
  setx BREEZE_STT_DEVICE 4
  ```

  或在 PowerShell 單次：

  ```powershell
  $env:BREEZE_STT_DEVICE = "4"
  ```

---

## 10. 參考

- HF model：<https://huggingface.co/MediaTek-Research/Breeze-ASR-25>
- MTK GitHub：<https://github.com/mtkresearch/Breeze-ASR-25>
- Whisper fine-tuning：<https://huggingface.co/docs/transformers/model_doc/whisper>
- PEFT：<https://huggingface.co/docs/peft>
- CTranslate2 conversion：<https://opennmt.net/CTranslate2/guides/transformers.html>
- BreezyVoice：<https://huggingface.co/MediaTek-Research/BreezyVoice>
