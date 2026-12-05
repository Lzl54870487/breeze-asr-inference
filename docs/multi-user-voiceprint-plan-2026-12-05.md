# 多用戶聲紋註冊與個人化喚醒規劃

> 文件版本：0.1  
> 日期：2026-12-05  
> 專案：`STT_test` / breeze-asr-inference  
> 狀態：v1 CLI 已整合（`--wake`／`--enroll`／`--users`）；Jetson 尚未實測
> 關聯文件：`docs/kws-always-on-research-2026-12-05.md`

---

## 摘要

### 結論

1. **不需要更換 KWS 或 ASR 技術。** 目前選定的 sherpa-onnx KWS 與 Breeze ASR 25 都可以沿用。
2. **需要新增「聲紋辨識／說話者驗證」模組。** sherpa-onnx 本身就有 `SpeakerEmbeddingExtractor` 與 `SpeakerEmbeddingManager`，不需要引入新的推論框架。
3. **建議 v1 採用「共用喚醒詞 + 每人聲紋」**，也就是類似 Google Voice Match 的做法：
   - 所有人說同一句「Hey Breeze」或「你好小布」。
   - KWS 負責偵測喚醒詞。
   - 聲紋模型負責判斷「這是哪一位已註冊使用者」。
   - 只有比對成功才啟動 ASR。
4. **每位使用者單獨錄製喚醒詞**是可行的：
   - 註冊時錄 3–5 次。
   - 只儲存 embedding（192 維浮點向量），不儲存原始音檔。
   - 可註冊多個使用者，使用 `SpeakerEmbeddingManager` 做 1:N 搜尋。
5. **「每人不同的喚醒詞」也可以做，但建議放到 v2**：
   - sherpa-onnx KWS 支援執行時動態加入關鍵詞，不需要重新訓練。
   - 但關鍵詞越多，誤觸與管理複雜度越高；v1 先用共用詞 + 聲紋。
6. **若「只允許本人」是安全需求，而不是便利性需求，聲紋本身不夠。**
   - 聲音可以被錄音重播。
   - 需要另外加 anti-spoofing（例如 ASVspoof / AASIST 類模型）或第二因素驗證。

### 本機 PoC 結果（2026-12-05）

| 項目 | 結果 |
|---|---|
| 平台 | 本機 Windows / x86 CPU（非 Jetson） |
| KWS | sherpa-onnx zh-en 3M，chunk-8 int8 |
| KWS 延遲 | 3.5–16.7 秒音檔，推論約 104–394ms（RTF 約 0.02–0.03） |
| KWS 中文 | 正確偵測「文森特卡索」「法國」「蔣友伯」「女兒」「周望軍」「落實」「朱麗楠」「見面會」 |
| KWS 英文 | 正確偵測 LIGHT_UP、LOVELY_CHILD |
| 聲紋模型 | 3D-Speaker CAM++ zh-en advanced，27MB，192 維 |
| 多用戶註冊 | 3 位使用者（各 2–3 段註冊音） |
| 1:N 辨識 | 7/7 正確 |
| 聲紋推論 | 2.3–5.2 秒音檔，約 28–100ms |
| 短音訊測試 | 0.8 秒截斷仍 7/7，但樣本數很小，不能當成正式結論 |

> 注意：以上是本機 x86 的初步驗證，不能直接推論 Jetson 的延遲與功耗；樣本也只有 3 位說話者、7 段測試音，統計意義有限。

### v1 已實作

```bash
breeze-stt --users
breeze-stt --enroll alice
breeze-stt --wake
breeze-stt --keyword ni_hao_xiaobu --wake
breeze-stt --keyword xiao_jiang --wake
```

實作檔案：

- `breeze_stt/audio.py`：音訊擷取、重採樣、ffmpeg 解碼、CommandRecorder
- `breeze_stt/ack.py`：喚醒後的「在」toast／彈窗／嗶聲回饋
- `breeze_stt/asr.py`：Breeze ASR 25 推論與文字清理
- `breeze_stt/enrollment.py`：互動與檔案註冊流程
- `breeze_stt/wake_engine.py`：KWS 引擎、模型下載、喚醒詞定義
- `breeze_stt/wake_session.py`：always-on 喚醒 → 聲紋 → ASR 狀態機
- `breeze_stt/voiceprint.py`：聲紋 embedding、使用者資料庫、1:N 比對
- `breeze_stt/cli.py`：`--enroll`／`--users`／`--delete-user`／`--wake`
- `--wake` 未指定 `--keyword` 時，會沿用註冊時的喚醒詞
- 已用假麥克風串流模擬「Hey Breeze + 指令」，KWS → 聲紋 → ASR 路徑通過
- 已用假麥克風串流模擬「你好小布 + 指令」，中文 KWS → 聲紋 → ASR 路徑通過

喚醒詞測試結果：

- 英文 `Hey Breeze`：TTS 測試命中
- 純中文 `你好小布`：TTS 測試命中
- 中英混合 `你好 Breeze`：TTS 測試未命中；v1 先不支援，避免不可靠的預設值

---

## 1. 需求定義

### 1.1 功能性需求

| 編號 | 需求 |
|---|---|
| F1 | 可註冊多位使用者 |
| F2 | 每位使用者註冊時單獨錄製喚醒詞 |
| F3 | 喚醒詞偵測後，判斷說話者是否為已註冊使用者 |
| F4 | 只有比對成功才啟動 ASR |
| F5 | 可列出、刪除、重新註冊使用者 |
| F6 | 可調整每位使用者的辨識門檻 |
| F7 | 未知說話者可以有不同處理（忽略／提示／訪客模式） |
| F8 | 可選擇共用喚醒詞或每人不同喚醒詞 |

### 1.2 非功能性需求

| 類別 | 需求 |
|---|---|
| 延遲 | 喚醒到 ASR 啟動的額外延遲 < 300ms（不含 ASR 載入） |
| 資源 | 聲紋模型在 Jetson CPU 上可接受；不佔用 GPU |
| 隱私 | 預設不儲存原始音檔，只存 embedding |
| 安全 | 需知道聲紋不是高安全性的生物辨識 |
| 可維護 | 使用者資料可備份／匯出／刪除 |
| 可擴充 | 之後可加 ESP32-S3 衛星 |

### 1.3 使用者故事

```text
作為 Alice，
我想要先錄製 3 次「Hey Breeze」，
之後只有我說「Hey Breeze」時裝置才會聽我的指令，
而且不會被 Bob 或電視聲音觸發。
```

```text
作為管理者，
我想要查看目前註冊了哪些人，
刪除離職員工的聲紋，
並調整每個人的辨識門檻。
```

---

## 2. 名詞釐清

| 名詞 | 說明 |
|---|---|
| Speaker verification（1:1） | 「這是 Alice 嗎？」需要先知道候選人是誰 |
| Speaker identification（1:N） | 「這是誰？」從多位註冊者中找最像的 |
| Open-set identification | 1:N 加上「不屬於任何人」的拒絕能力 |
| Text-dependent SV | 註冊與驗證都說同一句話，短音訊效果較好 |
| Text-independent SV | 任意語句，較靈活但通常需要更長音訊 |
| Enrollment | 註冊，收集使用者語音並計算 embedding |
| Embedding | 聲紋向量，例如 192 維浮點數 |
| EER | Equal Error Rate，FAR = FRR 時的錯誤率 |
| FAR / FRR | False Accept Rate / False Reject Rate |

本專案的多用戶觸發屬於 **open-set 1:N identification**：

- 先由 KWS 確認有人說了喚醒詞。
- 再由聲紋模型判斷「是哪一位已註冊者」或「未知」。

---

## 3. 架構選項

### 方案 A：共用喚醒詞 + 每人聲紋（建議 v1）

```text
所有人說同一句「Hey Breeze」
        ↓
KWS 偵測喚醒詞
        ↓
取出喚醒詞前後 1.5–2 秒音訊
        ↓
聲紋模型 → 1:N 比對已註冊使用者
        ↓ 比對成功
啟動 Breeze ASR 25
```

**優點**

- 與 Google Voice Match 的概念最接近。
- KWS 只需一個關鍵詞，誤觸率最低。
- 聲紋註冊與管理最簡單。
- 使用者的喚醒體驗一致。

**缺點**

- 不能為每個人設定不同喚醒詞。
- 1:N 的準確率會隨註冊人數增加而下降，需要調 threshold / margin。

**適合**：v1、多數家庭／辦公室情境。

---

### 方案 B：每人不同喚醒詞 + 每人聲紋（v2）

```text
Alice 說「Hey Alice」
Bob 說「Hey Bob」
        ↓
KWS 偵測任一已註冊關鍵詞
        ↓
聲紋模型確認是否為該詞對應的使用者
        ↓
啟動 ASR
```

**優點**

- 個人化程度高。
- sherpa-onnx KWS 支援執行時加入關鍵詞，不需要重新訓練模型。

**缺點**

- 關鍵詞越多，KWS 的誤觸與運算量越高。
- 需要維護「關鍵詞 → 使用者」映射。
- 若使用者說錯詞，體驗較差。
- 短詞的聲紋驗證準確率可能較低。

**適合**：v2、個人化產品。

---

### 方案 C：每人一個專屬 KWS 模型（不建議）

- 每位使用者訓練一個專屬喚醒詞模型。
- 優點：可完全個人化。
- 缺點：訓練、版本管理、儲存、更新成本最高；與 sherpa-onnx 的開放詞彙能力重疊。

**結論**：不需要。方案 A/B 已可覆蓋需求。

---

## 4. 技術選型

### 4.1 KWS：維持 sherpa-onnx

- 模型：`sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`
- 3M 參數、中英混合、開放詞彙。
- 執行時可動態加入關鍵詞：

  ```python
  stream = kws.create_stream("n ǐ h ǎo b r i z @你好Breeze")
  ```

- 同一個 runtime 同時支援 KWS 與聲紋，不需要新增 framework。

### 4.2 聲紋：sherpa-onnx Speaker Embedding

sherpa-onnx 提供：

- `SpeakerEmbeddingExtractor`：從音訊計算 embedding。
- `SpeakerEmbeddingManager`：多使用者註冊、1:N 搜尋、門檻判斷。
- 官方範例：`python-api-examples/speaker-identification.py`

文件：

- <https://k2-fsa.github.io/sherpa/onnx/speaker-identification/index.html>

模型下載：

- <https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models>

### 4.3 聲紋模型建議

| 模型 | 大小 | 語言 | 備註 |
|---|---|---|---|
| `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` | 27MB | 中英 | **建議 v1**；速度與準確率平衡 |
| `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | 27MB | 中文 | 中文專用 |
| `3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | 68MB | 中文 | 可能更準，但較重 |
| `wespeaker_zh_cnceleb_resnet34.onnx` | 25MB | 中文 | 另一個穩定選項 |
| `nemo_en_titanet_small.onnx` | 38MB | 英文 | 英文為主 |

建議先用 **CAM++ zh-en advanced 27MB**：

- 192 維 embedding。
- 本機 PoC 3 位使用者 7/7 正確。
- CPU 推論約 28–100ms / 2–5 秒音訊。

### 4.4 ASR：維持 Breeze ASR 25

- 模型：MediaTek Breeze ASR 25。
- 推論引擎：faster-whisper / CTranslate2。
- 不需要因為聲紋功能更換 ASR。

### 4.5 VAD

- 建議使用 Silero VAD 或 WebRTC VAD。
- 若使用 ESP32-S3 衛星，可用 ESP-SR 的 VADNet。
- 職責：判斷使用者何時說完，避免一直錄音。

### 4.6 使用者資料庫

建議使用 SQLite：

```sql
CREATE TABLE users (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    embedding BLOB NOT NULL,        -- float32[192]
    threshold REAL NOT NULL DEFAULT 0.6,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

也可以先用 JSON：

```json
{
  "alice": {
    "dim": 192,
    "embeddings": [[0.01, -0.02, "..."], ["..."]],
    "threshold": 0.6
  }
}
```

重點：**不要存原始音檔**；若需要保留註冊音，應加密並取得同意。

---

## 5. 註冊流程設計

### 5.1 註冊步驟

```text
enroll --user alice
  ├─ 提示：請說「Hey Breeze」
  ├─ 錄音 1：2 秒
  ├─ 錄音 2：2 秒
  ├─ 錄音 3：2 秒
  ├─ 品質檢查（音量、SNR、clipping、長度）
  ├─ 計算 3 個 embedding
  ├─ 平均 / 正規化 → 使用者 centroid
  ├─ 可選：保留多個 centroid（不同語調 / 距離）
  └─ 寫入資料庫
```

### 5.2 註冊次數

| 次數 | 效果 | 建議 |
|---|---|---|
| 1 次 | 最快，但容易受單次錄音品質影響 | 不建議 |
| 3 次 | 平衡 | **v1 建議** |
| 5 次 | 較穩定 | 產品級建議 |

### 5.3 品質檢查

- 音訊長度 ≥ 1 秒。
- 音量不能太小或 clipping。
- SNR 太低 → 要求重錄。
- 同一使用者多次 embedding 的 cosine 相似度過低 → 要求重錄。
- 與已註冊使用者的相似度過高 → 警告「可能重複註冊」。

### 5.4 多個 centroid

除了平均成一個 centroid，也可以保留多個：

- 不同語調（正常／小聲／大聲）。
- 不同距離（近講／遠講）。
- 不同麥克風。

驗證時取最大相似度。這會增加儲存量，但 192 維向量很小（每個約 768 bytes），成本可忽略。

---

## 6. 驗證與觸發流程

### 6.1 流程

```text
麥克風串流
  ↓
ring buffer（保留 2 秒）
  ↓
KWS 每 80–160ms 推論
  ↓ 命中喚醒詞
取出命中前後 1.5–2 秒
  ↓
SpeakerEmbeddingExtractor
  ↓
SpeakerEmbeddingManager.search(embedding, threshold)
  ↓
best match + margin 檢查
  ├─ 成功 → 啟動 ASR
  ├─ 未知 → 忽略 / 提示「未註冊使用者」
  └─ 不確定 → 要求再說一次
```

### 6.2 門檻與 margin

只使用 cosine threshold 不夠，建議同時檢查：

```text
best_score >= threshold
且
best_score - second_best_score >= margin
```

建議起始值：

- `threshold = 0.6`
- `margin = 0.1`

再用實際資料校準。sherpa 官方範例預設 `threshold=0.6`，但每個模型與麥克風不同。

### 6.3 未知使用者處理

| 模式 | 行為 |
|---|---|
| 嚴格 | 未註冊者完全忽略，不啟動 ASR |
| 提示 | 顯示「未註冊使用者」 |
| 訪客 | 允許觸發，但標記為 guest |
| 自訂 | 依產品需求 |

### 6.4 Debounce / cooldown

- KWS 可能在多個 frame 重複命中。
- 命中後進入 1–2 秒 cooldown。
- 同一句話只啟動一次 ASR。

### 6.5 Pre-roll

- 保留喚醒詞前 1–2 秒。
- 避免使用者的指令第一個字被漏掉。
- 聲紋驗證可以使用喚醒詞附近的音訊；ASR 使用完整句子。

---

## 7. 多用戶擴充

### 7.1 1:N 的準確率

- 使用者越多，錯誤匹配機率越高。
- 需要更大的測試集與 threshold 校準。
- 建議 v1 先支援 5–10 人，再往上測試。

### 7.2 管理功能

```text
users list
users add alice
users remove alice
users rename alice "Alice Chen"
users test alice
users threshold alice 0.65
```

### 7.3 重複註冊偵測

- 新使用者的 centroid 與現有使用者相似度 > 0.8 → 警告。
- 避免同一人被註冊兩次。

### 7.4 資料備份

- 只備份 embedding 與設定，不備份原始音檔。
- 匯出格式可用 JSON。
- 刪除使用者時同時刪除 embedding。

---

## 8. 安全與隱私

### 8.1 聲紋不是高安全性的密碼

- 聲音可以被錄音重播。
- 聲紋會隨感冒、年齡、麥克風、環境改變。
- 若產品宣稱「只有本人可以使用」，需要 anti-spoofing 或第二因素。

### 8.2 Anti-spoofing

可考慮：

- ASVspoof / AASIST 類模型。
- 隨機挑戰詞（text-dependent challenge）。
- 結合 PIN / 手機 / 裝置解鎖。

**注意**：sherpa-onnx 目前不包含 anti-spoofing；這是額外模組。

### 8.3 法規

- 聲紋可能被視為生物特徵個資。
- 台灣：個人資料保護法。
- 歐盟：GDPR。
- 需要：
  - 明確告知與同意。
  - 可刪除。
  - 加密儲存。
  - 最小化收集。
  - 避免將原始音訊上傳雲端。

### 8.4 儲存建議

- embedding 以 float32 或 float16 儲存。
- 資料庫加密（SQLCipher 或 OS-level encryption）。
- 註冊音檔預設刪除。
- 存取權限控管。

---

## 9. 運算、記憶體與延遲

### 9.1 模型大小

| 模組 | 模型 | 大小 |
|---|---|---|
| KWS | zh-en 3M int8 | 約 5–7MB |
| 聲紋 | CAM++ zh-en 27MB | 27MB |
| ASR | Breeze ASR 25 | 約 3GB |
| VAD | Silero VAD | 約 2MB |

### 9.2 本機 PoC 量測（x86）

| 工作 | 音訊長度 | 時間 |
|---|---|---|
| KWS 推論 | 3.55s | 約 104ms |
| KWS 推論 | 4.15s | 約 110ms |
| KWS 推論 | 8.03s | 約 205ms |
| KWS 推論 | 16.71s | 約 394ms |
| 聲紋 embedding | 2.30s | 約 33ms |
| 聲紋 embedding | 5.17s | 約 66ms |
| 聲紋 embedding | 3.95s | 約 45ms |

RTF 約 0.02–0.03（KWS）；聲紋約 0.01–0.02。Jetson 上預期較慢，需實測。

### 9.3 Jetson 記憶體策略

- Jetson Orin Nano 4GB：
  - KWS + 聲紋常駐。
  - Breeze ASR 25 喚醒後才載入，或使用 `int8_float16`。
- Jetson Orin Nano 8GB：
  - 可考慮 ASR 常駐，降低喚醒後延遲。

### 9.4 ESP32 衛星

- ESP32-S3 只跑 KWS。
- 聲紋與 ASR 在 Jetson 上執行。
- 需要把喚醒詞附近的音訊送到 Jetson：
  - USB / UART（需足夠頻寬）。
  - Wi-Fi / UDP（較適合音訊串流）。
  - 或 ESP32 錄 2 秒 WAV 後傳送。

---

## 10. 本機 PoC 詳細結果

### 10.1 環境

- Windows x86_64
- Python 3.12
- `sherpa-onnx 2.0.3`
- `soundfile 0.14.0`
- `numpy 2.5.5`
- 麥克風未參與；使用官方測試 wav

### 10.2 KWS 結果

使用模型：`sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`  
使用 encoder：chunk-8 int8

| 音檔 | 長度 | 偵測結果 | 推論時間 |
|---|---|---|---|
| en_0.wav | 6.62s | LIGHT_UP | 154ms |
| en_1.wav | 16.71s | LOVELY_CHILD | 394ms |
| zh_0.wav | 5.61s | 無 | 153ms |
| zh_1.wav | 5.15s | 無 | 130ms |
| zh_2.wav | 4.52s | 無 | 119ms |
| zh_3.wav | 8.03s | 文森特卡索、法國 | 205ms |
| zh_4.wav | 4.60s | 蔣友伯、女兒 | 134ms |
| zh_5.wav | 4.15s | 周望軍、落實 | 110ms |
| zh_6.wav | 3.55s | 朱麗楠、見面會 | 104ms |

觀察：

- 中文與英文都能偵測。
- 同一段音訊可能命中多個關鍵詞（因為 test keywords 同時包含多個詞）。
- 沒有命中的 zh_0–zh_2 可能是負向樣本；需要更多測試確認誤觸率。

### 10.3 聲紋結果

模型：`3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`  
維度：192

註冊：

| 使用者 | 註冊音檔數 |
|---|---|
| fangjun | 3 |
| leijun | 2 |
| liudehua | 2 |

測試：

| 音檔 | 真實使用者 | 最佳匹配 | 分數 |
|---|---|---|---|
| fangjun-test-sr-1 | fangjun | fangjun | 0.8795 |
| fangjun-test-sr-2 | fangjun | fangjun | 0.7956 |
| leijun-test-sr-1 | leijun | leijun | 0.7810 |
| leijun-test-sr-2 | leijun | leijun | 0.8187 |
| leijun-test-sr-3 | leijun | leijun | 0.7705 |
| liudehua-test-sr-1 | liudehua | liudehua | 0.8316 |
| liudehua-test-sr-2 | liudehua | liudehua | 0.7423 |

結果：7/7 正確；threshold 0.4–0.7 都得到 7/7（因為分數分布很開）。

### 10.4 短音訊測試

把測試音檔截斷到不同長度：

| 長度 | 1:N 正確率 | 平均 margin | 最小 margin |
|---|---|---|---|
| 0.8s | 7/7 | 0.339 | 0.212 |
| 1.0s | 7/7 | 0.362 | 0.186 |
| 1.5s | 7/7 | 0.413 | 0.266 |
| 2.0s | 7/7 | 0.442 | 0.310 |
| 3.0s | 7/7 | 0.446 | 0.320 |

觀察：

- 即使 0.8 秒仍能分辨這 3 位使用者，但樣本太少。
- 喚醒詞通常 1–1.5 秒；建議實際使用 1.5–2 秒音訊做聲紋驗證。
- 若使用者數增加，短音訊的準確率會下降。

---

## 11. 是否需要換技術？

| 層級 | 目前 | 是否需要換 | 說明 |
|---|---|---|---|
| KWS | sherpa-onnx KWS 3M | **否** | 已支援中文／英文、開放詞彙 |
| 聲紋 | 無 | **新增** | 用 sherpa-onnx SpeakerEmbeddingExtractor + Manager |
| ASR | Breeze ASR 25 / faster-whisper | **否** | 喚醒後才啟動 |
| Runtime | Python + ONNX Runtime | **否** | KWS 與聲紋共用 |
| 硬體 | Jetson | **v1 否** | 電池需求才加 ESP32 衛星 |
| 安全 | 無 | **視需求** | 需要 anti-spoofing 或第二因素 |

### 三種「換技術」情境

1. **只要便利性（避免電視誤觸、個人化）**
   - 不需要換技術。
   - KWS + 聲紋 + ASR 即可。

2. **要安全等級的「只有本人」**
   - 需要 anti-spoofing、挑戰詞、或其他驗證。
   - 聲紋只能當其中一個因素。

3. **要超低功耗、電池供電**
   - 需要改硬體架構：ESP32-S3 或 MCU/NDP 衛星。
   - KWS 模型與 SV 模型不變，只是執行位置改變。

---

## 12. 實作路線圖

### Phase 0：本機可行性（已完成）

- [x] KWS 模型載入與中文／英文偵測
- [x] 多用戶聲紋註冊與 1:N 搜尋
- [x] 量測 x86 延遲

### Phase 1：Jetson KWS PoC

- [ ] 在 Jetson 安裝 sherpa-onnx
- [ ] 用麥克風串流跑 KWS
- [ ] 量測 CPU、延遲、功耗
- [ ] 測試 2–3 個喚醒詞

### Phase 2：加入聲紋

- [x] `--enroll` 註冊流程（本機 CLI）
- [x] `--users` 管理（本機 CLI）
- [x] `--wake` KWS + SV + ASR（本機 CLI）
- [ ] threshold / margin 校準（需真實資料）

### Phase 3：多用戶與 UX

- [ ] 5–10 人測試
- [ ] 未知使用者處理
- [ ] 重複註冊偵測
- [ ] 資料庫加密

### Phase 4：低功耗衛星

- [ ] ESP32-S3 + ESP-SR / microWakeWord
- [ ] 傳輸喚醒音訊
- [ ] Jetson 端 SV + ASR

---

## 13. 驗證計畫

### 13.1 資料集

- 已註冊使用者：5–10 人。
- 冒充者：10 人以上。
- 每人：
  - 3 個 session（不同天）。
  - 不同距離（0.5m / 1m / 3m）。
  - 安靜 / 電視 / 音樂 / 聊天。
  - 正常 / 小聲 / 大聲。

### 13.2 指標

| 指標 | 說明 |
|---|---|
| SV EER | 聲紋模型本身的好壞 |
| FAR / FRR | 固定 threshold 下的錯誤率 |
| 1:N accuracy | 多使用者辨識正確率 |
| Combined FAR | KWS + SV 整體誤觸率 |
| 喚醒延遲 | 最後音框到觸發 |
| CPU / RAM | Jetson 上的資源 |
| 功耗 | 整機瓦數 |

### 13.3 測試項目

- 本人說喚醒詞 → 應通過。
- 他人說喚醒詞 → 應拒絕。
- 電視說出類似詞 → 應拒絕。
- 錄音重播 → 應拒絕（若無 anti-spoofing，可能通過）。
- 感冒 / 不同麥克風 → 應通過。
- 多人同時說話 → 行為需定義。

---

## 14. 風險與待確認

| 風險 | 影響 | 緩解 |
|---|---|---|
| 短喚醒詞聲紋不穩 | 誤判 | 用 1.5–2 秒音訊、增加註冊次數 |
| 更換麥克風／聲道 | 聲紋分數大幅下降 | 換麥克風後重新註冊（實測耳機 mic 約 0.55、筆電 mic 約 0.76） |
| 1:N 人數增加 | 錯誤匹配 | threshold + margin、cohort normalization |
| 台灣口音 | 模型表現未知 | 自建測試集 |
| 中英混合 | 發音差異 | 實測 CAM++ zh-en |
| 錄音重播 | 安全漏洞 | anti-spoofing / 第二因素 |
| 聲紋隱私 | 法規風險 | 同意、加密、可刪除 |
| Jetson 功耗 | 電池不適用 | ESP32 衛星 |
| ESP32 音訊傳輸 | 頻寬 / 延遲 | Wi-Fi 或壓縮音訊 |

---

## 15. 建議

### v1 建議

1. **共用喚醒詞 + 每人聲紋**。
2. KWS：sherpa-onnx zh-en 3M。
3. 聲紋：CAM++ zh-en advanced 27MB。
4. ASR：Breeze ASR 25（faster-whisper）。
5. 只儲存 embedding，不存原始音檔。
6. threshold 0.6、margin 0.1 起步，實測校準。
7. 先支援 5–10 位使用者。

### 先不要做

- 不要為每個人訓練專屬 KWS 模型。
- 不要把聲紋當成高安全性密碼。
- 不要在 ESP32 上跑聲紋模型。
- 不要讓 Whisper 一直常駐，除非記憶體與功耗可接受。

### 下一步

1. 在 Jetson 上重跑 KWS PoC，量測 RTF 與功耗。
2. 用真實使用者錄 3 次喚醒詞，測試 1:N 聲紋。
3. 決定要不要做 anti-spoofing。
4. 再決定 Jetson 單機或 ESP32 衛星。

---

## 16. 參考資料

- sherpa-onnx Speaker Identification：<https://k2-fsa.github.io/sherpa/onnx/speaker-identification/index.html>
- sherpa-onnx speaker models：<https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models>
- sherpa-onnx speaker identification 範例：<https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/speaker-identification.py>
- sherpa-onnx KWS：<https://k2-fsa.github.io/sherpa/onnx/kws/index.html>
- 3D-Speaker：<https://github.com/modelscope/3D-Speaker>
- WeSpeaker：<https://github.com/wenet-e2e/wespeaker>
- SpeechBrain：<https://github.com/speechbrain/speechbrain>
- ASVspoof：<https://www.asvspoof.org/>
- Google Voice Match：<https://support.google.com/assistant/answer/9071681>
- 台灣個人資料保護法：<https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode=I0050021>
