# KWS 調校、客製喚醒詞與帕雷托評估

> 日期：2026-12-06  
> 範圍：多喚醒詞、自訂中文喚醒詞、KWS 參數、低功耗模式、防重播  
> 結論：目前 sherpa-onnx + Zipformer zh-en 3M 在「開源、中文／英文、CPU、可自訂詞」條件下接近帕雷托最優

---

## 1. 名詞與現況

本專案的喚醒功能分成三層：

| 層級 | 內容 |
|---|---|
| 任務 | Keyword Spotting（KWS） |
| 推論框架 | sherpa-onnx `KeywordSpotter` |
| 模型 | `sherpa-onnx-kws-zipformer-zh-en-3M` |
| 應用包裝 | `WakeWordEngine` + `WakeSession` |

待機時只常駐 KWS 與聲紋模型；Breeze ASR 25 在喚醒後才載入，現在會與指令錄音重疊預載。

---

## 2. 本機量測

環境：Windows x86_64、sherpa-onnx 2.0.3、CPU、模型內附測試音檔。  
以下是一次粗略量測，不是正式 benchmark。

| 設定 | 1 秒音訊推論時間 | RTF |
|---|---:|---:|
| chunk-8 + int8 + 1 thread | 約 24–27ms | 0.024–0.027 |
| chunk-8 + int8 + 2 threads | 約 27–29ms | 0.027–0.029 |
| chunk-8 + fp32 + 1 thread | 約 27–36ms | 0.027–0.036 |
| chunk-16 + int8 + 1 thread | 約 17–19ms | 0.017–0.019 |

觀察：

- 目前 KWS 約有 37–42 倍即時速度，CPU 不是主要瓶頸。
- 2 threads 沒有帶來效益，維持 1 thread。
- chunk-16 約快 30%，但演算法延遲增加，適合低功耗模式。
- fp32、chunk-16 與目前設定在模型內附 9 個測試音檔上命中結果相同；樣本太小，不能宣稱 fp32 更準。
- 尚未用小蔣／小愛等真實喚醒音、不同距離與噪音做正式 FAR／FRR 量測。

---

## 3. 已完成的調整

### 3.1 同時監聽多個喚醒詞

`wake` 現在會讀取所有已註冊使用者使用的喚醒詞，寫入同一個 `keywords.txt`，每個詞有獨立 tag。  
例如：

```text
x iǎo j iǎng x iǎo j iǎng @XIAO_JIANG
n ǐ h ǎo x iǎo b ù @NI_HAO_XIAOBU
```

不再要求所有使用者使用同一個喚醒詞，也不需要在不同喚醒詞間手動切換。

### 3.2 任意中文喚醒詞

新增 `keywords` 管理命令：

```bash
breeze-stt keywords add "小愛小愛"
breeze-stt keywords
breeze-stt keywords delete xiao_ai_xiao_ai
```

中文文字透過 pypinyin 轉成模型音素，再驗證每個 token 都存在於 `tokens.txt`：

```text
小愛小愛 -> x iǎo ài x iǎo ài
```

自訂詞儲存在 `~/.breeze_stt/wake_words.json`，內建詞不會被修改。  
英文、非中文詞或多音字發音不符預期時，可用 `--tokens` 手動指定 KWS token。

### 3.3 KWS 調參與低功耗

`wake` 新增：

- `--kws-profile balanced|low-power`
- `--kws-chunk-size 8|16`
- `--kws-precision int8|fp32`
- `--kws-score`
- `--kws-threshold`
- `--kws-max-active-paths`
- `--kws-trailing-blanks`

低功耗模式使用 chunk-16；需要低延遲時使用預設 chunk-8。

### 3.4 防重播驗證

新增可選的：

```bash
breeze-stt wake --challenge digits
```

喚醒並通過聲紋後，系統顯示隨機 4 位數字，要求使用者說出；通過後才錄製真正指令。

這是低成本 anti-replay 措施，不是完整 anti-spoofing：

- 可阻擋把「小蔣小蔣」錄音直接重播。
- 不能保證阻擋即時回應挑戰的攻擊者。
- 若要對抗合成語音或高階重播，仍需 AASIST／ASVspoof 類模型或第二因素。

---

## 4. 噪音抑制評估

目前不預設加入 noise suppression，原因：

1. 盲目降噪可能破壞 KWS 所需的低頻／音節邊界，反而降低召回率。
2. 目前 RTF 約 0.025，CPU 節省不是主要目標。
3. 沒有真實負向資料前，無法判斷 NS 是改善還是惡化。

建議先建立以下資料再決定：

- 正向：10 位說話者、每人 20 次、0.5m／1m／3m。
- 負向：電視、Podcast、音樂、聊天、冷氣，至少 2–5 小時。
- 比較 baseline、WebRTC NS、AEC、Silero VAD gate 的 FRR／每小時誤觸。

---

## 5. 帕雷托評估

在目前限制「開源、可部署、中文／英文、自訂喚醒詞、CPU、不要大型 ASR 常駐」下：

| 方案 | 中文 | 自訂詞 | 開源 | 常駐成本 | 平台 | 評價 |
|---|---|---|---|---|---|---|
| sherpa-onnx Zipformer 3M zh-en | 可 | 可 | 是 | 低 | Windows／Linux／ARM64 | **目前最平衡** |
| ESP-SR WakeNet | 可 | 部分 | 限制在 Espressif | 極低 | ESP32 | 電池／MCU 更佳，但需換硬體 |
| openWakeWord | 英文為主 | 需訓練 | 是 | 低 | Linux／RPi | 中文不適合 |
| microWakeWord | 英文為主 | 需訓練 | 是 | 極低 | ESP32-S3 | 中文與工具鏈成本高 |
| Vosk grammar | 可 | 可 | 是 | 中高 | Linux／RPi | 模型較大、較慢 |
| 大型 ASR 當 KWS | 可 | 可 | 是 | 很高 | GPU | 不適合 always-on |

### 結論

- 對「插電、CPU、中文／英文、開放詞彙」：目前選擇已接近帕雷托最優。
- 對「mW 級電池 always-on」：ESP32-S3 + ESP-SR 才是更適合的另一個帕雷托點。
- 對「最高準確率、可接受 GPU／雲端」：大型 ASR 或商用雲端可能更準，但不符合目前限制。

因此現階段不建議換模型；先把自訂詞、參數、低功耗模式與真實資料校準做好。

---

## 6. 下一步量測

1. 錄製「小蔣小蔣」「小愛小愛」正向資料。
2. 收集 2–5 小時負向音。
3. 網格搜尋 `keywords_score`、`keywords_threshold`、`max_active_paths`。
4. 比較 chunk-8／16 的 FRR、每小時誤觸、p50／p95 延遲。
5. 再決定是否加入 NS／AEC 或 anti-spoofing 模型。

---

## 7. 參考

- sherpa-onnx KWS：<https://k2-fsa.github.io/sherpa/onnx/kws/index.html>
- sherpa-onnx KeywordSpotter API：<https://github.com/k2-fsa/sherpa-onnx>
- pypinyin：<https://github.com/mozillazg/python-pinyin>
- AASIST：<https://github.com/clovaai/aasist>
