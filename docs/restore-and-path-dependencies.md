# 專案還原與路徑依賴

> 用途：設備還原、換機或重新 clone 後，快速恢復可執行狀態  
> 日期：2026-12-06

---

## 1. GitHub 有備份的內容

以下內容已納入 Git：

- 程式碼：`breeze_stt/`、`run.py`
- 專案規範：`AGENTS.md`、`docs/coding-standards.md`
- 文件與研究報告：`docs/`
- CI：`.github/workflows/ci.yml`
- 依賴與鎖檔：`pyproject.toml`、`pixi.toml`、`pixi.lock`
- 測試：`tests/`
- 專案簡介 PPTX：`deliverables/Breeze-ASR-專案簡介-完稿.pptx`

---

## 2. 不會進 Git 的本機資料

以下路徑被 `.gitignore` 排除，還原前如有需要請另行備份：

| 路徑 | 內容 | 處理方式 |
|---|---|---|
| `models/` | KWS、聲紋模型 | 可自動重新下載 |
| `~/.cache/breeze_stt/models/` | 非 repo 根目錄啟動時的模型目錄 | 可自動重新下載 |
| `~/.breeze_stt/users.json` | 已註冊聲紋 embedding | **不會上 GitHub，需私人備份** |
| `~/.breeze_stt/wake_words.json` | 自訂喚醒詞 | 可重新建立；要保留則私人備份 |
| `~/.breeze_stt/keywords.txt` | 執行時產生的關鍵詞檔 | 可重新產生 |
| `.pixi/` | Python／系統依賴環境 | `pixi install` 重建 |
| `.codegraph/` | CodeGraph 索引 | `codegraph init -y` 重建 |
| `test.wav`、`*_enroll.wav` 等 | 測試錄音 | 需要時自行備份 |
| `dist/`、`build/` | 建置產物 | 可重建 |

> `users.json` 含生物特徵資料，不應提交到公開 GitHub repo。

---

## 3. 還原步驟

```bash
git clone https://github.com/Lzl54870487/breeze-asr-inference.git
cd breeze-asr-inference
pixi install
```

若需要使用 CodeGraph：

```bash
codegraph init -y
```

驗證：

```bash
pixi run lint
pixi run mypy
pixi run test
pixi run breeze-stt devices
pixi run python -c "import breeze_stt; print(breeze_stt.__version__)"
```

---

## 4. 模型自動下載

模型二進位檔不進 Git。程式會在需要時下載：

- KWS：sherpa-onnx Zipformer zh-en 3M
- 聲紋：3D-Speaker CAM++ zh-en
- ASR：Breeze ASR 25（faster-whisper / CTranslate2，約 3GB）

模型目錄解析順序：

1. `BREEZE_STT_MODELS_DIR` 環境變數
2. 目前工作目錄下的 `models/`（若存在）
3. `~/.cache/breeze_stt/models`

因此：

- 在 repo 根目錄執行時，預設使用 `./models`。
- 在其他目錄執行時，預設使用 `~/.cache/breeze_stt/models`。
- 若不確定目前工作目錄，請明確指定：

```bash
breeze-stt wake --models-dir "C:\path\to\models"
```

或設定：

```powershell
$env:BREEZE_STT_MODELS_DIR = "C:\path\to\models"
```

---

## 5. 使用者資料路徑

預設：

```text
~/.breeze_stt/users.json
~/.breeze_stt/wake_words.json
```

可用 `BREEZE_STT_DATA_DIR` 或 `--data-dir` 覆寫：

```bash
breeze-stt wake --data-dir "D:\breeze-data"
```

若使用相對路徑，會相對於目前工作目錄；跨專案使用時建議使用絕對路徑。

---

## 6. 常見路徑問題

| 症狀 | 原因 | 解法 |
|---|---|---|
| 換目錄後找不到模型 | `models/` 只相對於當時工作目錄 | 指定 `--models-dir` 或 `BREEZE_STT_MODELS_DIR` |
| 換目錄後聲紋消失 | 使用者資料在 `~/.breeze_stt` | 指定 `--data-dir` 或備份原資料 |
| KWS 模型重複下載 | 工作目錄不同，模型路徑不同 | 固定 `BREEZE_STT_MODELS_DIR` |
| CodeGraph 沒有索引 | `.codegraph/` 不進 Git | 執行 `codegraph init -y` |
| 沒有 pypinyin | 未安裝最新依賴 | 執行 `pixi install` 或 `pip install -e .` |
