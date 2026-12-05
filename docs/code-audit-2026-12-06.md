# 程式碼稽核報告

> 日期：2026-12-06  
> 範圍：`breeze_stt/`、`run.py`、`tests/`、`pyproject.toml`  
> 目標：Pythonic 風格、物件導向、模組化、PEP 257 docstring、測試與封裝

---

## 1. 稽核工具

- `ruff check`：PEP 8、import、未使用符號、現代型別、bugbear、RUF
- `ruff format --check`：PEP 8 相容格式化
- `tests/test_docstrings.py`：檢查 module／public class／function／method／property 的 docstring
- `mypy`：公開模組型別檢查
- `coverage.py`：行／分支覆蓋率
- `unittest`：70 個測試
- `pip install -e .`、`pip wheel`：封裝驗證

---

## 2. 稽核前狀態

`ruff` 初始結果包含：

- `__all__` 未排序
- import 未排序
- `Iterable` 從 `typing` 匯入
- 多餘的 `int(round(...))`
- 可變 class attribute
- `raise SystemExit` 未使用 `from`
- **60 個公開 object 缺少 docstring**（D100–D107）
- 大量 `RUF001`：中文全形標點（`：`、`，`、`（`）

`RUF001` 對本專案是誤報：使用者可見字串刻意使用中文全形標點。已在 `pyproject.toml` 明確忽略 `RUF001`／`RUF002`／`RUF003`，並在規範中說明原因。

---

## 3. 已修正項目

### 風格與 import

- `__all__` 以 isort 規則排序
- import 區塊排序
- `Iterable` 改從 `collections.abc`
- 移除多餘的 `int(round(...))`
- `MODES` 改為 `ClassVar[frozenset[str]]`
- `raise SystemExit(1) from exc`
- `ruff format` 格式化 9 個檔案

### Docstring

補齊：

- 所有 module docstring（含 `__main__.py`）
- public class docstring
- public function docstring
- public method／`__init__`／property docstring
- dataclass 的 `Attributes` 說明
- `Args`／`Returns`／`Raises` 區塊（公開 API）

新增 `tests/test_docstrings.py`，未來若新增公開 API 但沒有 docstring，測試會失敗。

### 物件與模組

確認現有邊界：

- `audio.py`：音訊 I/O 與前處理
- `asr.py`：模型載入與推論
- `devices.py`：裝置列舉與解析
- `enrollment.py`：註冊流程
- `voiceprint.py`：聲紋資料與比對
- `wake_engine.py`：KWS 與模型管理
- `wake_session.py`：always-on 狀態機
- `ack.py`：使用者提示
- `cli.py`：命令列與模式分派

公開 API 由 `breeze_stt/__init__.py` 的 `__all__` 控制；私有 helper 以 `_` 前綴。

### 音訊與模型安全

- 喚醒串流統一由 `open_input_stream()` 開啟；不支援 16kHz 時會降級至裝置預設取樣率，再即時重採樣回 16kHz。
- KWS 壓縮檔解壓前會檢查每個成員路徑，拒絕 `../` 路徑穿越與非檔案／目錄項目。

### KWS 與喚醒詞

- 支援多個已註冊喚醒詞同時監聽，並以 tag 對應回觸發詞。
- 自訂中文喚醒詞由 pypinyin 轉 token，並以 `WakeWordStore` 持久化。
- 支援 chunk-8／16、int8／fp32、score／threshold 等 KWS 參數。
- `--challenge digits` 提供可選的隨機數字防重播。

### 型別

- Public API 參數與回傳值有型別註解
- 容器改為 `list[...]`、`dict[...]`、`T | None`
- `devices`、`audio`、`asr`、`voiceprint` 的公開介面都有明確型別

---

## 4. 驗證結果

```text
ruff check breeze_stt run.py tests
All checks passed!

ruff format --check breeze_stt run.py tests
23 files already formatted

mypy breeze_stt
Success: no issues found in 11 source files

python -m unittest discover -s tests
Ran 70 tests
OK

coverage report
TOTAL 63%

python -m compileall -q breeze_stt tests run.py
OK

pip wheel . --no-deps -w dist
breeze_stt-0.5.0-py3-none-any.whl
```

額外驗證：

- wheel 在暫存目錄可獨立 `import breeze_stt`
- `python -m breeze_stt --help` 可在非專案目錄執行
- `breeze-stt` console script 可用
- `breeze-stt mic --device laptop` 可解析到 Intel 筆電麥克風
- `breeze-stt mic --device headset` 可解析到 WASAPI 耳機麥克風
- `breeze-stt file test.wav` ASR 正常

---

## 5. 尚未完成

- 尚未在 CI 加上 coverage badge
- 尚未把 coverage 門檻拉到 60% 以上（目前為 55%）
- 尚未在 Jetson 上重跑完整硬體驗證
- 少數第三方型別（sounddevice、sherpa-onnx）沒有 stub，因此型別檢查可能需忽略

---

## 6. 結論

本輪已把「風格、docstring、模組邊界、測試與封裝」拉到可持續維護的狀態：

- `ruff check` / `ruff format --check` 全數通過
- 公開 object 都有 docstring，並有測試防止回歸
- 70 個測試通過
- wheel 可建置並獨立 import

後續若新增功能，應依照 `docs/coding-standards.md` 與本報告的檢查清單執行。
