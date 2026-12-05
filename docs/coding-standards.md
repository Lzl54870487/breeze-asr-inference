# 專案程式規範

> 版本：1.0  
> 適用：`breeze_stt/`、`run.py`、`tests/`  
> 基準：PEP 8、PEP 257、PEP 484、PEP 621、Google Python Style Guide

---

## 1. 語言與相容性

### CodeGraph-first

- 本專案使用 `.codegraph/` 索引。
- 了解架構、symbol、call path、impact 或找程式碼時，先用：
  - MCP：`codegraph_explore`
  - CLI：`codegraph explore "<query>"`、`codegraph node "<symbol>"`
- **不要用 `rg`、`grep`、`find` 或大範圍檔案掃描來找程式碼**，除非 CodeGraph 不可用；若必須 fallback，先說明原因。
- 若 `.codegraph/` 不存在，先詢問使用者是否執行 `codegraph init`；索引是使用者決策。
- 一次使用窄範圍查詢，取代多次搜尋與整檔讀取。
- CodeGraph 已回傳的檔案不要重讀；只針對它沒回傳的檔案做 targeted read。

- Python 版本：`>=3.10`
- 使用 `from __future__ import annotations`
- 公開 API 必須有型別註解
- 優先使用標準函式庫與既有依賴，不為單一功能引入大型套件

---

## 2. 模組化與物件導向

### 模組責任

| 模組 | 責任 |
|---|---|
| `breeze_stt/cli.py` | 命令列參數、模式分派、錯誤輸出 |
| `breeze_stt/audio.py` | 音訊擷取、重採樣、ffmpeg、CommandRecorder |
| `breeze_stt/asr.py` | Breeze ASR 25 / faster-whisper 推論 |
| `breeze_stt/devices.py` | 音訊裝置列舉與 index／名稱／角色解析 |
| `breeze_stt/wake_engine.py` | KWS 模型管理與串流推論 |
| `breeze_stt/wake_session.py` | always-on 喚醒 → 聲紋 → ASR 狀態機 |
| `breeze_stt/voiceprint.py` | 聲紋 embedding、使用者資料庫 |
| `breeze_stt/enrollment.py` | 註冊流程 |
| `breeze_stt/ack.py` | 喚醒提示 |

### 物件設計

- 一個類別只負責一個主要責任。
- 使用組合（composition）而非繼承來組合 KWS、聲紋、ASR。
- 需要外部資源的類別（模型、裝置、store）由呼叫端注入。
- 不要在 import 時做網路下載、開麥克風或載入大模型。
- 公開 API 放在 `breeze_stt/__init__.py` 的 `__all__`。
- 內部狀態使用 `_` 前綴；不要讓外部直接依賴私有成員。

---

## 3. 命名

| 類型 | 規則 | 範例 |
|---|---|---|
| 模組／函式／變數 | `snake_case` | `record_audio` |
| 類別 | `PascalCase` | `WakeSession` |
| 常數 | `UPPER_CASE` | `TARGET_SR` |
| 私有成員 | 前綴 `_` | `_stream` |
| 型別別名 | `PascalCase` | `AudioDevice` |

避免縮寫，除非是領域慣用詞（ASR、KWS、VAD、SV）。

---

## 4. Docstring 規範

遵循 **PEP 257**，並使用 Google 風格描述參數與回傳值。

### 必須有 docstring 的對象

- 每個 module
- 每個 public class
- 每個 public function
- 每個 public method（包含 `__init__`）
- public property

私有函式可用單行 docstring，但不可完全沒有說明。

### 格式

```python
def record_audio(duration: float, device: int | None = None) -> np.ndarray:
    """Record a fixed number of seconds and resample to 16 kHz.

    Args:
        duration: Recording length in seconds.
        device: Optional sounddevice input index.

    Returns:
        Mono float32 samples resampled to 16 kHz.

    Raises:
        ValueError: If ``duration`` is not positive.
        RuntimeError: If no supported microphone stream can be opened.
    """
```

規則：

- 第一行用祈使句描述「做什麼」，不重複函式名稱。
- 第一行與細節之間留一個空行。
- `Args`、`Returns`、`Raises`、`Attributes` 使用 Google 風格。
- 參數名稱與簽章一致；有單位或範圍要寫出來（秒、Hz、0–1）。
- 有副作用（寫檔、開麥克風、下載模型）要明確描述。
- 不要在 docstring 重複已由型別註解表達的型別。

### 類別與成員

```python
@dataclass(frozen=True)
class AudioDevice:
    """One sounddevice input endpoint.

    Attributes:
        index: sounddevice device index.
        name: Endpoint name reported by PortAudio.
        hostapi: Host API name, such as ``MME`` or ``Windows WASAPI``.
    """
```

dataclass 的欄位用 class docstring 的 `Attributes` 說明；不要只寫「資料類別」。

---

## 5. 型別與錯誤處理

- Public API 必須标注參數與回傳型別。
- 容器使用 `list[str]`、`dict[str, float]`，不用 `List`、`Dict`。
- 可選值用 `T | None`。
- 不回傳 `None` 來表示錯誤；使用例外或 `int` exit code（CLI 邊界）。
- 自訂例外使用 `AudioDeviceError` 這類型別。
- 重新拋出例外時使用 `raise ... from exc` 或 `from None`。
- 不使用裸 `except:`。
- 只在硬體／UI 邊界捕捉 broad `Exception`，並要有註解說明原因。

---

## 6. 註解與可讀性

- 註解解釋「為什麼」，不要重述程式碼。
- 避免過長函式；超過約 50 行時考慮拆成 private helper。
- 避免多層嵌套；優先 early return。
- 使用者可見文字可是中文；識別字與 docstring 主要使用英文。
- 中文字串中的全形標點是刻意的，不套用 `RUF001`。

---

## 7. 測試規範

- 使用 `unittest`
- 測試檔放在 `tests/`
- 每個測試只驗證一個行為
- 不依賴實體麥克風或 GPU；使用 fake device／fake stream
- 測試名稱描述行為：`test_laptop_prefers_builtin_microphone`
- 新增 public API 時要補測試
- 修改 docstring 規則時要更新 `tests/test_docstrings.py`

執行：

```bash
pixi run test
pixi run mypy
pixi run coverage
pixi run lint
pixi run format-check
pixi run ruff check breeze_stt run.py tests
pixi run ruff format --check breeze_stt run.py tests
```

---

## 8. 文件與版本

- `README.md`：使用者導向
- `docs/`：研究、設計、API、規範
- `docs/README.md`：文件索引
- 版本需同步：
  - `pyproject.toml`
  - `breeze_stt/__init__.py`
  - `pixi.toml`
- 封裝驗證：

  ```bash
  pixi run pip install -e .
  pixi run pip wheel . --no-deps -w dist
  ```

---

## 9. 提交前檢查清單

- [ ] `pixi run test` 全數通過
- [ ] `ruff check` 通過
- [ ] `ruff format --check` 通過
- [ ] `mypy breeze_stt` 通過
- [ ] coverage ≥ 55%
- [ ] GitHub Actions `ci` 通過
- [ ] 公開 API 有 docstring
- [ ] 新行為有測試
- [ ] 文件與版本已更新
- [ ] wheel 可建置
- [ ] 沒有把模型、音檔、產出物加入版控
