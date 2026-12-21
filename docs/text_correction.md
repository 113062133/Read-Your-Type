# 本地文字校正

結果頁的「本地英文拼字校正」將原始文字及每個事件的前三名候選、機率送給本機後端。請在停止錄音後使用。沒有傳送參考答案，也不會修改原始按鍵、聲學準確率或訓練模型。

## Windows

在專案根目錄、既有 Python 環境中執行

```powershell
python -m pip install -r requirements-text-correction.txt
python scripts/download_text_model.py --profile windows
```

再依 README 啟動原有後端與前端，選 Windows 模型。模型為 Qwen/Qwen3-0.6B，CPU 推論，首次使用才載入記憶體。

## MacBook（Apple Silicon）

在 MacBook 的 Python 環境執行

```sh
python -m pip install -r requirements-text-correction.txt
python scripts/download_text_model.py --profile mac
```

依 README 啟動專案，在結果頁選 Mac 模型。使用 mlx-community/Qwen2.5-7B-Instruct-4bit，權重約 4.28 GB，推論還需要額外記憶體。MLX 需 Apple Silicon，Intel Mac 不適用。此版本需在 Mac 實機驗證。

權重放在 .model-cache/text-windows 或 text-mac，不加入 Git。下載完成後推論使用本機檔案。下載器可在 Windows 預先下載 Mac 權重，但 Windows 無法執行 MLX。

## API

POST /api/correct-text，JSON 包含 original_text、events、profile。events 每項包含 key 與 top，top 為 1 至 3 組 key/prob，prob 範圍 0 至 1。profile 為 windows 或 mac。回傳 original_text、corrected_text、model、profile。

對字典不認得的小寫英文詞，SymSpell 提供最多 2 次字母編輯的相近字，保留最多 32 個整句候選。Qwen 對整句計算語言機率，配合參考 Top-3 的軟性編輯成本重新排序，允許選取 Top-3 之外的字及補回漏字。沒有字典候選時使用指令模型產生 JSON 建議。專有名詞可能被改錯，此功能以一般英文為主。

請分開報告原始與校正後的字元錯誤率，保留隨機字串、專有名詞及未見句子作為測試資料，不能用單一句子證明改善。字典候選與語言模型都在本機運作。

Windows 0.6B 實機測試，單靠生成曾輸出 `machine earning`。加入一般相近字搜尋與語言模型整句評分後，`machind earnng` 產生 `machine learning`。程式沒有寫死此替換。這是範例驗證，尚無完整測試集的改善數據。Mac 7B 設定已提供，目前依使用者指示暫停下載，未進行 Mac 實機測試。

另外 `helo wrld` 產生 `hello world`，`hello world`、`meeting at 3` 保持原文；`meetng tomorow` 則產生 `meet tomorrow`，顯示模型仍可能選到其他語意合理的詞。CPU 校正需另外等待數秒，與快速／緩衝聲學辨識延遲分開計算。

模型來源

本地模型推論檢查可執行 `python scripts/smoke_text_correction.py windows`。此範例只驗證可完成真實推論並回傳格式，不代表整體準確率提高。

- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit
