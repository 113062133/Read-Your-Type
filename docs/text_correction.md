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

後端直接將原始文字與逐鍵 Top-3 傳給本地 Qwen，讓模型根據英文拼字與上下文產生校正文字。提示允許補字、刪字及選擇 Top-3 之外的詞。程式只檢查輸出 JSON 格式，沒有字典候選搜尋、編輯成本排序或指定詞替換。

請分開報告原始與校正後的字元錯誤率，保留隨機字串、專有名詞及未見句子作為測試資料，不能用單一句子證明改善。語言模型在本機運作，校正可能改變原本意思。

Windows 0.6B 的早期生成測試曾輸出 `machine earning`，效果有限。現行版本已移除字典搜尋，先交付校正介面與模型載入流程，供組員下載 Mac 7B 後驗證。Mac 7B 尚未在本機下載或執行，沒有完整測試集的改善數據。

校正需另外等待模型推論，與快速／緩衝聲學辨識延遲分開計算。未下載權重時 API 回傳 503，原始辨識仍可使用。下載後先執行 `python scripts/smoke_text_correction.py mac`，再重啟後端與網頁測試。MacBook 必須使用 Apple Silicon 才能執行這個 MLX 版本。

模型來源

本地模型推論檢查可執行 `python scripts/smoke_text_correction.py windows`。此範例只驗證可完成真實推論並回傳格式，不代表整體準確率提高。

- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit
