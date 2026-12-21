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

POST /api/correct-text，JSON 包含 original_text、events、profile。events 每項包含 key 與 top，top 必須為 3 組 key/prob，prob 範圍 0 至 1。profile 為 windows 或 mac。回傳 original_text、corrected_text、model、profile。缺少 Top-3 時拒絕校正，不填入預設機率。

資料來自 `model/realtime.py` 的 `KeyClassifier`，依實際聲學分類分數排序回傳 `top`。前端以辨識結果 `result.keys` 建立初步文字，逐鍵擷取 `top.slice(0, 3)` 傳給 API，再將同一份資料放進 Qwen 的輸入。此流程不讀取對照答案。

後端直接將原始文字與逐鍵 Top-3 傳給本地 Qwen，讓模型根據英文拼字與上下文產生校正文字。提示允許補字、刪字及選擇 Top-3 之外的詞。程式只檢查輸出 JSON 格式，沒有字典候選搜尋、編輯成本排序或指定詞替換。

請分開報告原始與校正後的字元錯誤率，保留隨機字串、專有名詞及未見句子作為測試資料，不能用單一句子證明改善。語言模型在本機運作，校正可能改變原本意思。

先交付校正介面與模型載入流程，供組員下載 Mac 7B 後驗證。已移除人工建立 Top-3 的推論範例，沒有使用真實聲學 Top-3 完成的校正效果數據。Mac 7B 尚未在本機下載或執行。

校正需另外等待模型推論，與快速／緩衝聲學辨識延遲分開計算。未下載權重時 API 回傳 503，原始辨識仍可使用。下載後重啟後端與網頁，先完成一段真實錄音辨識，再按「本地英文拼字校正」。MacBook 必須使用 Apple Silicon 才能執行這個 MLX 版本。

模型來源

自動化單元測試只驗證介面資料傳遞、格式與錯誤處理，使用替代模型，不作校正效果評估。

- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit
