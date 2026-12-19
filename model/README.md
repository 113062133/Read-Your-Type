# 鍵盤聲音辨識：CNN 模型

輸入一段 0.15 秒的按鍵聲，判斷按的是哪個鍵。主模型為 SmallCNN，ResNet-18 為對照。

若只需要判斷有沒有打字及估計每秒次數，請看[獨立即時展示、現場補測與比較結果](../docs/typing_activity.md)。

## 安裝

```bash
python -m pip install -r requirements.txt
```

有 NVIDIA 顯卡時，請到 pytorch.org 安裝 CUDA 版的 torch；程式會自動使用 `cuda`（Mac 為 `mps`）。

## 資料格式

每個檔案是一下按鍵的聲音（44.1 kHz、單聲道、0.15 秒），label 取自檔名：

```
資料夾/
  key_0/key_0_0001.wav
  key_a/key_a_0001.wav
  ...
```

- 檔名開頭為 `key_<鍵>_<編號>` 即可，`key_0_001_clean.wav` 也可以。
- 上層資料夾可用 `user-<名字>`、`session-<代號>`、`laptop` / `phone` / `zoom` 標示使用者、錄音次數與情境，沒標示會自動給預設值。
- 底線開頭的資料夾（例如 `_old_cut_xxx`）會被忽略。
- 用 `recorder/keyrec.py` 錄的資料已經是這個格式，可以直接使用。

## 訓練

```bash
# 5 折區塊交叉驗證（建議，回報 mean ± std）
python train_cnn.py --raw <資料夾> --split blockcv

# ResNet-18
python train_cnn.py --raw <資料夾> --split blockcv --arch resnet18

# 全部資料拿來訓練，訓練完直接測外部資料
python train_cnn.py --raw <訓練資料夾> --split none --test-raw <測試資料夾1> <測試資料夾2>
```

`--raw` 可以給多個資料夾，資料會合併。

### 常用參數

| 參數 | 說明 |
|---|---|
| `--arch small` / `resnet18` | 模型（預設 small） |
| `--split blockcv` | 每個鍵依編號切 5 段，輪流當 test |
| `--split auto` | 有 2 個以上 session 時依 session 切，否則依編號切最後 25% |
| `--split session` / `user` | 跨 session / 跨使用者測試 |
| `--split none` | 全部拿來訓練（搭配 `--test-raw`） |
| `--epochs 80`、`--bs 32`、`--lr 1e-3`、`--seed 0` | 訓練設定 |

### 消融實驗

| 參數 | 拿掉的部分 |
|---|---|
| `--no-norm` | 最大振幅正規化 |
| `--no-aug` | SpecAugment 與時間平移 |
| `--no-noise-aug` | 真實背景噪音 augmentation |

## 測試與預測

若要重現 39 鍵加 `non_key` 的展示評估，請見[同檔重播與漏失分析](../docs/demo_audit.md)。這個實驗使用另外保存的模型與四場連續錄音。下列片段測試的分母不同。

```bash
# 用存好的模型測試外部資料夾
python test_model.py --ckpt runs/<實驗名稱>/best.pt --test <資料夾>

# 預測一段錄音裡的每一下按鍵
python predict.py runs/<實驗名稱>/best.pt 錄音.wav
```

只有 `--split none` 或單次切分的實驗才會存 `best.pt`，交叉驗證不存模型。

## 輸出

每個實驗存在 `runs/<實驗名稱>/`：

| 檔案 | 內容 |
|---|---|
| `report.txt` | 完整結果（先看這個） |
| `result.json` | 各折準確率等數字 |
| `confusion.png` | 混淆矩陣 |
| `log.txt` | 每個 epoch 的 loss |
| `best.pt` | 模型 |

## 方法摘要

- **前處理**：最大振幅正規化 → Mel 頻譜圖（64 個頻帶 × 64 個時間格，dB）→ 以訓練集平均 / 標準差標準化。
- **SmallCNN**：4 個卷積區塊（32→64→128→256 通道）+ Global Average Pooling + Dropout 0.3。
- **ResNet-18**：第一層改為單通道輸入，不使用預訓練權重。
- **訓練**：AdamW（lr 1e-3）、OneCycle 學習率排程、80 epochs、label smoothing 0.1。
- **Augmentation**（只在訓練時使用）：時間平移 ±6 格、SpecAugment（遮掉最多 8 個頻帶與 8 個時間格）、50% 機率加入真實背景噪音（SNR 15～35 dB）。

## 檔案

| 檔案 | 作用 |
|---|---|
| `train_cnn.py` | 模型定義與訓練 |
| `test_model.py` | 測試外部資料 |
| `predict.py` | 預測單段錄音 |
| `features.py` | 正規化、Mel 頻譜圖、噪音 augmentation |
| `splits.py` | 資料切分 |
| `segment.py`、`data_index.py` | 讀取資料、解析檔名 |
| `config.py` | 共用設定（取樣率、片段長度、頻譜參數） |
| `logutil.py` | 輸出同時存檔 |
