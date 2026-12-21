# Read Your Type

Read Your Type 是一個從筆電鍵盤敲擊聲辨識實體按鍵的機器學習專題。系統支援預錄音檔上傳及瀏覽器即時辨識，並顯示預測按鍵、信心分數與累積輸出。專案另提供獨立的打字活動偵測頁面。

本專題評估換一場錄音後的按鍵分類表現，以及系統能否從連續錄音找出敲擊事件、排除非按鍵聲並輸出正確的按鍵序列。

## 取得正式繳交版本

正式繳交時以合併後的 **main** 為入口。繳交前的開發與整合在 **dev** 進行。

~~~bash
git clone --branch main https://github.com/113062133/Read-Your-Type.git
cd Read-Your-Type
~~~

若 GitHub 要求登入，請使用具有此儲存庫存取權的帳號。

## 啟動 Demo

### 1. 安裝依賴

整合啟動流程適用於 macOS／Linux。建議使用 Node.js 22.12 以上及 Python 3.11。從專案根目錄執行下列指令。

~~~bash
npm --prefix frontend ci
python3.11 -m venv .venv-separation
.venv-separation/bin/python -m pip install -r model/requirements_api.txt
~~~

前端與後端的獨立啟動方式見[專案架構與工作規則](docs/working_rules.md#本機操作)。

### 2. 取得模型權重

| 權重 | 用途 |
|---|---|
| [key_classifier_39_ensemble.local.pt](https://github.com/113062133/Read-Your-Type/releases/download/dev-demo-weights-v1/key_classifier_39_ensemble.local.pt) | 預測候選音訊片段對應的實體按鍵 |
| [key_gate_binary.local.pt](https://github.com/113062133/Read-Your-Type/releases/download/dev-demo-weights-v1/key_gate_binary.local.pt) | 判斷候選片段是否包含敲擊聲，供系統決定是否保留分類結果 |

這兩份檔案是雙階段 Demo 權重，可從 [GitHub Pre-release](https://github.com/113062133/Read-Your-Type/releases/tag/dev-demo-weights-v1) 下載。論文使用的錄音與標註另行保存。打字活動偵測使用獨立權重，檔名與放置方式見[打字聲偵測文件](docs/typing_activity.md)。

### 3. 啟動並確認模型已載入

將範例路徑換成實際取得的權重路徑。

~~~bash
KEY_MODEL="/absolute/path/to/classifier.pt" \
KEY_GATE_MODEL="/absolute/path/to/key-gate.pt" \
npm run dev
~~~

第一次使用預錄音檔的人聲抑制功能時，ClearVoice 會下載所需的 MossFormer2 權重。結束時按 Ctrl+C 停止前後端。

| 入口 | 功能 |
|---|---|
| [原始介面](http://localhost:5173/) | 上傳 WAV／FLAC 或開啟即時辨識。即時辨識可切換 fast 與 accurate。 |
| [Neon Dashboard](http://localhost:5173/neon.html) | 以視覺化介面展示即時按鍵辨識，使用預設的 fast 模式。 |
| [打字聲偵測](http://localhost:5173/?mode=activity) | 以每秒為單位判斷是否有打字活動。 |
| [模型狀態](http://127.0.0.1:8000/api/health) | 確認分類器和 KeyGate 的載入狀態。 |
| [API 文件](http://127.0.0.1:8000/docs) | 查看 API 路由及輸入輸出格式。 |

## 系統流程

預錄音檔先經人聲與背景噪音抑制，再找出候選敲擊位置並擷取片段。KeyGate 與按鍵分類器各自評估同一批候選片段，系統綜合兩者的結果決定要輸出哪些按鍵。

即時辨識由瀏覽器透過 WebSocket 將音訊送到本機推論服務。原始介面可選低延遲的 fast 或採用緩衝處理的 accurate。

## 論文結果與重現方式

論文 *Read Your Type: Identifying Laptop Keystrokes from Acoustic Recordings* 分開評估切片的按鍵分類和整段錄音的序列辨識。以下表號對應論文。

| 論文表格 | 評估內容 | 重現所需資料與說明 |
|---|---|---|
| **表 1：十鍵切片分類** | 用 1,000 個切片做五折區塊交叉驗證，另用獨立錄製的 400 個切片測試。SmallCNN 的 top-1 準確率分別為 **96.8%** 和 **71.3%**。 | 論文第 2 節說明如何按按鍵、使用者及錄音場次分組，再按切片編號切成區塊。訓練與測試指令見[模型文件](model/README.md)。重跑表 1 需取得兩批原始切片及當時的模型設定。 |
| **表 2：早期連續錄音辨識** | 在 **35 ms** 內配對預測與標註，統計正確、認錯、漏失及額外輸出。基準版與更新版使用相同的非按鍵門檻。 | 論文第 3.2 節記錄原始評估方法與結果。[同檔重播文件](docs/demo_audit.md)提供四場標註錄音的後續重播及去人聲比較。重跑表 2 需取得原始程式版本、基準版與更新版權重及評估設定。 |
| **表 3：雙階段序列辨識** | 以最長共同子序列（LCS）計算 recall 與 precision。安靜條件下，一般按壓和輕按的 recall 分別為 **89.8%** 和 **75.7%**。 | 論文第 3.3 節說明 LCS 計分方式。重跑表 3 需取得保留測試錄音與標註、原始評估權重、評估指令及 **0 dB SNR** 混音設定。上方連結提供 Demo 權重。 |

目前的實驗證據來自單一筆電的受控錄音。跨裝置、跨使用者及不同麥克風位置的表現仍待驗證。

## 專案結構

| 路徑 | 內容 |
|---|---|
| frontend/ | React、Vite、TypeScript 前端，包含原始介面與 Neon Dashboard |
| model/ | 按鍵分類、KeyGate、錄音處理、串流推論及模型 API |
| backend/ | FastAPI 基礎應用與 CI 啟動檢查 |
| scripts/ | 開發服務啟動及離線處理工具 |
| tests/、model/tests/ | 音訊處理與模型 API 測試 |
| docs/ | 操作方式、實驗紀錄及團隊工作規則 |

## 團隊分工

各組員的負責項目見[團隊分工表](docs/team-contributions.md)。

## 開發與驗證

開發工作從 dev 建立分支，完成後透過 PR 合回 dev。準備正式繳交時，再將驗證過的版本合併到 main。

已安裝相應依賴後，可從專案根目錄執行下列檢查。

~~~bash
npm --prefix frontend run build
python -m unittest discover -s tests -v
python -m unittest discover -s model/tests -v
~~~

分支、PR 與 CI 細節見[專案架構與工作規則](docs/working_rules.md)。GitHub Actions 的安裝與測試步驟見 [CI 設定](.github/workflows/ci.yml)。
