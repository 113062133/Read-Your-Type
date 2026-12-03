# 專案架構、操作與工作規則

網站目前支援上傳預錄音檔、扣除人聲、切割按鍵聲和顯示模型預測。

## 專案架構

```text
frontend/                 React + Vite + TypeScript，負責畫面
  src/                    前端程式
  vite.config.ts          開發設定與 /api 代理
model/                    FastAPI 後端與模型
  api_server.py           上傳與推論 API
  recording.py            預錄音檔前處理
  realtime.py             模型載入、推論與既有串流偵測
scripts/                  離線資料處理工具
tests/                   既有測試
docs/                    專案說明

```

前端透過 `/api/predict/recording` 上傳音檔，後端完成前處理和推論後回傳結果。

## 本機操作

整合啟動指令適用於 macOS / Linux。建議使用 Node.js 22.12 以上和 Python 3.11。ClearVoice 0.1.2 需要 NumPy 1.x。

### 一個指令啟動

首次使用先安裝依賴，從專案根目錄執行：

```bash
npm --prefix frontend ci
python3.11 -m venv .venv-separation
.venv-separation/bin/python -m pip install -r model/requirements_api.txt
```

將自己訓練的 `best.pt` 放在 `model/best.pt`，再從專案根目錄啟動。若權重放在其他位置，可用 `KEY_MODEL="/完整路徑/best.pt" npm run dev`。

```bash
npm run dev
```

前端：<http://localhost:5173>。後端文件：<http://127.0.0.1:8000/docs>。
按 `Ctrl+C` 一起停止；任一服務退出時，另一個也會停止。不需要先啟用虛擬環境。

需要單獨啟動服務時，使用以下指令。

### 前端

```bash
cd frontend
npm ci
npm run dev
```

瀏覽器開啟 <http://localhost:5173>。檢查 TypeScript 與正式建置：

```bash
npm run build
```

### 後端

安裝上述依賴後，可從專案根目錄單獨啟動模型 API。

```bash
.venv-separation/bin/python model/api_server.py --host 127.0.0.1 --port 8000
```

API 文件見 <http://127.0.0.1:8000/docs>。首次處理時，ClearVoice 會在服務的工作目錄下下載 MossFormer2 權重。若之前在 `making_data/checkpoints/` 下載過，`npm run dev` 會直接重用。

Vite 開發伺服器會把 `/api` 請求轉送到後端，保留此前綴；未來後端路由應使用 `/api`。正式部署的路由設定之後再處理。

## 工作規則

- `main`：穩定展示版本。
- `dev`：日常開發整合分支。從 `dev` 開工作分支，完成後提 PR 合回 `dev`。
- 不直接在 `main` 或 `dev` 提交；一個分支處理一件事。
- 音檔、資料集、模型權重、`.env`、虛擬環境及 `node_modules` 不提交。

### Branch 命名

使用小寫英文，單字以 `-` 分隔：

- 新功能：`feature/audio-upload`
- 修正問題：`fix/audio-format`
- 文件：`docs/project-guide`
- 環境與依賴：`chore/update-dependencies`

### Commit 命名

格式：`type: 簡短說明`。說明可用中文或英文。

```text
feat: 新增音檔上傳介面
fix: 修正音檔格式驗證
docs: 更新專案操作說明
chore: 建立前後端開發環境
refactor: 整理音訊處理程式
```

### 開發與 PR 流程

以下以新增功能為例，切換分支前先確認手邊變更已提交或暫存。

```bash
git switch dev
git pull --ff-only origin dev
git switch -c feature/audio-upload

# 修改完成後，指定這次要提交的檔案
git add <檔案路徑>
git commit -m "feat: 新增音檔上傳介面"
git push -u origin feature/audio-upload
```

到 GitHub 建立 PR，目標選 `dev`。PR 標題沿用 commit 格式，內容簡單寫「改了什麼、如何驗證」。前端修改至少執行 `npm run build`；後端修改確認可啟動，並執行相關測試。檢查通過後合併，刪除工作分支。

### CI 與合併規則

設定檔：[`ci.yml`](../.github/workflows/ci.yml)。

PR 指向 `dev` 或 `main` 時，以及推送或合併進這兩個分支後，GitHub Actions 會執行：

- `Frontend build`：安裝鎖定依賴、TypeScript 檢查與正式建置。
- `Backend smoke check`：安裝依賴、檢查依賴與 Python 語法，啟動 FastAPI 並確認 API 文件可讀取。
- `Audio regression tests`：驗證音訊切片、正常／噪音資料分流與人聲扣除運算；不下載模型。

- 合併前，確認 PR 的 Checks 中三項檢查全部通過；失敗時先看日誌、修正並推送，CI 會重新執行。
- 日常工作分支先合回 `dev`；確認展示版本可用後，再從 `dev` 提 PR 合回 `main`，同樣必須通過 CI。
- 新增或修改功能時，同步維護相關測試；音訊測試使用合成資料或替代模型，避免 CI 下載模型權重。
- 本機可先執行 `npm --prefix frontend run build`；音訊修改在安裝根目錄 `requirements.txt` 的 Python 環境執行 `python -m unittest discover -s tests -v`。

目前這些是團隊工作規則，尚未設定 GitHub 強制限制。若要強制檢查通過才能合併，需在 `dev`、`main` 分支規則中，將上述三項設為必要檢查。尚未設定部署平台，因此不包含自動部署（CD）。

事件設定參考：[GitHub Actions 文件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)。
