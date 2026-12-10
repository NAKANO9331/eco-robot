# eco-robot：環保教育語音機器人＋可回收物分類手臂

用中文語音和機器人對話：

- **問答**：回答臺灣 22 縣市的垃圾分類與資源回收問題（檢索官方資料＋Gemma 作答，附來源檢查）。
- **指令**：說「去撿寶特瓶」「把桌上的東西分類」，口頭確認後，手臂用 D405 相機找出桌上的積木，認出頂面貼的回收物照片，用吸盤吸起來放到該類的回收區。「停止」隨時有效。

系統架構、每個功能的細節和目前限制見 [docs/系統架構.md](docs/系統架構.md)。

## 專案結構

```
eco-robot/
├─ src/eco_robot/            程式（Python 套件）
│  ├─ paths.py               專案路徑（全部程式從這裡取路徑）
│  ├─ voice/                 語音：收音、語音辨識、對話主程式 chat.py、指令解析、語音合成、連接手臂
│  ├─ rag/                   問答：檢索、重排序、Gemma 作答（llama.cpp）、地名容錯、安全檢查
│  ├─ arm/                   手臂：指令伺服程式 server.py、WLKATA 驅動、舊 Mirobot 角度驅動、撿取順序
│  └─ vision/                視覺：Hand-eye 相機定位、圖片積木辨識 blocks.py、積木照片產生、垃圾分類模型
├─ config/                   所有設定
│  ├─ rag.json               問答檢索參數
│  ├─ handeye.json           相機、手臂、撿取區、各類放置點、圖片積木門檻
│  ├─ calibration/           手眼標定 hand_eye_calib.npz
│  ├─ block_refs/            圖片積木的參考圖（<類別>/<物品名>_*.png）
│  └─ arm.json、bins.json、markers_world.json、model_trust.json   舊 ArUco 路線與分類模型設定
├─ scripts/                  開發工具（不屬於執行時程式）
│  ├─ data/                  下載官方資料、建立 RAG 語料、產生資料清冊
│  ├─ train/                 準備資料集、訓練與比較分類模型
│  ├─ eval/                  問答與語音評測、出題、盲評
│  └─ calibration/           Hand-eye 手眼標定（handeye/）、舊 ArUco 標定
├─ tests/                    自動測試（不需相機、手臂、麥克風）
├─ docs/                     文件
├─ assets/                   列印用積木照片 block_pictures/、示範照片 demo_photos/
├─ data/                     RAG 語料與向量索引（原始資料不入庫）
├─ eval/                     評測題目、凍結紀錄、測試錄音與結果
├─ datasets/、weights/        分類模型訓練資料與權重（不入庫）
├─ third_party/llama.cpp/    作答模型執行檔（不入庫）
├─ out/                      執行輸出：指令紀錄、相機截圖、llama-server 紀錄（不入庫）
├─ pyproject.toml            套件、相依套件、pytest、ruff 設定
├─ requirements.lock.txt     實際安裝的版本（重現環境用）
└─ start.bat                 雙擊啟動語音助理
```

## 安裝

需要 Windows 10/11、Python 3.13、NVIDIA 顯示卡（在 RTX 3050 Ti 4 GB 上開發）、16 GB 記憶體。整個系統只用一個環境 `.venv`。
在 PowerShell、專案根目錄執行：

```powershell
# 1. 建立環境，先裝 CUDA 版 PyTorch，再裝本專案與其他套件
E:\Python313\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -e ".[dev,data]" --extra-index-url https://download.pytorch.org/whl/cu126
#    要完全重現目前的版本：pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu126 ，再 pip install -e . --no-deps

# 2. llama.cpp：從 https://github.com/ggml-org/llama.cpp/releases 下載 Windows CUDA 12 版，
#    解壓到 third_party\llama.cpp\，確認有 third_party\llama.cpp\llama-server.exe

# 3. 第一次執行先連網下載模型（作答約 5 GB、語音辨識約 3 GB、向量與重排序約 1.6 GB），之後可離線
$env:HF_HUB_OFFLINE="0"; .venv\Scripts\python.exe -m eco_robot.rag.ask 寶特瓶要去瓶蓋嗎
$env:HF_HUB_OFFLINE="0"; .venv\Scripts\python.exe -c "from eco_robot.voice import asr; asr.load()"
Remove-Item Env:HF_HUB_OFFLINE
```

- 語料、分類模型權重和訓練資料不入庫，要從頭重建見下面「資料與模型」。
- 文字一律以 UTF-8 讀寫；自己在終端機執行時先 `$env:PYTHONUTF8="1"`。
- 顯示記憶體只有 4 GB：語音模式把語音辨識、向量、重排序放顯示卡，作答模型放 CPU；分類模型預設用 CPU。

## 使用

**語音助理**：雙擊 `start.bat`，聽到「我準備好了，請說」後直接說話。或在終端機：

```powershell
.venv\Scripts\python.exe -m eco_robot.voice.chat                  # 只問答，不接手臂
.venv\Scripts\python.exe -m eco_robot.voice.chat --text --arm sim # 打字＋模擬手臂（不需任何硬體）
.venv\Scripts\python.exe -m eco_robot.voice.chat --arm dry        # D405 相機認積木，手臂只印指令
.venv\Scripts\python.exe -m eco_robot.voice.chat --arm real       # 實機：D405＋WLKATA Mirobot 吸盤取放
```

其他選項：`--ptt`（按 Enter 說話，吵雜環境用）、`--level 國小|國高中|大專`、`--county 新竹市`、
`--arm-detector block|color|yolo`（圖片積木〔預設〕／Hand-eye 紅綠藍積木／垃圾分類模型）、`--arm-source 資料夾`（離線影像）。
安裝後也可以直接打 `eco-robot`（同 `python -m eco_robot.voice.chat`）。

**手臂指令**（說完會先確認，回答「對」才動作）：

| 說法 | 動作 |
|---|---|
| 去撿寶特瓶、撿兩個鋁罐、把紙杯都撿起來 | 撿該類（塑膠、金屬、紙容器、紙類、玻璃），數量 1–5 或全部 |
| 把桌上的東西分類、開始做垃圾分類 | 5 類可回收物全部撿起，各放到自己的回收區 |
| 看看桌上有什麼 | 只掃描，唸出看到的東西 |
| 停止／暫停／繼續／歸位 | 停止不必確認，動作中隨時有效 |

**上機前準備**：

1. **印積木照片**：`assets/block_pictures/print_25mm.pdf`（另有 20、30 mm），以實際大小 100% 列印、剪下貼在積木頂面。
   別的邊長：`python -m eco_robot.vision.pictures --size 22`。
2. **標定相機與手臂**（換了相機或手臂位置才需要）：`scripts/calibration/handeye/` 的 `Cal.py` → `solve_calib.py`，結果寫到 `config/calibration/hand_eye_calib.npz`。
3. **設定放置點**：`config/handeye.json` 的 `drop_zones`（紙容器、玻璃兩格是預設值，要改成實際位置，並放在撿取區 `pick_area` 外）；序列埠 `port`。
4. **存參考圖**（建議，比用原圖準）：桌上只放一塊積木，按空白鍵存，轉幾個角度多存幾張：
   ```powershell
   .venv\Scripts\python.exe -m eco_robot.vision.blocks --enroll plastic --name 寶特瓶
   .venv\Scripts\python.exe -m eco_robot.vision.blocks             # 即時檢查：類別、分數、手臂座標
   ```
5. 先 `--arm dry` 確認，再 `--arm real`。**手臂旁要有實體急停開關。**

## 設定

所有設定都在 `config/`，程式裡的路徑都以專案根目錄為準（`eco_robot/paths.py`），不需要設環境變數。

| 檔案 | 內容 |
|---|---|
| `config/rag.json` | 檢索筆數、分數門檻、作答長度 |
| `config/handeye.json` | 相機解析度、標定檔、序列埠、速度、桌面高度、撿取區、搬運高度、停放位置、各類放置點、顏色積木 HSV、圖片積木門檻 |
| `config/calibration/hand_eye_calib.npz` | 手眼標定：手臂(mm) = R · 相機(mm) + t |
| `config/block_refs/` | 圖片積木參考圖；目前是 `assets/block_pictures` 13 張照片的原圖 |
| `config/model_trust.json` | 分類模型集成時各類的權重 |
| `config/arm.json`、`bins.json`、`markers_world.json` | 舊 ArUco＋角度模式手臂（`--arm aruco`）用 |

可選的環境變數（預設都會自動判斷）：`ECO_DEVICE`（向量與重排序用 cuda／cpu）、`ECO_ASR_DEVICE`（語音辨識）、`ECO_LLM_PORT`（llama-server 連接埠，預設 8089）、`ECO_LLAMA_SERVER`（llama-server.exe 位置）。

## 測試

```powershell
.venv\Scripts\python.exe -m pytest               # 全部測試，不需相機、手臂、麥克風、語言模型
.venv\Scripts\python.exe -m pytest -m "not arm"  # 跳過會啟動手臂子程序的測試
.venv\Scripts\python.exe -m ruff check src scripts tests
```

需要模型或錄音的評測在 `scripts/eval/`（在專案根目錄執行），例如 `python scripts/eval/e2e.py`（語音端到端）、
`python scripts/eval/rag_evaluate.py test6 --llm`（問答驗證題）。結果與限制見 `docs/RAG評測結果.md`、`docs/語音評測結果.md`。

## 資料與模型

| 項目 | 重建方式 | 授權與限制 |
|---|---|---|
| RAG 語料 `data/` | `scripts/data/collect.py` → `collect_counties.py` → `build_corpus.py` → `report.py` | 環境部網站宣告須註明出處、**不得再授權**，所以只公開程式與網址；來源見 `docs/資料清冊.md` |
| 分類模型訓練資料 `datasets/` | `scripts/train/prepare_data.py`（需 `pip install -e ".[train]"`） | TACO（CC BY 4.0）、Open Images V7、ZeroWaste-f（CC BY-NC 4.0） |
| 分類模型權重 `weights/` | `scripts/train/train_yolo.py`；edwin 權重由 `model_zoo` 自動下載 | edwin 權重授權未註明，僅供學習研究 |
| 積木照片 `assets/block_pictures/` | `python -m eco_robot.vision.pictures` | TACO 實拍照片（CC BY 4.0），列印頁已附出處 |
| 語言、語音模型 | 第一次執行時從 Hugging Face 下載 | 不使用中國背景的模型，清單與查證見 `docs/模型來源.md` |

真人錄音 `eval/audio_human/` 屬個人資料，不可外流。

## 文件

| 文件 | 內容 |
|---|---|
| [docs/系統架構.md](docs/系統架構.md) | 架構、流程、每個模組、指令協定、圖片積木辨識、限制 |
| [docs/模型來源.md](docs/模型來源.md) | 使用的模型、開發者與查證紀錄 |
| [docs/資料清冊.md](docs/資料清冊.md) | RAG 資料來源、授權、縣市涵蓋（由 `scripts/data/report.py` 產生） |
| [docs/縣市續做清單.md](docs/縣市續做清單.md) | 縣市資料缺口 |
| [docs/RAG評測結果.md](docs/RAG評測結果.md)、[docs/語音評測結果.md](docs/語音評測結果.md) | 評測紀錄 |
| `docs/環保教育語音機器人計劃書.docx` | 計劃書 |
| [CLAUDE.md](CLAUDE.md) | 專案規定 |
