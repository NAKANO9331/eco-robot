# eco-robot：環保教育語音機器人＋可回收物分類手臂

用中文語音和機器人對話：

- **問答**：回答臺灣 22 縣市的垃圾分類與資源回收問題（檢索官方資料＋Gemma 作答，附來源檢查）。
- **指令**：說「幫我回收桌上所有可回收物」「幫我回收塑膠」，口頭確認後，D405 相機從上方看一次桌面，認出五色積木
  （紅＝塑膠、綠＝紙類、藍＝金屬、黑＝紙容器、黃＝玻璃）和位置，WLKATA Mirobot 用夾爪一塊一塊夾進該類的格子，
  每放一塊拍照確認。「停止」隨時有效。相機和手臂的對應由手臂自己標定（不用座標紙、標記或治具）。

- 操作方式、標定、常見狀況：[docs/使用說明.md](docs/使用說明.md)
- 系統架構、每個功能的細節和目前限制：[docs/系統架構.md](docs/系統架構.md)

## 專案結構

```
eco-robot/
├─ src/eco_robot/            程式（Python 套件）
│  ├─ paths.py               專案路徑（全部程式從這裡取路徑）
│  ├─ voice/                 語音：收音、語音辨識、對話主程式 chat.py、指令解析、語音合成、連接手臂
│  ├─ rag/                   問答：檢索、重排序、Gemma 作答（llama.cpp）、地名容錯、安全檢查
│  ├─ arm/                   手臂：指令伺服程式 server.py、WLKATA＋夾爪驅動 wlkata.py、
│  │                         拍照時手臂會不會擋住積木 occlusion.py
│  └─ vision/                視覺：相機定位 handeye.py、自我標定 selfcal.py、桌面幾何 table.py、
│                            相機碰動檢查 camera_check.py、動態校準 dynamic_calib.py；
│                            圖片積木 blocks.py、垃圾分類模型 model_zoo.py
├─ config/                   所有設定
│  ├─ handeye.json           相機、手臂、夾爪、五色積木、撿取範圍、放置格、標定點
│  ├─ rag.json               問答檢索參數
│  ├─ calibration/           標定 hand_eye_calib.npz、標定時的參考照片（相機碰動檢查、範圍來源）、
│  │                         動態校準參考 dynamic_ref.npz
│  ├─ block_refs/            圖片積木的參考圖（<類別>/<物品名>_*.png）
│  └─ model_trust.json       垃圾分類模型集成的各類權重
├─ scripts/                  開發工具（不屬於執行時程式）
│  ├─ calibration/handeye/   self_calib.py 自我標定、arm_check.py 實機檢查、camera_align.py 相機即時對位、
│  │                         dynamic_ref.py 動態校準參考、enroll_cells.py 存積木參考圖、drop_correction.py 放置補償
│  ├─ data/                  下載官方資料、建立 RAG 語料、產生資料清冊
│  ├─ eval/                  問答（rag_evaluate）與語音（e2e、voice_evaluate、錄音）評測
│  ├─ train/                 準備資料集、訓練與比較垃圾分類模型
│  └─ demo_photos.py         離線演示（不需相機和手臂）
├─ tests/                    自動測試（不需相機、手臂、麥克風）
├─ eval/                     評測題目、凍結紀錄、測試錄音
├─ assets/                   列印用積木照片 block_pictures/、示範照片 demo_photos/
├─ docs/                     文件（不入庫）
├─ local/                    只在本機的大檔（不入庫）：
│                            data/ RAG 語料與向量索引、datasets/ weights/ 分類模型、third_party/llama.cpp/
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
#    解壓到 local\third_party\llama.cpp\，確認有 local\third_party\llama.cpp\llama-server.exe

# 3. 第一次執行先連網下載模型（作答約 5 GB、語音辨識約 3 GB、向量與重排序約 1.6 GB），之後可離線
$env:HF_HUB_OFFLINE="0"; .venv\Scripts\python.exe -m eco_robot.rag.ask 寶特瓶要去瓶蓋嗎
$env:HF_HUB_OFFLINE="0"; .venv\Scripts\python.exe -c "from eco_robot.voice import asr; asr.load()"
Remove-Item Env:HF_HUB_OFFLINE
```

- 語料、分類模型權重和訓練資料都在 `local/`，不入庫，要從頭重建見下面「資料與模型」。
- 文字一律以 UTF-8 讀寫；自己在終端機執行時先 `$env:PYTHONUTF8="1"`。
- 顯示記憶體只有 4 GB：語音模式把語音辨識、向量、重排序放顯示卡，作答模型放 CPU；分類模型預設用 CPU。

## 使用

詳細步驟見 [docs/使用說明.md](docs/使用說明.md)。

```powershell
.venv\Scripts\python.exe -m eco_robot.voice.chat --arm real     # 實機：D405＋WLKATA Mirobot 夾爪，五色積木
.venv\Scripts\python.exe -m eco_robot.voice.chat --arm real --text   # 打字代替說話
.venv\Scripts\python.exe -m eco_robot.voice.chat --arm dry      # 相機認積木，手臂只印指令
.venv\Scripts\python.exe -m eco_robot.voice.chat --text --arm sim    # 不需任何硬體
.venv\Scripts\python.exe -m eco_robot.voice.chat                # 只問答，不接手臂
```

也可以 `start.bat --arm real`。其他選項：`--ptt`（按 Enter 說話）、`--level 國小|國高中|大專`、`--county 新竹市`、
`--arm-detector color|block|yolo`（五色積木〔預設〕／圖片積木／垃圾分類模型）。

**手臂指令**（說完會先確認，回答「對」才動作）：

| 說法 | 動作 |
|---|---|
| 幫我回收桌上所有可回收物、把桌上的東西分類 | 五類全部撿起，各放進自己的格子 |
| 幫我回收塑膠、幫我回收兩個寶特瓶 | 撿該類全部／幾個 |
| 看看桌上有什麼 | 只看，唸出看到的東西 |
| 停止／暫停／繼續／歸位 | 停止不必確認，動作中隨時有效 |

**動態校準**：每次撿之前拍的照片都和參考照片比，相機、墊子、手臂被碰動幾 mm 會自動修正標定、撿取範圍和放置格；
動超過 30 mm／5° 才停下來要求重新標定。相機被碰歪時，先用即時畫面把相機對回原位：

```powershell
.venv\Scripts\python.exe scripts\calibration\handeye\camera_align.py      # 即時畫面疊參考邊線，顯示要往哪裡移
.venv\Scripts\python.exe scripts\calibration\handeye\dynamic_ref.py --check  # 看現在相機、墊子、手臂各偏多少
```

**標定**（相機、手臂底座或墊子動太多才需要；寫入後會自動重存動態校準參考）：

```powershell
.venv\Scripts\python.exe scripts\calibration\handeye\arm_check.py visit            # 空手走一遍標定點，確認都看得到
.venv\Scripts\python.exe scripts\calibration\handeye\self_calib.py --no-guess      # 自我標定（約 20 分鐘）
.venv\Scripts\python.exe scripts\calibration\handeye\arm_check.py regions --write  # 重算撿取範圍與放置格
.venv\Scripts\python.exe scripts\calibration\handeye\arm_check.py pick             # 撿一塊驗證落點
```

**手臂旁要有實體急停開關。**

## 設定

所有設定都在 `config/`，程式裡的路徑都以專案根目錄為準（`eco_robot/paths.py`），不需要設環境變數。

| 檔案 | 內容 |
|---|---|
| `config/rag.json` | 檢索筆數、分數門檻、作答長度 |
| `config/handeye.json` | 序列埠、相機、桌面高度、搬運高度、縮回點、停靠點、夾爪（指尖偏移、轉角）、五色 HSV、撿取範圍、放置格、標定點、相機碰動檢查、動態校準門檻、放置補償、拍照姿勢 |
| `config/calibration/hand_eye_calib.npz` | 標定：手臂(mm) = R · 相機(mm) + t（`self_calib.py` 寫入） |
| `config/calibration/hand_eye_ref.png`、`regions_ref.png` | 標定時的空桌照片：相機碰動檢查、撿取範圍與放置格的來源 |
| `config/calibration/dynamic_ref.npz` | 動態校準參考（手臂在停靠點的彩色＋深度照片、當時的標定） |
| `config/block_refs/` | 圖片積木參考圖：印出來的 5 張原圖，加上相機實拍、放在格子裡拍的照片（`enroll_cells.py`） |
| `config/model_trust.json` | 分類模型集成時各類的權重 |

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
| RAG 語料 `local/data/` | `scripts/data/collect.py` → `collect_counties.py` → `build_corpus.py` → `report.py` | 環境部網站宣告須註明出處、**不得再授權**，所以只公開程式與網址；來源見 `docs/資料清冊.md` |
| 分類模型訓練資料 `local/datasets/` | `scripts/train/prepare_data.py`（需 `pip install -e ".[train]"`） | TACO（CC BY 4.0）、Open Images V7、ZeroWaste-f（CC BY-NC 4.0） |
| 分類模型權重 `local/weights/` | `scripts/train/train_yolo.py`；edwin 權重由 `model_zoo` 自動下載 | edwin 權重授權未註明，僅供學習研究 |
| 積木照片 `assets/block_pictures/` | `python -m eco_robot.vision.pictures` | TACO 實拍照片（CC BY 4.0），列印頁已附出處 |
| 語言、語音模型 | 第一次執行時從 Hugging Face 下載 | 不使用中國背景的模型，清單與查證見 `docs/模型來源.md` |

真人錄音 `eval/audio_human/` 屬個人資料，不可外流。

## 文件

| 文件 | 內容 |
|---|---|
| [docs/使用說明.md](docs/使用說明.md) | 擺放、開機、語音指令、重新標定、常見狀況、安全 |
| [docs/系統架構.md](docs/系統架構.md) | 架構、流程、每個模組、指令協定、自我標定、定位、夾取、限制、實機結果 |
| [docs/模型來源.md](docs/模型來源.md) | 使用的模型、開發者與查證紀錄 |
| [docs/資料清冊.md](docs/資料清冊.md) | RAG 資料來源、授權、縣市涵蓋（由 `scripts/data/report.py` 產生） |
| [docs/縣市續做清單.md](docs/縣市續做清單.md) | 縣市資料缺口 |
| [docs/RAG評測結果.md](docs/RAG評測結果.md)、[docs/語音評測結果.md](docs/語音評測結果.md) | 評測紀錄 |
| `docs/環保教育語音機器人計劃書.docx` | 計劃書 |
| [CLAUDE.md](CLAUDE.md) | 專案規定 |
