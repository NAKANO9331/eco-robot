# 環保教育語音機器人

學生用語音詢問環保與資源回收問題，系統依據臺灣官方資料以語音回答；也能聽懂「去撿寶特瓶」這類指令，讓之後接上的機械手臂執行。全部在本機（Apple Silicon Mac）執行。

## 檔案結構

```
scripts/            下載官方資料並整理成語料
  collect.py          全國資料（環境部、法規、開放資料）
  collect_counties.py 各縣市垃圾分類頁面
  build_corpus.py     解析成 data/processed/corpus.jsonl
rag/                問答
  engine.py           檢索與作答
  config.json         檢索參數
  geo.py              語音聽錯縣市名時的猜測
  ask.py              文字問答
  evaluate.py         用題庫評測
voice/              語音
  asr.py              語音辨識
  listen.py           免按鍵收音（自動判斷開始與說完）
  commands.py         指令判斷（撿寶特瓶、歸位、停止…）
  chat.py             語音對話主程式
  e2e.py / replay_human.py / test_listen.py   語音測試
eval/
  questions/          測試題目與語音句
  tools/              出題、盲評工具
tests/              不載模型的快速測試
啟動語音助理.command  雙擊啟動語音對話
```

資料（`data/`）、錄音與測試輸出不在倉庫內，需自行下載或重建。

## 設計思路

**問答（RAG）**
1. 先從問題找出縣市；「新竹」「嘉義」這類分不清市或縣的，先反問。
2. 只在全國資料與該縣市資料中檢索：BM25 關鍵字＋Granite 向量，再用重排序模型排出前 4 筆。
3. 把這 4 筆原文交給 Gemma 4 E4B，要求只根據資料、先講結論，並寫出用到的來源編號。
4. 程式只做確定性的檢查：必須是繁體中文、數字要出現在資料裡、要有來源編號；沒有就拒答，不讓模型自由發揮。
5. 逐句輸出，第一句一好就開始朗讀，並唸出資料來源機關。

**語音與指令**
1. 用音量自動判斷說話開始與結束，再交給 Whisper 辨識。
2. 分流順序：「停止」最優先，而且不經過 LLM → 手臂指令 → 環保問答。
3. 手臂指令一律要先口頭確認，回答「對」才會送出；否定、猶豫或改問別的都會取消。
4. 手臂尚未連接，指令先寫進 `voice/commands.log`，日後在 `chat.py` 的 `send()` 接上轉接層。

**模型**（不使用中國背景的模型）

| 用途 | 模型 | 開發者 |
|---|---|---|
| 作答 | Gemma 4 E4B（MLX 4-bit） | Google DeepMind |
| 向量 | granite-embedding-278m-multilingual | IBM |
| 重排序 | mmarco-mMiniLMv2-L12-H384-v1 | SBERT |
| 語音辨識 | Whisper large-v3（MLX） | OpenAI |
| 語音合成 | macOS 內建「美佳」 | Apple |

## 安裝

需要 Apple Silicon Mac（建議 16 GB 以上記憶體）、Python 3.11。

```bash
# 1. 資料整理用環境
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt uv

# 2. 問答與語音用環境
.venv/bin/uv venv --python 3.11 .venv-rag
.venv/bin/uv pip install --python .venv-rag/bin/python -r requirements-rag.txt

# 3. 下載官方資料並建立語料（約數分鐘）
.venv/bin/python scripts/collect.py
.venv/bin/python scripts/collect_counties.py
.venv/bin/python scripts/build_corpus.py

# 4. 第一次執行時先連網下載模型（問答約 6 GB、語音辨識約 3 GB），之後可離線
HF_HUB_OFFLINE=0 .venv-rag/bin/python rag/ask.py 寶特瓶要去瓶蓋嗎
HF_HUB_OFFLINE=0 .venv-rag/bin/python voice/chat.py
```

## 使用

```bash
.venv-rag/bin/python voice/chat.py            # 語音對話：直接說話，說完停一下就會回答
.venv-rag/bin/python voice/chat.py --ptt      # 吵雜環境：按 Enter 開始、再按 Enter 結束
.venv-rag/bin/python rag/ask.py --county 高雄市 寶特瓶要去瓶蓋嗎   # 文字問答
```

也可以在 Finder 雙擊 `啟動語音助理.command`。第一次使用要允許麥克風權限。

## 測試

用 VS Code 開啟專案時，會自動使用 `.venv-rag` 環境。可以從左側「測試」面板執行，或從「終端機 → 執行工作」選擇。

| 指令 | 內容 | 時間 |
|---|---|---|
| `.venv-rag/bin/python -m pytest tests -q` | 指令判斷、急停、地名、對話安全規則（不載模型） | 約 1 秒 |
| `.venv-rag/bin/python voice/e2e.py` | 語音端到端：辨識、分流、回答、指令確認 | 約 2 分鐘 |
| `.venv-rag/bin/python voice/test_listen.py A01` | 免按鍵收音切句（需真人錄音） | 約 2 分鐘 |
| `.venv-rag/bin/python voice/replay_human.py A01` | 真人錄音走完整流程（需真人錄音） | 約 1 分鐘 |
| `.venv-rag/bin/python rag/evaluate.py test4 --llm --tag=_check --quiet` | 問答題庫 v4 | 約 3 分鐘 |
| `.venv-rag/bin/python rag/evaluate.py test4 --ablation` | 比較不同檢索組合（不載 LLM） | 約 1 分鐘 |

`voice/e2e.py` 需要的合成語音可以用 `eval/tools/make_voice_set2.py` 產生。真人錄音可以用 `voice/record_test.py <代號>` 錄製。
