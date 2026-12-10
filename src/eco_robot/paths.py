"""專案路徑：所有程式都從這裡取，不寫死絕對路徑。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # src/eco_robot/paths.py → 專案根目錄
CONFIG = ROOT / "config"                        # 設定（JSON、標定檔、參考圖）
DATA = ROOT / "data"                            # RAG 語料與索引
DATASETS = ROOT / "datasets"                    # 分類模型訓練資料
WEIGHTS = ROOT / "weights"                      # 分類模型權重
ASSETS = ROOT / "assets"                        # 列印用照片、示範照片
OUT = ROOT / "out"                              # 執行輸出（紀錄、截圖），不入庫
THIRD_PARTY = ROOT / "third_party"              # llama.cpp 等外部執行檔

OUT.mkdir(exist_ok=True)
