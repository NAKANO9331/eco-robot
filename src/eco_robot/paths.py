"""專案路徑：所有程式都從這裡取，不寫死絕對路徑。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # src/eco_robot/paths.py → 專案根目錄
CONFIG = ROOT / "config"                        # 設定（JSON、標定檔、參考圖）
LOCAL = ROOT / "local"                          # 只在本機、不入庫的大檔（下面四個）
DATA = LOCAL / "data"                           # RAG 語料與索引
DATASETS = LOCAL / "datasets"                   # 分類模型訓練資料
WEIGHTS = LOCAL / "weights"                     # 分類模型權重
ASSETS = ROOT / "assets"                        # 列印用照片、示範照片
# 執行輸出（紀錄、截圖），不入庫。ECO_OUT：測試時改到暫存資料夾，不蓋掉實機留下的照片（2026-12-19 測試曾蓋掉實拍）
OUT = Path(os.environ["ECO_OUT"]) if os.environ.get("ECO_OUT") else ROOT / "out"
THIRD_PARTY = LOCAL / "third_party"             # llama.cpp 等外部執行檔

OUT.mkdir(exist_ok=True)
