"""測試時，所有執行輸出（截圖、紀錄）寫到暫存資料夾，不碰專案的 out/（實機留下的照片）。
要在任何 eco_robot 模組載入前設好；手臂子程序（arm_link）會繼承這個環境變數。"""
import os
import tempfile

os.environ["ECO_OUT"] = tempfile.mkdtemp(prefix="eco_test_out_")
