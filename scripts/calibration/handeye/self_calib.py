"""
手臂自己標定相機（不需要座標紙）：夾爪夾著一塊積木放到 config/handeye.json 的 selfcal_points（目前 15 點），
每點依序轉 selfcal_angles（90、0、-90、0°）放下，相機逐一找出來，算出相機 → 手臂的轉換和夾爪指尖偏移。
做法見 eco_robot.vision.selfcal（solve_turned）。相機、手臂或墊子移動過、或撿取位置不準時重跑。

    .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\self_calib.py --no-guess   # 實機（手臂會動）
    .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\self_calib.py --no-save    # 只量，不改標定檔

準備：桌面清空（只留手臂），一塊紅色積木拿在手上，燈要開；手臂旁要有急停開關。
手臂停在第 1 點上方時，把積木放在夾爪正下方的桌上按 Enter；手臂退開拍照、再回來停在積木上方 10 mm，
把積木推到兩指正中間、邊和指尖平行，人離開畫面後按 Enter。之後全自動：夾起 → 下一點放下 → 退開拍照 → 夾回。
結果（殘差中位數 ≤ 2.5 mm 才寫入）：config/calibration/hand_eye_calib.npz（舊檔備份成 hand_eye_calib.before_selfcal_<時間>.npz）、
     相機參考照片 config/calibration/hand_eye_ref.png（相機碰動檢查用，舊的也備份），z_table。
寫入後印出的「偏離轉軸 (x, y)」是夾爪指尖偏移：和 gripper.tcp_offset 差超過 2 mm 就改設定；
再跑 scripts/calibration/handeye/arm_check.py regions --write 重算撿取範圍和放置格。
"""
import argparse
import json
import re
import shutil
import time

import cv2
import numpy as np

from eco_robot.arm.wlkata import WlkataArm
from eco_robot.paths import CONFIG, OUT
from eco_robot.vision import handeye, selfcal

CFG_JSON = CONFIG / "handeye.json"


def save(res, cfg):
    calib = CONFIG / "calibration" / "hand_eye_calib.npz"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if calib.exists():
        shutil.copy(calib, calib.with_name(f"hand_eye_calib.before_selfcal_{stamp}.npz"))
    np.savez(calib, R=res["R"], t=res["t"])
    text = CFG_JSON.read_text(encoding="utf-8")
    text = re.sub(r'"z_table":\s*[-0-9.]+', f'"z_table": {res["z_table"]:.1f}', text, count=1)
    CFG_JSON.write_text(text, encoding="utf-8")
    json.loads(text)                                        # 確認還是合法的 JSON
    print("已寫入", calib, "；z_table =", round(res["z_table"], 1), "；舊標定已備份")


def main(a):
    cfg = handeye.load_config()
    points = [tuple(map(float, p.split(","))) for p in a.points.split(";")] if a.points else None
    cam = handeye.open_source(None, cfg)
    arm = WlkataArm(cfg, a.port)
    try:
        frames = OUT / f"selfcal_{time.strftime('%Y%m%d_%H%M%S')}"
        print("每一步拍到的畫面存在", frames)
        cal = selfcal.SelfCal(arm, cam, cfg, color=a.color, points=points, guess=None if a.no_guess else handeye.load_calib(cfg["calib"]),
                              save_dir=frames)
        res = cal.run()
    finally:
        arm.ee_off()                                        # 氣泵關／夾爪張開
        arm.close()
        cam.stop()
    np.savez(OUT / f"selfcal_{time.strftime('%Y%m%d_%H%M%S')}.npz", **{k: v for k, v in res.items() if k != "plane"},
             plane_n=res["plane"][0], plane_d=res["plane"][1])
    for (x, y), r, u in zip(res["arm_xy"], res["resid"], res["used"]):
        print(f"  ({x:5.0f}, {y:5.0f})  殘差 {r:4.1f} mm{'' if u else '  （剔除）'}")
    problem = quality_problem(res)
    if a.no_save:
        return
    if problem and not a.force:
        print("不寫入標定檔：", problem, "（確定要用就加 --force）")
        return
    save(res, cfg)
    ref = frames / "table.png"                              # 標定開始時的空桌照片：之後用來檢查相機有沒有被碰動
    if ref.exists():
        from eco_robot.vision import camera_check
        old = camera_check.ref_path(cfg)
        if old.exists():
            shutil.copy(old, old.with_name(f"{old.stem}.before_{time.strftime('%Y%m%d_%H%M%S')}{old.suffix}"))
        p = camera_check.save_reference(cfg, cv2.imdecode(np.fromfile(str(ref), np.uint8), cv2.IMREAD_COLOR))
        print("相機參考照片：", p)


def quality_problem(res, min_used=6, max_median=2.5):
    """標定結果夠不夠好；不好就回傳原因。2026-12-14 實機只用到 4 點、全在 y ≤ 0 一側，卻被自動寫入。"""
    used = res["used"]
    xy = res["arm_xy"][used]
    if used.sum() < min_used:
        return f"只有 {used.sum()} 點可用（至少 {min_used}）"
    if np.median(res["resid"][used]) > max_median:
        return f"殘差中位數 {np.median(res['resid'][used]):.1f} mm 超過 {max_median} mm"
    if np.ptp(xy[:, 0]) < 60 or np.ptp(xy[:, 1]) < 120:
        return "可用的點沒有涵蓋整個工作範圍"
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", choices=["Red", "Green", "Blue"], help="只認這個顏色的積木（預設紅綠藍都可，吸起來後自動認顏色）")
    ap.add_argument("--points", help='放置點，例如 "160,-110;200,0;240,110"（預設 config/handeye.json 的 selfcal_points）')
    ap.add_argument("--port", help="序列埠（預設 config/handeye.json 的 port）")
    ap.add_argument("--no-save", action="store_true", help="只量測、印出結果，不改標定檔和設定")
    ap.add_argument("--force", action="store_true", help="結果品質不夠（點太少、殘差太大）也照樣寫入")
    ap.add_argument("--no-guess", action="store_true",
                    help="相機移過位置時加：舊標定的旋轉不能用，跳過自動置中（夾爪夾緊時本來就會把積木推正）")
    main(ap.parse_args())
