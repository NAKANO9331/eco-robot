"""
相機被碰到後，照即時畫面把相機調回標定時的位置（只開相機，手臂不動）
=====================================================================
和標定時存的參考照片（config/calibration/hand_eye_ref.png）比對，即時顯示：
  - 洋紅色線：參考照片的邊緣（墊子格線等）；調到和畫面上的格線重疊就對了
  - 黃色箭頭：畫面中間 9 個點現在在哪 → 應該在哪（放大 5 倍畫，看得出方向）
  - 上方文字：偏移多少像素、往哪個方向動相機、還差多少；綠色＝對準、黃色＝在上限內、紅色＝偏太多

  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\camera_align.py           # 即時視窗：q 離開、s 存圖、e 格線開關
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\camera_align.py --once    # 不開視窗：量一次、印建議、存圖

相機畫面和洋紅格線每一張都即時更新；偏移數字和箭頭在背景比對，大約每 0.3 秒更新一次。
圖存在 out/camera_align_<時間>.jpg。目標：最大偏移在上限的 1/3 以內（預設 2 px）；上限內（6 px）分揀可以跑。
"""
import argparse
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eco_robot.paths import OUT
from eco_robot.vision import camera_check, handeye
from eco_robot.vision.pictures import font

ARROW_GAIN = 5.0
PENDING = "pending"                                          # 背景還沒算出第一次比對
COLORS = {"對準了": (60, 200, 60), "可以用（在上限內）": (0, 200, 255), "偏太多，要調": (40, 40, 230)}


def ref_edges(ref):
    g = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.dilate(cv2.Canny(g, 40, 120), np.ones((2, 2), np.uint8)) > 0


def render(cur, edges, o, lim):
    vis = cur.copy()
    vis[edges] = (0.4 * vis[edges] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    if o is PENDING:
        state, lines = "可以用（在上限內）", ["比對中…"]
    elif o is None:
        state, lines = "偏太多，要調", ["畫面和參考照片對不起來：相機可能被擋住、偏太多或燈沒開"]
    else:
        state, tips = camera_check.advice(o, lim)
        for a, b in zip(o["ref_pts"], o["cur_pts"]):            # 現在 b → 應該 a
            tip = b + (a - b) * ARROW_GAIN
            cv2.arrowedLine(vis, tuple(int(v) for v in b), tuple(int(v) for v in tip), (0, 230, 255), 3, tipLength=0.25)
            cv2.circle(vis, tuple(int(v) for v in a), 6, (255, 0, 255), 2)
        lines = [f"最大偏移 {o['max']:.1f} px（上限 {lim:.0f}，目標 {lim / 3:.0f} 以內）  平移 ({o['dx']:+.1f}, {o['dy']:+.1f}) px"
                 f"  轉 {o['rot']:+.2f}°  縮放 {(o['scale'] - 1) * 100:+.2f}%"]
        lines += tips or ["不用再動了"]
    h = 46 + 34 * len(lines)
    bar = np.zeros((h, vis.shape[1], 3), np.uint8)
    bar[:] = COLORS[state]                                        # BGR
    img = Image.fromarray(cv2.cvtColor(np.vstack([bar, vis]), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((12, 6), state, font=font(32), fill=(255, 255, 255))
    for i, s in enumerate(lines):
        d.text((12, 46 + 34 * i), s, font=font(26), fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def report(o, lim):
    if o is PENDING:
        return "比對中…"
    if o is None:
        return "對不起來：相機可能被擋住、偏太多或燈沒開"
    state, tips = camera_check.advice(o, lim)
    return (f"{state}：最大偏移 {o['max']:.1f} px，平移 ({o['dx']:+.1f}, {o['dy']:+.1f}) px，"
            f"轉 {o['rot']:+.2f}°，縮放 {(o['scale'] - 1) * 100:+.2f}%" + "".join("\n  → " + t for t in tips))


def save(img):
    p = OUT / f"camera_align_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img)[1].tofile(str(p))
    return p


def main(a):
    cfg = handeye.load_config()
    ref = camera_check.load_reference(cfg)
    if ref is None:
        raise SystemExit("沒有參考照片：先做一次標定")
    lim = cfg.get("camera_check", {}).get("max_shift_px", 6.0)
    edges = ref_edges(ref)
    cam = handeye.open_source(None, cfg)
    try:
        if a.once:
            cur, _ = cam.read_avg(3)
            o = camera_check.offset(ref, cur)
            print(report(o, lim))
            print("存圖", save(render(cur, edges, o, lim)))
            return
        # 畫面和格線每張都即時畫；SIFT 比對比較慢（約 0.3 秒），放到背景執行緒算最新一張，結果一好就換上
        latest = {"frame": None, "o": PENDING, "n": 0}
        lock, stop = threading.Lock(), threading.Event()

        def worker():
            done = -1
            while not stop.is_set():
                with lock:
                    f, n = latest["frame"], latest["n"]
                if f is None or n == done:
                    time.sleep(0.02)
                    continue
                o = camera_check.offset(ref, f)
                with lock:
                    latest["o"] = o
                done = n

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        last, show_edges = 0.0, True
        try:
            while True:
                cur, _ = cam.read()
                with lock:
                    latest["frame"], latest["n"] = cur, latest["n"] + 1
                    o = latest["o"]
                vis = render(cur, edges if show_edges else np.zeros_like(edges), o, lim)
                cv2.imshow("camera align  [q]=quit  [s]=save  [e]=grid on/off", cv2.resize(vis, None, fx=a.view, fy=a.view))
                if time.time() - last > 2.0:
                    print(report(o, lim), flush=True)
                    last = time.time()
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    print("存圖", save(vis))
                if k == ord("e"):
                    show_edges = not show_edges
        finally:
            stop.set()
            th.join(timeout=2)
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="不開視窗：量一次、印建議、存圖")
    ap.add_argument("--view", type=float, default=0.75, help="視窗縮放")
    main(ap.parse_args())
