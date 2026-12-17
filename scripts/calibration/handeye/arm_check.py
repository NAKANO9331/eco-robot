"""
夾爪＋相機的實機檢查工具（開發用；正式使用走語音 eco_robot.voice.chat）
=====================================================================
  look     只開相機：認到哪些積木、在不在撿取區、相機有沒有被碰動，畫一張範圍圖（手臂不動）
  visit    空手依序到每個標定點（指尖離桌 30 mm）拍照，檢查每點相機都看得到（標定前用）
  hover    夾爪停在每塊積木正上方 10 mm（夾取角度），按 Enter 才離開：人從上面看有沒有對準（不夾）
  pick     撿起撿取區裡唯一的一塊積木，放進它那類的放置格，再拍照量落點和角度
  regions  從參考照片重算撿取範圍、放置格、格線角度（--write 寫回 config/handeye.json）

照片都存在 out/arm_check_<時間>/。手臂鎖住（Alarm）時加 --home 先歸位。
換點一律經過縮回點（WlkataArm.travel）：手臂伸長時直接轉會撞到相機（2026-12-16 實機）。

  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\arm_check.py look
  .venv\\Scripts\\python.exe scripts\\calibration\\handeye\\arm_check.py regions --write
"""
import argparse
import json
import math
import re
import time

import cv2
import numpy as np

from eco_robot.paths import CONFIG, OUT, ROOT
from eco_robot.vision import camera_check, handeye

CFG_JSON = CONFIG / "handeye.json"


def out_dir(tag):
    d = OUT / f"arm_check_{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


def arm_to_px(cfg, calib, intr, xy, z=None):
    R, t = calib
    xy = np.atleast_2d(np.asarray(xy, float))
    P = np.c_[xy, np.full(len(xy), cfg["z_table"] if z is None else z)]
    C = (P - t) @ R
    return np.c_[intr.fx * C[:, 0] / C[:, 2] + intr.ppx, intr.fy * C[:, 1] / C[:, 2] + intr.ppy]


def px_to_arm(cfg, calib, intr, uv):
    """像素 → 沿射線投到手臂座標的桌面（z = z_table）。"""
    R, t = calib
    uv = np.atleast_2d(np.asarray(uv, float))
    x, y = intr.normalize(uv[:, 0], uv[:, 1])
    ray = np.stack([x, y, np.ones(len(x))], 1) @ R.T
    s = (cfg["z_table"] - t[2]) / ray[:, 2]
    return t[:2] + ray[:, :2] * s[:, None]


def area_overlay(cfg, calib, intr, img, step=4):
    """綠＝撿取區，紫點＝放置格。"""
    h, w = img.shape[:2]
    u, v = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    P = px_to_arm(cfg, calib, intr, np.c_[u.ravel(), v.ravel()])
    m = np.array([handeye.in_area(cfg["pick_area"], x, y) for x, y in P], np.uint8).reshape(u.shape)
    m = cv2.resize(m * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    vis = img.copy()
    vis[m > 0] = (0.6 * vis[m > 0] + 0.4 * np.array([60, 200, 60])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (0, 160, 0), 3)
    for cells in cfg.get("drop_cells", {}).values():
        for c in cells:
            cv2.circle(vis, tuple(int(v) for v in arm_to_px(cfg, calib, intr, c)[0]), 7, (255, 0, 255), -1)
    return vis


def open_arm(cfg, a):
    from eco_robot.arm.wlkata import WlkataArm
    arm = WlkataArm(cfg, a.port)
    if a.home:
        arm.home()
    return arm


def park(arm):
    try:
        arm.park()
    except Exception as e:                                  # 鎖住（A106）：要先歸位
        if "A106" not in str(e):
            raise
        print("手臂鎖住，先歸位")
        arm.home()
        arm.park()


def locate_stable(loc, cam, tries=3):
    for _ in range(tries):
        c1, d1 = cam.read_avg(5)
        a = loc.locate(c1, d1, cam.intr)
        time.sleep(0.3)
        c2, d2 = cam.read_avg(5)
        objs, ok = handeye.stable_objects(a, loc.locate(c2, d2, cam.intr))
        if ok:
            return objs, c1
        print("  畫面在動（手或東西還在畫面裡？），再拍")
    return objs, c1


# ---------------------------------------------------------------- look
def look(cfg, a):
    calib = handeye.load_calib(cfg["calib"])
    cam = handeye.open_source(None, cfg)
    try:
        c, d = cam.read_avg(5)
        intr = cam.intr
    finally:
        cam.stop()
    ok, px, why = camera_check.check(cfg, c)
    print("相機：", "正常" if ok else "被碰動了", "" if px is None else f"（和標定時差 {px:.1f} 像素）", why)
    loc = handeye.HandEyeLocator(handeye.ColorDetector(cfg), calib, cfg)
    for o in loc.locate(c, d, intr):
        print(f"  撿得到 {o['raw']:6s} {o['zh']}  {o['robot_mm']}  角度 {o.get('yaw_deg', 0):.1f}°  {o['note']}")
    for o in loc.outside:
        print(f"  撿取區外 {o['raw']:6s} {o['zh']}  {o['robot_mm']}")
    for o in loc.rejected:
        if a.verbose:
            print(f"  （略過 {o['raw']}：{o['note']}）")
    d_ = out_dir("look")
    save(d_ / "photo.png", c)
    save(d_ / "area.jpg", area_overlay(cfg, calib, intr, c))
    print("照片與範圍圖：", d_)


# ---------------------------------------------------------------- visit
def visit(cfg, a):
    arm, cam = open_arm(cfg, a), handeye.open_source(None, cfg)
    d_ = out_dir("visit")
    z = cfg["gripper"].get("tip_table_z", cfg["z_table"]) + 30.0
    shots = []
    try:
        for i, (x, y) in enumerate(cfg["selfcal_points"], 1):
            arm.travel(x, y, c=90.0)
            arm.move_to(x, y, z, motion=1, c=90.0)
            time.sleep(0.8)
            img, _ = cam.read_avg(3)
            save(d_ / f"p{i}.png", img)
            shots.append((str(i), img))
            print(f"第 {i} 點 ({x}, {y})：到了")
        park(arm)
        time.sleep(0.8)
        img, _ = cam.read_avg(3)
        save(d_ / "park.png", img)
        shots.append(("park", img))
    finally:
        arm.close()
        cam.stop()
    tiles = []
    for name, img in shots:
        t = cv2.resize(img, (426, 240))
        cv2.putText(t, name, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    save(d_ / "all.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print("總圖：", d_ / "all.jpg")


# ---------------------------------------------------------------- hover / pick
def hover(cfg, a):
    calib = handeye.load_calib(cfg["calib"])
    loc = handeye.HandEyeLocator(handeye.ColorDetector(cfg), calib, cfg)
    arm, cam = open_arm(cfg, a), handeye.open_source(None, cfg)
    try:
        park(arm)
        objs, _ = locate_stable(loc, cam)
        zt = cfg["gripper"].get("tip_table_z", cfg["z_table"])
        for o in [o for o in objs if o.get("suction")]:
            x, y, ztop = o["robot_mm"]
            c = arm.grasp_c(o.get("yaw_deg"))
            cx, cy = arm.tool_xy(x, y, c)
            print(f"{o['raw']}：積木 ({x}, {y})，角度 {o['yaw_deg']:.1f}°，夾爪 c = {c:.1f}°")
            arm.travel(cx, cy, c)
            arm.move_to(cx, cy, zt + (ztop - cfg["z_table"]) + 10.0, motion=1, c=c)
            input("  指尖停在積木上方 10 mm：從正上方看有沒有在兩指中間、邊有沒有平行，看完按 Enter ")
            arm.move_to(cx, cy, cfg["transit_z"], motion=1, c=c)
        park(arm)
    finally:
        arm.close()
        cam.stop()


def pick(cfg, a):
    calib = handeye.load_calib(cfg["calib"])
    loc = handeye.HandEyeLocator(handeye.ColorDetector(cfg), calib, cfg)
    arm, cam = open_arm(cfg, a), handeye.open_source(None, cfg)
    d_ = out_dir("pick")
    try:
        park(arm)
        time.sleep(0.5)
        objs, before = locate_stable(loc, cam)
        save(d_ / "before.png", before)
        ok, px, why = camera_check.check(cfg, before)
        if not ok:
            raise SystemExit(why)
        good = [o for o in objs if o.get("suction")]
        if len(good) != 1:
            raise SystemExit(f"撿取區裡要剛好一塊積木（現在 {len(good)} 塊）")
        o = good[0]
        drop = cfg["drop_cells"][o["cls"]][0] + [cfg["z_table"]]
        print(f"夾 {o['raw']}（{o['zh']}）於 {o['robot_mm']}，角度 {o['yaw_deg']:.1f}° → 夾爪 c = {arm.grasp_c(o['yaw_deg']):.1f}°，放到 {drop[:2]}")
        arm.pick_and_place(o["robot_mm"], drop, yaw=o.get("yaw_deg"))
        park(arm)
        time.sleep(0.5)
        c, d = cam.read_avg(5)
        save(d_ / "after.png", c)
        loc.locate(c, d, cam.intr)
        near = [b for b in loc.outside if b["raw"] == o["raw"] and math.dist(b["robot_mm"][:2], drop[:2]) < 40]
        if not near:
            print("放下後在放置格附近沒看到它（沒夾到、掉在別處或被擋住）")
        for b in near:
            dy = (b["yaw_deg"] - cfg.get("drop_yaw", 0.0) + 45) % 90 - 45
            print(f"落點 {b['robot_mm'][:2]}，離格子中心 {math.dist(b['robot_mm'][:2], drop[:2]):.1f} mm，和格線差 {dy:+.1f}°")
    finally:
        try:
            arm.ee_off()
        finally:
            arm.close()
            cam.stop()
    print("照片：", d_)


# ---------------------------------------------------------------- regions
def grid_cell(G, col, row, ncol, nrow):
    a, b = (col + 0.5) / ncol, (row + 0.5) / nrow
    tl, tr, br, bl = G
    return (1 - b) * ((1 - a) * tl + a * tr) + b * ((1 - a) * bl + a * br)


def regions(cfg, a):
    """regions 的像素角點（在 regions.ref 照片上）→ 現在的參考照片（SIFT 對齊）→ 新標定的手臂座標。"""
    reg, calib = cfg["regions"], handeye.load_calib(cfg["calib"])
    intr = handeye.Intrinsics.from_dict(json.loads((ROOT / reg["intr"]).read_text(encoding="utf-8")))
    src = cv2.imdecode(np.fromfile(str(ROOT / reg["ref"]), np.uint8), cv2.IMREAD_COLOR)
    cur = camera_check.load_reference(cfg)
    H = np.eye(3)
    if cur is not None:
        H = camera_check.homography(src, cur)
        if H is None:
            raise SystemExit("regions.ref 和現在的參考照片對不起來：要在新照片上重讀格子角點")
    mp = lambda pts: px_to_arm(cfg, calib, intr, cv2.perspectiveTransform(np.float32([pts]), H)[0])
    r1 = lambda v: [round(float(v[0]), 1), round(float(v[1]), 1)]
    G = {k: mp(reg[k]) for k in ("left_grid", "right_grid")}
    ncol, nrow = reg.get("grid_size", [3, 5])
    for k, g in G.items():
        print(k, "邊長 mm", [round(float(np.linalg.norm(g[i] - g[(i + 1) % 4])), 1) for i in range(4)])
    ang = np.array([math.degrees(math.atan2(*(g[(i + 1) % 4] - g[i])[::-1])) % 90 for g in G.values() for i in range(4)])
    drop_yaw = round(math.degrees(math.atan2(np.sin(np.radians(4 * ang)).mean(), np.cos(np.radians(4 * ang)).mean())) / 4 % 90, 1)
    cells = {c: [r1(grid_cell(G[g], col, row, ncol, nrow)) for row in rows] for c, (g, col, rows) in reg["cells"].items()}
    zones = {c: cs[len(cs) // 2] + [cfg["z_table"]] for c, cs in cells.items()}
    pk, b = cfg["park"][:2], reg.get("park_box_mm", 45)
    area = dict(cfg["pick_area"], polygon=[r1(p) for p in mp(reg["mat"])],
                exclude=[[r1(p) for p in G["left_grid"]], [r1(p) for p in G["right_grid"]],
                         [[pk[0] - b, pk[1] - b], [pk[0] + b, pk[1] - b], [pk[0] + b, pk[1] + b], [pk[0] - b, pk[1] + b]]]
                + [[r1(p) for p in mp(e)] for e in reg["exclude"]])
    new = dict(drop_yaw=drop_yaw, drop_cells=cells, drop_zones=zones, pick_area=area)
    print(json.dumps(dict(drop_yaw=drop_yaw, drop_cells=cells), ensure_ascii=False))
    if a.write:
        text = CFG_JSON.read_text(encoding="utf-8")
        for k, v in new.items():
            m = re.search(r'"%s": ' % k, text)
            _, j = json.JSONDecoder().raw_decode(text, m.end())
            text = text[:m.end()] + json.dumps(v, ensure_ascii=False) + text[j:]
        json.loads(text)
        CFG_JSON.write_text(text, encoding="utf-8")
        print("已寫回", CFG_JSON)
    if cur is not None:
        d_ = out_dir("regions")
        save(d_ / "area.jpg", area_overlay(dict(cfg, **new), calib, intr, cur))
        print("範圍圖：", d_ / "area.jpg")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["look", "visit", "hover", "pick", "regions"])
    p.add_argument("--port", default=None, help="序列埠（預設用 config/handeye.json 的 port）")
    p.add_argument("--home", action="store_true", help="先歸位（手臂鎖住、剛開機時）")
    p.add_argument("--write", action="store_true", help="regions：寫回 config/handeye.json")
    p.add_argument("--verbose", "-v", action="store_true")
    a = p.parse_args()
    cfg = handeye.load_config()
    dict(look=look, visit=visit, hover=hover, pick=pick, regions=regions)[a.what](cfg, a)


if __name__ == "__main__":
    main()
