"""
圖片積木：找出桌上的積木（深度），辨識頂面貼的回收物圖片 → 垃圾類別
======================================================================
1. 找積木：深度 → 手臂座標，高出桌面 min_height_mm 的像素連成一塊就是一個積木；
   頂面點（最高處往下 5 mm 內）在手臂 XY 平面上取最小外接矩形，邊長要在 block.size_mm 之內。
2. 拉正頂面：矩形四角（手臂座標）投影回影像，透視轉換成正方形小圖（不受相機斜拍影響）。
3. 認圖片：和參考圖比對（灰階正規化相關＋色相直方圖），試 4 個方向，取最像的類別。
   參考圖放在 config/block_refs/<類別>/<物品名>_*.png，類別用 plastic、paper、paper_container、metal、glass
   （也可以放 general、food_waste，讓手臂認得但不撿）。

參考圖最好用同一台相機拍（光線、解析度都一樣）：

    python -m eco_robot.vision.blocks --enroll plastic --name 寶特瓶   # 桌上放一個積木，按空白鍵存一張（換角度多存幾張）
    python -m eco_robot.vision.blocks --import 圖片資料夾              # 匯入印出來的原圖：資料夾/<類別>/*.jpg
    python -m eco_robot.vision.blocks                                  # 即時檢查：每個積木的類別、分數、手臂座標
    python -m eco_robot.vision.blocks --source 資料夾                  # 離線影像（eco_robot.vision.handeye 存的格式）
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

from eco_robot.vision import handeye, table

ROOT = handeye.ROOT
CLASSES = ("plastic", "paper", "paper_container", "metal", "glass", "general", "food_waste")
FACE = 64            # 拉正後的頂面邊長（像素）
DESC = 32            # 比對用的大小


def _imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)      # 中文路徑


def _imwrite(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imencode(os.path.splitext(path)[1] or ".png", img)[1].tofile(path)


def ref_from_source(img, inset=0.12):
    """原圖（整張貼滿頂面）→ 參考圖：和相機拉正頂面時一樣，四邊各裁掉 inset。"""
    h, w = img.shape[:2]
    y0, x0 = int(round(h * inset)), int(round(w * inset))
    return cv2.resize(img[y0:h - y0, x0:w - x0], (FACE, FACE), interpolation=cv2.INTER_AREA)


# ============================================================ 認圖片
class PictureClassifier:
    """參考圖最近鄰：分數 = 0.5 × 灰階相關（試 4 個方向取最大）＋ 0.3 × 色相直方圖相似度 ＋ 0.2 × 紋理（邊緣多寡）相似度，都在 0～1。"""

    def __init__(self, ref_dir, min_score=0.45, min_margin=0.05):
        self.dir, self.min_score, self.min_margin = ref_dir, min_score, min_margin
        self.refs = []                                    # (類別, 物品名, 描述, 檔名)
        for cls in CLASSES:
            for f in sorted(glob.glob(os.path.join(ref_dir, cls, "*"))):
                img = _imread(f) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) else None
                if img is not None:
                    name = os.path.splitext(os.path.basename(f))[0].split("_")[0]
                    self.refs.append((cls, name, self.describe(img), f))

    def __len__(self):
        return len(self.refs)

    @staticmethod
    def describe(bgr):
        img = cv2.resize(bgr, (DESC, DESC), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rots = []
        for k in range(4):
            r = np.rot90(g, k).ravel()
            r = r - r.mean()
            rots.append(r / (np.linalg.norm(r) + 1e-6))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 色相 18 格 × 飽和度 3 格；亮度不算（對光線變化不敏感），灰白區另外算一格
        sat = hsv[..., 1] >= 50
        h = cv2.calcHist([hsv], [0, 1], sat.astype(np.uint8), [18, 3], [0, 180, 50, 256]).ravel()
        h = np.append(h, (~sat).sum() * 0.5)
        # 紋理：邊緣強度的平均（除以對比，光線變暗不影響）——報紙滿是線條、衛生紙幾乎沒有
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        tex = float(np.mean(np.hypot(gx, gy)) / (g.std() + 8.0))
        return np.stack(rots), h / (h.sum() + 1e-6), tex

    def scores(self, bgr):
        """每個類別最像的那張參考圖：{類別: (分數, 物品名)}"""
        rots, hist, tex = self.describe(bgr)
        out = {}
        for cls, name, (rrots, rhist, rtex), _ in self.refs:
            ncc = float(np.max(rots @ rrots[0]))                     # 試 4 個方向
            col = float(np.sum(np.sqrt(hist * rhist)))               # Bhattacharyya 係數
            txs = min(tex, rtex) / (max(tex, rtex) + 1e-6)
            s = 0.5 * max(0.0, ncc) + 0.3 * col + 0.2 * txs
            if s > out.get(cls, (-1, ""))[0]:
                out[cls] = (s, name)
        return out

    def classify(self, bgr):
        """→ (類別, 信心, 物品名, 各類分數)。分數太低或和第二名太接近時，信心壓在 0.5 以下（不會去撿）。"""
        sc = self.scores(bgr)
        if not sc:
            return "unknown", 0.0, "", sc
        ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
        cls, (best, name) = ranked[0]
        second = ranked[1][1][0] if len(ranked) > 1 else 0.0
        conf = min(1.0, best)
        if best < self.min_score or best - second < self.min_margin:
            conf = min(conf, 0.49)
        return cls, conf, name, sc


# ============================================================ 找積木
def _area(p):
    x, y = p[:, 0], p[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class BlockDetector:
    """深度找積木＋頂面圖片分類。predict 需要深度，回傳 model_zoo.Det（cls、conf、box、mask、raw＝物品名）。"""
    uses_depth = True

    def __init__(self, cfg, calib, classifier=None):
        b = cfg.get("block", {})
        self.cfg, (self.R, self.t) = cfg, calib
        self.size = b.get("size_mm", [15, 60])
        self.inset = b.get("inset", 0.12)
        refs = b.get("refs", "config/block_refs")
        refs = refs if os.path.isabs(refs) else os.path.join(ROOT, refs)
        self.clf = classifier or PictureClassifier(refs, b.get("min_score", 0.45), b.get("min_margin", 0.05))
        self.classes = sorted({c for c, *_ in self.clf.refs}) or ["(沒有參考圖)"]   # 有 classes → 依積木層數鎖定頂面高度
        self.top_only = True            # 遮罩是拉正的頂面，不含側面（不扣側面偏差，見 table.side_bias）
        self.last = []                                            # 最近一次的頂面小圖（--enroll 用）

    def faces(self, color, depth_m, intr):
        """→ [dict(mask, box, face, corners, rect_mm, z_top, note)]"""
        P = intr.cloud_mm(depth_m) @ self.R.T + self.t
        zt, min_h = self.cfg["z_table"], self.cfg["min_height_mm"]
        plane = getattr(self, "plane", None) or table.fit_table_arm(P, zt) or table.flat(zt)   # 定位器先算好的桌面平面
        with np.errstate(invalid="ignore"):
            m = (table.height(plane, P) > min_h).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        out = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 30:
                continue
            comp = lab == i
            pts = P[comp]
            pts = pts[np.isfinite(pts).all(1)]
            z_top = float(np.percentile(pts[:, 2], 80))
            top = pts[pts[:, 2] >= z_top - 5.0]
            (cx, cy), (w, h), ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
            x, y, bw, bh = stats[i, :4]
            o = dict(mask=comp, box=np.array([x, y, x + bw, y + bh], float), face=None, corners=None,
                     rect_mm=((cx, cy), (w, h), ang), z_top=z_top, note="")
            lo, hi = self.size
            if max(w, h) > 1.4 * min(w, h) and min(w, h) > 0:
                o["note"] = f"不是正方形（{w:.0f}×{h:.0f} mm），可能是兩塊靠在一起"
            elif max(w, h) > hi:
                o["note"] = f"太大（{max(w, h):.0f} mm），可能是兩塊靠在一起或不是積木"
            elif min(w, h) < lo:
                o["note"] = f"太小（{min(w, h):.0f} mm）"
            else:
                s = 1.0 - 2 * self.inset                                  # 往內縮一點，避開邊緣
                c3 = np.array([[*p, z_top] for p in cv2.boxPoints(((cx, cy), (w * s, h * s), ang))])
                cam = (c3 - self.t) @ self.R                              # 手臂 → 相機（R 是旋轉矩陣）
                uv = np.stack([cam[:, 0] / cam[:, 2] * intr.fx + intr.ppx,
                               cam[:, 1] / cam[:, 2] * intr.fy + intr.ppy], 1).astype(np.float32)
                dst = np.float32([[0, FACE - 1], [0, 0], [FACE - 1, 0], [FACE - 1, FACE - 1]])
                if _area(uv) * _area(dst) < 0:                            # 繞的方向相反＝鏡像，反過來排
                    uv = uv[::-1].copy()
                o["face"] = cv2.warpPerspective(color, cv2.getPerspectiveTransform(uv, dst), (FACE, FACE),
                                                flags=cv2.INTER_LINEAR)
                o["corners"] = uv
            out.append(o)
        return out

    def predict(self, color, depth_m=None, intr=None):
        from eco_robot.vision.model_zoo import Det
        if depth_m is None:
            raise ValueError("BlockDetector 需要深度")
        self.last = self.faces(color, depth_m, intr)
        dets = []
        for o in self.last:
            if o["face"] is None:
                o.update(cls="unknown", conf=0.0, item=o["note"], scores={})
            else:
                cls, conf, item, sc = self.clf.classify(o["face"])
                o.update(cls=cls, conf=conf, item=item, scores=sc)
            dets.append(Det(cls=o["cls"], conf=o["conf"], box=o["box"], mask=o["mask"], source="block", raw=o["item"]))
        return dets


def draw_faces(color, faces):
    vis = color.copy()
    for i, o in enumerate(faces):
        if o["corners"] is not None:
            cv2.polylines(vis, [o["corners"].astype(np.int32)], True, (255, 0, 255), 1)
        x1, y1 = int(o["box"][0]), int(o["box"][1])
        txt = f"{o.get('cls', '?')} {o.get('item', '')} {o.get('conf', 0):.2f}"
        cv2.putText(vis, txt, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 200, 0) if o.get("conf", 0) >= 0.5 else (0, 200, 255), 2)
        if o["face"] is not None:                                     # 左上角排出拉正的頂面
            fx = 4 + i * (FACE + 4)
            if fx + FACE < vis.shape[1]:
                vis[4:4 + FACE, fx:fx + FACE] = o["face"]
    return vis


# ============================================================ 測試用：貼圖片的假積木
def icon(kind, n=96):
    """程式畫的簡單回收物圖案（沒有真的圖片時測試用）。"""
    img = np.full((n, n, 3), 245, np.uint8)
    c = n // 2
    if kind == "plastic":          # 透明藍寶特瓶
        cv2.rectangle(img, (c - 14, 30), (c + 14, 86), (230, 160, 60), -1)
        cv2.rectangle(img, (c - 6, 12), (c + 6, 30), (230, 160, 60), -1)
        cv2.rectangle(img, (c - 8, 6), (c + 8, 14), (40, 40, 200), -1)
        cv2.rectangle(img, (c - 14, 50), (c + 14, 62), (60, 200, 60), -1)
    elif kind == "glass":          # 綠色玻璃瓶
        cv2.ellipse(img, (c, 66), (18, 22), 0, 0, 360, (40, 120, 30), -1)
        cv2.rectangle(img, (c - 5, 10), (c + 5, 50), (40, 120, 30), -1)
    elif kind == "metal":          # 鋁罐：灰底紅帶
        cv2.rectangle(img, (c - 22, 14), (c + 22, 84), (170, 170, 170), -1)
        cv2.rectangle(img, (c - 22, 36), (c + 22, 58), (30, 30, 210), -1)
        cv2.ellipse(img, (c, 14), (22, 5), 0, 0, 360, (120, 120, 120), -1)
    elif kind == "paper":          # 報紙：一行行黑字
        cv2.rectangle(img, (10, 10), (86, 86), (225, 225, 225), -1)
        for y in range(18, 82, 8):
            cv2.line(img, (16, y), (80 if y % 16 else 60, y), (30, 30, 30), 2)
    elif kind == "paper_container":  # 鋁箔包：黃色盒子＋吸管
        cv2.rectangle(img, (c - 20, 24), (c + 20, 88), (40, 200, 240), -1)
        cv2.rectangle(img, (c - 20, 50), (c + 20, 70), (40, 140, 40), -1)
        cv2.line(img, (c + 10, 24), (c + 18, 4), (200, 60, 200), 3)
    elif kind == "general":        # 衛生紙團（不撿）
        cv2.circle(img, (c, c), 30, (200, 200, 200), -1)
        cv2.circle(img, (c - 8, c - 6), 8, (170, 170, 170), 2)
        cv2.circle(img, (c + 10, c + 8), 10, (170, 170, 170), 2)
    return img


ITEM_ZH = {"plastic": "寶特瓶", "glass": "玻璃瓶", "metal": "鋁罐", "paper": "報紙", "paper_container": "鋁箔包", "general": "衛生紙"}
SYN_PICTURES = [("plastic", 145.0, -215.0, 10.0), ("metal", 115.0, 230.0, 35.0),         # 撿取區內（離邊界 20 mm 以上），彼此相距 40 mm 以上
                ("paper_container", 255.0, 15.0, -20.0), ("glass", 125.0, -65.0, 70.0), ("paper", 115.0, 80.0, 5.0), ("general", 240.0, -100.0, 50.0)]


def synthetic_frame(calib, cfg, blocks=SYN_PICTURES, size_mm=25.0, intr=None, gain=1.0, noise=0.0, seed=0):
    """假畫面：灰色桌面上放 20 mm 高、頂面貼圖片的積木。blocks：(圖案, x, y, 角度°)；圖案可以是名稱或 BGR 影像。"""
    R, t = calib
    intr = intr or handeye.Intrinsics(640, 480, 430.0, 430.0, 320.0, 240.0)
    u, v = np.meshgrid(np.arange(intr.width), np.arange(intr.height))
    ray = np.dstack([(u - intr.ppx) / intr.fx, (v - intr.ppy) / intr.fy, np.ones(u.shape)])
    rz = ray @ R[2]
    zt, top = cfg["z_table"], cfg["z_table"] + cfg.get("block_height_mm", 20.0)
    depth = (zt - t[2]) / rz
    color = np.full((intr.height, intr.width, 3), 150, np.uint8)
    d_top = (top - t[2]) / rz
    p_top = (ray * d_top[..., None]) @ R.T + t
    for kind, bx, by, deg in blocks:
        tex = icon(kind) if isinstance(kind, str) else kind
        px = size_mm * intr.fx / float(np.median(d_top))                   # 積木在畫面上約幾個像素寬
        tex = cv2.resize(tex, (max(8, int(px * 1.5)),) * 2, interpolation=cv2.INTER_AREA)   # 先縮小（像鏡頭一樣模糊），避免鋸齒
        a = np.deg2rad(deg)
        dx, dy = p_top[..., 0] - bx, p_top[..., 1] - by
        lx, ly = np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy
        m = (np.abs(lx) <= size_mm / 2) & (np.abs(ly) <= size_mm / 2)
        n = tex.shape[0] - 1
        mx = ((lx / size_mm + 0.5) * n).astype(np.float32)
        my = ((-ly / size_mm + 0.5) * n).astype(np.float32)          # 從上往下看圖是正的（不鏡像）
        sampled = cv2.remap(tex, mx, my, cv2.INTER_LINEAR)
        depth[m], color[m] = d_top[m], sampled[m]
    img = color.astype(np.float32) * gain
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), (depth / 1000.0).astype(np.float32), intr


# ============================================================ 指令列
def main(a):
    cfg = handeye.load_config()
    if a.refs:
        cfg.setdefault("block", {})["refs"] = a.refs
    refs = cfg.get("block", {}).get("refs", "config/block_refs")
    refs = refs if os.path.isabs(refs) else os.path.join(ROOT, refs)
    inset = cfg.get("block", {}).get("inset", 0.12)
    if a.make_synthetic:                                              # 測試用：假畫面＋原圖當參考圖
        w, h = cfg.get("camera_size", [640, 480])                     # 和實機相同解析度（D405 約 fx = 0.5 × 寬）
        intr = handeye.Intrinsics(w, h, 645.0 * w / 1280, 645.0 * w / 1280, w / 2, h / 2)
        color, depth, intr = synthetic_frame(handeye.load_calib(cfg["calib"]), cfg, intr=intr)
        handeye.save_frame(a.make_synthetic, "synthetic_pictures", color, depth, intr)
        for k in ("plastic", "paper", "paper_container", "metal", "glass", "general"):
            _imwrite(os.path.join(a.make_synthetic, "refs", k, f"{ITEM_ZH[k]}_src.png"), ref_from_source(icon(k), inset))
        print("假畫面＋參考圖 →", a.make_synthetic, "積木（類別, x, y, 角度）：", SYN_PICTURES)
        return
    if a.import_dir:
        n = 0
        for cls in CLASSES:
            for f in glob.glob(os.path.join(a.import_dir, cls, "*")):
                img = _imread(f)
                if img is None:
                    continue
                _imwrite(os.path.join(refs, cls, os.path.splitext(os.path.basename(f))[0] + "_src.png"),
                         ref_from_source(img, inset))
                n += 1
        print(f"匯入 {n} 張參考圖 → {refs}")
        return
    if a.enroll and a.enroll not in CLASSES:
        raise SystemExit(f"類別要是 {', '.join(CLASSES)} 其中之一")
    det = BlockDetector(cfg, handeye.load_calib(cfg["calib"]))
    print(f"參考圖 {len(det.clf)} 張（{refs}）")
    src = handeye.open_source(a.source, cfg)
    loc = handeye.HandEyeLocator(det, handeye.load_calib(cfg["calib"]), cfg)
    title = "block  [space]=save ref  [q]=quit" if a.enroll else "block  [p]=print  [q]=quit"
    try:
        while True:
            color, depth = src.read()
            objs = loc.locate(color, depth, src.intr)
            cv2.imshow(title, draw_faces(handeye.draw(color, objs), det.last))
            k = cv2.waitKey(1 if not a.source else 0) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p") or (a.source and not a.enroll):
                for o, f in zip(objs, det.last):
                    sc = "  ".join(f"{c}={s:.2f}" for c, (s, _) in sorted(f.get("scores", {}).items(), key=lambda kv: -kv[1][0]))
                    print(f"  {o['zh']}（{f.get('item')}）{o['conf']:.2f} 手臂(mm)={o['robot_mm']} {o['note']}  [{sc}]")
            if k == ord(" ") and a.enroll:
                good = [f for f in det.last if f["face"] is not None]
                if len(good) != 1:
                    print(f"  畫面上要剛好一個積木（現在 {len(good)} 個）")
                    continue
                path = os.path.join(refs, a.enroll, f"{a.name or a.enroll}_{time.strftime('%Y%m%d_%H%M%S')}.png")
                _imwrite(path, good[0]["face"])
                det.clf = PictureClassifier(refs, det.clf.min_score, det.clf.min_margin)
                print("  存參考圖", path)
    finally:
        src.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enroll", metavar="類別", help="存參考圖到這個類別（按空白鍵）")
    ap.add_argument("--name", help="--enroll 的物品名稱（例如 寶特瓶），會唸給使用者聽")
    ap.add_argument("--import", dest="import_dir", metavar="資料夾", help="匯入原圖：資料夾/<類別>/*.jpg")
    ap.add_argument("--refs", help="參考圖資料夾（預設 config/handeye.json 的 block.refs）")
    ap.add_argument("--source", help="離線影像資料夾（預設 D405）")
    ap.add_argument("--make-synthetic", metavar="資料夾", help="不開相機：產生假的圖片積木畫面和參考圖（refs/）存到資料夾（測試用）")
    main(ap.parse_args())
