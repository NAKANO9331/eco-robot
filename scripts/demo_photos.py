"""
離線演示（不需要相機和手臂）
==========================
    python scripts/demo_photos.py                 # 全部
    python scripts/demo_photos.py detect          # 1. 可回收物辨識：own+edwin 在 assets/demo_photos 上的結果
    python scripts/demo_photos.py arm             # 2. 手臂指令：夾爪撿一塊積木放進放置格的動作序列（不連手臂）
    python scripts/demo_photos.py metrics         # 3. 訓練與模型比較的成績

輸出存在 out/demo_results/。
"""
import glob
import os
import sys

from eco_robot.paths import ROOT

PHOTOS = os.path.join(ROOT, "assets", "demo_photos")
RESULTS = os.path.join(ROOT, "out", "demo_results")


def demo_detect(spec="own+edwin"):
    import cv2

    from eco_robot.vision.model_zoo import draw_dets, load_detector
    from eco_robot.vision.trash_classes import CLASS_ZH
    os.makedirs(RESULTS, exist_ok=True)
    det = load_detector(spec, conf=0.35)
    files = sorted(glob.glob(os.path.join(PHOTOS, "*.jpg")))
    print(f"\n=== 1. 可回收物辨識（{spec}，{len(files)} 張實拍照片）===")
    print("檔名開頭是照片裡標註的主要類別，可對照模型的判斷。")
    for f in files:
        img = cv2.imread(f)
        dets = det.predict(img)
        cv2.imwrite(os.path.join(RESULTS, os.path.basename(f)), draw_dets(img, dets))
        found = "、".join(f"{CLASS_ZH[d.cls]}({d.conf:.2f})" for d in dets) or "（沒偵測到）"
        print(f"  {os.path.basename(f)[:34]:34s} → {found}")
    print(f"標好輪廓與類別的圖 → {RESULTS}")


def demo_arm():
    from eco_robot.arm.wlkata import WlkataArm
    from eco_robot.vision import handeye
    cfg = handeye.load_config()
    block, drop = (200.0, 0.0, 85.0), cfg["drop_zones"]["metal"]   # 假設相機定位到一塊藍色積木（頂面中心，mm）
    print("\n=== 2. 手臂指令（乾跑，不連手臂）===")
    print(f"相機定位：積木頂面 {block} mm、角度 20° → 夾起；金屬類放置格 {drop[:2]} mm")
    arm = WlkataArm(cfg, None, dry_run=True, dry_sleep=0)
    arm.park()
    arm.pick_and_place(block, drop, yaw=20.0)
    arm.park()


def demo_metrics():
    print("\n=== 3. 成績 ===")
    print("自己的模型（YOLOv8n-seg，約 6750 張實拍照片，臺灣 7 類），驗證集遮罩 mAP50：")
    for c, v in [("紙類", .623), ("塑膠類", .501), ("金屬類", .344), ("廚餘", .314),
                 ("玻璃類", .172), ("紙容器", .125), ("一般垃圾", .122)]:
        print(f"  {c:6s} {v:.3f} " + "█" * int(v * 40))
    print("模型比較（可回收物平均 AP50）：own 0.375、edwin 0.141、own+edwin 0.389（採用）")
    print("訓練曲線：training_curves.png")
    trust = os.path.join(ROOT, "config", "model_trust.json")
    if os.path.exists(trust):
        print("集成用的各類可信度：config/model_trust.json")


if __name__ == "__main__":
    which = sys.argv[1:] or ["detect", "arm", "metrics"]
    for w in which:
        {"detect": demo_detect, "arm": demo_arm, "metrics": demo_metrics}[w]()
