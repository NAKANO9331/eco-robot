"""
垃圾自動分類：固定相機 3D 定位 + 機械手臂吸取放置
================================================
流程（每一輪）：
    手臂收回盒裝姿態（不擋相機）→ 拍照（深度取多張中位數）→ 辨識與 3D 定位
    → 挑一個可吸、到得了的物體 → pickUpOnXY → 移到該類分類桶 putDownOnXY → 下一輪

座標換算：本專案內部用公尺（機器人基座座標）；手臂指令沿用舊專案的公分。

    python -m eco_robot.arm.sort_trash --dry                 # 不接手臂，只印出 G-code（相機照常）
    python -m eco_robot.arm.sort_trash --dry --source captures/   # 相機也離線
    python -m eco_robot.arm.sort_trash                       # 實際執行
    python -m eco_robot.arm.sort_trash --rounds 5 --min-conf 0.5
"""
import argparse
import math
import os

import cv2

from eco_robot.arm.mirobot import ArmError, MirobotArm
from eco_robot.arm.pick_policy import M2CM, pick_target
from eco_robot.vision.camera_rs import open_camera
from eco_robot.vision.locate_objects import ROOT, TrashLocator, draw, print_objects


def main(a):
    loc = TrashLocator(a.model, conf=min(a.min_conf, 0.4), device=a.device)
    pick = set(a.pick or loc.pick)
    print("只撿這些類別：", "、".join(sorted(pick)))
    cam = open_camera(a.source)
    arm = MirobotArm(a.port, dry_run=a.dry)
    failed, last = [], None
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    try:
        arm.init_action_shake()
        for r in range(1, a.rounds + 1):
            arm.arm_back_to_box()                            # 離開相機視野
            arm.sleep(a.settle)
            color, depth = cam.read_avg(a.avg)
            objs = loc.locate(color, depth)
            cv2.imwrite(os.path.join(ROOT, "out", f"round_{r:02d}.jpg"), draw(color, objs, loc.cam))
            print(f"\n===== 第 {r} 輪 =====")
            print_objects(objs)

            # 上一輪的物體還在原位 → 吸取失敗，記下來避免一直重試
            if last is not None and any(
                    math.dist((o["center"][0] * M2CM, o["center"][1] * M2CM), last) < 2.0
                    for o in objs):
                print("  上一個物體還在原位，判定吸取失敗")
                failed.append(last)

            o, target = pick_target(objs, failed, a.min_conf, a.press_cm, pick)
            if o is None:
                print("沒有可處理的物體，結束。")
                break
            x, y, z = target
            bx, by, bz = (v * M2CM for v in o["bin"])
            print(f"→ 吸取 {o['zh']}（{o['cls']}，信心 {o['conf']:.2f}）於 ({x:.1f}, {y:.1f}, {z:.1f}) cm，"
                  f"放到 ({bx:.1f}, {by:.1f}, {bz:.1f}) cm")
            if a.step:
                input("按 Enter 執行這一步（Ctrl+C 中止）...")
            try:
                arm.pick_up_on_xy(x, y, z)
                arm.put_down_on_xy(bx, by, bz)
                last = (o["center"][0] * M2CM, o["center"][1] * M2CM)
            except ArmError as e:
                print("  ⚠", e)
                arm.arm_pumping(False)
                failed.append((x, y))
                last = None
        arm.arm_back_to_box()
    except KeyboardInterrupt:
        print("\n中止：關閉吸盤並收回手臂")
        arm.arm_pumping(False)
        arm.arm_back_to_box()
    finally:
        cam.stop()
        arm.close()
        print("每輪的辨識畫面存在 out/round_XX.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="own+edwin",
                    help="辨識模型：own、edwin，或集成 own+edwin（見 model_zoo.py）")
    ap.add_argument("--pick", nargs="+", default=None,
                    help="要撿的類別（預設看 config/bins.json 的 pick：只撿可回收物）")
    ap.add_argument("--source", default=None, help="離線影像資料夾（預設 RealSense）")
    ap.add_argument("--port", default=None, help="手臂序列埠（預設看 config/arm.json）")
    ap.add_argument("--dry", action="store_true", help="不連接手臂，只印出 G-code")
    ap.add_argument("--rounds", type=int, default=20, help="最多處理幾個物體")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--press-cm", type=float, default=0.3, help="吸盤往下多壓幾 cm 以確保密合")
    ap.add_argument("--avg", type=int, default=8, help="深度取幾張中位數")
    ap.add_argument("--settle", type=float, default=2.0, help="手臂收回後等幾秒再拍照")
    ap.add_argument("--step", action="store_true", help="每次動作前等待確認（第一次上機建議開）")
    ap.add_argument("--device", default=None)
    main(ap.parse_args())
