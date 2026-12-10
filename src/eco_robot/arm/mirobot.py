"""
機械手臂驅動（依舊專案 ArmMachineForAI / GetVideoBlockV3 的 C# 寫法移植）
======================================================================
舊專案（C# WinForms）控制的是 6 軸桌面手臂，透過序列埠送 G-code：

    $h                                             回原點（之後等 15 秒）
    M21 G90 G01 X{j1} Y{j2} Z{j3} A{j4} B{j5} C{j6} F{速度}
                                                   角度模式、絕對值、直線插補
    M3 S1000 / M3 S0                               吸盤吸取 / 關閉

座標轉角度用舊專案的解析逆運動學 Inverse.CalcDegree（輸入單位 cm，以手臂基座為原點）。
本檔逐行對照移植，命名與流程保持一致（moveArm / armReset / armBackToBox / armPumping /
pickUpOnXY / putDownOnXY），新手臂若介面相同即可直接使用。

與舊程式不同、刻意修正的地方：
  * 到不了的位置：舊程式在根號內為負時會算出 NaN 並送出錯誤角度；這裡改為回傳 None 並拒絕移動。
  * 每行指令結尾加換行（G-code/GRBL 以換行判斷一行結束）。若新手臂確認不需要，
    把 config/arm.json 的 "newline" 改成 "" 即與舊程式完全相同。
  * 會讀取並印出手臂回應，方便除錯。

用法（不接手臂也能用 --dry 只印出指令）：
    python -m eco_robot.arm.mirobot ports                    # 列出序列埠
    python -m eco_robot.arm.mirobot home                     # 回原點
    python -m eco_robot.arm.mirobot box                      # 收回「盒裝」姿態（不擋相機）
    python -m eco_robot.arm.mirobot goto 20 0 8              # 移到 (x, y, z) cm
    python -m eco_robot.arm.mirobot pick 20 0 6              # 在 (x, y, z) 吸起
    python -m eco_robot.arm.mirobot place 15 12 6            # 在 (x, y, z) 放下
    python -m eco_robot.arm.mirobot pump on|off
    python -m eco_robot.arm.mirobot jog                      # 鍵盤微調並記錄標定點（見 scripts/calibration/calibrate_aruco.py）
    python -m eco_robot.arm.mirobot --dry pick 20 0 6        # 不連線，只印出 G-code
"""
import argparse
import json
import math
import os
import sys
import time

from eco_robot.paths import ROOT

ARM_JSON = os.path.join(ROOT, "config", "arm.json")

DEFAULT_CONFIG = {
    "port": "auto",              # 舊專案為 Windows 的 COM23 / COM6；macOS 例如 /dev/cu.usbserial-xxxx
    "baudrate": 115200,
    "newline": "\r\n",
    "home_wait_s": 15,           # $h 後等待（舊：Thread.Sleep(15000)）
    "move_speed": 5000,          # moveArm 的 F 值（舊：F5000）
    "sleep_s": 1.5,              # 每個動作之間等待（舊：intSleepTime = 1500）
    "up_down_cm": 4,             # 取放時先停在上方幾 cm（舊：intUpDownCM = 4）
    "box_degrees": [0, -35, 40, 0, -90, 0],   # armBackToBox 的六軸角度
    "pump_on": 1000,             # ArmPumpStatus.Suction
    "pump_off": 0,               # ArmPumpStatus.Close
}


def load_config(path=ARM_JSON):
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            cfg.update({k: v for k, v in json.load(fh).items() if not k.startswith("說明")})
    return cfg


# ============================================================ Inverse.cs 移植
def csharp_round(x):
    """C# Math.Round 預設為「四捨六入五成雙」，Python round() 相同。"""
    return float(round(x))


def calculate_inverse_kinematics(x, y, z):
    """Inverse.CalculateInverseKinematics：輸入 cm，回傳六軸角度 (deg)。
    超出關節限制時舊程式回傳全部 1；這裡沿用，另外把無解（NaN）也視為超出。"""
    a = [0.0] * 6
    x1, y1, z1 = x * 10, y * 10, z * 10 + 24.29
    cs = math.pi / 180.0
    flag = 0
    try:
        a[0] = math.atan2(y1, x1) / cs                                   # Theta1
        m1 = (x1 * x1 + y1 * y1 + z1 * z1
              - 59.38 * (math.cos(a[0] * cs) * x1 + math.sin(a[0] * cs) * y1)
              - 254 * z1 + 29.69 * 29.69 + 127 * 127)
        m2 = (m1 - 108 * 108 - 20 * 20 - 168.98 * 168.98) / 216
        a[2] = (math.atan2(m2, math.sqrt(20 * 20 + 168.98 * 168.98 - m2 * m2)) / cs
                - math.atan2(20, 168.98) / cs)                           # Theta3
        m3 = math.cos(a[0] * cs) * x1 + math.sin(a[0] * cs) * y1 - 29.69
        m4 = 108 * math.cos(a[2] * cs) + 20
        a[1] = (math.atan2(m4, -math.sqrt(m3 * m3 + (z1 - 127) * (z1 - 127) - m4 * m4)) / cs
                - math.atan2(m3, z1 - 127) / cs - a[2])                  # Theta2
    except ValueError:                                                   # 根號內為負：到不了
        return [1.0] * 6
    a[1] = csharp_round(-a[1] + 90)                                      # Revise
    a[2] = csharp_round(-a[2])
    a[3] = -35
    a[4] = -a[1] - a[2]
    a[5] = 0
    if a[0] > 160 or a[0] < -100:
        flag = 1
    if a[1] > 70 or a[1] < -40:
        flag = 1
    if a[2] > 60 or a[2] < -170:
        flag = 1
    if a[4] > 36 or a[4] < -205:
        flag = 1
    return [1.0] * 6 if flag else a


def calc_degree(x, y, z):
    """Inverse.CalcDegree：(x, y, z) cm → 六軸整數角度；到不了回傳 None。"""
    ang = calculate_inverse_kinematics(x, y, z)
    if ang == [1.0] * 6:
        return None
    return [int(round(v)) for v in ang]


def reachable(x, y, z):
    return calc_degree(x, y, z) is not None


# ============================================================ Form1.cs 手臂部分移植
class ArmError(RuntimeError):
    pass


class MirobotArm:
    def __init__(self, port=None, dry_run=False, config=None, verbose=True):
        self.cfg = dict(load_config(), **(config or {}))
        self.dry_run = dry_run
        self.verbose = verbose
        self.ser = None
        self.arm_degree = [0] * 6        # ArmDegreeArr
        self.last_arm_degree = [0] * 6   # LastArmDegreeArr
        self.pump = False
        if not dry_run:
            self._connect(port or self.cfg["port"])

    # ---------------------------------------------------------------- 連線
    @staticmethod
    def list_ports():
        try:
            from serial.tools import list_ports
        except ImportError:
            raise SystemExit("需要 pyserial：.venv/bin/pip install pyserial")
        return list(list_ports.comports())

    def _connect(self, port):
        try:
            import serial
        except ImportError:
            raise SystemExit("需要 pyserial：.venv/bin/pip install pyserial")
        if port in (None, "", "auto"):
            cands = [p.device for p in self.list_ports()
                     if any(k in (p.device + " " + (p.description or "")).lower()
                            for k in ("usbserial", "wchusbserial", "ch340", "ch910", "cp210",
                                      "usbmodem", "ttyusb", "ttyacm", "com"))]
            cands = [c for c in cands if not c.startswith("/dev/tty.") or
                     c.replace("/dev/tty.", "/dev/cu.") not in cands]   # macOS 用 cu.*
            if len(cands) != 1:
                raise ArmError(f"無法自動判斷手臂序列埠，候選：{cands}。"
                               "請在 config/arm.json 設定 port，或用 --port 指定。")
            port = cands[0]
        print("Try to Link Arm:", port)
        self.ser = serial.Serial(port, self.cfg["baudrate"], timeout=0.2)
        time.sleep(2.0)                  # 開埠時控制板可能重置
        self._drain()
        print("Arm Link OK!")

    def close(self):
        if self.ser is not None:
            self.ser.close()
            self.ser = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- PortWrite
    def port_write(self, msg):
        """傳遞指令給機器手臂（舊：PortWrite）。"""
        if self.verbose:
            print("msg=" + msg)
        if self.dry_run:
            return
        self.ser.write((msg + self.cfg["newline"]).encode("ascii"))
        self.ser.flush()
        self._drain(0.05)

    def _drain(self, wait=0.0):
        if self.ser is None:
            return ""
        time.sleep(wait)
        data = self.ser.read(self.ser.in_waiting or 0).decode("ascii", "replace").strip()
        if data and self.verbose:
            print("  ←", data.replace("\r", " ").replace("\n", " | "))
        if "error" in data.lower() or "alarm" in data.lower():
            print("  ⚠ 手臂回報錯誤／警報，可能需要重新 home")
        return data

    def sleep(self, s=None):
        if not self.dry_run:
            time.sleep(self.cfg["sleep_s"] if s is None else s)

    # ---------------------------------------------------------------- 動作
    def init_action_shake(self):
        """回原點（舊：InitActionShake → $h 後等 15 秒）。"""
        self.port_write("$h")
        self.sleep(self.cfg["home_wait_s"])
        self.arm_degree = [0] * 6
        self.last_arm_degree = list(self.arm_degree)

    home = init_action_shake

    def copy_arm_degree(self):
        self.last_arm_degree = list(self.arm_degree)

    def move_arm(self):
        """舊：moveArm。A 固定 0，C = -J1 讓吸盤朝向不隨底座旋轉。"""
        if self.arm_degree == self.last_arm_degree:
            if self.verbose:
                print("Arm Move is equal on last, Not Move.")
            return
        d = self.arm_degree
        self.port_write(f"M21 G90 G01 X{d[0]} Y{d[1]} Z{d[2]} A0 B{d[4]} C{-d[0]} "
                        f"F{self.cfg['move_speed']}")

    def move_to_xyz(self, x, y, z):
        """移到 (x, y, z) cm（舊：moveToXYZButton_Click）。到不了丟出 ArmError。"""
        deg = calc_degree(x, y, z)
        if deg is None:
            raise ArmError(f"位置 ({x:.1f}, {y:.1f}, {z:.1f}) cm 超出手臂可達範圍")
        self.copy_arm_degree()
        self.arm_degree = deg
        self.move_arm()

    def arm_reset(self):
        self.copy_arm_degree()
        self.arm_degree = [0] * 6
        self.move_arm()

    def arm_back_to_box(self):
        """收回盒裝姿態；拍照前呼叫，讓手臂離開相機視野。"""
        self.copy_arm_degree()
        self.arm_degree = list(self.cfg["box_degrees"])
        self.move_arm()

    def arm_pumping(self, on):
        self.port_write("M3 S" + str(self.cfg["pump_on"] if on else self.cfg["pump_off"]))
        self.pump = bool(on)

    def pick_up_on_xy(self, x, y, z):
        """從 (x, y, z) cm 吸起物體（舊：pickUpOnXY）：
        上方 → 下降 → 開吸盤 → 上升，每步之間等待 sleep_s。"""
        up = z + self.cfg["up_down_cm"]
        for (px, py, pz) in ((x, y, up), (x, y, z)):          # 先檢查整段都到得了
            if not reachable(px, py, pz):
                raise ArmError(f"位置 ({px:.1f}, {py:.1f}, {pz:.1f}) cm 超出手臂可達範圍")
        self.move_to_xyz(x, y, up)
        self.sleep()
        self.move_to_xyz(x, y, z)
        self.sleep()
        self.arm_pumping(True)
        self.sleep()
        self.move_to_xyz(x, y, up)
        self.sleep()

    def put_down_on_xy(self, x, y, z):
        """在 (x, y, z) cm 放下（舊：putDownOnXY）。"""
        up = z + self.cfg["up_down_cm"]
        for (px, py, pz) in ((x, y, up), (x, y, z)):
            if not reachable(px, py, pz):
                raise ArmError(f"位置 ({px:.1f}, {py:.1f}, {pz:.1f}) cm 超出手臂可達範圍")
        self.move_to_xyz(x, y, up)
        self.sleep()
        self.move_to_xyz(x, y, z)
        self.sleep()
        self.arm_pumping(False)
        self.sleep()
        self.move_to_xyz(x, y, up)
        self.sleep()


# ============================================================ 鍵盤微調（記錄標定點）
def jog(arm, start=(20.0, 0.0, 10.0)):
    """用鍵盤把吸盤尖端移到 ArUco 標記中心，記錄座標到 config/markers_world.json。
    對應舊程式介面上的 X+/X-/Y+/Y-/Z+/Z- 按鈕。"""
    x, y, z = start
    step = 0.5
    markers_json = os.path.join(ROOT, "config", "markers_world.json")
    print("指令：x+ x- y+ y- z+ z-（可加數字，如 z-2）、step 0.2、"
          "save <標記ID>、pump on/off、box、q 離開")
    arm.move_to_xyz(x, y, z)
    while True:
        print(f"目前 ({x:.2f}, {y:.2f}, {z:.2f}) cm  步長 {step} cm")
        cmd = input("> ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        try:
            if cmd.startswith(("x", "y", "z")) and len(cmd) >= 2 and cmd[1] in "+-":
                amt = float(cmd[2:]) if len(cmd) > 2 else step
                amt = amt if cmd[1] == "+" else -amt
                nx, ny, nz = x + amt * (cmd[0] == "x"), y + amt * (cmd[0] == "y"), z + amt * (cmd[0] == "z")
                arm.move_to_xyz(nx, ny, nz)
                x, y, z = nx, ny, nz
            elif cmd.startswith("step"):
                step = float(cmd.split()[1])
            elif cmd.startswith("save"):
                mid = cmd.split()[1]
                with open(markers_json, encoding="utf-8") as fh:
                    data = json.load(fh)
                data.setdefault("markers", {})[mid] = [round(x / 100, 4), round(y / 100, 4),
                                                        round(z / 100, 4)]
                with open(markers_json, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=1, ensure_ascii=False)
                print(f"已記錄標記 {mid} = ({x:.2f}, {y:.2f}, {z:.2f}) cm → {markers_json}")
            elif cmd.startswith("pump"):
                arm.arm_pumping(cmd.endswith("on"))
            elif cmd == "box":
                arm.arm_back_to_box()
            else:
                print("看不懂的指令")
        except ArmError as e:
            print("⚠", e)


def main():
    ap = argparse.ArgumentParser(description="機械手臂測試工具")
    ap.add_argument("--port", default=None)
    ap.add_argument("--dry", action="store_true", help="不連線，只印出 G-code")
    ap.add_argument("--no-home", action="store_true", help="連線後不執行 $h")
    ap.add_argument("cmd", choices=["ports", "home", "reset", "box", "goto", "pick", "place",
                                    "pump", "jog", "ik"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "ports":
        for p in MirobotArm.list_ports():
            print(f"{p.device:32s} {p.description}")
        return
    if a.cmd == "ik":
        x, y, z = map(float, a.args)
        print("六軸角度：", calc_degree(x, y, z) or "到不了")
        return
    with MirobotArm(a.port, dry_run=a.dry) as arm:
        if a.cmd == "home" or not a.no_home:
            arm.init_action_shake()
        if a.cmd == "reset":
            arm.arm_reset()
        elif a.cmd == "box":
            arm.arm_back_to_box()
        elif a.cmd in ("goto", "pick", "place"):
            x, y, z = map(float, a.args)
            {"goto": arm.move_to_xyz, "pick": arm.pick_up_on_xy,
             "place": arm.put_down_on_xy}[a.cmd](x, y, z)
        elif a.cmd == "pump":
            arm.arm_pumping(a.args[:1] == ["on"])
        elif a.cmd == "jog":
            jog(arm)


if __name__ == "__main__":
    try:
        main()
    except ArmError as e:
        sys.exit(f"⚠ {e}")
