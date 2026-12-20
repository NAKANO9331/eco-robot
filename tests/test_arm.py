"""語音指令 → 分類 → 手臂。前半不載模型；最後幾個會啟動手臂子程序 eco_robot.arm.server（假桌面＋乾跑手臂，約數秒）。
執行：.venv\\Scripts\\python.exe -m pytest"""
import sys
import time

import pytest
from test_fast import FakeRag

from eco_robot.paths import ROOT as R
from eco_robot.vision import handeye
from eco_robot.voice import arm_link, commands
from eco_robot.voice.chat import Assistant
from eco_robot.voice.commands import PICKABLE

ALL = list(PICKABLE)


@pytest.mark.parametrize("t,classes,q", [
    ("去撿鋁罐", ["metal"], 1), ("把紙杯撿起來", ["paper_container"], 1), ("把鋁箔包放進回收桶", ["paper_container"], 1),
    ("去撿玻璃瓶", ["glass"], 1), ("去撿報紙", ["paper"], 1), ("去撿三個寶特瓶", ["plastic"], 3),
    ("把寶特瓶和鋁罐撿起來", ["metal", "plastic"], 1), ("把罐子都放進回收桶", ["metal"], "all"),
    ("有幾個鋁罐就撿幾個", ["metal"], "all"), ("把桌上的東西分類", ALL, "all"), ("開始做垃圾分類", ALL, "all"),
    ("請幫我把桌上的垃圾分類好", ALL, "all"), ("幫我把可回收的東西撿起來", ALL, 1), ("把回收物全部撿起來", ALL, "all"),
    ("幫我回收塑膠", ["plastic"], "all"), ("請回收桌上的金屬", ["metal"], "all"), ("機器人幫我回收紙類吧", ["paper"], "all"),
    ("幫我回收兩個寶特瓶", ["plastic"], 2), ("幫我回收桌上所有可回收物", ALL, "all"),
    ("請回收所有的可回收物", ALL, "all")])
def test_pick_by_class(t, classes, q):
    c = commands.parse(t)
    assert c["intent"] == "pick_and_place" and sorted(c["classes"]) == sorted(classes) and c["quantity"] == q, c
    assert commands.valid(c)


@pytest.mark.parametrize("t", ["把衛生紙撿起來", "去撿廚餘", "把電池放進回收桶", "幫我撿錢包", "把杯子拿起來", "把玻璃杯撿起來"])
def test_not_pickable(t):
    assert commands.parse(t)["intent"] == "unsupported"


@pytest.mark.parametrize("t", ["垃圾分類分幾類", "紙杯可以回收嗎", "鋁罐要壓扁嗎", "介紹一下垃圾分類", "垃圾分類",
                               "鋁箔包要怎麼分類", "為什麼要做垃圾分類", "不要把鋁罐撿起來", "回收塑膠要洗嗎", "幫我回收塑膠嗎", "回收塑膠"])
def test_class_words_not_command(t):
    assert commands.parse(t)["intent"] == "none"


def test_describe():
    assert commands.describe(commands.parse("去撿兩個寶特瓶")) == "我要撿起兩個寶特瓶，放到塑膠類回收桶，對嗎？"
    assert "各自的回收桶" in commands.describe(commands.parse("把桌上的東西分類"))


def test_invalid_rejected():
    c = commands.parse("去撿鋁罐")
    assert not commands.valid(dict(c, classes=["general"])) and not commands.valid(dict(c, classes=[]))


class FakeArm:
    alive, busy = True, False

    def __init__(self):
        self.got, self.q = [], []

    def send(self, c):
        self.got.append(c); return True

    def scan(self):
        return [dict(cls="plastic", zh="塑膠類", conf=.9, pickable=True), dict(cls="general", zh="一般垃圾", conf=.8, pickable=False)]

    def notices(self):
        out, self.q = self.q, []
        return out


@pytest.fixture
def armbot(tmp_path):
    said = []
    b = Assistant(FakeRag(), lambda t: said.append(t) or True, log=tmp_path / "cmd.log", arm=FakeArm())
    b.said = said
    return b


def test_confirm_then_arm_gets_classes(armbot):
    assert armbot.handle("去撿鋁罐")[0] == "command" and armbot.arm.got == []
    assert armbot.handle("對")[0] == "command_sent"
    assert armbot.arm.got[0]["classes"] == ["metal"] and "開始動作" in armbot.said[-1]


def test_cancel_never_reaches_arm(armbot):
    armbot.handle("把桌上的東西分類"); armbot.handle("不要")
    assert armbot.arm.got == []


def test_stop_reaches_arm(armbot):
    armbot.handle("停止")
    assert armbot.arm.got[0]["intent"] == "stop"


@pytest.mark.parametrize("t", ["看看桌上有什麼", "可以看看現在桌上有什麼垃圾嗎?", "看看現在桌子上有什麼。", "幫我看一下桌面上有哪些東西",
                               "機器人看看桌上", "桌上有什麼", "現在桌子上有什麼東西呢", "你可以檢查一下桌上有沒有垃圾嗎",
                               "你現在看得到桌上有什麼垃圾嗎?", "你看得到桌上有什麼嗎", "桌上現在有哪些垃圾", "現在桌上有東西嗎",
                               "可以幫我看一下桌上有哪些可回收物嗎", "桌子上面有幾個積木", "你能看到桌面上的東西嗎"])
def test_scan_phrases(t):
    assert commands.parse(t)["intent"] == "scan", t


@pytest.mark.parametrize("t", ["桌上的寶特瓶要回收嗎", "看看寶特瓶要怎麼回收", "桌子可以回收嗎", "桌上有什麼垃圾要怎麼分類",
                               "桌上的鋁罐算哪一類", "舊桌子要怎麼丟", "桌上的垃圾可以幫我撿起來嗎", "看看這個瓶子能不能回收"])
def test_not_scan(t):
    assert commands.parse(t)["intent"] != "scan", t


def test_scan_speaks_classes(armbot):
    assert armbot.handle("看看桌上有什麼")[0] == "scan"
    assert armbot.said[-1] == "桌上有一個塑膠類、一個一般垃圾。其中可回收、我能撿的有一個。"


def test_announce(armbot):
    armbot.arm.q = ["撿好了，一個金屬類已經放進回收桶。"]
    armbot.announce()
    assert armbot.said == ["撿好了，一個金屬類已經放進回收桶。"]


def test_describe_scan_unsure():
    objs = [dict(cls="metal", zh="金屬類", conf=.9, sure=True, pickable=True), dict(cls="plastic", zh="塑膠類", conf=.4, sure=False, pickable=False)]
    assert arm_link.describe_scan(objs) == "桌上有一個金屬類。其中可回收、我能撿的有一個。另外有一樣我看不清楚，不會去撿。"
    assert arm_link.describe_scan(objs[1:]) == "桌上好像有一樣東西，但我看不清楚是什麼，不會去撿。"


def test_describe_done():
    assert arm_link.describe_done(dict(reason="clear", picked={"plastic": 2}, left=0)) == "撿好了，兩個塑膠類已經放進回收桶。"
    assert arm_link.describe_done(dict(reason="clear", picked={}, left=0)) == "桌上沒有找到要撿的東西。"
    assert "停下前" in arm_link.describe_done(dict(reason="stopped", picked={"metal": 1}, left=1))


# ---------------------------------------------------------------- 實際啟動手臂程式（假桌面、乾跑）
needs_sorter = pytest.mark.arm  # 會啟動手臂子程序（eco_robot.arm.server，假桌面＋乾跑），每個數秒


@pytest.fixture(scope="module")
def link():
    lk = arm_link.ArmLink("sim", extra=["--dry-sleep", "0.01", "--objects", "plastic*2,metal,paper_container,general,food_waste"])
    yield lk
    lk.close()


@needs_sorter
def test_server_scan_and_sort(link, tmp_path):
    said = []
    b = Assistant(FakeRag(), lambda t: said.append(t) or True, log=tmp_path / "cmd.log", arm=link)
    assert b.handle("看看桌上有什麼")[0] == "scan"
    assert said[-1] == "桌上有兩個塑膠類、一個金屬類、一個紙容器、一個一般垃圾、一個廚餘。其中可回收、我能撿的有四個。"
    b.handle("去撿全部的寶特瓶"); b.handle("對"); link.wait_idle(); b.announce()
    assert said[-1] == "撿好了，兩個塑膠類已經放進回收桶。"
    b.handle("去撿寶特瓶"); b.handle("對"); link.wait_idle(); b.announce()
    assert said[-1] == "桌上沒有找到要撿的東西。"  # 塑膠類已經撿完
    b.handle("把桌上的東西分類"); b.handle("對"); link.wait_idle(); b.announce()
    assert said[-1] in ("撿好了，一個金屬類、一個紙容器已經放進回收桶。", "撿好了，一個紙容器、一個金屬類已經放進回收桶。")  # 一般垃圾、廚餘不撿；由近到遠撿，順序不限
    b.handle("看看桌上有什麼")
    assert said[-1] == "桌上有一個一般垃圾、一個廚餘。這些我都不能撿。"


# ---------------------------------------------------------------- Hand-eye 相機偵測（假畫面＋乾跑 WLKATA）
@pytest.fixture(scope="module")
def handeye_link(tmp_path_factory):
    import subprocess
    folder = tmp_path_factory.mktemp("handeye_frames")
    subprocess.run([sys.executable, "-m", "eco_robot.vision.handeye", "--make-synthetic", str(folder)], cwd=str(R), check=True,
                   capture_output=True, env=dict(__import__("os").environ, PYTHONUTF8="1"))
    lk = arm_link.ArmLink("dry", extra=["--detector", "color", "--source", str(folder), "--dry-sleep", "0.05", "--settle", "0"])
    yield lk
    lk.close()


@needs_sorter
def test_handeye_camera_flow(handeye_link, tmp_path):
    """紅＝塑膠、綠＝紙、藍＝金屬（config/handeye.json）。假畫面上有紅 2、綠 1、藍 1。"""
    said = []
    b = Assistant(FakeRag(), lambda t: said.append(t) or True, log=tmp_path / "cmd.log", arm=handeye_link)
    b.handle("看看桌上有什麼")
    assert said[-1] == "桌上有兩個塑膠類、一個紙類、一個金屬類。其中可回收、我能撿的有四個。"
    b.handle("去撿寶特瓶"); b.handle("對"); handeye_link.wait_idle(); b.announce()
    assert said[-1] == "撿好了，一個塑膠類已經放進回收桶。"
    b.handle("把桌上的東西分類"); b.handle("對")
    time.sleep(0.4)
    assert b.handle("停止")[0] == "stop"
    handeye_link.wait_idle(); b.announce()
    assert said[-1] == "已停止。" or said[-1].startswith("停下前已經放好了")
    b.handle("看看桌上有什麼")
    assert "可回收、我能撿的" in said[-1]  # 停下後剩下的還在桌上


# ---------------------------------------------------------------- 圖片積木（假畫面＋參考圖＋乾跑 WLKATA）
@pytest.fixture(scope="module")
def block_link(tmp_path_factory):
    import subprocess
    folder = tmp_path_factory.mktemp("block_frames")
    subprocess.run([sys.executable, "-m", "eco_robot.vision.blocks", "--make-synthetic", str(folder)], cwd=str(R), check=True,
                   capture_output=True, env=dict(__import__("os").environ, PYTHONUTF8="1"))
    lk = arm_link.ArmLink("dry", extra=["--detector", "block", "--source", str(folder), "--block-refs", str(folder / "refs"),
                                        "--dry-sleep", "0.02", "--settle", "0"])
    yield lk
    lk.close()


@needs_sorter
def test_picture_block_flow(block_link, tmp_path):
    """假畫面：寶特瓶、鋁罐、鋁箔包、玻璃瓶、報紙、衛生紙的圖片各貼在一塊積木上（vision.blocks.SYN_PICTURES）。"""
    said = []
    b = Assistant(FakeRag(), lambda t: said.append(t) or True, log=tmp_path / "cmd.log", arm=block_link)
    zones = handeye.load_config()["drop_zones"]                   # 能撿的類別看現場有哪些放置點
    can = [c for c in ("plastic", "metal", "paper_container", "glass", "paper") if c in zones]
    b.handle("看看桌上有什麼")
    for t in ("一個塑膠類（寶特瓶）", "一個金屬類（鋁罐）", "一個紙容器（鋁箔包）", "一個玻璃類（玻璃瓶）", "一個紙類（報紙）", "一個一般垃圾（衛生紙）",
              "其中可回收、我能撿的有%s個" % arm_link.n_zh(len(can))):
        assert t in said[-1], said[-1]
    if "glass" in zones:
        b.handle("去撿玻璃瓶"); b.handle("對"); block_link.wait_idle(300); b.announce()
        assert said[-1] == "撿好了，一個玻璃類已經放進回收桶。"
    # 假畫面 1280×720、每撿一個都重拍定位，整批分類要 1 分鐘以上（預設等 60 秒不夠）
    b.handle("把桌上的東西分類"); b.handle("對"); block_link.wait_idle(300); b.announce()
    zh = {"plastic": "塑膠類", "metal": "金屬類", "paper_container": "紙容器", "paper": "紙類"}
    assert said[-1].startswith("撿好了，") and all(zh[c] in said[-1] for c in can if c in zh), said[-1]
    b.handle("看看桌上有什麼")
    left = ["一個一般垃圾（衛生紙）"] + ([] if "glass" in zones else ["一個玻璃類（玻璃瓶）"])
    assert said[-1].endswith("這些我都不能撿。") and all(t in said[-1] for t in left), said[-1]


def test_drop_cells_fill_in_order():
    """同一類有好幾格：相機看到有積木的格子跳過，乾跑放過的也記住；都滿了回報 ArmError（換下一個物體）。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    cfg = dict(handeye.load_config(), drop_cells={"plastic": [[150.0, -130.0], [190.0, -120.0]]})
    d = server.WlkataDriver(server.Control(), SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
    z = cfg["drop_zones"]["plastic"][2]
    assert d.drop_for("plastic") == (150.0, -130.0, z)
    assert d.drop_for("plastic", occupied=[[152.0, -128.0, 85.0]]) == (190.0, -120.0, z)   # 第 1 格有積木
    d.placed.append((190.0, -120.0))
    with pytest.raises(server.ArmError):
        d.drop_for("plastic", occupied=[[150.0, -130.0, 85.0]])
    assert d.drop_for("metal") == tuple(cfg["drop_cells"].get("metal", [cfg["drop_zones"]["metal"][:2]])[0]) + (cfg["drop_zones"]["metal"][2],)


def test_check_drop_asks_to_refine_crooked_block():
    """放下後相機看到的積木：在格子裡且角度對 → 不修正；偏太多或歪太多 → 回傳那塊重夾。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    cfg = dict(handeye.load_config(), effector="gripper", drop_yaw=0.0)
    d = server.WlkataDriver(server.Control(), SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
    d.arm.dry_run = False                                   # 只測判斷，不動手臂
    d.last_drop = (150.0, -130.0, 65.0)
    o = {"raw": "Red"}
    ok = {"raw": "Red", "robot_mm": [152.0, -128.0, 85.0], "yaw_deg": 4.0}
    assert d.check_drop(o, [ok])[0] is None
    far = dict(ok, robot_mm=[160.0, -130.0, 85.0])
    turned = dict(ok, yaw_deg=80.0 - 50.0)                 # 差 30°，超過 yaw_deg 25
    assert d.check_drop(o, [far])[0] is far and d.check_drop(o, [turned])[0] is turned
    other = dict(far, raw="Blue")                           # 名字不同，但在格子中心 12 mm 內：當成同一塊（換了光線認成別的）
    assert d.check_drop(o, [other])[0] is other
    away = dict(other, robot_mm=[170.0, -130.0, 85.0])      # 名字不同、又離格子 20 mm：不是它
    b, msg = d.check_drop(o, [away])
    assert b is None and "沒看到" in msg


def test_sort_once_retries_block_left_in_place(monkeypatch):
    """只看一次就連續撿：放下後拍照，積木還在原處＝沒夾到，用新位置再夾一次；不再報成已放好（2026-12-17 實機）。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    events = []
    monkeypatch.setattr(server, "emit", lambda **kw: events.append(kw))
    red = {"cls": "plastic", "zh": "塑膠類", "raw": "Red", "conf": 1.0, "robot_mm": [150.0, -70.0, 85.0], "yaw_deg": 10.0, "suction": {}}
    blue = {"cls": "metal", "zh": "金屬類", "raw": "Blue", "conf": 1.0, "robot_mm": [200.0, 20.0, 85.0], "yaw_deg": 0.0, "suction": {}}
    pushed = dict(red, robot_mm=[152.0, -60.0, 85.0])
    looks = iter([[red, blue], [pushed, blue], [blue], [], []])

    class Scene:
        outside = []

        def refresh(self):
            pass

        def observe(self, driver):
            return next(looks)

        def picked(self, o):
            pass

    calls = []
    cfg = dict(handeye.load_config(), effector="gripper")
    ctl = server.Control()
    d = server.WlkataDriver(ctl, SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
    d.arm.dry_run = False                                   # 只測流程：pick_place 換成記錄，不動手臂
    d.pick_place = lambda o, t: (calls.append(list(t)), d.placed.append(t[:2]))
    d.check_drop = lambda o, seen: (None, "")
    d.park = lambda: None
    s = server.Server.__new__(server.Server)
    s.a, s.ctl, s.driver, s.scene, s.allowed = SimpleNamespace(min_conf=0.5), ctl, d, Scene(), d.allowed
    s.sort_once({"classes": ["plastic", "metal"], "quantity": "all"})
    assert calls == [[150.0, -70.0, 85.0], [152.0, -60.0, 85.0], [200.0, 20.0, 85.0]]
    assert [e["event"] for e in events if e["event"] in ("missed", "placed")] == ["missed", "placed", "placed"]
    assert events[-1]["picked"] == {"plastic": 1, "metal": 1} and events[-1]["reason"] == "clear"


def test_sort_stops_when_camera_moved(monkeypatch):
    """相機被碰動（畫面和標定時對不起來）：不撿，回報 camera_moved，語音說清楚原因。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    from eco_robot.voice.arm_link import CAMERA_MOVED, describe_done
    events = []
    monkeypatch.setattr(server, "emit", lambda **kw: events.append(kw))

    class Scene:
        outside = []

        def refresh(self):
            pass

        def observe(self, driver):
            raise server.CameraMoved("相機畫面比標定時偏了 30 像素")

    calls = []
    ctl = server.Control()
    d = server.WlkataDriver(ctl, SimpleNamespace(port=None, dry=True, dry_sleep=0), dict(handeye.load_config(), effector="gripper"))
    d.pick_place = lambda o, t: calls.append(t)
    d.park = lambda: None
    s = server.Server.__new__(server.Server)
    s.a, s.ctl, s.driver, s.scene, s.allowed = SimpleNamespace(min_conf=0.5), ctl, d, Scene(), d.allowed
    s.sort_once({"classes": ["plastic"], "quantity": "all"})
    assert not calls and events[-1]["reason"] == "camera_moved" and "30 像素" in events[-1]["note"]
    assert describe_done(events[-1]) == CAMERA_MOVED


def test_verify_photo_is_quick_and_falls_back_to_park(monkeypatch):
    """放下後確認：只拍一張（quick）；設了確認姿勢但看不到放下的積木（被手臂擋住），回停靠點重拍。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    monkeypatch.setattr(server, "emit", lambda **kw: None)
    seen = []

    class Scene:
        outside = []

        def observe(self, driver, quick=False, at=None):
            seen.append((quick, at))
            self.outside = [] if at is not None else [{"raw": "Red", "robot_mm": [150.0, -130.0, 85.0], "yaw_deg": 0.0}]
            return []

    ctl = server.Control()
    cfg = dict(handeye.load_config(), effector="gripper", drop_yaw=0.0)
    cfg["gripper"] = dict(cfg["gripper"], verify=dict(cfg["gripper"]["verify"], pose=[150.0, 0.0, 140.0]))
    d = server.WlkataDriver(ctl, SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
    d.arm.dry_run = False                                   # 只測判斷，不動手臂
    d.last_drop = (150.0, -130.0, 65.0)
    s = server.Server.__new__(server.Server)
    s.a, s.ctl, s.driver, s.scene, s.allowed = SimpleNamespace(min_conf=0.5), ctl, d, Scene(), d.allowed
    assert s.verify_drop({"raw": "Red", "cls": "plastic", "zh": "塑膠類"}, (200.0, 0.0, 85.0)) is None
    assert seen == [(True, [150.0, 0.0, 140.0]), (True, None)]


def test_camera_scene_quick_takes_one_shot():
    import numpy as np

    from eco_robot.arm import server
    reads = []

    class Src:
        def read_avg(self, n):
            reads.append(n)
            return np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4))

    class Drv:
        def park(self):
            pass

        def sleep(self, s):
            reads.append(("sleep", s))

    sc = server.CameraScene("handeye", Src(), lambda c, d: ([], np.zeros((4, 4, 3), np.uint8)), 1.0, 5, dry=True)
    sc.settle_quick = 0.3
    sc.observe(Drv(), quick=True)
    assert reads == [("sleep", 0.3), 5]


def test_drop_aim_uses_own_cell_correction():
    """放置補償：量過的格子反方向補（位置、角度）；沒量過的格子不補。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    cfg = dict(handeye.load_config(), effector="gripper", drop_yaw=0.6,
               drop_correction={"cells": [[96.3, 128.2, 7.5, 0.5, 2]], "yaw": 10.0})
    d = server.WlkataDriver(server.Control(), SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
    aimed, yaw, corr = d.aim((96.3, 128.2, 60.0))
    assert aimed == pytest.approx((88.8, 127.7, 60.0)) and yaw == pytest.approx(-9.4) and corr == (7.5, 0.5, 10.0)
    aimed, _, corr = d.aim((146.5, 129.4, 60.0))
    assert aimed == (146.5, 129.4, 60.0) and corr[:2] == (0.0, 0.0)


def test_drop_correction_adds_back_used_correction():
    """補償後還剩的誤差 + 已經補的量 = 那格真正的偏差。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("drop_correction", R / "scripts" / "calibration" / "handeye" / "drop_correction.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    recs = [dict(drop=[96.3, 128.2, 60], err_xy=[7.0, 0.4], err_yaw=10.0),
            dict(drop=[96.3, 128.2, 60], corr=[7.0, 0.4, 10.0], err_xy=[0.6, 0.0], err_yaw=1.0)]
    cells, yaw = m.solve(recs, {"paper_container": [[96.3, 128.2]]})
    assert cells[0][:2] == [96.3, 128.2] and cells[0][2] == pytest.approx(7.3) and cells[0][4] == 2
    assert yaw == pytest.approx(10.5)


def test_sort_once_picks_block_recognised_on_second_look_and_reports_unsure(monkeypatch):
    """第一次看不清楚（信心 < 0.5）的積木：撿完其他的再看一次，認得出來就再撿；
    到最後都看不清楚的要回報（2026-12-20 實機：鋁箔包沒撿就報撿完了）。"""
    from types import SimpleNamespace

    from eco_robot.arm import server
    from eco_robot.voice.arm_link import describe_done
    events = []
    monkeypatch.setattr(server, "emit", lambda **kw: events.append(kw))
    blue = {"cls": "metal", "zh": "金屬類", "raw": "Blue", "conf": 0.9, "robot_mm": [200.0, 20.0, 85.0], "yaw_deg": 0.0, "suction": {}}
    carton = {"cls": "paper_container", "zh": "紙容器", "raw": "鋁箔包", "conf": 0.49, "robot_mm": [180.0, 10.0, 85.0], "yaw_deg": 0.0, "suction": {}}
    seen_ok = dict(carton, conf=0.8)
    other = dict(carton, raw="?", conf=0.45, robot_mm=[230.0, -60.0, 85.0])

    def run(looks_list):
        events.clear()
        looks = iter(looks_list)

        class Scene:
            outside = []

            def refresh(self):
                pass

            def observe(self, driver):
                return next(looks)

            def picked(self, o):
                pass

        calls = []
        cfg = dict(handeye.load_config(), effector="gripper")
        ctl = server.Control()
        d = server.WlkataDriver(ctl, SimpleNamespace(port=None, dry=True, dry_sleep=0), cfg)
        d.arm.dry_run = False
        d.pick_place = lambda o, t: (calls.append(list(t)), d.placed.append(t[:2]))
        d.check_drop = lambda o, seen: (None, "")
        d.park = lambda: None
        s = server.Server.__new__(server.Server)
        s.a, s.ctl, s.driver, s.scene, s.allowed = SimpleNamespace(min_conf=0.5), ctl, d, Scene(), d.allowed
        s.sort_once({"classes": ["metal", "paper_container"], "quantity": "all"})
        return calls

    # 第一輪只撿藍的；再看一次鋁箔包認得出來 → 第二輪撿它
    calls = run([[blue, carton], [carton], [seen_ok], [], []])   # 起始、放藍後確認、第一輪後再看、放鋁箔包後確認、第二輪後
    assert calls == [[200.0, 20.0, 85.0], [180.0, 10.0, 85.0]]
    assert events[-1]["picked"] == {"metal": 1, "paper_container": 1} and events[-1]["unsure"] == 0
    # 一直看不清楚：不撿，最後回報 1 塊看不清楚，語音要說
    calls = run([[blue, other], [other], [other]])
    assert calls == [[200.0, 20.0, 85.0]] and events[-1]["unsure"] == 1
    assert "看不清楚" in describe_done(events[-1])
