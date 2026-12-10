"""語音指令 → 分類 → 手臂。前半不載模型；最後幾個會啟動手臂子程序 eco_robot.arm.server（假桌面＋乾跑手臂，約數秒）。
執行：.venv\\Scripts\\python.exe -m pytest"""
import sys
import time

import pytest
from test_fast import FakeRag

from eco_robot.paths import ROOT as R
from eco_robot.voice import arm_link, commands
from eco_robot.voice.chat import Assistant
from eco_robot.voice.commands import PICKABLE

ALL = list(PICKABLE)


@pytest.mark.parametrize("t,classes,q", [
    ("去撿鋁罐", ["metal"], 1), ("把紙杯撿起來", ["paper_container"], 1), ("把鋁箔包放進回收桶", ["paper_container"], 1),
    ("去撿玻璃瓶", ["glass"], 1), ("去撿報紙", ["paper"], 1), ("去撿三個寶特瓶", ["plastic"], 3),
    ("把寶特瓶和鋁罐撿起來", ["metal", "plastic"], 1), ("把罐子都放進回收桶", ["metal"], "all"),
    ("有幾個鋁罐就撿幾個", ["metal"], "all"), ("把桌上的東西分類", ALL, "all"), ("開始做垃圾分類", ALL, "all"),
    ("請幫我把桌上的垃圾分類好", ALL, "all"), ("幫我把可回收的東西撿起來", ALL, 1), ("把回收物全部撿起來", ALL, "all")])
def test_pick_by_class(t, classes, q):
    c = commands.parse(t)
    assert c["intent"] == "pick_and_place" and sorted(c["classes"]) == sorted(classes) and c["quantity"] == q, c
    assert commands.valid(c)


@pytest.mark.parametrize("t", ["把衛生紙撿起來", "去撿廚餘", "把電池放進回收桶", "幫我撿錢包", "把杯子拿起來", "把玻璃杯撿起來"])
def test_not_pickable(t):
    assert commands.parse(t)["intent"] == "unsupported"


@pytest.mark.parametrize("t", ["垃圾分類分幾類", "紙杯可以回收嗎", "鋁罐要壓扁嗎", "介紹一下垃圾分類", "垃圾分類",
                               "鋁箔包要怎麼分類", "為什麼要做垃圾分類", "不要把鋁罐撿起來"])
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
    assert said[-1] == "撿好了，一個金屬類、一個紙容器已經放進回收桶。"  # 一般垃圾、廚餘不撿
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
    b.handle("看看桌上有什麼")
    for t in ("一個塑膠類（寶特瓶）", "一個金屬類（鋁罐）", "一個紙容器（鋁箔包）", "一個玻璃類（玻璃瓶）", "一個紙類（報紙）", "一個一般垃圾（衛生紙）",
              "其中可回收、我能撿的有五個"):
        assert t in said[-1], said[-1]
    b.handle("去撿玻璃瓶"); b.handle("對"); block_link.wait_idle(); b.announce()
    assert said[-1] == "撿好了，一個玻璃類已經放進回收桶。"
    b.handle("把桌上的東西分類"); b.handle("對"); block_link.wait_idle(); b.announce()
    assert said[-1].startswith("撿好了，") and all(z in said[-1] for z in ("塑膠類", "金屬類", "紙容器", "紙類")), said[-1]
    b.handle("看看桌上有什麼")
    assert said[-1] == "桌上有一個一般垃圾（衛生紙）。這些我都不能撿。"
