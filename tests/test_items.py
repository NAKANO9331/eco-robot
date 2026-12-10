"""物品詞典、★安全規則、串流不可悄悄略過句子（不載入任何模型）。
執行：.venv\\Scripts\\python.exe -m pytest"""
import json
import types

import pytest

from eco_robot.paths import ROOT as R
from eco_robot.rag import items, safety
from eco_robot.rag.engine import PLACES

CORPUS = R / "data/processed/corpus.jsonl"
need_corpus = pytest.mark.skipif(not CORPUS.exists(), reason="語料不在倉庫中，需先跑 scripts/data/build_corpus.py")


@pytest.fixture(scope="module")
def vocab():
    docs = [d for d in map(json.loads, CORPUS.read_text(encoding="utf-8").splitlines()) if d["index"]]
    return items.build_vocab(docs)


@need_corpus
@pytest.mark.parametrize("q,want", [
    ("塑膠臉盆可以回收嗎", "塑膠臉盆"), ("高雄的粽葉要丟哪裡", "粽葉"), ("臺北市的吹風機哪天回收", "吹風機"),
    ("彰化的舊電風扇可以給清潔隊嗎", "電風扇"), ("冰淇淋的紙盒算紙容器嗎", "紙盒"), ("新竹市的鏡子能回收嗎", "鏡子"),
    ("彰化拜拜的香灰怎麼處理", "香灰"), ("燈管破了可以直接丟垃圾桶嗎", "燈管")])
def test_find_item(vocab, q, want):
    assert want in items.find(q, vocab, PLACES)


@need_corpus
@pytest.mark.parametrize("q", ["新竹市的滑鼠可以回收嗎", "高雄的玻璃杯要怎麼處理", "臺中的水銀溫度計怎麼回收"])
def test_county_not_item(vocab, q):
    assert not set(items.find(q, vocab, PLACES)) & PLACES


@need_corpus
@pytest.mark.parametrize("q", ["回收日是禮拜幾", "清潔隊幾點收垃圾", "誰要負責推動環境教育"])
def test_no_item(vocab, q):
    assert items.find(q, vocab, PLACES) == []


def test_variants():
    assert {"臉盆", "塑膠盆"} <= items.variants(["塑膠臉盆"])
    assert "發泡塑膠" in items.variants(["保麗龍"])
    assert "陶瓷" in items.variants(["陶瓷碗"])
    assert not items.variants(["塑膠"])  # 只有材質詞不算物品


@pytest.mark.parametrize("q,body", [
    ("瓦斯鋼瓶用完可以給清潔隊嗎", "瓦斯鋼瓶排乾淨後，可以交給清潔隊回收。"),
    ("農藥瓶裡剩下的藥水怎麼辦", "剩下的藥水可以噴灑於農地。"),
    ("吃剩的藥可以沖馬桶嗎", "可以沖進馬桶。"),
    ("行動電源可以丟一般垃圾嗎", "行動電源可以丟一般垃圾。"),
    ("水銀溫度計打破了怎麼辦", "打破的水銀溫度計直接丟垃圾車。"),
    ("沒用完的噴霧罐怎麼辦", "可以戳洞把氣體放掉。"),
    ("廢食用油怎麼處理", "少量可以倒進水槽。")])
def test_safety_blocks(q, body):
    assert safety.violation(body, q)


@pytest.mark.parametrize("q,body", [
    ("瓦斯鋼瓶用完可以給清潔隊嗎", "瓦斯鋼瓶不在清潔隊回收範圍，要交給瓦斯行回收。"),
    ("農藥瓶要怎麼回收", "農藥空容器先洗三次，清洗液噴灑於農地，再交給清潔隊資源回收車。"),
    ("吃剩的藥可以沖馬桶嗎", "剩下的藥要丟一般垃圾，不要倒進馬桶。"),
    ("行動電源可以丟一般垃圾嗎", "不可以，行動電源要交給資源回收車。"),
    ("卡式瓦斯罐怎麼回收", "瓦斯罐用完後交給清潔隊資源回收車。"),
    ("乾電池怎麼回收", "乾電池要交給垃圾車旁的資源回收車。")])
def test_safety_allows_correct(q, body):
    assert safety.violation(body, q) == ""


def test_reminder_once():
    assert safety.reminders("鋰電池怎麼回收", "交給回收車。") and not safety.reminders("鋰電池怎麼回收", "電極要貼絕緣膠帶。")
    assert not safety.reminders("寶特瓶要去瓶蓋嗎", "要。")
    assert not any("馬桶" in t for t in safety.reminders("農藥瓶裡剩下的藥水怎麼辦", ""))  # 農藥的藥水不是吃的藥


# ---- 串流：假的 LLM，逐字吐出指定文字 ----
@pytest.fixture
def fake_rag(monkeypatch):
    if not CORPUS.exists():
        pytest.skip("語料不在倉庫中")
    out = {"text": ""}
    from eco_robot.rag.engine import Rag
    rag = Rag(llm=False, dense=False, rerank=False)
    rag.llm = types.SimpleNamespace(generate=lambda msgs, n: out["text"], stream=lambda msgs, n: iter(out["text"]))
    rag.out = out
    return rag


def test_stream_bad_later_sentence_not_silently_dropped(fake_rag):
    fake_rag.out["text"] = "寶特瓶要交給資源回收車。回收前要倒乾淨，大約99公升。\n來源：1"
    said = [t for t, _ in fake_rag.stream("寶特瓶要怎麼回收")]
    assert said[0].startswith("寶特瓶") and "不確定" in said[-1] and not any("99" in t for t in said)


def test_stream_last_sentence_without_period(fake_rag):
    fake_rag.out["text"] = "寶特瓶要交給資源回收車。回收前要倒乾淨\n來源：1"
    said = "".join(t for t, _ in fake_rag.stream("寶特瓶要怎麼回收"))
    assert "回收前要倒乾淨。" in said


def test_stream_appends_safety_reminder(fake_rag):
    fake_rag.out["text"] = "乾電池要交給資源回收車。\n來源：1"
    said = [t for t, _ in fake_rag.stream("乾電池要怎麼回收")]
    assert "絕緣膠帶" in said[-1]


def test_item_docs_only(fake_rag):
    """問題的物品在資料裡找得到時，交給模型的每一筆資料都要提到它。"""
    r = fake_rag.ask("新北的椰子殼怎麼丟", generate=False)
    assert r.kind == "answer" and r.sources and all(items.mentions(d, r.item_vs) for d in r.sources)
