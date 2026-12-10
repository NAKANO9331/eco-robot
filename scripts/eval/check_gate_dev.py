"""相關度門檻在開發題上的檢查（不載 LLM）：v1–v4 該回答／該反問的題不可被擋；chat_dev 的閒聊擋下多少。
用法：python scripts/eval/check_gate_dev.py"""
import json, sys
from eco_robot.rag import engine
from eco_robot.rag.engine import Rag
rag = Rag(llm=False)
blocked, n, chat, other = [], 0, [], []
for f in ["questions.jsonl", "questions_v2.jsonl", "questions_v3.jsonl", "questions_v4.jsonl", "chat_dev.jsonl"]:
    for l in open("eval/questions/" + f, encoding="utf-8"):
        x = json.loads(l)
        r = rag.ask(x["q"], generate=False)
        gated = r.text == engine.OFFTOPIC
        if x["type"] != "refuse":
            n += 1
            if gated: blocked.append((f, x["q"], x["type"]))
        elif x.get("cat") == "chat": chat.append((gated, x["q"]))
        else: other.append(gated)
print("answer/ask_county gated: %d/%d" % (len(blocked), n), blocked)
print("dev chat gated: %d/%d" % (sum(g for g, _ in chat), len(chat)))
print("  not gated:", [q for g, q in chat if not g])
print("old refuse gated: %d/%d" % (sum(other), len(other)))
