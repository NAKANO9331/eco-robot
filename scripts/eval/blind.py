import json,random,hashlib,re
T=['generate','extract','simple_e4b','simple_12b']
R={t:{json.loads(l)['q']:json.loads(l) for l in open(f'eval/results/test4_llm_{t}.jsonl', encoding="utf-8")} for t in T}
Q=[json.loads(l) for l in open('eval/questions/questions_v4.jsonl', encoding="utf-8")]
D=[json.loads(l) for l in open('data/processed/corpus.jsonl', encoding="utf-8")]
rng=random.Random(int(hashlib.sha256(b'v4blind').hexdigest()[:8],16));key=[];out=[]
for i,x in enumerate(Q):
    if x['type']!='answer': continue
    g={}
    for t in T: g.setdefault(R[t][x['q']]['text'] if R[t][x['q']]['pred']=='answer' else '（拒答）' if R[t][x['q']]['pred']=='refuse' else '（反問）',[]).append(t)
    it=list(g.items());rng.shuffle(it)
    d=[d for d in D if d['index'] and d['county']==x['county'] and re.search(x['gold'],d['text'])]
    m=re.search(x['gold'],d[0]['text']);a=max(0,m.start()-60)
    out.append('\n#%d %s%s\n  原文(%d筆): %s'%(i,'★' if x.get('safety') else '',x['q'],len(d),d[0]['text'][a:m.end()+130].replace('\n',' ')))
    for k,(txt,ts) in enumerate(it): out.append('  %s. %s'%('ABCD'[k],txt[:300]));key.append(dict(i=i,k='ABCD'[k],ts=ts))
open('eval/results/v4_blind.txt','w', encoding="utf-8", newline="\n").write('\n'.join(out));json.dump(key,open('eval/results/v4_key.json','w', encoding="utf-8", newline="\n"))
