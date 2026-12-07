# TASK-60: alvarobartt/grok-2-tokenizer against xAI release ranks, byte-pair merged here by rank.
import json,os,random,sys
import regex
from tokenizers import Tokenizer
sys.path.insert(0,sys.argv[3])
import check_tokenizer as ct
x=json.load(open(sys.argv[1])); hf=Tokenizer.from_file(sys.argv[2])
ranks={bytes(t["bytes"]):t["token"] for t in x["regular_tokens"]}
sp={bytes(t["bytes"]).decode():t["token"] for t in x["special_tokens"]}
assert {t.content:i for i,t in hf.get_added_tokens_decoder().items()}==sp
pat=regex.compile(r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
sre=regex.compile("("+"|".join(regex.escape(s) for s in sorted(sp,key=len,reverse=True))+")")
def bpe(b):
    if b in ranks: return [ranks[b]]
    p=[bytes([c]) for c in b]
    while len(p)>1:
        r,i=min((ranks.get(p[i]+p[i+1],1<<30),i) for i in range(len(p)-1))
        if r==1<<30: break
        p[i:i+2]=[p[i]+p[i+1]]
    return [ranks[q] for q in p]
def enc(t):
    out=[]
    for part in sre.split(t):
        if part in sp: out.append(sp[part])
        else:
            for w in pat.findall(part): out+=bpe(w.encode())
    return out
rng=random.Random(30)
texts=ct.golden_prompts()+ct.EDGE+["".join(rng.choice(ct.POOL) for _ in range(rng.randint(1,40))) for _ in range(500)]+list(sp)
texts+=[open(f).read() for f in sys.argv[4:]]
bad=[t for t in texts if enc(t)!=hf.encode(t).ids]
print(len(texts)-len(bad),"of",len(texts),"texts the same under xAI ranks",[b[:60] for b in bad[:5]])
