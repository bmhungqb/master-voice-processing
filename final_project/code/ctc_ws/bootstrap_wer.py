import json,random
from kaldialign import edit_distance
def load(run,sub):
    out=[]
    for l in open(f'/work/plus/runs/eval/{run}/preds.json'):
        d=json.loads(l); r=d['text'].split(); h=d['pred_text'].split(); out.append((edit_distance(r,h)['total'],len(r)))
    return out
random.seed(0)
for sub in ('test-clean','test-other'):
    g=load(f'{sub}_N1000_guard_only',sub)
    for ref in ('base_default','base_tuned','greedy'):
        b=load(f'{sub}_N1000_{ref}',sub); n=len(g); diffs=[]
        for _ in range(1000):
            idx=[random.randrange(n) for _ in range(n)]
            W=sum(g[i][1] for i in idx); diffs.append(100*(sum(b[i][0] for i in idx)-sum(g[i][0] for i in idx))/W)
        diffs.sort(); print(f'{sub} WER({ref}) - WER(CTC-WS+): mean {sum(diffs)/1000:.2f}  95% CI [{diffs[25]:.2f}, {diffs[974]:.2f}]  utts={n}')
