import json,difflib,collections,sys
tg=set()
for l in open('/work/work/is21/test-clean.biasing_100.tsv',encoding='utf8'):
    u,t,r,_=l.rstrip('\n').split('\t'); tg|=set(json.loads(r))
for run in sys.argv[1:]:
    c=collections.Counter(); ex=collections.defaultdict(list)
    for l in open(f'/work/plus/runs/eval/{run}/preds.json'):
        d=json.loads(l); r=d['text'].split(); h=d['pred_text'].split()
        for op,i1,i2,j1,j2 in difflib.SequenceMatcher(None,r,h,autojunk=False).get_opcodes():
            if op=='equal': continue
            hw=[w for w in h[j1:j2] if w in tg and w not in r]
            if not hw: continue
            rw=r[i1:i2]; g="".join(rw).replace("'",""); 
            for w in hw:
                v=w.replace("'","")
                if not rw: k='insertion (no greedy word replaced)'
                elif g==v: k='same word, apostrophe only'
                elif g.startswith(v) or v.startswith(g): k='prefix/inflection variant'
                else: k='other substitution'
                c[k]+=1; 
                if len(ex[k])<4: ex[k].append((' '.join(rw),w))
    print(run,sum(c.values()))
    for k,v in c.most_common(): print('  ',v,k,ex[k])
