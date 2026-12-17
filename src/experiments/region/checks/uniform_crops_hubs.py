import json, collections, numpy as np, sys
sys.path.insert(0,'src/experiments/coverage')
from coverage_diag_vis import FR, sees, S
D={r['id']:r for r in json.load(open('results/coverage/coverage_diag.json'))['instrucoes']}
R={}
for l in open('results/region/respostas_regioes.jsonl'):
    r=json.loads(l)
    if 'k' in r and r['k'].startswith('rrr|'): R[r['k']]=r
fc=collections.Counter(); rc=collections.Counter(); hits=collections.Counter(); n=0
TOP={5,8,11,1,3}  # linha de cima da 3x3 e metade de cima da 2x2
for iid,d in D.items():
    xy=S[d['spot']]['xy'][:2]; seen=set(); hitreg=None
    for k,r in R.items():
        if not k.startswith(f'rrr|{iid}|'): continue
        for j in list(np.argsort(-np.array(r['score'])))[:10]:
            fi,rg=r['frames'][j],r['regioes'][j]; seen.add(fi); rc[rg]+=1; n+=1
            if hitreg is None and FR[fi]['day']==d['goal_day'] and sees(FR[fi],xy): hitreg=rg
    for f in seen: fc[f]+=1
    if hitreg is not None: hits['topo' if hitreg in TOP else ('inteira' if hitreg==0 else 'baixo/meio')]+=1
print('regiões no top10 (todas as instruções):', sorted(rc.items()), 'n',n)
print('quadros mais frequentes nos top10 (em quantas instruções):', fc.most_common(8))
print('região do primeiro quadro que vê o alvo, nos acertos:', dict(hits))
import cv2
# r10 só com regiões que não são do topo; e uniformidade das regiões 'topo' que acertaram
honest=0; viaTop=[]
for iid,d in D.items():
    xy=S[d['spot']]['xy'][:2]; ok=False; top=False
    for k,r in R.items():
        if not k.startswith(f'rrr|{iid}|'): continue
        for j in list(np.argsort(-np.array(r['score'])))[:10]:
            fi,rg=r['frames'][j],r['regioes'][j]
            if FR[fi]['day']==d['goal_day'] and sees(FR[fi],xy):
                if rg in TOP: top=True
                else: ok=True
    honest+=ok
    if top and not ok: viaTop.append(iid)
print('r10 contando só acertos por regiões fora do topo:', honest, '| só por região do topo:', len(viaTop), viaTop)
g={x['id']:x for x in json.load(open('results/region/goals_C8_max.json'))}
g6={x['id']:x for x in json.load(open('results/region/goals_C6S.json'))}
print('dessas, meta certa na C8:', [i for i in viaTop if g[i]['meta_ok']], '| meta certa na C6:', [i for i in viaTop if g6[i]['meta_ok']])
def std_reg(fi,rg):
    im=cv2.imread(f'/home/claude/nara_sim/data/W1/merged_d1-3/{fi:04d}.png',0); h,w=im.shape
    sw,sh=w/3,h/3; B={5:(0,0),8:(1,0),11:(2,0)}
    if rg in B: i,j=B[rg]; c=im[int(j*sh):int((j+1)*sh), int(i*sw):int((i+1)*sw)]; return round(float(c.std()),1)
print('desvio-padrão de cinza da região 8 em quadros-hub:', [(f,std_reg(f,8)) for f in (616,638,709,776,601)])
