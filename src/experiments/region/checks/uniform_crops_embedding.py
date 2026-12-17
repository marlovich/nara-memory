import json, sys, numpy as np, cv2
sys.path.insert(0,'src/experiments/coverage'); from coverage_diag_vis import visible_frames, FR
def boxes(w,h):
    B=[(0,0,w,h)]
    for n in (2,3):
        sw,sh=w/n,h/n
        for i in range(n):
            for j in range(n): B.append((int(i*sw),int(j*sh),int((i+1)*sw),int((j+1)*sh)))
    return B
U=np.zeros((len(FR),14),bool)
for k,f in enumerate(FR):
    im=cv2.imread(f"/home/claude/nara_sim/data/W1/merged_d1-3/{f['id']:04d}.png",0); h,w=im.shape
    for r,(x0,y0,x1,y1) in enumerate(boxes(w,h)): U[k,r]=im[y0:y1,x0:x1].std()<3
print('regiões quase uniformes:',int(U.sum()),'de',U.size,'| por índice:',U.sum(0).tolist())
V={}
for l in open('results/region/respostas_regioes.jsonl'):
    r=json.loads(l)
    if r.get('k','').startswith('rvl|'): V[r['k'][4:]]=r
cov=json.load(open('results/coverage/coverage_diag.json'))['instrucoes']
res={'inteiro':[], 'regioes':[], 'regioes_sem_uniformes':[]}; miss=0
for r in cov:
    q=r.get('llm_target') or r['target']
    if q not in V: miss+=1; continue
    v=V[q]; I=np.array(v['inteiro']); N=np.array(v['nota']); G=np.array(v['regiao'])
    Nf=np.where(U[np.arange(len(FR)),G], I, N)
    vis=set(visible_frames(r)); cand=[k for k,f in enumerate(FR) if f['day']==r['goal_day']]
    for name,sc in (('inteiro',I),('regioes',N),('regioes_sem_uniformes',Nf)):
        order=sorted(cand,key=lambda k:-sc[k]); res[name].append(min(order.index(k) for k in vis))
print('instruções sem lista rvl:',miss)
for k,v in res.items():
    v=np.array(v); print(f'{k:24s} alvo nos 10: {int((v<10).sum())}  nos 50: {int((v<50).sum())}  mediana {np.median(v):.0f}  (n={len(v)})')
a=np.array(res['inteiro'])<50; b=np.array(res['regioes_sem_uniformes'])<50
print('top50, sem uniformes vs inteiro: melhores',int((b&~a).sum()),'piores',int((a&~b).sum()))
from math import comb
a=np.array(res['inteiro'])<10; b=np.array(res['regioes_sem_uniformes'])<10
bb,cc=int((b&~a).sum()),int((a&~b).sum()); n=bb+cc
print('top10 sem uniformes vs inteiro:',bb,cc,'p=',round(min(1,2*sum(comb(n,i) for i in range(min(bb,cc)+1))/2**n),3))
