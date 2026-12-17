import json, sys, numpy as np, cv2
sys.path.insert(0, 'src/experiments/coverage'); sys.path.insert(0, 'src/experiments/region')
from coverage_diag_vis import FR, sees, S
exec(open('src/experiments/region/region_batch.py').read().split('def boxes')[1].join(['def boxes','']) if False else '')
def boxes(w, h):
    B = [(0, 0, w, h)]
    for n in (2, 3):
        sw, sh = w / n, h / n
        for i in range(n):
            for j in range(n):
                B.append((int(i * sw), int(j * sh), int((i + 1) * sw), int((j + 1) * sh)))
    return B
D = {r['id']: r for r in json.load(open('results/coverage/coverage_diag.json'))['instrucoes']}
R = {}
for l in open('results/region/respostas_u.jsonl'):
    r = json.loads(l); 
    if 'k' in r: R[r['k']] = r
tiles = []; info = []
for iid, d in D.items():
    if d['classe'] == 'recuperado' and iid not in ('d3_012','d3_016','d3_017','d3_040','d3_056'): continue
    lists = [r for k, r in R.items() if k.startswith(f'rrru|{iid}|')]
    xy = S[d['spot']]['xy'][:2]
    found = None
    for r in lists:
        order = list(np.argsort(-np.array(r['score'])))[:10]
        for rank, j in enumerate(order):
            fi, rg = r['frames'][j], r['regioes'][j]
            if FR[fi]['day'] == d['goal_day'] and sees(FR[fi], xy): found = (fi, rg, rank); break
        if found: break
    if not found: continue
    fi, rg, rank = found
    im = cv2.imread(f'/home/claude/nara_sim/data/W1/merged_d1-3/{fi:04d}.png'); h, w = im.shape[:2]
    x0, y0, x1, y1 = boxes(w, h)[rg]; cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 3)
    cv2.putText(im, f"{iid} {d['target']} r{rank+1} reg{rg}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
    tiles.append(cv2.resize(im, (480, 360))); info.append((iid, d['target'], d['spot'], fi, rg, rank + 1))
print(len(tiles)); [print(x) for x in info]
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
cv2.imwrite('results/region/checks/amostra_quadros_c8u.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
