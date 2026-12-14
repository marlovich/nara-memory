#!/usr/bin/env python3
"""Pacote do Colab para a busca híbrida (conjunto de desenvolvimento: piloto W1, dia 3, memória dos dias 1 a 3).
Leva: imagens da memória (webp), metadados dos quadros, legendas do piloto, inventário, as instruções já interpretadas
(P2 + guard2, feitas aqui) e as respostas do piloto (para não recalcular). Não leva o gabarito.
Uso (ambiente ROS, GUARD=2, PARSE_SRC=...:P2): make_hybrid_package.py <W1> <memória> <tasks.json> <model_outputs.jsonl>
       <model_outputs da interpretação> <saida.zip>
"""
import os, sys, json, runpy, zipfile, hashlib, tempfile, shutil
import cv2

W, MEM, TJ, RESP, INTERP, OUT = sys.argv[1:7]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['decide', W, MEM, TJ, RESP, '/tmp/_decide_pkg.json']
D = runpy.run_path(os.path.join(here, '..', 'pilot', 'decide_w1.py'))
FR, T = D['FR'], D['T']
R = {r['k']: r for r in map(json.loads, open(RESP))}
inv = next(json.loads(l) for l in open(INTERP) if json.loads(l)['k'] == 'inventario')['itens']
ins = []
for i in T['instrucoes']:
    d, err = D['parsed'](i['id'])
    ins.append(dict(id=i['id'], text=i['text'], alvo=d['target'] if d else None,
                    dias=D['days_filter'](d['time'], i['query_day']) if d else [], comodo=d['room'] if d else None,
                    habitual=bool(d) and d['time']['kind'] == 'usual'))
H = dict(quadros=[dict(id=f['id'], day=f['day'], room=f['room']) for f in FR], instrucoes=ins, inventario=inv,
         legendas=[R.get(f'leg|{f["id"]}', {}).get('legenda', '') for f in FR], k_img=30, k_cap=10)
H['hash'] = hashlib.sha256(json.dumps(H, sort_keys=True).encode()).hexdigest()
tmp = tempfile.mkdtemp(); P = f'{tmp}/pacote_hibrido'; os.makedirs(f'{P}/img')
for f in FR:
    cv2.imwrite(f"{P}/img/{f['id']:04d}.webp", cv2.imread(f"{MEM}/{f['id']:04d}.png"), [cv2.IMWRITE_WEBP_QUALITY, 92])
json.dump(H, open(f'{P}/hybrid.json', 'w'))
with open(f'{P}/piloto_respostas.jsonl', 'w') as fo:
    for k, r in R.items():
        if k.split('|')[0] in ('vlemb', 'rr', 'seg'):
            fo.write(json.dumps(r) + '\n')
shutil.copy(os.path.join(here, 'hybrid_batch.py'), f'{P}/hybrid_batch.py')
shutil.copy(os.path.join(here, 'hybrid_colab.ipynb'), f'{P}/hybrid_colab.ipynb')
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(P):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), tmp))
print(len(FR), 'quadros,', len(ins), 'instruções, inventário', len(inv), '| hash', H['hash'][:16], '->', OUT)
