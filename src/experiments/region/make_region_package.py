#!/usr/bin/env python3
"""Pacote do Colab para a busca por regiões (piloto W1: 60 instruções, memória dos dias 1 a 3).
Leva: imagens da memória (webp), metadados dos quadros, as instruções já interpretadas (P2 + guard2) e a lista de
segmentações que o piloto e o lote híbrido já têm (para não refazer). Não leva o gabarito.
Uso (ambiente ROS, GUARD=2, PARSE_SRC=...:P2): make_region_package.py <W1> <memória> <tasks.json> <model_outputs.jsonl>
       <respostas_hibrido.jsonl> <saida.zip>"""
import os, sys, json, runpy, zipfile, hashlib, tempfile, shutil
import cv2
W, MEM, TJ, RESP, HYB, OUT = sys.argv[1:7]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = ['decide', W, MEM, TJ, RESP, '/tmp/_decide_region_pkg.json']
D = runpy.run_path(os.path.join(here, '..', 'pilot', 'decide_w1.py'))
FR, T = D['FR'], D['T']
ins = []
for i in T['instrucoes']:
    d, err = D['parsed'](i['id'])
    ins.append(dict(id=i['id'], text=i['text'], alvo=d['target'] if d else None,
                    dias=D['days_filter'](d['time'], i['query_day']) if d else [], comodo=d['room'] if d else None,
                    habitual=bool(d) and d['time']['kind'] == 'usual'))
seg = sorted({json.loads(l)['k'] for f in (RESP, HYB) for l in open(f) if l.startswith('{"k": "seg|')})
H = dict(quadros=[dict(id=f['id'], day=f['day'], room=f['room']) for f in FR], instrucoes=ins, seg_existentes=seg)
H['hash'] = hashlib.sha256(json.dumps(H, sort_keys=True).encode()).hexdigest()
tmp = tempfile.mkdtemp(); P = f'{tmp}/pacote_regioes'; os.makedirs(f'{P}/img')
for f in FR:
    cv2.imwrite(f"{P}/img/{f['id']:04d}.webp", cv2.imread(f"{MEM}/{f['id']:04d}.png"), [cv2.IMWRITE_WEBP_QUALITY, 92])
json.dump(H, open(f'{P}/region.json', 'w'))
shutil.copy(os.path.join(here, 'region_batch.py'), P); shutil.copy(os.path.join(here, 'region_colab.ipynb'), P)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(P):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), tmp))
print(len(FR), 'quadros,', len(ins), 'instruções,', len(seg), 'segmentações existentes | hash', H['hash'][:16], '->', OUT)
