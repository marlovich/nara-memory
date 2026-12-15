#!/usr/bin/env python3
"""Pacote do Colab para a verificação ao chegar: imagens de chegada (webp) e o alvo nomeado pelo LLM para cada uma.
Uso: make_verify_package.py <pasta de imagens> <goals.json> [<goals.json> ...] <saida.zip>"""
import os, sys, json, glob, zipfile, tempfile, shutil
import cv2
ARR, GOALS, OUT = sys.argv[1], sys.argv[2:-1], sys.argv[-1]
lab = {}
for g in GOALS:
    for r in json.load(open(g)):
        if r.get('llm_target'):
            lab[(r['id'], r['cond'])] = r['llm_target']
tmp = tempfile.mkdtemp(); P = f'{tmp}/pacote_verif'; os.makedirs(f'{P}/img'); T = []
for f in sorted(glob.glob(f'{ARR}/*.png')):
    iid, cond, rep = os.path.basename(f)[:-4].rsplit('_', 2)
    if (iid, cond) not in lab:
        continue
    n = os.path.basename(f)[:-4] + '.webp'; cv2.imwrite(f'{P}/img/{n}', cv2.imread(f), [cv2.IMWRITE_WEBP_QUALITY, 92])
    T.append(dict(img=n, label=lab[(iid, cond)]))
json.dump(T, open(f'{P}/chegadas.json', 'w'))
here = os.path.dirname(os.path.abspath(__file__))
shutil.copy(f'{here}/verify_batch.py', P); shutil.copy(f'{here}/verify_colab.ipynb', P)
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(P):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), tmp))
print(len(T), 'imagens ->', OUT)
