#!/usr/bin/env python3
"""Pacote do piloto para o Colab: memória dos dias 1..N (imagens webp + metadados), instruções congeladas, cômodos.
Uso: python make_package.py <W1> <data/W1> <dias> <saida.zip>
"""
import json, os, sys, shutil, zipfile, hashlib, tempfile
import cv2, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.rooms import Rooms
from nara_memory.store import merge_days

W, DATA, ND, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rooms = Rooms.load(f'{W}/rooms.yaml')
mem = f'{DATA}/merged_d1-{ND}'; shutil.rmtree(mem, ignore_errors=True)
items = merge_days([f'{DATA}/day{d}' for d in range(1, ND + 1)], mem, rooms.of)
ins = [json.loads(l) for l in open(f'{W}/instructions_day{ND}.jsonl')]
tmp = tempfile.mkdtemp(); P = f'{tmp}/pacote'; os.makedirs(f'{P}/img')
for it in items:
    cv2.imwrite(f"{P}/img/{it['id']:04d}.webp", cv2.imread(f"{mem}/{it['id']:04d}.png"), [cv2.IMWRITE_WEBP_QUALITY, 92])
T = dict(rooms=rooms.names(), top_k=10, top_rerank=10, consultas_rr=[],
         quadros=[dict(id=it['id'], day=it['day'], t=it['t'], room=it['room'], pose=it['pose']) for it in items],
         instrucoes=[dict(id=i['id'], text=i['text'], query_day=i['query_day']) for i in ins])   # sem gabarito no pacote
json.dump(T, open(f'{P}/tarefas.json', 'w'))
shutil.copy(os.path.join(os.path.dirname(__file__), 'pilot_batch.py'), f'{P}/pilot_batch.py')
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, fs in os.walk(P):
        for f in fs:
            z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), tmp))
h = hashlib.sha256(open(f'{P}/tarefas.json', 'rb').read()).hexdigest()
print(len(items), 'quadros,', len(ins), 'instruções; tarefas.json sha256', h[:16], '->', OUT)
