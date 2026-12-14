"""verif2.json: alvos e combinações (alvo, dias, cômodo) das interpretações P0 e P2 (+ guard2) das 60 instruções do piloto,
para o lote calcular busca, reordenação e segmentação que faltam. Uso: make_verif2.py <respostas_interp.jsonl> <tarefas.json> <saida>"""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.schema import guard2
from nara_memory.temporal import days_filter
RESP, TJ, OUT = sys.argv[1:4]
T = json.load(open(TJ)); TXT = {i['id']: i['text'] for i in T['instrucoes']}
R = {r['k']: r for r in map(json.loads, open(RESP))}
alvos, combos, n = set(), set(), 0
for v in ('P0', 'P2'):
    for iid, text in TXT.items():
        d, err, _ = guard2(text, R[f'{v}|pil_{iid}']['texto'], T['rooms'])
        if not d:
            continue
        o = d['target']; days = days_filter(d['time'], 3); alvos.add(o); n += 1
        if d['time']['kind'] == 'usual':
            for dd in days:
                combos.add((o, (dd,), d['room']))
        else:
            combos.add((o, tuple(days or ()), d['room']))
json.dump(dict(alvos=sorted(alvos), combos=[[o, list(dd), r] for o, dd, r in sorted(combos, key=str)]), open(OUT, 'w'))
print(n, 'interpretações válidas;', len(alvos), 'alvos;', len(combos), 'combinações')
