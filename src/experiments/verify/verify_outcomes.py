"""Resultado informado ao usuário com verificação numa rodada (rejeitou: para e avisa), por condição e repetição.
Uso: verify_outcomes.py <score_all.json> <nav.jsonl> [<nav.jsonl> ...] <saida.json> [TAU]"""
import sys, json, collections
args = sys.argv[1:]; TAU = 0.8
if args[-1].replace('.', '').isdigit(): TAU = float(args.pop())
SC, NAVS, OUT = args[0], args[1:-1], args[-1]
sc = {(r['id'], r['cond'], r['rep']): r for r in json.load(open(SC))['imagens']}
nav = {}
for f in NAVS:
    for r in map(json.loads, open(f)):
        nav[(r['id'], r['cond'], r.get('rep'))] = r
def cat(ok, claim): return ('sucesso declarado' if ok else 'falha silenciosa') if claim else ('no alvo, mas avisou' if ok else 'falha avisada')
out = collections.defaultdict(lambda: {'sem': collections.Counter(), 'com': collections.Counter(), 'n': 0, 'sem_imagem': 0})
for k, n in nav.items():
    if k not in sc and n.get('rep') == 1 and n['cond'] != 'C7':
        continue   # rep1 de OR e C6 rodou sem câmera
    o = out[k[1]]; o['n'] += 1
    claim = n['status'] == 'SUCCEEDED'; o['sem'][cat(n['sucesso'], claim)] += 1
    s = sc.get(k)
    if s is None: o['sem_imagem'] += 1; o['com'][cat(n['sucesso'], claim)] += 1
    else: o['com'][cat(n['sucesso'], claim and s['conf'] >= TAU)] += 1
res = {c: dict(n=v['n'], sem_imagem=v['sem_imagem'], sem=dict(v['sem']), com=dict(v['com'])) for c, v in out.items()}
json.dump(dict(tau=TAU, condicoes=res), open(OUT, 'w'), indent=1, ensure_ascii=False)
for c, v in sorted(res.items()): print(c, v)
