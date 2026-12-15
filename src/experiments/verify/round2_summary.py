"""Resumo da verificação ao chegar em duas rodadas (C6, rep2): sem verificação, a cadeira declara sucesso quando o Nav2
termina; com verificação, só quando o Molmo3 confirma (conf >= TAU) ou quando a 2ª rodada chega a outra hipótese.
Na 2ª rodada, a chegada também é verificada (V2: verificacao.jsonl com as imagens *_C6V_*); sem V2, conta como aceita.
A verificação só roda quando o Nav2 chega a uma pose.
Uso: round2_summary.py <score.json> <nav_bt.jsonl> <nav_round2.jsonl> <saida.json> [TAU] [V2]"""
import sys, json
SC, NAV, R2, OUT = sys.argv[1:5]; TAU = float(sys.argv[5]) if len(sys.argv) > 5 else 0.8
V2 = {json.loads(l)['k'].split('|')[1].split('_C6V')[0]: json.loads(l)['conf'] or 0.0 for l in open(sys.argv[6]) if '_C6V_' in l} if len(sys.argv) > 6 else None
sc = {r['id']: r for r in json.load(open(SC))['imagens'] if r['cond'] == 'C6' and r['rep'] == 2}
nav = {r['id']: r for r in map(json.loads, open(NAV)) if r['cond'] == 'C6' and r['rep'] == 2}
r2 = {r['id']: r for r in map(json.loads, open(R2))}
def cat(ok, claim): return ('sucesso declarado' if ok else 'falha silenciosa') if claim else ('no alvo, mas avisou' if ok else 'falha avisada')
out = {'tau': TAU, 'sem_verificacao': {}, 'com_verificacao': {}, 'ensaios': []}
for iid, n in sorted(nav.items()):
    a = cat(n['sucesso'], n['status'] == 'SUCCEEDED')
    s = sc.get(iid)
    if n['status'] != 'SUCCEEDED': b, how = a, 'Nav2 não chegou: a árvore já avisou, sem verificação'
    elif s is None: b, how = a, 'sem imagem'
    elif s['conf'] >= TAU: b, how = cat(n['sucesso'], True), 'aceita'
    elif iid in r2:
        q = r2[iid]; ok2 = q['status'] == 'SUCCEEDED' and (V2 is None or V2.get(iid, 0.0) >= TAU)
        b, how = cat(q['sucesso'], ok2), '2a rodada ' + q['status'] + ('' if V2 is None else ' conf2=%.2f' % V2.get(iid, 0.0))
    else: b, how = cat(n['sucesso'], False), 'rejeitada, sem outra hipótese'
    for k, v in (('sem_verificacao', a), ('com_verificacao', b)): out[k][v] = out[k].get(v, 0) + 1
    out['ensaios'].append(dict(id=iid, conf=s and s['conf'], sem=a, com=b, como=how))
out['tempo_2a_rodada'] = [round(r2[i]['tempo_nav'], 1) for i in r2]
json.dump(out, open(OUT, 'w'), indent=1)
for k in ('sem_verificacao', 'com_verificacao'): print(k, out[k])
