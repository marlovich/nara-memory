"""Monta pacote_interp.zip: instruções sem gabarito, legendas da memória (Molmo3, rodada do piloto), rótulos dos 15 objetos.
O gabarito fica em instrucoes.jsonl, fora do pacote. Uso: make_interp_package.py <instrucoes.jsonl> <respostas_piloto.jsonl>
<objects_w1.yaml> <saida.zip>"""
import json, sys, zipfile, hashlib, yaml, os

INS, RESP, OBJ, OUT = sys.argv[1:5]
I = [json.loads(l) for l in open(INS)]
leg = sorted(((int(r['k'].split('|')[1]), r['legenda']) for r in map(json.loads, open(RESP))
              if r['k'].startswith('leg|') and r.get('legenda')), key=lambda t: t[0])
O = yaml.safe_load(open(OBJ))
lab = [dict(id=k, texto=k if v['noun'] == k else f"{k}, {v['noun']}") for k, v in O.items()]
P = dict(rooms=['bedroom', 'family room', 'living room', 'gym', 'kitchen'],
         instrucoes=[dict(id=i['id'], text=i['text']) for i in I],
         legendas=[t for _, t in leg], rotulos=lab)
P['sha256'] = hashlib.sha256(json.dumps(P, sort_keys=True).encode()).hexdigest()[:16]
here = os.path.dirname(os.path.abspath(__file__))
with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('pacote_interp/pacote_interp.json', json.dumps(P, ensure_ascii=False))
    z.write(f'{here}/interp_batch.py', 'pacote_interp/interp_batch.py')
print(len(P['instrucoes']), 'instruções,', len(P['legendas']), 'legendas,', len(lab), 'rótulos; sha256', P['sha256'])
