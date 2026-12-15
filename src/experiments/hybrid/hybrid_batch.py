"""Lote de GPU da busca híbrida (Colab, T4 ou melhor). Retomável: o que já está em respostas.jsonl é pulado.

Etapas:
  1. exp|<id>     Qwen3-4B escolhe, do inventário da memória, até 3 objetos que atendem ao pedido (expansão).
  2. vlemb|<q>    Qwen3-VL-Embedding: similaridade consulta x quadro, para as consultas novas.
     rr|<q>       Qwen3-VL-Reranker nos 200 melhores quadros de cada consulta nova.
  3. capsim|<q>   Qwen3-Embedding-0.6B: similaridade consulta x legenda (legendas do Molmo3 já gravadas no piloto).
  4. seg|<f>|<q>  Molmo3-4B (mesma revisão do piloto) segmenta a consulta nos quadros candidatos ainda sem máscara:
                  os K_IMG melhores do reordenador (dias do pedido; cômodo brando) e os K_CAP melhores por legenda,
                  para o alvo do LLM e para o primeiro item da expansão.
Uso: python hybrid_batch.py <pacote> <saida>
"""
import os, sys, json, re, time, gc
import numpy as np
from PIL import Image

PKG, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); F = f'{OUT}/respostas.jsonl'
ETAPA = int(sys.argv[sys.argv.index('--etapa') + 1]) if '--etapa' in sys.argv else 0   # 0: todas; 1 expansão e embeddings; 2 reordenação; 3 legendas; 4 Molmo3
DRY = os.environ.get('DRY') == '1'   # só conta o que falta (sem GPU)
MAX_SEG = int(os.environ.get('MAX_SEG', 1500))
H = json.load(open(f'{PKG}/hybrid.json')); FR = H['quadros']; K_IMG, K_CAP = int(os.environ.get('K_IMG', 20)), int(os.environ.get('K_CAP', 5))
LLM, EMB, VLEMB, VLRR = 'Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-VL-Embedding-2B', 'Qwen/Qwen3-VL-Reranker-2B'
MOLMO, MOLMO_REV = 'allenai/Molmo3-4B', '652d8f8166420a34bab1cde0a841290eb1c43f4d'
DONE = {}
if os.path.exists(F):
    for l in open(F):
        try:
            r = json.loads(l); DONE[r['k']] = r
        except json.JSONDecodeError:
            pass
OLD = {r['k']: r for r in map(json.loads, open(f'{PKG}/piloto_respostas.jsonl'))}   # vlemb, rr e seg já calculados no piloto


def save(k, **v):
    r = dict(k=k, **v); DONE[k] = r
    with open(F, 'a') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')


def img(i):
    return Image.open(f'{PKG}/img/{i:04d}.webp').convert('RGB')


def free():
    gc.collect(); import torch; torch.cuda.empty_cache()


if not DRY:
    import torch
    assert torch.cuda.is_available(), 'Ative a GPU do notebook.'
    DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    save(f'env|{int(time.time())}', gpu=torch.cuda.get_device_name(0), pacote=H['hash'], etapa=ETAPA)
INV = H['inventario']


def in_inv(o):   # o alvo do LLM já é um item do inventário (ou contém um)? Então não precisa de expansão
    return any(o == x or o in x.split() or x.endswith(' ' + o) or o.endswith(' ' + x) for x in INV)


def run_stage(n):
    return ETAPA in (0, n) and not DRY
t0 = time.time()

# 1. expansão pelo LLM -------------------------------------------------------------------------------------------
SYS = ('You help a robotic wheelchair find objects at home. The home contains these objects: INV. '
       'Choose, from that list only, up to 3 objects that the person most likely wants to go to, best first. '
       'Reply only with JSON: {"items": ["...", "..."]}.').replace('INV', '; '.join(H['inventario']))
todo = [i for i in H['instrucoes'] if f'exp|{i["id"]}' not in DONE]
if todo and run_stage(1):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(LLM); m = AutoModelForCausalLM.from_pretrained(LLM, dtype=DT, device_map='cuda').eval()
    for i in todo:
        x = tok.apply_chat_template([dict(role='system', content=SYS), dict(role='user', content=i['text'])],
                                    add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda')
        with torch.inference_mode():
            o = m.generate(**x, max_new_tokens=60, do_sample=False)
        t = tok.decode(o[0, x['input_ids'].shape[1]:], skip_special_tokens=True)
        try:
            it = [s for s in json.loads(re.search(r'\{.*\}', t, re.S).group(0))['items'] if s in H['inventario']][:3]
        except Exception:
            it = []
        save(f'exp|{i["id"]}', texto=t, itens=it)
    del m; free()
print('1. expansão ok', round(time.time() - t0), 's', flush=True)


def queries(i):
    """Alvo do LLM; os itens da expansão só entram quando o alvo não está no inventário (expansão automática)."""
    e = DONE.get(f'exp|{i["id"]}', {}).get('itens', []) if not in_inv(i['alvo']) else []
    return list(dict.fromkeys([i['alvo']] + e))[:3]


Q = sorted({q for i in H['instrucoes'] if i['alvo'] for q in queries(i)})

# 2. imagem: embedding e reordenação para as consultas que o piloto não tinha ----------------------------------------
new = [q for q in Q if f'vlemb|{q}' not in OLD and f'vlemb|{q}' not in DONE]
print('consultas', len(Q), '| embeddings a fazer', len(new), flush=True)
if new and run_stage(1):
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(VLEMB, device='cuda', trust_remote_code=True)
    V = np.concatenate([st.encode([img(f['id']) for f in FR[a:a + 16]], normalize_embeddings=True) for a in range(0, len(FR), 16)])
    for q in new:
        e = st.encode([f'a photo of a {q}'], prompt='Retrieve images that show the object in the query.', normalize_embeddings=True)[0]
        save(f'vlemb|{q}', sim=(V @ e).round(5).tolist())
    del st, V; free()
new_rr = [q for q in Q if f'rr|{q}' not in OLD and f'rr|{q}' not in DONE]
print('reordenações a fazer', len(new_rr), flush=True)
if new_rr and run_stage(2):
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(VLRR, device='cuda', trust_remote_code=True)
    for q in new_rr:
        s = np.array((DONE.get(f'vlemb|{q}') or OLD[f'vlemb|{q}'])['sim']); ix = [int(j) for j in np.argsort(-s)[:100]]   # 100 melhores (o piloto usou 200; cabe numa sessão da T4)
        sc = ce.predict([(f'a photo of a {q}', img(FR[j]['id'])) for j in ix], batch_size=8, show_progress_bar=False)
        save(f'rr|{q}', frames=ix, score=[round(float(x), 5) for x in sc]); print('   rr', q, round(time.time() - t0), 's', flush=True)
    del ce; free()
print('2. imagem ok', round(time.time() - t0), 's', flush=True)

# 3. legendas -----------------------------------------------------------------------------------------------------
if any(f'capsim|{q}' not in DONE for q in Q) and run_stage(3):
    from sentence_transformers import SentenceTransformer
    se = SentenceTransformer(EMB, device='cuda')
    CE = se.encode(H['legendas'], normalize_embeddings=True, batch_size=32)
    for q in Q:
        if f'capsim|{q}' not in DONE:
            save(f'capsim|{q}', sim=(CE @ se.encode([q], prompt_name='query', normalize_embeddings=True)[0]).round(5).tolist())
    del se; free()
print('3. legendas ok', round(time.time() - t0), 's', flush=True)


# 4. Molmo3 nos candidatos novos -----------------------------------------------------------------------------------
def ok(fi, days, room):
    return (not days or FR[fi]['day'] in days) and (room is None or FR[fi]['room'] == room)


need = []
for i in H['instrucoes']:
    if not i['alvo']:
        continue
    for q in queries(i)[:2]:
        if not (DONE.get(f'rr|{q}') or OLD.get(f'rr|{q}') or DONE.get(f'vlemb|{q}') or OLD.get(f'vlemb|{q}')):
            continue
        r = DONE.get(f'rr|{q}') or OLD.get(f'rr|{q}')
        if r and 'frames' in r:
            order = [r['frames'][j] for j in np.argsort(-np.array(r['score']))]
        else:   # sem reordenação: ordem do embedding
            v = DONE.get(f'vlemb|{q}') or OLD.get(f'vlemb|{q}')
            order = [int(j) for j in np.argsort(-np.array(v['sim']))[:100]] if v else []
        dsets = [[d] for d in i['dias']] if i['habitual'] else [i['dias']]
        for days in dsets:
            a = [f for f in order if ok(f, days, i['comodo'])]
            b = [f for f in order if ok(f, days, None) and f not in a]          # cômodo brando
            cs = DONE.get(f'capsim|{q}')
            c = [int(f) for f in np.argsort(-np.array(cs['sim'])) if ok(int(f), days, None)][:K_CAP] if cs else []
            for rank, f in list(enumerate((a + b)[:K_IMG])) + list(enumerate(c)):
                k = f'seg|{FR[f]["id"]}|{q}'
                if k not in OLD and k not in DONE:
                    need.append((rank + (0 if q == i['alvo'] else 5), k, FR[f]['id'], q))
need = [x[1:] for x in sorted(dict(((x[1], x) for x in sorted(need, reverse=True))).values())]   # mais bem colocados primeiro
print('4. segmentações a fazer:', len(need), '(limite', MAX_SEG, ')', flush=True); need = need[:MAX_SEG]
if need and run_stage(4):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    p = AutoProcessor.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True)
    mm = AutoModelForImageTextToText.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True, dtype=DT, device_map='cuda').eval()
    if DT == torch.float16:   # T4: o preenchimento SMALL_VALUE estoura em float16 (mesma correção do piloto)
        mod = sys.modules[type(mm).__module__]
        if hasattr(mod, 'SMALL_VALUE'):
            mod.SMALL_VALUE = -6.0e4
    for n, (k, fid, q) in enumerate(need, 1):
        im = img(fid); msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=f'Segment the {q}.')])]
        x = p.apply_chat_template(msg, images=[im], tokenize=True).to('cuda')
        for kk, v in list(x.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                x[kk] = v.to(DT)
        try:
            with torch.inference_mode():
                o = mm.generate(**x, max_new_tokens=256, do_sample=False, return_dict_in_generate=True)
            d = p.decode(o.sequences[0, x['input_ids'].shape[1]:], o.grounding[0], images=[im])
            els = [e for e in d['multi_modal'] if e.get('masks')]
            save(k, conf=els[0].get('confidence') if els else None, masks=[r for e in els for r in e['masks']][:4])
        except Exception as e:
            save(k, erro=repr(e)[:300])
        if n % 100 == 0:
            print(f'   {n}/{len(need)}  {(time.time() - t0) / 60:.0f} min', flush=True)
print('FIM', round((time.time() - t0) / 60), 'min', flush=True)
