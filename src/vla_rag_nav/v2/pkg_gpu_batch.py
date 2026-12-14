"""Lote de inferencia em GPU: Qwen3-4B (alvo e agente), OpenCLIP (recuperacao), Molmo3-4B (segmentacao e legendas), Qwen3-Embedding.
Entrada: pacote com imagens e tarefas. Saida: respostas.jsonl (retomavel: o que ja foi respondido e pulado).
Uso: python gpu_batch.py <pasta_do_pacote> <pasta_de_saida> [--limite N]"""
import os, sys, json, re, time, gc, hashlib, platform
import numpy as np
from PIL import Image
PKG, OUT = sys.argv[1], sys.argv[2]; LIM = int(sys.argv[sys.argv.index('--limite') + 1]) if '--limite' in sys.argv else None
MOCK = os.environ.get('MOCK') == '1'; os.makedirs(OUT, exist_ok=True); F = f'{OUT}/respostas.jsonl'
MOLMO, LLM, EMB = 'allenai/Molmo3-4B', 'Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-Embedding-0.6B'
T = json.load(open(f'{PKG}/tarefas.json')); PREF = json.load(open(f'{PKG}/prefs.json')); CLIP = np.load(f'{PKG}/clip_memoria.npz')
DONE = {}
if os.path.exists(F):
    for l in open(F):
        try: r = json.loads(l); DONE[r['k']] = r
        except json.JSONDecodeError: pass          # linha cortada por queda da sessao
def save(k, **v):
    r = dict(k=k, **v); DONE[k] = r
    with open(F, 'a') as f: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return r
def img(n): return Image.open(f'{PKG}/img/{n}.webp').convert('RGB')
def free():
    gc.collect()
    if not MOCK:
        import torch; torch.cuda.empty_cache()


class Chat:
    def __init__(s):
        if MOCK: return
        import torch; from transformers import AutoTokenizer, AutoModelForCausalLM
        s.tok = AutoTokenizer.from_pretrained(LLM); s.m = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16, device_map='cuda').eval(); s.rev = getattr(s.m.config, '_commit_hash', None)
    def __call__(s, system, user, n=64):
        if MOCK: return s.mock(system, user)
        import torch
        x = s.tok.apply_chat_template([dict(role='system', content=system), dict(role='user', content=user)], add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda')
        with torch.inference_mode(): o = s.m.generate(**x, max_new_tokens=n, do_sample=False)
        return s.tok.decode(o[0, x['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    def mock(s, system, user):
        if 'queries' in system: return '{"queries":[{"tool":"text","arg":"table"},{"tool":"position","arg":[0,0]}]}'
        if '"answer"' in system: return 'ok {"answer":{"x":1.0,"y":2.0,"memory":3}}'
        return next((w for w in ('refrigerator', 'bed', 'television', 'desk', 'stove') if w in user), 'bed')


class Molmo:
    def __init__(s):
        if MOCK: return
        import torch; from transformers import AutoModelForImageTextToText, AutoProcessor
        s.p = AutoProcessor.from_pretrained(MOLMO, trust_remote_code=True)
        try: s.m = AutoModelForImageTextToText.from_pretrained(MOLMO, trust_remote_code=True, dtype=torch.bfloat16, device_map='cuda')     # carrega direto na GPU: poupa RAM
        except (ValueError, NotImplementedError, TypeError) as e: print('device_map indisponivel:', e); s.m = AutoModelForImageTextToText.from_pretrained(MOLMO, trust_remote_code=True, dtype=torch.bfloat16).to('cuda')
        s.m.eval(); s.rev = getattr(s.m.config, '_commit_hash', None)
    def __call__(s, im, prompt, n):
        if MOCK: return dict(text='mock', multi_modal=[dict(type='segmentation', confidence=0.5, masks=[dict(size=[480, 640], counts='x')])])
        import torch
        msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=prompt)])]
        x = s.p.apply_chat_template(msg, images=[im], tokenize=True).to('cuda')
        with torch.inference_mode(): o = s.m.generate(**x, max_new_tokens=n, do_sample=False, return_dict_in_generate=True)
        return s.p.decode(o.sequences[0, x['input_ids'].shape[1]:], o.grounding[0], images=[im])


def run(items, fn, name):
    todo = [i for i in items if i[0] not in DONE][:LIM]; t0 = time.time(); print(f'== {name}: {len(items) - len(todo)} prontos ou adiados, {len(todo)} a fazer', flush=True)
    for n, it in enumerate(todo, 1):
        t = time.time()
        try: r = fn(*it[1:])
        except Exception as e:
            if 'out of memory' in str(e).lower() or n <= 3: raise       # erro sistematico: para e mostra
            r = dict(erro=repr(e)[:300])
        save(it[0], s=round(time.time() - t, 3), **r)
        if n % 25 == 0 or n == len(todo): print(f'   {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s por item, faltam {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min', flush=True)


def js(s):
    """Primeiro objeto JSON valido do texto, ou None."""
    for m in re.finditer(r'\{', s):
        try: return json.JSONDecoder().raw_decode(s[m.start():])[0]
        except json.JSONDecodeError: continue


# 0. ambiente -------------------------------------------------------------------------------------------------
import importlib.metadata as im_
def ver(p):
    try: return im_.version(p)
    except im_.PackageNotFoundError: return None
env = dict(python=platform.python_version(), mock=MOCK, pacote=hashlib.sha256(open(f'{PKG}/tarefas.json', 'rb').read()).hexdigest(),
           **{p: ver(p) for p in ('torch', 'transformers', 'open_clip_torch', 'sentence-transformers')})
if not MOCK:
    import torch; assert torch.cuda.is_available(), 'Ative a GPU do notebook antes de rodar.'
    env.update(gpu=torch.cuda.get_device_name(0), vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
ant = [r['pacote'] for k, r in DONE.items() if k.startswith('env|') and 'pacote' in r]
assert all(h == env['pacote'] for h in ant), 'A pasta de saida tem respostas de outro pacote. Use uma pasta vazia.'
save(f'env|{int(time.time())}', **env); print(env, flush=True)

# 1. alvo de cada instrucao -----------------------------------------------------------------------------------
SYS = 'You help a home robot. Given a request, name the single household object the robot should go to. Answer with the object name only, in one to three English words.'
todo = [(f'alvo|{i["id"]}', i['text']) for i in T['instrucoes']]
if any(k not in DONE for k, _ in todo):
    llm = Chat(); run(todo, lambda q: dict(alvo=re.sub(r'^(the|a|an) ', '', llm(SYS, q, 12).strip().strip('."').lower())), 'alvos (Qwen3-4B)'); del llm; free()
alvo = {i['id']: DONE[f'alvo|{i["id"]}']['alvo'] for i in T['instrucoes'] if f'alvo|{i["id"]}' in DONE and 'alvo' in DONE[f'alvo|{i["id"]}']}

# 2. recuperacao visual (OpenCLIP) ----------------------------------------------------------------------------
objs = sorted(set(alvo.values()) | {q['object'] for q in PREF['queries']})
if any(f'rec|{m}|{o}' not in DONE for m in T['memorias'] for o in objs):
    import torch, open_clip
    c, _, _ = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained=os.environ.get('CLIP_CKPT', 'laion400m_e32')); c.eval(); tk = open_clip.get_tokenizer('ViT-B-32-quickgelu')
    for o in objs:
        with torch.no_grad(): v = torch.nn.functional.normalize(c.encode_text(tk([f'a photo of a {o}'])))[0].numpy()
        for m in T['memorias']:
            if f'rec|{m}|{o}' not in DONE:
                s = CLIP[f'm{m}'] @ v; ix = np.argsort(-s)[:T['top_k']]; save(f'rec|{m}|{o}', frames=ix.tolist(), sim=s[ix].round(4).tolist())
    del c; free()

# 3. Molmo3: segmentacao e legendas ---------------------------------------------------------------------------
seg = {}
def want(name, o): seg[f'seg|{name}|{o}'] = (name, o)
for m in T['memorias']:
    for o in objs:
        for f in DONE[f'rec|{m}|{o}']['frames']: want(f'm{m}_{f:04d}', o)
for e in T['ensaios']:
    if e['instrucao'] not in alvo: continue
    o = alvo[e['instrucao']]
    for j in range(T.get('n_vistas', 8)): want(f"{e['vista_partida']}_{j}", o)                         # sem memoria: vistas da partida
    top = DONE[f"rec|{e['memoria']}|{o}"]['frames'][0]; p = T['local_do_quadro'][f"{e['memoria']}|{top}"]
    for j in range(T.get('n_vistas', 8)): want(f'p_{p:03d}_{j}', o)                                   # segundo estagio: vistas na pose recuperada
def segment(name, o):
    d = molmo(img(name), f'Segment the {o}.', 256); els = [e for e in d['multi_modal'] if e.get('masks')]
    return dict(conf=els[0].get('confidence') if els else None, masks=[r for e in els for r in e['masks']][:6], texto=d['text'][:200])
caps = [(f'leg|m{m}_{f:04d}', f'm{m}_{f:04d}') for m in T['memorias'] for f in range(T['n_quadros'][str(m)])]
if any(k not in DONE for k in list(seg) + [c[0] for c in caps]):
    molmo = Molmo(); save(f'rev|molmo|{int(time.time())}', modelo=MOLMO, rev=getattr(molmo, 'rev', None))
    run([(k, *v) for k, v in seg.items()], segment, 'segmentacao (Molmo3-4B)')
    run(caps, lambda n: dict(legenda=molmo(img(n), 'Describe the room and the visible objects in this image in at most two sentences.', 90)['text']), 'legendas (Molmo3-4B)')
    del molmo; free()

# 4. embeddings de texto (Qwen3-Embedding): preferencias e legendas --------------------------------------------
class Emb:
    def __init__(s):
        if MOCK: return
        from sentence_transformers import SentenceTransformer; s.m = SentenceTransformer(EMB, device='cuda')
    def __call__(s, x, query=False):
        if MOCK: return np.stack([(lambda r: r / np.linalg.norm(r))(np.random.default_rng(abs(hash(t)) % 2**32).normal(size=64)) for t in x])
        return s.m.encode(x, normalize_embeddings=True, batch_size=16, **(dict(prompt_name='query') if query else {}))
emb = Emb()
if 'pref|sim' not in DONE:
    S = emb([q['query'] for q in PREF['queries']], True) @ emb([m['text'] for m in PREF['memories']]).T; save('pref|sim', sim=np.round(S, 5).tolist())

# 5. agente com legendas, no estilo do ReMEmbR ------------------------------------------------------------------
A1 = ('You search a robot memory to find where an object is. Each memory has an id, a time in seconds, the robot position (x, y) in meters and a caption. '
      'Reply only with JSON: {"queries":[...]} with at most 3 queries. Each query is {"tool":"text","arg":"words"}, {"tool":"position","arg":[x,y]} or {"tool":"time","arg":seconds}. If the memories already answer the request, reply {"queries":[]}.')
A2 = ('You choose where a robot must go to fulfil a request, using the retrieved memories. Reply only with JSON: {"answer":{"x":number,"y":number,"memory":id}}, '
      'where x and y are the coordinates to go to, in meters, and memory is the id of the memory that best supports the choice.')
ag = [(f"agente|{e['memoria']}|{e['instrucao']}", e['memoria'], e['instrucao']) for e in T['ensaios']]; ag = list(dict.fromkeys(ag))
ready = all(c[0] in DONE for c in caps)
if ready and any(a[0] not in DONE for a in ag):
    CE = {m: emb([DONE[f'leg|m{m}_{f:04d}'].get('legenda', '') for f in range(T['n_quadros'][str(m)])]) for m in T['memorias']}
    llm = Chat(); text = {i['id']: i['text'] for i in T['instrucoes']}
    def agent(m, ins):
        fr = T['quadros'][str(m)]; R = {}; log = []
        show = lambda: '\n'.join(f"id {i}: t={fr[i]['t']:.0f}, pos=({fr[i]['pose'][0]:.1f}, {fr[i]['pose'][1]:.1f}), {DONE[f'leg|m{m}_{i:04d}'].get('legenda', '')}" for i in R) or '(none yet)'
        for it in range(3):
            out = llm(A1, f'Request: {text[ins]}\nRetrieved memories:\n{show()}', 160); q = (js(out) or {}).get('queries') or ([] if R else [dict(tool='text', arg=text[ins])]); log.append(out[:300])
            if not isinstance(q, list) or not q: break
            for c in q[:3]:
                try:
                    a = c['arg']
                    if c['tool'] == 'text': s = -(CE[m] @ emb([str(a)], True)[0])
                    elif c['tool'] == 'position': s = np.array([np.hypot(f['pose'][0] - float(a[0]), f['pose'][1] - float(a[1])) for f in fr])
                    else: s = np.array([abs(f['t'] - float(a)) for f in fr])
                    for i in np.argsort(s)[:5]: R[int(i)] = 1
                except (KeyError, TypeError, ValueError, IndexError): continue
        out = llm(A2, f'Request: {text[ins]}\nRetrieved memories:\n{show()}', 80); a = (js(out) or {}).get('answer')
        return dict(resposta=a, recuperadas=list(R), log=log + [out[:300]])
    run(ag, agent, 'agente com legendas (Qwen3-4B)'); del llm; free()

falta = [k for k in list(seg) + [c[0] for c in caps] + [a[0] for a in ag] + ['pref|sim'] if k not in DONE]; err = sum('erro' in r for r in DONE.values())
print(f'\nCONCLUIDO. Baixe {F}' if not falta else f'\nFaltam {len(falta)} itens: rode de novo para continuar.', f'| erros registrados: {err}')
