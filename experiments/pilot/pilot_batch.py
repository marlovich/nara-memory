"""Lote de GPU do piloto (W1, dias 1 a 3): modelos reais sobre a memória gravada no Gazebo pela câmera da NARA.
Base: gpu_batch.py do v2 (mesmos Qwen3-4B, Molmo3-4B, Qwen3-Embedding e OpenCLIP), mais Qwen3-VL-Embedding e Qwen3-VL-Reranker.
Saída: respostas.jsonl, retomável (o que já foi respondido é pulado). MOCK=1 roda sem GPU, só para testar o encadeamento.
Uso: python pilot_batch.py <pacote> <saida> [--limite N]
"""
import os, sys, json, re, time, gc, hashlib, platform
import numpy as np
from PIL import Image

PKG, OUT = sys.argv[1], sys.argv[2]
LIM = int(sys.argv[sys.argv.index('--limite') + 1]) if '--limite' in sys.argv else None
MOCK = os.environ.get('MOCK') == '1'; os.makedirs(OUT, exist_ok=True); F = f'{OUT}/respostas.jsonl'
MOLMO, LLM, EMB = 'allenai/Molmo3-4B', 'Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-Embedding-0.6B'
MOLMO_REV = '652d8f8166420a34bab1cde0a841290eb1c43f4d'   # revisão do Molmo3 usada em todas as rodadas do v2 e do artigo8 (transformers 5.5.3)
VLEMB, VLRR = 'Qwen/Qwen3-VL-Embedding-2B', 'Qwen/Qwen3-VL-Reranker-2B'
T = json.load(open(f'{PKG}/tarefas.json')); FR = T['quadros']; K_TOP, K_RR = T['top_k'], T['top_rerank']
DONE = {}
if os.path.exists(F):
    for l in open(F):
        try:
            r = json.loads(l); DONE[r['k']] = r
        except json.JSONDecodeError:
            pass


def save(k, **v):
    r = dict(k=k, **v); DONE[k] = r
    with open(F, 'a') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return r


def img(i):
    return Image.open(f"{PKG}/img/{i:04d}.webp").convert('RGB')


def free():
    gc.collect()
    if not MOCK:
        import torch; torch.cuda.empty_cache()


def run(items, fn, name):
    todo = [i for i in items if i[0] not in DONE][:LIM]; t0 = time.time()
    print(f'== {name}: {len(items) - len(todo)} prontos, {len(todo)} a fazer', flush=True)
    for n, it in enumerate(todo, 1):
        t = time.time()
        try:
            r = fn(*it[1:])
        except Exception as e:
            if 'out of memory' in str(e).lower() or n <= 3:
                import traceback   # grava a causa antes de parar, para ela chegar no respostas.jsonl
                save(f'rev|falha|{name}|{int(time.time())}', item=it[0], erro=repr(e)[:500], trace=traceback.format_exc()[-2500:]); raise
            r = dict(erro=repr(e)[:300])
        save(it[0], s=round(time.time() - t, 3), **r)
        if n % 25 == 0 or n == len(todo):
            print(f'   {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s por item', flush=True)


def rev(m):
    return getattr(getattr(m, 'config', None), '_commit_hash', None)


# 0. ambiente --------------------------------------------------------------------------------------------------
import importlib.metadata as im_


def ver(p):
    try:
        return im_.version(p)
    except im_.PackageNotFoundError:
        return None


env = dict(python=platform.python_version(), mock=MOCK, pacote=hashlib.sha256(open(f'{PKG}/tarefas.json', 'rb').read()).hexdigest(),
           **{p: ver(p) for p in ('torch', 'transformers', 'open_clip_torch', 'sentence-transformers', 'qwen-vl-utils')})
if not MOCK:
    import torch; assert torch.cuda.is_available(), 'Ative a GPU do notebook antes de rodar.'
    env.update(gpu=torch.cuda.get_device_name(0), vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
ant = [r['pacote'] for k, r in DONE.items() if k.startswith('env|')]
assert all(h == env['pacote'] for h in ant), 'A pasta de saída tem respostas de outro pacote. Use uma pasta vazia.'
save(f'env|{int(time.time())}', **env); print(env, flush=True)

# 1. interpretação estruturada (Qwen3-4B, o mesmo modelo de alvo do v2) -------------------------------------------
SYS = ('You help a robotic wheelchair. Read the request and reply only with JSON: '
       '{"target": "<object, one to three English words>", "room": <one of ROOMS or null>, '
       '"time": {"kind": "now" | "yesterday" | "days_ago" | "usual", "k": <integer days, only for days_ago>}}. '
       'Use "room" only if the request names a room. Use "usual" when the request asks where the object is usually kept, '
       'and "now" for its current place (also for "is it back in its usual place"). ROOMS: ' + ', '.join(T['rooms']))


class Chat:
    def __init__(s):
        if MOCK:
            return
        import torch; from transformers import AutoTokenizer, AutoModelForCausalLM
        s.tok = AutoTokenizer.from_pretrained(LLM)
        s.m = AutoModelForCausalLM.from_pretrained(LLM, dtype=(torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16), device_map='cuda').eval()

    def __call__(s, system, user, n=96):
        if MOCK:
            w = re.findall(r'the ([a-z ]+?)(?: in| was| is|$|\?)', user.lower())
            k = re.findall(r'(\d) days ago', user)
            t = {'kind': 'days_ago', 'k': int(k[0])} if k else {'kind': 'yesterday'} if 'yesterday' in user else {'kind': 'usual'} if 'usually' in user else {'kind': 'now'}
            return json.dumps(dict(target=(w[0] if w else 'ball'), room=None, time=t))
        import torch
        x = s.tok.apply_chat_template([dict(role='system', content=system), dict(role='user', content=user)],
                                      add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda')
        with torch.inference_mode():
            o = s.m.generate(**x, max_new_tokens=n, do_sample=False)
        return s.tok.decode(o[0, x['input_ids'].shape[1]:], skip_special_tokens=True).strip()


todo = [(f'parse|{i["id"]}', i['text']) for i in T['instrucoes']]
if any(k not in DONE for k, _ in todo):
    llm = Chat(); save(f'rev|llm|{int(time.time())}', modelo=LLM, rev=rev(getattr(llm, 'm', None)))
    run(todo, lambda q: dict(texto=llm(SYS, q)), 'interpretação (Qwen3-4B)')
    del llm; free()


def target_of(iid):
    r = DONE.get(f'parse|{iid}', {}); m = re.search(r'\{.*\}', r.get('texto', ''), re.S)
    try:
        return json.loads(m.group(0))['target'].strip().lower()
    except Exception:
        return None


targets = sorted({t for t in (target_of(i['id']) for i in T['instrucoes']) if t})
V2 = json.load(open(f'{PKG}/verif2.json')) if os.path.exists(f'{PKG}/verif2.json') else None   # verificação 2: alvos das interpretações P0/P2 + guard2
if V2:
    targets = sorted(set(targets) | set(V2['alvos']))

# 2a. OpenCLIP (C1, como o RAG-pose do v2) ------------------------------------------------------------------------
if any(f'clip|{o}' not in DONE for o in targets) or 'clipmem' not in DONE:
    if MOCK:
        Em = np.random.default_rng(0).normal(size=(len(FR), 8)); Em /= np.linalg.norm(Em, axis=1, keepdims=True)
        enc_t = lambda o: (lambda v: v / np.linalg.norm(v))(np.random.default_rng(abs(hash(o)) % 2**32).normal(size=8))
    else:
        import torch, open_clip
        c, _, pre = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='laion400m_e32'); c.eval().cuda()
        tk = open_clip.get_tokenizer('ViT-B-32-quickgelu')
        with torch.no_grad():
            Em = torch.cat([torch.nn.functional.normalize(c.encode_image(torch.stack([pre(img(f['id'])) for f in FR[a:a + 32]]).cuda()))
                            for a in range(0, len(FR), 32)]).cpu().numpy()
        enc_t = lambda o: torch.nn.functional.normalize(c.encode_text(tk([f'a photo of a {o}']).cuda()))[0].detach().cpu().numpy()
    save('clipmem', n=len(FR))
    for o in targets:
        if f'clip|{o}' not in DONE:
            s = Em @ enc_t(o); ix = np.argsort(-s)[:K_TOP]; save(f'clip|{o}', frames=ix.tolist(), sim=s[ix].round(4).tolist())
    free()

# 2b. Qwen3-VL-Embedding: todas as similaridades alvo x quadro (os filtros de dia e cômodo são aplicados depois) ----
if any(f'vlemb|{o}' not in DONE for o in targets):
    if MOCK:
        V = np.random.default_rng(1).normal(size=(len(FR), 8)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        qv = lambda o: (lambda v: v / np.linalg.norm(v))(np.random.default_rng(abs(hash(o)) % 2**31).normal(size=8))
    else:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(VLEMB, device='cuda', trust_remote_code=True)
        save(f'rev|vlemb|{int(time.time())}', modelo=VLEMB, rev=getattr(st, '_commit_hash', None))
        V = np.concatenate([st.encode([img(f['id']) for f in FR[a:a + 16]], normalize_embeddings=True) for a in range(0, len(FR), 16)])
        qv = lambda o: st.encode([f'a photo of a {o}'], prompt='Retrieve images that show the object in the query.', normalize_embeddings=True)[0]
    for o in targets:
        if f'vlemb|{o}' not in DONE:
            save(f'vlemb|{o}', sim=(V @ qv(o)).round(5).tolist())
    del V; free()

# 2c. Qwen3-VL-Reranker sobre os 50 melhores de cada consulta, com e sem filtros (C5) --------------------------------
rr_items = []
for q in T['consultas_rr']:          # montadas pelo make_package: (alvo cru do texto, dias, cômodo) -> 50 candidatos
    pass
def rr_candidates(o, days, room):
    s = np.array(DONE[f'vlemb|{o}']['sim'])
    ok = np.array([(not days or f['day'] in days) and (room is None or f['room'] == room) for f in FR])
    s[~ok] = -np.inf; ix = [int(i) for i in np.argsort(-s)[:50] if np.isfinite(s[i])]
    return ix
for i in T['instrucoes']:
    o = target_of(i['id'])
    if o:
        rr_items.append((f'rr|{o}', o))
if V2:
    rr_items += [(f'rr|{o}', o) for o in V2['alvos']]
rr_items = list(dict(rr_items).items())
rr_items = [(k, o) for k, o in rr_items]
if any(k not in DONE for k, _ in rr_items):
    if MOCK:
        scorer = lambda o, ims: list(np.random.default_rng(len(o)).random(len(ims)))
    else:
        try:
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(VLRR, device='cuda', trust_remote_code=True)
            scorer = lambda o, ims: [float(x) for x in ce.predict([(f'a photo of a {o}', im) for im in ims])]
            save(f'rev|vlrr|{int(time.time())}', modelo=VLRR)
        except Exception as e:
            save('rev|vlrr|erro', erro=repr(e)[:400]); scorer = None
    if scorer:
        # reordena os 200 melhores sem filtro; os filtros de C5 são aplicados sobre essa lista no decide.py
        def rerank(o):
            s = np.array(DONE[f'vlemb|{o}']['sim']); ix = [int(i) for i in np.argsort(-s)[:200]]
            sc = scorer(o, [img(FR[i]['id']) for i in ix]); return dict(frames=ix, score=[round(x, 5) for x in sc])
        run(rr_items, rerank, 'reordenação (Qwen3-VL-Reranker)')
    scorer = ce = None; free()      # solta o reranker da GPU antes do Molmo3

# 3. Molmo3: segmentação do alvo nos quadros candidatos (C6) e legendas de todos os quadros (C2) ---------------------
cand = set()
for i in T['instrucoes']:
    o = target_of(i['id'])
    if not o:
        continue
    for k in (f'rr|{o}', f'vlemb|{o}'):
        r = DONE.get(k)
        if r and 'frames' in r:
            cand |= {(fi, o) for fi in r['frames'][:60]}
        elif r and 'sim' in r:
            cand |= {(int(fi), o) for fi in np.argsort(-np.array(r['sim']))[:60]}
seg = [(f'seg|{FR[fi]["id"]}|{o}', FR[fi]['id'], o) for fi, o in sorted(cand)]
if os.path.exists(f'{PKG}/seg_extra.json'):    # verificação do piloto: candidatos novos com os filtros corrigidos
    have = {k for k, *_ in seg}
    seg += [(f'seg|{i}|{o}', int(i), o) for i, o in json.load(open(f'{PKG}/seg_extra.json')) if f'seg|{i}|{o}' not in have]
if V2:   # para cada (alvo, dias, cômodo) que o decide vai consultar: os 10 primeiros do reordenador, como no C6
    have = {k for k, *_ in seg}
    for o, days, room in V2['combos']:
        r = DONE.get(f'rr|{o}')
        if not r or 'frames' not in r:
            continue
        order = [r['frames'][j] for j in np.argsort(-np.array(r['score']))]
        top = [fi for fi in order if (not days or FR[fi]['day'] in days) and (room is None or FR[fi]['room'] == room)][:K_RR]
        for fi in top:
            k = f'seg|{FR[fi]["id"]}|{o}'
            if k not in have:
                seg.append((k, FR[fi]['id'], o)); have.add(k)
caps = [(f'leg|{f["id"]}', f['id']) for f in FR]


class Molmo:
    def __init__(s):
        if MOCK:
            return
        import torch; from transformers import AutoModelForImageTextToText, AutoProcessor
        s.dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16   # T4 (Turing) não tem bfloat16 nativo
        s.p = AutoProcessor.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True)
        try:     # mesma salvaguarda do v2: sem device_map, carrega na CPU e move para a GPU
            s.m = AutoModelForImageTextToText.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True, dtype=s.dt, device_map='cuda').eval()
        except (ValueError, NotImplementedError, TypeError) as e:
            print('device_map indisponivel:', e)
            s.m = AutoModelForImageTextToText.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True, dtype=s.dt).to('cuda').eval()
        s.small = None
        if s.dt == torch.float16:   # resolve_grounding preenche logits com SMALL_VALUE, que estoura em float16 (T4)
            import sys as _s
            mod = _s.modules[type(s.m).__module__]
            if hasattr(mod, 'SMALL_VALUE'):
                s.small = (float(mod.SMALL_VALUE), -6.0e4); mod.SMALL_VALUE = -6.0e4

    def __call__(s, im, prompt, n):
        if MOCK:
            return dict(text='mock caption', multi_modal=[dict(type='segmentation', confidence=0.6, masks=[dict(size=[480, 640], counts='x')])])
        import torch
        msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=prompt)])]
        x = s.p.apply_chat_template(msg, images=[im], tokenize=True).to('cuda')
        for k, v in list(x.items()):      # imagens saem do processador em float32; o modelo está em s.dt (float16 na T4)
            if torch.is_tensor(v) and v.is_floating_point():
                x[k] = v.to(s.dt)
        with torch.inference_mode():
            o = s.m.generate(**x, max_new_tokens=n, do_sample=False, return_dict_in_generate=True)
        return s.p.decode(o.sequences[0, x['input_ids'].shape[1]:], o.grounding[0], images=[im])


if any(k not in DONE for k in [s[0] for s in seg] + [c[0] for c in caps]):
    if not MOCK:
        import torch
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
        assert vram >= 14, f'GPU com {vram:.0f} GB: o Molmo3-4B (cerca de 8 GB em 16 bits) não cabe; use T4, L4 ou A100'
    try:
        molmo = Molmo()
    except Exception as e:      # registra a causa no respostas.jsonl antes de parar
        import traceback; save(f'rev|molmo|erro|{int(time.time())}', modelo=MOLMO, erro=repr(e)[:500], trace=traceback.format_exc()[-1500:]); raise
    save(f'rev|molmo|{int(time.time())}', modelo=MOLMO, rev=rev(getattr(molmo, 'm', None)), dtype=str(getattr(molmo, 'dt', None)), small_value=getattr(molmo, 'small', None))

    def segment(i, o):
        d = molmo(img(i), f'Segment the {o}.', 256); els = [e for e in d['multi_modal'] if e.get('masks')]
        return dict(conf=els[0].get('confidence') if els else None, masks=[r for e in els for r in e['masks']][:4])
    run(seg, segment, 'segmentação (Molmo3-4B)')
    run(caps, lambda i: dict(legenda=molmo(img(i), 'Describe the room and the visible objects in this image in at most two sentences.', 90)['text']), 'legendas (Molmo3-4B)')
    del molmo; free()

# 4. C2: legendas + Qwen3-Embedding + agente no estilo do ReMEmbR (prompts do v2) ------------------------------------
A1 = ('You search a robot memory to find where an object is. Each memory has an id, a day, a time in seconds, the robot position (x, y) in meters and a caption. '
      'Reply only with JSON: {"queries":[...]} with at most 3 queries. Each query is {"tool":"text","arg":"words"}, {"tool":"position","arg":[x,y]} or {"tool":"day","arg":day}. If the memories already answer the request, reply {"queries":[]}.')
A2 = ('You choose where a robot must go to fulfil a request, using the retrieved memories. Today is day DAY. '
      'Reply only with JSON: {"answer":{"x":number,"y":number,"memory":id}}.')
if any(f'agent|{i["id"]}' not in DONE for i in T['instrucoes']):
    if MOCK:
        CE = np.random.default_rng(2).normal(size=(len(FR), 8)); CE /= np.linalg.norm(CE, axis=1, keepdims=True)
        etxt = lambda t: (lambda v: v / np.linalg.norm(v))(np.random.default_rng(abs(hash(t)) % 2**31).normal(size=8))
    else:
        from sentence_transformers import SentenceTransformer
        se = SentenceTransformer(EMB, device='cuda')
        CE = se.encode([DONE[f'leg|{f["id"]}'].get('legenda', '') for f in FR], normalize_embeddings=True, batch_size=32)
        etxt = lambda t: se.encode([t], prompt_name='query', normalize_embeddings=True)[0]
    llm = Chat()

    def fmt(ix):
        return '\n'.join(f'id={j} day={FR[j]["day"]} t={FR[j]["t"] % 86400:.0f} x={FR[j]["pose"][0]:.2f} y={FR[j]["pose"][1]:.2f}: '
                         f'{DONE[f"leg|{FR[j]["id"]}"].get("legenda", "")[:160]}' for j in ix)

    def agent(q, day):
        ix = list(np.argsort(-(CE @ etxt(q)))[:8]); log = []
        for _ in range(3):
            r = llm(A1, f'Request: {q}\nToday is day {day}.\nMemories:\n{fmt(ix)}', 128); log.append(r)
            m = re.search(r'\{.*\}', r, re.S)
            try:
                qs = json.loads(m.group(0)).get('queries', [])
            except Exception:
                qs = []
            if not qs:
                break
            for x in qs[:3]:
                if x.get('tool') == 'text':
                    ix += list(np.argsort(-(CE @ etxt(str(x.get('arg', q)))))[:5])
                elif x.get('tool') == 'position':
                    P = np.array([f['pose'][:2] for f in FR]); ix += list(np.argsort(np.linalg.norm(P - np.array(x['arg'][:2], float), axis=1))[:5])
                elif x.get('tool') == 'day':
                    ix += [j for j in np.argsort(-(CE @ etxt(q))) if FR[j]['day'] == int(x['arg'])][:5]
            ix = list(dict.fromkeys(int(j) for j in ix))[:24]
        r = llm(A2.replace('DAY', str(day)), f'Request: {q}\nMemories:\n{fmt(ix)}', 64); log.append(r)
        return dict(resposta=r, log=log)
    run([(f'agent|{i["id"]}', i['text'], i['query_day']) for i in T['instrucoes']], agent, 'agente com legendas (C2)')
    del llm; free()
print('FIM', flush=True)
