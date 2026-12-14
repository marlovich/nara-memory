"""Testes de interpretação (P0 a P5) no Colab: só texto, sem imagens.

Variantes de prompt sobre o mesmo Qwen3-4B-Instruct-2507 do piloto, mais o Qwen3-4B-Thinking-2507 (P4):
  P0   prompt do piloto, sem exemplos
  P1   P0 + 6 exemplos resolvidos (objetos que NÃO existem no W1: guarda-chuva, notebook, chaves...)
  P2   P0 + inventário de objetos vistos na memória (tirado das 812 legendas do Molmo3 pelo próprio LLM)
  P12  P1 + P2
  P3   duas passadas: análise livre, depois só a formatação em JSON
  P4   Qwen3-4B-Thinking-2507 com o prompt P0 (raciocínio limitado a 2048 tokens)
  P5b..P5e  quatro formatações do P0 com o mesmo conteúdo (P5a = P0)
A verificação (guard2) e a pontuação são feitas depois, fora do Colab. No fim, o Qwen3-Embedding-0.6B associa cada alvo
devolvido ao objeto mais próximo entre os 15 do W1 (só para avaliar; o sistema real busca nas imagens).
Saída: respostas_interp.jsonl, retomável. MOCK=1 roda sem GPU.
Uso: python interp_batch.py <pacote> <saida> [--limite N]
"""
import os, sys, json, re, time, gc, platform

PKG, OUT = sys.argv[1], sys.argv[2]
LIM = int(sys.argv[sys.argv.index('--limite') + 1]) if '--limite' in sys.argv else None
MOCK = os.environ.get('MOCK') == '1'; os.makedirs(OUT, exist_ok=True); F = f'{OUT}/respostas_interp.jsonl'
LLM, THINK, EMB = 'Qwen/Qwen3-4B-Instruct-2507', 'Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3-Embedding-0.6B'
P = json.load(open(f'{PKG}/pacote_interp.json'))
INS, ROOMS, LEG, LABELS = P['instrucoes'], P['rooms'], P['legendas'], P['rotulos']
BATCH = int(os.environ.get('BATCH', 16))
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


def free():
    gc.collect()
    if not MOCK:
        import torch; torch.cuda.empty_cache()


R = ', '.join(ROOMS)
SYS = ('You help a robotic wheelchair. Read the request and reply only with JSON: '
       '{"target": "<object, one to three English words>", "room": <one of ROOMS or null>, '
       '"time": {"kind": "now" | "yesterday" | "days_ago" | "usual", "k": <integer days, only for days_ago>}}. '
       'Use "room" only if the request names a room. Use "usual" when the request asks where the object is usually kept, '
       'and "now" for its current place (also for "is it back in its usual place"). ROOMS: ' + R)
# P5: mesmo conteúdo, outra formatação (Sclar et al., ICLR 2024)
P5 = {
    'P5b': ('# Task\nYou assist a robotic wheelchair.\n\n# Output\nOnly JSON with keys:\n- target: the object, 1-3 English words\n'
            f'- room: one of [{R}] or null\n- time: {{"kind": now|yesterday|days_ago|usual, "k": days (days_ago only)}}\n\n'
            '# Rules\n- room: only if the request names a room\n- usual: where the object is usually kept\n'
            '- now: its current place, also for "is it back in its usual place"'),
    'P5c': ('<role>assistant of a robotic wheelchair</role>\n<format>JSON only: {"target": str (1-3 English words), '
            f'"room": one of {R} or null, "time": {{"kind": "now"|"yesterday"|"days_ago"|"usual", "k": int for days_ago}}}}</format>\n'
            '<rules>room only when the request names a room; usual = where it is usually kept; now = current place, '
            'including "is it back in its usual place"</rules>'),
    'P5d': (f'Wheelchair request -> JSON {{target, room, time}}. target: object (1-3 words). room: {R} or null, only if named. '
            'time.kind: now|yesterday|days_ago|usual (+k for days_ago); usual = usually kept; "back in its usual place" = now.'),
    'P5e': ('Rules: give a room only if the request names one; "usual" means where the object is usually kept; "now" means its '
            'current place, also for "is it back in its usual place". You help a robotic wheelchair. ROOMS: ' + R +
            '. Reply only with JSON: {"target": "<object, one to three English words>", "room": <room or null>, '
            '"time": {"kind": "now" | "yesterday" | "days_ago" | "usual", "k": <days, only for days_ago>}}.'),
}
# P1: exemplos com objetos que não existem no W1, para não vazar o gabarito
SHOTS = [
    ("I'm in the bedroom, take me to the umbrella", {"target": "umbrella", "room": None, "time": {"kind": "now"}}),
    ("Bring me to the laptop in the family room", {"target": "laptop", "room": "family room", "time": {"kind": "now"}}),
    ("My phone is almost dead", {"target": "phone charger", "room": None, "time": {"kind": "now"}}),
    ("Where were my keys three days ago? Take me there", {"target": "keys", "room": None, "time": {"kind": "days_ago", "k": 3}}),
    ("Go to where the mop is normally kept", {"target": "mop", "room": None, "time": {"kind": "usual"}}),
    ("Is the ironing board back in its usual place? Take me to it", {"target": "ironing board", "room": None, "time": {"kind": "now"}}),
]
ANALYSE = ('You help a robotic wheelchair. Think step by step, in at most five short sentences: which physical object would '
           'satisfy the request; whether the request says in which room the OBJECT is (not where the user is); and which time '
           'it refers to (now, yesterday, some days ago, or where it is usually kept). Do not write JSON.')


class Chat:
    def __init__(s, name):
        s.name = name
        if MOCK:
            return
        import torch; from transformers import AutoTokenizer, AutoModelForCausalLM
        s.tok = AutoTokenizer.from_pretrained(name, padding_side='left')
        dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16   # T4: float16
        s.m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, device_map='cuda').eval()

    def batch(s, convs, n=128, sample=False):
        if MOCK:
            out = []
            for c in convs:
                u = c[-1]['content'].split('\n')[0].lower(); w = re.findall(r'the ([a-z ]+?)(?: in| was| is| that|$|\?|,)', u)
                out.append(json.dumps(dict(target=(w[-1] if w else 'ball'), room=None, time={'kind': 'now'})) if 'JSON' in c[0]['content'] or 'json' in c[0]['content']
                           else 'The user wants the object mentioned.')
            return out
        import torch
        txt = [s.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        x = s.tok(txt, return_tensors='pt', padding=True).to('cuda')
        kw = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if sample else dict(do_sample=False)
        with torch.inference_mode():
            o = s.m.generate(**x, max_new_tokens=n, pad_token_id=s.tok.pad_token_id or s.tok.eos_token_id, **kw)
        return [s.tok.decode(r[x['input_ids'].shape[1]:], skip_special_tokens=True).strip() for r in o]


def rev(m):
    try:
        return getattr(getattr(m, 'config', None), '_commit_hash', None)
    except Exception:
        return None


def run(items, fn, name, bs=BATCH):
    """items: [(chave, conversa)]; fn: lote de conversas -> lote de textos."""
    todo = [i for i in items if i[0] not in DONE][:LIM]; t0 = time.time()
    print(f'== {name}: {len(items) - len(todo)} prontos, {len(todo)} a fazer', flush=True)
    for b in range(0, len(todo), bs):
        part = todo[b:b + bs]; t = time.time()
        try:
            outs = fn([c for _, c in part])
        except Exception as e:
            import traceback
            save(f'rev|falha|{name}|{int(time.time())}', item=part[0][0], erro=repr(e)[:500], trace=traceback.format_exc()[-2500:]); raise
        for (k, _), o in zip(part, outs):
            save(k, texto=o, s=round((time.time() - t) / len(part), 3))
        print(f'   {min(b + bs, len(todo))}/{len(todo)}  {(time.time() - t0) / min(b + bs, len(todo)):.2f} s por item', flush=True)


def conv(system, user, shots=()):
    c = [dict(role='system', content=system)]
    for q, a in shots:
        c += [dict(role='user', content=q), dict(role='assistant', content=json.dumps(a))]
    return c + [dict(role='user', content=user)]


if not MOCK:
    import torch
    save(f'env|{int(time.time())}', gpu=torch.cuda.get_device_name(0), python=platform.python_version(), torch=torch.__version__,
         pacote=P['sha256'])

# 1. Instruct: inventário, P0, P1, P2, P12, P3 e P5 ---------------------------------------------------------------------
need = any(f'{v}|{i["id"]}' not in DONE for v in ['P0', 'P1', 'P2', 'P12', 'P3b'] + list(P5) for i in INS)
if need:
    llm = Chat(LLM); save(f'rev|llm|{int(time.time())}', modelo=LLM, rev=rev(getattr(llm, 'm', None)))
    # inventário: o LLM lista objetos de cada bloco de 40 legendas; a união vira a lista do P2
    INV_SYS = ('List the movable household objects mentioned in these captions of a home robot camera, one per line, '
               'singular, lowercase, one to three words. Ignore furniture, walls, floors, doors and windows.')
    chunks = [(f'inv|{j}', conv(INV_SYS, '\n'.join(LEG[j:j + 40]))) for j in range(0, len(LEG), 40)]
    run(chunks, lambda cs: llm.batch(cs, n=200), 'inventário', bs=4)
    inv = sorted({re.sub(r'^[-*\d.\s]+', '', l).strip().lower() for k, r in DONE.items() if k.startswith('inv|')
                  for l in r['texto'].splitlines() if 1 <= len(l.split()) <= 4 and len(l) < 40} - {''})
    if 'inventario' not in DONE and all(k in DONE for k, _ in chunks):   # só grava com todos os blocos prontos
        save('inventario', itens=inv)
    inv = DONE['inventario']['itens'] if 'inventario' in DONE else inv
    SYS2 = SYS + '\nObjects seen in this home: ' + ', '.join(inv[:80]) + '. When the request implies an object without naming it, prefer one of these.'
    V = {'P0': lambda q: conv(SYS, q), 'P1': lambda q: conv(SYS, q, SHOTS), 'P2': lambda q: conv(SYS2, q),
         'P12': lambda q: conv(SYS2, q, SHOTS)}
    V.update({k: (lambda q, t=t: conv(t, q)) for k, t in P5.items()})
    for v, mk in V.items():
        run([(f'{v}|{i["id"]}', mk(i['text'])) for i in INS], lambda cs: llm.batch(cs, n=96), v)
    run([(f'P3a|{i["id"]}', conv(ANALYSE, i['text'])) for i in INS], lambda cs: llm.batch(cs, n=160), 'P3 análise')
    run([(f'P3b|{i["id"]}', conv(SYS, i['text'] + '\n\nAnalysis of the request:\n' + DONE[f'P3a|{i["id"]}']['texto']))
         for i in INS if f'P3a|{i["id"]}' in DONE], lambda cs: llm.batch(cs, n=96), 'P3 formatação')
    del llm; free()

# 2. Thinking (P4): amostragem recomendada no cartão do modelo, semente fixa, 2048 tokens no máximo --------------------
if any(f'P4|{i["id"]}' not in DONE for i in INS):
    if not MOCK:
        torch.manual_seed(2026)
    th = Chat(THINK); save(f'rev|think|{int(time.time())}', modelo=THINK, rev=rev(getattr(th, 'm', None)), max_new_tokens=2048,
                           amostragem='temperature 0.6, top_p 0.95, top_k 20, seed 2026')
    run([(f'P4|{i["id"]}', conv(SYS, i['text'])) for i in INS], lambda cs: th.batch(cs, n=2048, sample=True), 'P4 thinking',
        bs=int(os.environ.get('BATCH_THINK', 8)))
    del th; free()

# 3. Associação de cada alvo devolvido a um dos 15 objetos (só para avaliar) --------------------------------------------
tg = set()
for k, r in DONE.items():
    if re.match(r'^P(0|1|2|12|3b|4|5[b-e])\|', k):
        t = r['texto'].split('</think>')[-1]
        m = re.search(r'"target"\s*:\s*"([^"]+)"', t)
        if m:
            tg.add(m.group(1).strip().lower())
todo = sorted(x for x in tg if f'res|{x}' not in DONE)
if todo:
    if MOCK:
        for x in todo:
            save(f'res|{x}', rotulo=LABELS[0], sim=0.0)
    else:
        from sentence_transformers import SentenceTransformer
        e = SentenceTransformer(EMB, device='cuda'); save(f'rev|emb|{int(time.time())}', modelo=EMB)
        L = e.encode([l['texto'] for l in LABELS], normalize_embeddings=True)
        Q = e.encode(todo, prompt='Instruct: Given an object name, find the household object it refers to\nQuery: ', normalize_embeddings=True)
        S = Q @ L.T
        for x, srow in zip(todo, S):
            j = int(srow.argmax()); save(f'res|{x}', rotulo=LABELS[j]['id'], sim=round(float(srow[j]), 4),
                                         sims=[round(float(v), 4) for v in srow])
print('FIM', flush=True)
