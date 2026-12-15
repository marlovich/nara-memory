"""Teste da solução para a falha principal: indexar recortes do quadro em vez do quadro inteiro.
OpenCLIP ViT-B-32 (laion400m_e32, local, CPU). Para cada quadro da memória: embedding do quadro inteiro e de 13 recortes
(grade 2x2 e 3x3). Pontuação do quadro = similaridade do quadro inteiro (base) ou máximo entre os recortes (recortes).
Medida: posição do melhor quadro que vê o alvo (geometria, coverage_diag.json), com o filtro de dia da interpretação.
Uso (ambiente ros): crop_retrieval.py <coverage_diag.json> <memória> <saida.json>"""
import sys, os, json, numpy as np, torch, open_clip
from PIL import Image
COV, MEM, OUT = sys.argv[1:4]
torch.set_num_threads(2)
W = os.path.expanduser('/home/claude/vla_rag/weights/vit_b_32-quickgelu-laion400m_e32-46683a32.pt')
model, _, pre = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained=W); model.eval()
tok = open_clip.get_tokenizer('ViT-B-32-quickgelu')
FR = json.load(open(f'{MEM}/frames.json'))
CACHE = '/home/claude/nara-memory/data/cache_crops_vitb32.npz'
def boxes(w, h):
    B = [(0, 0, w, h)]
    for n in (2, 3):
        sw, sh = w / n, h / n
        for i in range(n):
            for j in range(n):
                B.append((int(i * sw), int(j * sh), int((i + 1) * sw), int((j + 1) * sh)))
    return B
if os.path.exists(CACHE):
    E = np.load(CACHE)['E']
else:
    E = []
    with torch.no_grad():
        for k, f in enumerate(FR):
            im = Image.open(f"{MEM}/{f['id']:04d}.png").convert('RGB'); x = torch.stack([pre(im.crop(b)) for b in boxes(*im.size)])
            e = model.encode_image(x); E.append((e / e.norm(dim=-1, keepdim=True)).numpy().astype(np.float16))
            if k % 100 == 0: print(k, flush=True)
    E = np.stack(E); os.makedirs(os.path.dirname(CACHE), exist_ok=True); np.savez(CACHE, E=E)
cov = json.load(open(COV))['instrucoes']
I = {json.loads(l)['id']: json.loads(l) for l in open('config/worlds/W1/instructions_day3.jsonl')}
sys.path.insert(0, 'src/experiments/coverage'); from coverage_diag_vis import visible_frames  # noqa
days_of = lambda r: {r['goal_day']} if r.get('time') else None
rows = []
with torch.no_grad():
    for r in cov:
        q = r.get('llm_target') or r['target']
        t = model.encode_text(tok([f'a photo of a {q}'])); t = (t / t.norm(dim=-1, keepdim=True)).numpy()[0]
        S = E.astype(np.float32) @ t                      # (quadros, 14)
        vis = set(visible_frames(r))
        cand = [k for k, f in enumerate(FR) if f['day'] in days_of(r)] if days_of(r) else list(range(len(FR)))
        out = {}
        for name, sc in (('quadro', S[:, 0]), ('recortes', S[:, 1:].max(1)), ('quadro+recortes', S.max(1))):
            order = sorted(cand, key=lambda k: -sc[k]); out[name] = min([order.index(k) for k in vis if k in order], default=None)
        rows.append(dict(id=r['id'], classe=r['classe'], family=I[r['id']].get('family'), query=q, **{f'rank_{k}': v for k, v in out.items()}))
def summ(R):
    s = {}
    for k in ('quadro', 'recortes', 'quadro+recortes'):
        v = [x[f'rank_{k}'] for x in R if x[f'rank_{k}'] is not None]
        s[k] = dict(r10=sum(x < 10 for x in v), r50=sum(x < 50 for x in v), mediana=float(np.median(v)) if v else None, n=len(R))
    return s
res = dict(todas=summ(rows), falhas=summ([r for r in rows if r['classe'] != 'recuperado']), recuperadas=summ([r for r in rows if r['classe'] == 'recuperado']), instrucoes=rows)
json.dump(res, open(OUT, 'w'), indent=1, ensure_ascii=False)
for k in ('todas', 'falhas', 'recuperadas'): print(k, res[k])
