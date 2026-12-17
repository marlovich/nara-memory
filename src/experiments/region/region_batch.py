"""Lote de GPU da busca por regiões (Colab, T4 ou melhor). Retomável: o que já está em respostas.jsonl é pulado.

Cada quadro da memória vira 14 regiões: a imagem inteira e 13 recortes (grades 2x2 e 3x3, as mesmas do teste em CPU).
Etapas:
  1. Qwen3-VL-Embedding em todas as regiões (812 x 14), gravado em partes; depois, para cada consulta,
     rvl|<q>: nota de cada quadro = maior similaridade entre suas regiões, e a região que deu a nota.
  2. rrr|<id>|<dias>: Qwen3-VL-Reranker no recorte da melhor região dos 50 melhores quadros dos dias do pedido
     (para pedidos de hábito, 30 por dia).
  3. Molmo3 (mesma revisão do piloto) nos 10 melhores quadros de cada lista reordenada:
     segc|<quadro>|<q>|<região>: segmentação no recorte ampliado, com a máscara devolvida ao quadro inteiro (480x640);
     seg|<quadro>|<q>: segmentação no quadro inteiro, quando o piloto ainda não a tem.
Com --filtro (segunda rodada): recortes quase uniformes (teto, parede lisa; desvio-padrão de cinza < 3 no quadro original,
lista em region.json/uniforme) não entram na nota do quadro. As chaves ganham o sufixo u (rvlu, rrru), as respostas vão para
respostas_u.jsonl, e as segmentações já feitas na primeira rodada (respostas.jsonl) são reaproveitadas.
Etapa 4 (controle): OpenCLIP ViT-B/32 em todas as regiões, para refazer o teste em CPU; grava clip_scores.npz.
Uso: python region_batch.py <pacote> <saida> --etapa 1|2|3|4 [--filtro]
"""
import os, sys, json, time, gc
import numpy as np
from PIL import Image

PKG, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
FILT = '--filtro' in sys.argv; SUF = 'u' if FILT else ''
F = f'{OUT}/respostas_u.jsonl' if FILT else f'{OUT}/respostas.jsonl'
ETAPA = int(sys.argv[sys.argv.index('--etapa') + 1]) if '--etapa' in sys.argv else 0
H = json.load(open(f'{PKG}/region.json')); FR = H['quadros']; NQ = len(FR)
VLEMB, VLRR = 'Qwen/Qwen3-VL-Embedding-2B', 'Qwen/Qwen3-VL-Reranker-2B'
MOLMO, MOLMO_REV = 'allenai/Molmo3-4B', '652d8f8166420a34bab1cde0a841290eb1c43f4d'
K_RR, K_RR_DIA, K_SEG = 50, 30, 10
DONE = {}
for fn in ([f'{OUT}/respostas.jsonl'] if FILT else []) + [F]:
    if not os.path.exists(fn):
        continue
    for l in open(fn):
        try:
            r = json.loads(l); DONE[r['k']] = r
        except json.JSONDecodeError:
            pass
OLDSEG = set(H['seg_existentes'])
UNI = np.array(H['uniforme'], bool) if FILT else np.zeros((NQ, 14), bool)
assert UNI.shape == (NQ, 14) and not UNI[:, 0].any()


def save(k, **v):
    r = dict(k=k, **v); DONE[k] = r
    with open(F, 'a') as f:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')


def boxes(w, h):   # idêntico ao teste em CPU (crop_retrieval.py)
    B = [(0, 0, w, h)]
    for n in (2, 3):
        sw, sh = w / n, h / n
        for i in range(n):
            for j in range(n):
                B.append((int(i * sw), int(j * sh), int((i + 1) * sw), int((j + 1) * sh)))
    return B


def img(i):
    return Image.open(f'{PKG}/img/{i:04d}.webp').convert('RGB')


def region(i, r):
    im = img(i); return im.crop(boxes(*im.size)[r])


def free():
    gc.collect(); import torch; torch.cuda.empty_cache()


import torch
assert torch.cuda.is_available(), 'Ative a GPU do notebook.'
DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
save(f'env|{int(time.time())}', gpu=torch.cuda.get_device_name(0), pacote=H['hash'], etapa=ETAPA)
t0 = time.time()
Q = sorted({i['alvo'] for i in H['instrucoes'] if i['alvo']})
PROMPT = 'Retrieve images that show the object in the query.'

# 1. embeddings das regiões ------------------------------------------------------------------------------------------
if ETAPA in (0, 1):
    from sentence_transformers import SentenceTransformer
    st = None; CH = 32
    for a in range(0, NQ, CH):
        fn = f'{OUT}/regemb_{a:04d}.npy'
        if os.path.exists(fn):
            continue
        st = st or SentenceTransformer(VLEMB, device='cuda', trust_remote_code=True)
        ims = [region(f['id'], r) for f in FR[a:a + CH] for r in range(14)]
        E = np.concatenate([st.encode(ims[b:b + 16], normalize_embeddings=True) for b in range(0, len(ims), 16)])
        np.save(fn, E.astype(np.float16)); print(f'   regiões {a + CH}/{NQ}  {(time.time() - t0) / 60:.1f} min', flush=True)
    V = np.concatenate([np.load(f'{OUT}/regemb_{a:04d}.npy') for a in range(0, NQ, CH)]).astype(np.float32).reshape(NQ, 14, -1)
    st = st or SentenceTransformer(VLEMB, device='cuda', trust_remote_code=True)
    for q in Q:
        if f'rvl{SUF}|{q}' in DONE:
            continue
        e = st.encode([f'a photo of a {q}'], prompt=PROMPT, normalize_embeddings=True)[0]
        S = V @ e; S[UNI] = -9.0
        save(f'rvl{SUF}|{q}', inteiro=S[:, 0].round(5).tolist(), nota=S.max(1).round(5).tolist(), regiao=S.argmax(1).tolist())
    del st, V; free()
    print('1. embeddings ok', round((time.time() - t0) / 60, 1), 'min', flush=True)


def listas():
    """(chave, alvo, dias) de cada lista a reordenar."""
    out = []
    for i in H['instrucoes']:
        if not i['alvo']:
            continue
        dsets = [[d] for d in i['dias']] if i['habitual'] else [i['dias']]
        for days in dsets:
            out.append((f'rrr{SUF}|{i["id"]}|{"-".join(map(str, days)) or "todos"}', i['alvo'], days, K_RR_DIA if i['habitual'] else K_RR))
    return out


# 2. reordenação pelo recorte ----------------------------------------------------------------------------------------
if ETAPA in (0, 2):
    from sentence_transformers import CrossEncoder
    ce = None
    for k, q, days, kk in listas():
        if k in DONE:
            continue
        r = DONE[f'rvl{SUF}|{q}']; s = np.array(r['nota'])
        ix = [int(j) for j in np.argsort(-s) if not days or FR[int(j)]['day'] in days][:kk]
        ce = ce or CrossEncoder(VLRR, device='cuda', trust_remote_code=True)
        sc = ce.predict([(f'a photo of a {q}', region(FR[j]['id'], r['regiao'][j])) for j in ix], batch_size=8, show_progress_bar=False)
        save(k, frames=ix, regioes=[r['regiao'][j] for j in ix], score=[round(float(x), 5) for x in sc], nota=[round(float(s[j]), 5) for j in ix])
        print('   rr', k, round((time.time() - t0) / 60, 1), 'min', flush=True)
    del ce; free()
    print('2. reordenação ok', round((time.time() - t0) / 60, 1), 'min', flush=True)

# 3. Molmo3 -----------------------------------------------------------------------------------------------------------
if ETAPA in (0, 3):
    from pycocotools import mask as M
    need = []
    for k, q, days, kk in listas():
        r = DONE.get(k)
        if not r:
            continue
        order = np.argsort(-np.array(r['score']))[:K_SEG]
        for rank, o in enumerate(order):
            fi, reg = r['frames'][o], r['regioes'][o]; fid = FR[fi]['id']
            if reg and f'segc|{fid}|{q}|{reg}' not in DONE:
                need.append((rank, f'segc|{fid}|{q}|{reg}', fid, q, reg))
            if f'seg|{fid}|{q}' not in DONE and f'seg|{fid}|{q}' not in OLDSEG:
                need.append((rank, f'seg|{fid}|{q}', fid, q, 0))
    need = sorted(dict((x[1], x) for x in sorted(need, reverse=True)).values())
    print('3. segmentações a fazer:', len(need), flush=True)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    p = AutoProcessor.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True)
    mm = AutoModelForImageTextToText.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True, dtype=DT, device_map='cuda').eval()
    if DT == torch.float16:   # T4: mesma correção do piloto
        mod = sys.modules[type(mm).__module__]
        if hasattr(mod, 'SMALL_VALUE'):
            mod.SMALL_VALUE = -6.0e4
    for n, (_, k, fid, q, reg) in enumerate(need, 1):
        full = img(fid); W0, H0 = full.size; b = boxes(W0, H0)[reg]
        im = full.crop(b)
        if reg:   # amplia o recorte para o tamanho do quadro
            s = W0 / im.size[0]; im = im.resize((W0, int(round(im.size[1] * s))), Image.BICUBIC)
        msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=f'Segment the {q}.')])]
        x = p.apply_chat_template(msg, images=[im], tokenize=True).to('cuda')
        for kk, v in list(x.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                x[kk] = v.to(DT)
        try:
            with torch.inference_mode():
                o = mm.generate(**x, max_new_tokens=256, do_sample=False, return_dict_in_generate=True)
            d = p.decode(o.sequences[0, x['input_ids'].shape[1]:], o.grounding[0], images=[im])
            els = [e for e in d['multi_modal'] if e.get('masks')]
            masks = [r for e in els for r in e['masks']][:4]
            if reg:   # devolve cada máscara ao quadro inteiro
                out = []
                for rle in masks:
                    m = M.decode(dict(size=rle['size'], counts=rle['counts'].encode() if isinstance(rle['counts'], str) else rle['counts']))
                    m = np.array(Image.fromarray(m * 255).resize((b[2] - b[0], b[3] - b[1]), Image.NEAREST)) > 127
                    F0 = np.zeros((H0, W0), np.uint8); F0[b[1]:b[3], b[0]:b[2]] = m
                    e = M.encode(np.asfortranarray(F0)); out.append(dict(size=[H0, W0], counts=e['counts'].decode()))
                masks = out
            save(k, conf=els[0].get('confidence') if els else None, masks=masks, regiao=reg, caixa=list(b))
        except Exception as e:
            save(k, erro=repr(e)[:300])
        if n % 50 == 0:
            print(f'   {n}/{len(need)}  {(time.time() - t0) / 60:.0f} min', flush=True)
# 4. controle: OpenCLIP ViT-B/32 (o modelo do teste em CPU) em todas as regiões ---------------------------------------
if ETAPA == 4:
    import open_clip
    fn = f'{OUT}/clip_scores.npz'
    if not os.path.exists(fn):
        model, _, pre = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai'); tok = open_clip.get_tokenizer('ViT-B-32')
        model = model.cuda().eval(); E = []
        with torch.no_grad():
            for a in range(NQ):
                x = torch.stack([pre(region(FR[a]['id'], r)) for r in range(14)]).cuda()
                e = model.encode_image(x); E.append((e / e.norm(dim=-1, keepdim=True)).float().cpu().numpy())
            E = np.stack(E)
            T = model.encode_text(tok([f'a photo of a {q}' for q in Q]).cuda()); T = (T / T.norm(dim=-1, keepdim=True)).float().cpu().numpy()
        np.savez_compressed(fn, consultas=np.array(Q), S=np.einsum('frd,qd->qfr', E, T).astype(np.float16))
    print('4. OpenCLIP ok', flush=True)
print('FIM', round((time.time() - t0) / 60, 1), 'min', flush=True)
