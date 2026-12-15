"""Verificação ao chegar com o Molmo3 (Colab): para cada imagem da câmera na pose final, pede a segmentação do alvo
nomeado pelo LLM e grava a confiança e a área da máscara. Retomável. Uso: python verify_batch.py <pacote> <saida>"""
import os, sys, json, time
from PIL import Image
PKG, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); F = f'{OUT}/verificacao.jsonl'
MOLMO, MOLMO_REV = 'allenai/Molmo3-4B', '652d8f8166420a34bab1cde0a841290eb1c43f4d'
T = json.load(open(f'{PKG}/chegadas.json'))
DONE = set()
if os.path.exists(F):
    for l in open(F):
        try:
            DONE.add(json.loads(l)['k'])
        except Exception:
            pass
todo = [t for t in T if f'verif|{t["img"]}|{t["label"]}' not in DONE]
print(len(T), 'imagens,', len(todo), 'a fazer', flush=True)
if todo:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    p = AutoProcessor.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True)
    mm = AutoModelForImageTextToText.from_pretrained(MOLMO, revision=MOLMO_REV, trust_remote_code=True, dtype=DT, device_map='cuda').eval()
    if DT == torch.float16:
        mod = sys.modules[type(mm).__module__]
        if hasattr(mod, 'SMALL_VALUE'):
            mod.SMALL_VALUE = -6.0e4
    t0 = time.time()
    for n, t in enumerate(todo, 1):
        im = Image.open(f'{PKG}/img/{t["img"]}').convert('RGB')
        msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=f'Segment the {t["label"]}.')])]
        x = p.apply_chat_template(msg, images=[im], tokenize=True).to('cuda')
        for k, v in list(x.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                x[k] = v.to(DT)
        s = time.time()
        try:
            with torch.inference_mode():
                o = mm.generate(**x, max_new_tokens=256, do_sample=False, return_dict_in_generate=True)
            d = p.decode(o.sequences[0, x['input_ids'].shape[1]:], o.grounding[0], images=[im])
            els = [e for e in d['multi_modal'] if e.get('masks')]
            r = dict(conf=els[0].get('confidence') if els else None, masks=[m for e in els for m in e['masks']][:2])
        except Exception as e:
            r = dict(erro=repr(e)[:300])
        with open(F, 'a') as f:
            f.write(json.dumps(dict(k=f'verif|{t["img"]}|{t["label"]}', s=round(time.time() - s, 3), **r)) + '\n')
        if n % 20 == 0:
            print(f'  {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s por imagem', flush=True)
print('FIM', flush=True)
