import os, json, glob, yaml, shutil, zipfile, numpy as np, cv2
W = os.path.expanduser('~/work/v2_nara'); D = os.path.expanduser('~/work/data_nara'); R = os.path.expanduser('~/work/ws/src/vla_rag_nav'); P = W + '/pkg'
pr = yaml.safe_load(open(R + '/v2/protocolo.yaml')); cfg = yaml.safe_load(open(R + '/config/experiment.yaml')); plan = json.load(open(W + '/plan.json'))
Q = [int(cv2.IMWRITE_WEBP_QUALITY), 90]; ins = [dict(id=f'{t}|{k}', text=sp[k]) for t, sp in cfg['targets'].items() for k in ('explicit', 'indirect')]
keys = list(plan['starts']); ens = [dict(id=k, memoria=int(k.split('|')[0]), instrucao='|'.join(k.split('|')[1:]), vista_partida=f's_{i:03d}') for i, k in enumerate(keys)]
fr = {m: json.load(open(f'{D}/mem{m}/frames.json')) for m in pr['memorias']}
for m in fr:
    for f in fr[m]: cv2.imwrite(f"{P}/img/m{m}_{f['id']:04d}.webp", cv2.imread(f"{D}/mem{m}/{f['id']:04d}.png"), Q)
for f in glob.glob(W + '/views/*.png'): cv2.imwrite(f"{P}/img/{os.path.basename(f)[:-4]}.webp", cv2.imread(f), Q)
np.savez(P + '/clip_memoria.npz', **{f'm{m}': np.load(f'{D}/mem{m}/index.npz')['E'] for m in fr})
json.dump(dict(memorias=pr['memorias'], top_k=pr['top_m'], n_vistas=pr['n_vistas'], instrucoes=ins, ensaios=ens, local_do_quadro=plan['assign'], n_quadros={m: len(fr[m]) for m in fr},
               quadros={m: [dict(t=round(f['t'], 1), pose=[round(v, 3) for v in f['pose']]) for f in fr[m]] for m in fr}), open(P + '/tarefas.json', 'w'))
shutil.copy(R + '/v2/pkg_gpu_batch.py', P + '/gpu_batch.py'); shutil.copy(R + '/v2/protocolo.yaml', P)
n = len(os.listdir(P + '/img')); z = W + '/pacote_molmo3_nara.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as a:
    for r, _, fs in os.walk(P):
        for f in sorted(fs): a.write(os.path.join(r, f), os.path.join('pacote', os.path.relpath(os.path.join(r, f), P)))
print(n, 'imagens', round(os.path.getsize(z) / 1e6, 1), 'MB')
