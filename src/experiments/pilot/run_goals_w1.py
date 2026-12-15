"""Executa no Nav2 as metas decididas (decide_w1.py), com partida pareada por instrução. Retomável.
Adaptado de v2/run_goals.py: mesmo critério (contorno da cadeira a até 0,80 m do contorno do objeto, desvio <= 35 graus,
180 s), avaliado contra a posição do alvo no dia de referência da instrução.
Execuções iguais (mesma partida e mesmas metas) são feitas uma vez e compartilhadas, como no v2.
Uso: run_goals_w1.py <W1> <decide.json> <resultados.jsonl> [condições separadas por vírgula]
"""
import os, sys, json, time
import numpy as np, rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from vla_rag_nav.sensors import Sensors, spin_background
from vla_rag_nav.run_trials import teleport
from vla_rag_nav.tour import pose
from vla_rag_nav import truth, geometry as G
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.truth_w1 import target_quads
from nara_memory.bt_executor import run as run_bt

W, DEC, OUT = sys.argv[1:4]; FLT = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
ARR = os.environ.get('ARRIVAL_DIR')   # pasta para a imagem de chegada de cada ensaio
if ARR: os.makedirs(ARR, exist_ok=True)
BT = os.environ.get('BT') == '1'
VERIFY = os.environ.get('VERIFY') == '1'   # verificação ao chegar (YOLOE na imagem ao vivo), com hipóteses agrupadas
TAU = float(os.environ.get('TAU', 0.3))
if VERIFY:
    from vla_rag_nav.models import Grounder
    GR = Grounder()   # 1: executa com a árvore de recuperação (nara_memory.bt_executor)
REP = int(os.environ.get('REP', 0)); NOCACHE = os.environ.get('NOCACHE') == '1'   # repetições independentes: REP=1,2,... com NOCACHE=1
TBUDGET = float(os.environ.get('TBUDGET', 1e9)); T_START = time.time()   # para em blocos (s de relógio), retomável
H = os.environ.get('HOUSE_MODELS', os.path.expanduser('~/vla_rag/assets/house_models')); TIMEOUT, DMAX, AMAX = 180, 0.8, 35
rows = [r for r in json.load(open(DEC)) if not FLT or r['cond'] in FLT][:int(os.environ.get('LIMIT', 10**6))]
done = {(r['id'], r['cond'], r.get('rep', 0)) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
cache = {}
if os.path.exists(OUT) and not NOCACHE:
    for r in map(json.loads, open(OUT)):
        cache[r['exec_key']] = r
for _f in ([] if NOCACHE else filter(None, os.environ.get('CACHE', '').split(','))):    # ensaios já feitos (mesma partida e mesmas metas) de outros arquivos
    if os.path.exists(_f):
        for r in map(json.loads, open(_f)):
            cache.setdefault(r['exec_key'], r)
Q = {}
rclpy.init(); sens = Sensors(); nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
pub = sens.create_publisher(PoseWithCovarianceStamped, '/initialpose', 5); spin_background(sens); time.sleep(3)
for r in rows:
    if (r['id'], r['cond'], REP) in done:
        continue
    if time.time() - T_START > TBUDGET:
        print('PAUSA (TBUDGET)', flush=True); break
    gd = r['goal_day']; Q.setdefault(gd, target_quads(f'{W}/day{gd}.sdf', H)); q = Q[gd][r['target']]
    key = json.dumps([r['start'], [[round(v, 3) for v in m] for m in (r['cands'] if BT else r['metas'])], ('btv%.2f' % TAU) if VERIFY else 'bt' if BT else 'single'])
    used, btlog = None, []
    if key in cache:
        c = cache[key]; status, T, end, path = c['status'], c['tempo_nav'], c['end'], c['caminho']
    elif not ((r['hyps'] if VERIFY else r['cands']) if BT else r['metas']):
        status, T, end, path = 'NO_GOAL', 0.0, r['start'], 0.0
    else:
        x, y, yaw = r['start']; teleport(x, y, yaw); time.sleep(1.0)
        p = PoseWithCovarianceStamped(); qq = pose(nav, x, y, yaw); p.header = qq.header; p.pose.pose = qq.pose
        p.pose.covariance[0] = p.pose.covariance[7] = .04; p.pose.covariance[35] = .01; pub.publish(p); time.sleep(1.5)
        nav.clearAllCostmaps(); time.sleep(1.0); sens.path = 0.0; t0 = sens.now(); status = None
        if BT:   # árvore de recuperação: candidatas conferidas com ComputePathToPose, uma após a outra
            if VERIFY:
                H_ = r['hyps']

                def verify(h, H_=H_):
                    time.sleep(1.2)   # quadro novo da câmera (2 Hz) já na pose final
                    from vla_rag_nav.memory_builder import img_np
                    bgr = img_np(sens.raw[-1][0])[:, :, ::-1].copy()
                    d = GR(bgr, [H_[h - 1]['label']], conf=0.05)
                    c = max([x['conf'] for x in d], default=0.0); return c >= TAU, c
                okbt, used, btlog = run_bt(nav, lambda x, y, yaw: pose(nav, x, y, yaw), H_, budget_s=TIMEOUT, now=sens.now, verify=verify)
            else:
                okbt, used, btlog = run_bt(nav, lambda x, y, yaw: pose(nav, x, y, yaw), r['cands'], budget_s=TIMEOUT, now=sens.now)
            status = 'SUCCEEDED' if okbt else 'BT_FAILED'
        for g in ([] if BT else r['metas']):
            nav.goToPose(pose(nav, *g))
            while not nav.isTaskComplete():
                if sens.now() - t0 > TIMEOUT:
                    nav.cancelTask(); break
                time.sleep(0.05)
            while not nav.isTaskComplete():
                time.sleep(0.05)
            x_ = nav.getResult(); status = x_.name if isinstance(x_, TaskResult) else str(x_)
            if status != 'SUCCEEDED':
                break
        T = sens.now() - t0; time.sleep(.5); end, path = list(sens.gt), sens.path
        if ARR:   # imagem da câmera na pose final (calibração do verificador)
            time.sleep(1.2)
            if sens.raw:
                import cv2; from vla_rag_nav.memory_builder import img_np
                cv2.imwrite(f"{ARR}/{r['id']}_{r['cond']}_r{REP}.png", img_np(sens.raw[-1][0])[:, :, ::-1])
    d, a = truth.score_body(end, [q], G.ROBOT['footprint'])
    ok = bool(status != 'NO_GOAL' and d <= DMAX and a <= AMAX and T <= TIMEOUT + 5)
    out = dict(id=r['id'], cond=r['cond'], family=r['family'], sub=r['sub'], target=r['target'], meta_ok=r['meta_ok'],
               status=status, sucesso=ok, dist=d, ang=a, tempo_nav=T, caminho=path, end=end, exec_key=key, rep=REP, bt=BT, verify=VERIFY, tau=TAU if VERIFY else None, cand_used=used, n_cands=len(r.get('cands', [])), bt_log=btlog)
    cache[key] = out
    with open(OUT, 'a') as f:
        f.write(json.dumps(out, default=float) + '\n')
    print(r['id'], r['cond'], status, ok, round(d, 2), round(T), flush=True)
print('FIM', flush=True)
