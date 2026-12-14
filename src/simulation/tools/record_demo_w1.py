"""Grava o vídeo de demonstração do piloto W1 (Gazebo + Nav2 ao vivo).

As decisões da condição C6 (interpretação P2 + regras, busca, ancoragem 3D com Molmo3 e pose de aproximação) são as do
piloto, congeladas em results/pilot/goals_P2_guard2.json; os modelos rodaram antes, numa GPU em nuvem. Este script
reexecuta só a parte de ROS 2: posiciona a cadeira na partida pareada da instrução, envia a meta ao Nav2 pela ação
NavigateToPose e grava a câmera da cadeira e o mapa com a trajetória.
Uso (com a simulação no ar, ver launch/record_demo.sh):
  record_demo_w1.py <W1> <goals.json> <instructions_day3.jsonl> <saida.mp4> <id> [<id> ...]
"""
import os, sys, json, time, glob
import numpy as np, cv2, rclpy, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from vla_rag_nav.sensors import Sensors, spin_background
from vla_rag_nav.run_trials import teleport
from vla_rag_nav.memory_builder import img_np
from vla_rag_nav.tour import pose
from vla_rag_nav import truth, geometry as G
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'nara_memory'))
from nara_memory.truth_w1 import target_quads

W, DEC, INS, OUT = sys.argv[1:5]; IDS = sys.argv[5:]
H = os.environ.get('HOUSE_MODELS', os.path.expanduser('~/vla_rag/assets/house_models'))
DEC = {(r['id'], r['cond']): r for r in json.load(open(DEC))}
INS = {r['id']: r for r in map(json.loads, open(INS))}
FONT = [f for f in glob.glob('/usr/share/fonts/**/DejaVuSans*.ttf', recursive=True)]
F_B = ImageFont.truetype([f for f in FONT if f.endswith('DejaVuSans-Bold.ttf')][0], 26)
F_R = ImageFont.truetype([f for f in FONT if f.endswith('DejaVuSans.ttf')][0], 21)
SUB = dict(yesterday='ontem', k_days_ago='há k dias', habit='lugar habitual', **{'return': 'volta ao lugar habitual'})
FAM = dict(attribute='atributo', spatial='espacial', indirect='indireta', spatiotemporal='espaço-temporal', **{'class': 'classe'})

# mapa do Nav2 recortado na casa
import yaml
M = yaml.safe_load(open(f'{W}/maps/map_nav.yaml')); RES, (OX, OY, _) = M['resolution'], M['origin']
mp = cv2.imread(f'{W}/maps/{M["image"]}', cv2.IMREAD_GRAYSCALE); HM = mp.shape[0]
ys, xs = np.where(mp > 250); R0, R1, C0, C1 = ys.min() - 10, ys.max() + 10, xs.min() - 10, xs.max() + 10
base = cv2.cvtColor(np.where(mp[R0:R1, C0:C1] > 250, 255, np.where(mp[R0:R1, C0:C1] < 50, 60, 200)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
K = min(620 / base.shape[1], 465 / base.shape[0]); base = cv2.resize(base, None, fx=K, fy=K, interpolation=cv2.INTER_NEAREST)


def px(x, y):
    c = (x - OX) / RES - C0; r = HM - 1 - (y - OY) / RES - R0
    return int(c * K), int(r * K)


def text_layer(lines):
    im = Image.new('RGB', (1280, 720), (247, 247, 245)); d = ImageDraw.Draw(im)
    for (x, y), t, f, c in lines:
        d.text((x, y), t, font=f, fill=c)
    return np.array(im)[:, :, ::-1].copy()


def compose(layer, cam, trail, goal, obj):
    C = layer.copy()
    if cam is not None:
        C[100:565, 10:630] = cv2.resize(cam, (620, 465))
    m = base.copy()
    for a, b in zip(trail[:-1], trail[1:]):
        cv2.line(m, px(*a[:2]), px(*b[:2]), (200, 120, 40), 3, cv2.LINE_AA)
    if obj is not None:
        cv2.circle(m, px(*obj), 9, (40, 40, 220), -1, cv2.LINE_AA)
    if goal is not None:
        g0 = px(*goal[:2]); g1 = px(goal[0] + .6 * np.cos(goal[2]), goal[1] + .6 * np.sin(goal[2]))
        cv2.arrowedLine(m, g0, g1, (40, 150, 40), 3, cv2.LINE_AA, tipLength=.4)
    if trail:
        g = trail[-1]; a = px(*g[:2]); cv2.circle(m, a, 8, (90, 50, 20), -1, cv2.LINE_AA)
        cv2.line(m, a, px(g[0] + .6 * np.cos(g[2]), g[1] + .6 * np.sin(g[2])), (90, 50, 20), 3, cv2.LINE_AA)
    y0 = 100 + (465 - m.shape[0]) // 2; x0 = 650 + (620 - m.shape[1]) // 2
    C[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
    return C


rclpy.init(); sens = Sensors(); nav = BasicNavigator(); nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
pub = sens.create_publisher(PoseWithCovarianceStamped, '/initialpose', 5); spin_background(sens); time.sleep(3)
w = iio.get_writer(OUT, fps=10, quality=7, macro_block_size=8)
DARK, GRAY, GREEN, RED = (30, 30, 30), (90, 90, 90), (20, 120, 40), (180, 30, 30)
LEG = [((650, 572), 'mapa: azul = cadeira e trajetória; verde = meta;', F_R, GRAY), ((650, 597), 'vermelho = posição real do objeto (só para conferência)', F_R, GRAY)]

intro = text_layer([((60, 250), 'Busca de objetos com memória + Nav2 numa cadeira de rodas autônoma', F_B, DARK),
                    ((60, 300), 'Gazebo Harmonic, ROS 2 Jazzy, Nav2 — simulação do piloto W1 (dia 3)', F_R, GRAY),
                    ((60, 340), 'Decisões da condição C6 congeladas do piloto (modelos em GPU na nuvem);', F_R, GRAY),
                    ((60, 372), 'a navegação abaixo é reexecutada ao vivo no Nav2 (vídeo acelerado 2,5x),', F_R, GRAY),
                    ((60, 404), 'por isso tempos e distâncias podem diferir um pouco dos do piloto.', F_R, GRAY)])
for _ in range(40):
    w.append_data(intro[:, :, ::-1])

Q = {}
for i in IDS:
    r = DEC[(i, 'C6')]; ins = INS[i]; gd = r['goal_day']; Q.setdefault(gd, target_quads(f'{W}/day{gd}.sdf', H))
    obj = ins['goal_xy']; goal = r['metas'][0]
    fam = FAM[r['family']] + (f' ({SUB[r["sub"]]})' if r['sub'] else '')
    head = [((14, 14), f'"{ins["text"]}"', F_B, DARK), ((14, 54), f'família: {fam}', F_R, GRAY)] + LEG
    x, y, yaw = r['start']; teleport(x, y, yaw); time.sleep(1.0)
    p = PoseWithCovarianceStamped(); qq = pose(nav, x, y, yaw); p.header = qq.header; p.pose.pose = qq.pose
    p.pose.covariance[0] = p.pose.covariance[7] = .04; p.pose.covariance[35] = .01; pub.publish(p); time.sleep(1.5)
    nav.clearAllCostmaps(); time.sleep(1.0); sens.path = 0.0; trail = [sens.gt]
    cam = lambda: img_np(sens.raw[-1][0])[:, :, ::-1] if sens.raw else None
    L1 = text_layer(head + [((14, 610), f'interpretação (Qwen3-4B + inventário + regras): alvo = "{r["llm_target"]}"', F_R, DARK),
                            ((14, 645), 'busca na memória (812 quadros) → ancoragem 3D (Molmo3) → pose de aproximação', F_R, DARK)])
    for _ in range(30):
        w.append_data(compose(L1, cam(), trail, goal, obj)[:, :, ::-1])
    t0 = sens.now(); last = t0; nav.goToPose(pose(nav, *goal))
    while not nav.isTaskComplete():
        if sens.now() - t0 > 180:
            nav.cancelTask(); break
        if sens.now() - last >= .25:
            last = sens.now(); trail.append(sens.gt)
            L2 = text_layer(head + [((14, 610), f'interpretação: alvo = "{r["llm_target"]}"   |   meta enviada ao Nav2 (NavigateToPose)', F_R, DARK),
                                    ((14, 645), f'Nav2 navegando: t = {last - t0:4.1f} s   caminho = {sens.path:4.1f} m', F_R, DARK)])
            w.append_data(compose(L2, cam(), trail, goal, obj)[:, :, ::-1])
        time.sleep(0.02)
    res = nav.getResult(); st = res.name if isinstance(res, TaskResult) else str(res); time.sleep(.5); trail.append(sens.gt)
    d, a = truth.score_body(list(sens.gt), [Q[gd][r['target']]], G.ROBOT['footprint'])
    ok = st == 'SUCCEEDED' and d <= .8 and a <= 35
    msg = (f'SUCESSO: parou a {d:.2f} m do objeto, desvio de {a:.0f}°' if ok else f'FALHA: Nav2 {st}, {d:.2f} m, {a:.0f}°').replace('.', ',')
    L3 = text_layer(head + [((14, 610), f'Nav2: {st}  em {sens.now() - t0:.1f} s'.replace('.', ','), F_R, DARK), ((14, 645), msg, F_B, GREEN if ok else RED)])
    for _ in range(30):
        w.append_data(compose(L3, cam(), trail, goal, obj)[:, :, ::-1])
    print(i, st, ok, round(d, 2), round(a), round(sens.now() - t0, 1), flush=True)

end = text_layer([((60, 250), 'Piloto (60 instruções, dia 3)', F_B, DARK),
                  ((60, 300), 'C6 (memória + ancoragem 3D): 31/60 sucessos   |   oráculo: 55/60', F_R, DARK),
                  ((60, 340), 'metas na pose do quadro recuperado (C1–C5): 0–2 metas corretas de 60', F_R, DARK),
                  ((60, 380), 'gargalo: a busca na memória, não a navegação', F_R, GRAY)])
for _ in range(40):
    w.append_data(end[:, :, ::-1])
w.close(); rclpy.shutdown()
