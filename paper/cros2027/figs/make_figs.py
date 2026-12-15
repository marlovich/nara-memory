"""Gera as versões em inglês e português da Fig. 1 a partir de arch_template.tex. Uso: python3 make_figs.py"""
import pathlib, re
H = pathlib.Path(__file__).parent
T = (H / 'arch_template.tex').read_text()
L = {
 'en': dict(nav='Nav2\\\\AMCL\\\\BT Navigator\\\\Hybrid-A*, MPPI', gz='Gazebo Harmonic\\\\house + chair model', br='ros\\_gz\\_bridge\\\\RGB-D, scan, odom, tf',
            wr='Memory writer\\\\key frame every\\\\0.5 m or 0.45 rad', mem='Memory $\\mathcal{M}$\\\\image, depth, pose,\\\\time, room',
            ins='Instruction\\\\(text)', llm='Interpretation\\\\Qwen3-4B + inventory\\\\+ rule check', ret='Retrieval\\\\Qwen3-VL embedder\\\\and re-ranker\\\\+ day/room filter',
            grd='3D grounding\\\\Molmo3 mask\\\\+ depth + pose', app='Approach pose\\\\footprint on\\\\costmap, cost (2)',
            gzmsg='gz topics', sens='sensors', json='JSON', topk='top 10', xyz='$\\mathbf{x}$', action='\\texttt{NavigateToPose} action',
            gpu='models: cloud GPU, batch'),
 'pt': dict(nav='Nav2\\\\AMCL\\\\BT Navigator\\\\Hybrid-A*, MPPI', gz='Gazebo Harmonic\\\\casa + modelo da cadeira', br='ros\\_gz\\_bridge\\\\RGB-D, laser, odom, tf',
            wr='Gravação da memória\\\\quadro-chave a cada\\\\0,5 m ou 0,45 rad', mem='Memória $\\mathcal{M}$\\\\imagem, profundidade,\\\\pose, tempo, cômodo',
            ins='Instrução\\\\(texto)', llm='Interpretação\\\\Qwen3-4B + inventário\\\\+ regras', ret='Busca\\\\vetores e reordenação\\\\Qwen3-VL\\\\+ filtro dia/cômodo',
            grd='Ancoragem 3D\\\\máscara (Molmo3)\\\\+ profundidade\\\\+ pose', app='Pose de aproximação\\\\contorno no\\\\costmap, custo (2)',
            gzmsg='tópicos gz', sens='sensores', json='JSON', topk='top 10', xyz='$\\mathbf{x}$', action='ação \\texttt{NavigateToPose}',
            gpu='modelos: GPU em nuvem, em lote'),
}
BT = (H / 'bt_template.tex').read_text()
LB = {'en': dict(hyp='Fallback over position hypotheses', h='hyp.', poses='poses', pose='pose', notify='notify\\\\user',
                 path='forward-only\\\\path exists', go='navigate\\\\(Nav2)', verify='verify target\\\\(Molmo3)'),
      'pt': dict(hyp='Fallback sobre hipóteses de posição', h='hip.', poses='poses', pose='pose', notify='avisar o\\\\usuário',
                 path='existe caminho\\\\sem ré', go='navegar\\\\(Nav2)', verify='verificar alvo\\\\(Molmo3)')}
for lang, d in LB.items():
    s = BT
    for k, v in d.items():
        s = s.replace('@' + k + '@', v)
    (H / f'bt_{lang}.tex').write_text(s)
for lang, d in L.items():
    s = T
    for k, v in d.items():
        s = s.replace('@' + k + '@', v)
    assert not re.search(r'@\w+@', s), lang
    (H / f'arch_{lang}.tex').write_text(s)
print('ok')
