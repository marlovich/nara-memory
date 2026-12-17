# Aplica ao artigo (PT e EN) a correção do gargalo (busca, não cobertura) e os resultados da C8.
import sys

R = {}
R['artigo_pt.tex'] = [
 ("A cobertura da memória, e não a navegação, é o principal gargalo.",
  "A patrulha viu o alvo em todas as 60 instruções: o principal gargalo é a busca na memória, que perde objetos pequenos na imagem inteira. Indexar regiões dos quadros elevou as metas corretas para 37 de 60 e, com a mesma regra de aproximação, o sucesso de 52 para 61 de 120 ($p=0{,}12$)."),
 ("e uma análise do teto de uma seleção melhor de quadros;",
  "uma análise do teto de uma seleção melhor de quadros e o diagnóstico de que as falhas de meta vêm da busca, e não da cobertura da memória, com a busca por regiões avaliada até a navegação;"),
 ("e congelada antes dos ensaios de navegação.\n",
  "e congelada antes dos ensaios de navegação.\n\n\\textbf{Busca por regiões (C8).} Cada quadro é indexado pela imagem inteira e por 13 recortes (grades $2\\times2$ e $3\\times3$), com o mesmo Qwen3-VL-Embedding; a nota do quadro é a maior entre suas regiões. O reordenador recebe o recorte de maior nota, e o Molmo3 segmenta o recorte ampliado, com a máscara devolvida ao quadro inteiro (ou o quadro inteiro, se o recorte não der máscara). A busca não usa o filtro de cômodo; o cômodo pedido é aplicado à posição do objeto ancorado, como preferência. A escolha da posição e as metas candidatas seguem a C6.\n"),
 ("C7 & C6 + fusão com legendas e seleção pela concordância das vistas \\\\\n",
  "C7 & C6 + fusão com legendas e seleção pela concordância das vistas \\\\\nC8 & C6 com índice, reordenação e ancoragem por regiões dos quadros \\\\\n"),
 ("C7 & árvore & 31 & 31 & 62/120 (0,32--0,68) \\\\\n",
  "C7 & árvore & 31 & 31 & 62/120 (0,32--0,68) \\\\\nC8 & árvore & 28 & 30 & 58/120 (0,27--0,67) \\\\\n\\midrule\nC6 & árvore, aprox. partida & 26 & 26 & 52/120 (0,24--0,61) \\\\\nC8 & árvore, aprox. partida & 29 & 32 & 61/120 (0,30--0,68) \\\\\n"),
 ("Com ré (só simulação, Tabela~\\ref{tab:pilot}): OR 55, C6 31.}",
  "Com ré (só simulação, Tabela~\\ref{tab:pilot}): OR 55, C6 31. Aprox. partida: as duas condições abordam o objeto pelo lado de onde a cadeira parte.}"),
 ("O teto é dado pela cobertura: em cerca de 21 instruções nenhum quadro ancorado estava no alvo.",
  "Em 21 das 28 metas erradas da C6, nenhum dos dez quadros ancorados mostrava o alvo, embora a patrulha o tenha visto no dia de referência em todas as 60 instruções (de 4 a 17 quadros, pela visibilidade geométrica): o limite está na busca, não na cobertura da memória."),
 ("três metas corretas a mais não viraram ganho mensurável com 60 instruções.\n",
  "três metas corretas a mais não viraram ganho mensurável com 60 instruções.\n\n\\textbf{Busca por regiões.} Nas 25 instruções sem o alvo entre os dez primeiros quadros da C5, o melhor quadro com o alvo ficou fora dos candidatos da reordenação em 13 (posições 18 a 645), em geral objetos sobre bancadas e mesas vistos de longe. A C8 pôs o alvo entre os dez primeiros em 42 instruções (C5: 35; 11 melhores, 4 piores; $p=0{,}12$, sem ajuste) e produziu 37 metas corretas (C6: 32, $p=0{,}13$; C7: 35, $p=0{,}63$), com 12 de 12 pedidos por atributo e 3 de 12 indiretos, em que o LLM nomeia o objeto errado. Na navegação, a C8 teve 58 de 120, como a C6 (11 melhores, 11 piores): com a mesma meta, ela se aproximava pelo lado do quadro em que viu o objeto, muitas vezes mais apertado para a cadeira sem ré. Com a mesma regra nas duas condições, pelo lado de onde a cadeira parte, a C8 teve 61 de 120 e a C6 52 (18 melhores, 9 piores; $p=0{,}12$). A taxa de sucesso com meta correta foi a mesma (61 de 74 e 52 de 64 ensaios), de modo que o ganho veio das metas corretas a mais. Essa regra piorou a C6 (52 contra 58), e a C8 com ela empatou com a C7 (61 contra 62).\n"),
 ("O gargalo restante é a cobertura: das 28 metas incorretas da C6, 21 não tinham nenhum quadro com o alvo entre os dez candidatos, e uma seleção melhor entre os quadros ancorados recuperaria no máximo poucas das demais.",
  "O gargalo restante é a busca: a memória tinha o alvo em todas as instruções, mas o embedding da imagem inteira dilui objetos pequenos e distantes, e uma seleção melhor entre os quadros ancorados não recupera o que a busca não trouxe. Indexar regiões dos quadros atacou essa causa, e o ganho em metas corretas chegou à navegação na mesma proporção; numa cadeira sem ré, porém, o lado de aproximação pesa tanto quanto a meta."),
 ("As regras, o inventário, a seleção de quadros e o limiar foram escolhidos",
  "As regras, o inventário, a seleção de quadros, a busca por regiões, a regra de aproximação e o limiar foram escolhidos"),
 ("Uma seleção melhor entre os quadros ancorados acrescentou poucas metas corretas e nenhum sucesso mensurável, porque a memória muitas vezes não tem nenhum quadro do alvo.",
  "Uma seleção melhor entre os quadros ancorados acrescentou poucas metas corretas, porque a busca muitas vezes não traz um quadro do alvo, embora a memória o tenha; indexar regiões dos quadros elevou as metas corretas e, com a mesma regra de aproximação, o sucesso, sem significância com 60 instruções."),
 ("exploração quando a memória não tem o alvo;",
  "a busca por regiões e a escolha do lado de aproximação nesse teste;"),
]
R['artigo_en.tex'] = [
 ("Memory coverage, not navigation, is the main bottleneck.",
  "The patrol saw the target in all 60 instructions: the main bottleneck is memory retrieval, which misses small objects in the whole image. Indexing frame regions raised correct goals to 37 of 60 and, with the same approach rule, success from 52 to 61 of 120 ($p=0.12$)."),
 ("and an analysis of the ceiling of better frame selection;",
  "an analysis of the ceiling of better frame selection, and the finding that wrong goals come from retrieval rather than memory coverage, with region-level retrieval evaluated down to navigation;"),
 ("and frozen before the navigation trials.\n",
  "and frozen before the navigation trials.\n\n\\textbf{Region-level retrieval (C8).} Each frame is indexed by the whole image and by 13 crops ($2\\times2$ and $3\\times3$ grids) with the same Qwen3-VL-Embedding; a frame scores the maximum over its regions. The re-ranker receives the best-scoring crop, and Molmo3 segments the enlarged crop, with the mask mapped back to the full frame (or the full frame if the crop gives no mask). Retrieval uses no room filter; the requested room is applied to the position of the grounded object, as a preference. Position selection and candidate goals follow C6.\n"),
 ("C7 & C6 + caption fusion and selection by agreement of views \\\\\n",
  "C7 & C6 + caption fusion and selection by agreement of views \\\\\nC8 & C6 with region-level index, re-ranking and grounding \\\\\n"),
 ("C7 & recovery tree & 31 & 31 & 62/120 (0.32--0.68) \\\\\n",
  "C7 & recovery tree & 31 & 31 & 62/120 (0.32--0.68) \\\\\nC8 & recovery tree & 28 & 30 & 58/120 (0.27--0.67) \\\\\n\\midrule\nC6 & tree, start-side & 26 & 26 & 52/120 (0.24--0.61) \\\\\nC8 & tree, start-side & 29 & 32 & 61/120 (0.30--0.68) \\\\\n"),
 ("With reversing (simulation only, Table~\\ref{tab:pilot}): OR 55, C6 31.}",
  "With reversing (simulation only, Table~\\ref{tab:pilot}): OR 55, C6 31. Start-side: both conditions approach the object from the side the chair starts from.}"),
 ("The ceiling is set by coverage: in about 21 instructions no grounded frame was at the target.",
  "In 21 of the 28 wrong C6 goals, none of the ten grounded frames showed the target, although the patrol saw it on the reference day in all 60 instructions (4 to 17 frames, by geometric visibility): the limit lies in retrieval, not in memory coverage."),
 ("so three more correct goals did not translate into a measurable gain with 60 instructions.\n",
  "so three more correct goals did not translate into a measurable gain with 60 instructions.\n\n\\textbf{Region-level retrieval.} Of the 25 instructions without the target among the top ten C5 frames, the best frame showing the target fell outside the re-ranking candidates in 13 (ranks 18 to 645), mostly objects on counters and tables seen from afar. C8 placed the target among the top ten in 42 instructions (C5: 35; 11 better, 4 worse; $p=0.12$, unadjusted) and produced 37 correct goals (C6: 32, $p=0.13$; C7: 35, $p=0.63$), with 12 of 12 attribute requests and 3 of 12 indirect ones, where the LLM names the wrong object. In navigation, C8 reached 58 of 120, like C6 (11 better, 11 worse): for the same goal, it approached from the side of the frame where it saw the object, often tighter for a chair that cannot reverse. With the same rule for both conditions, from the side the chair starts from, C8 reached 61 of 120 and C6 52 (18 better, 9 worse; $p=0.12$). Success given a correct goal was the same (61 of 74 and 52 of 64 trials), so the gain came from the additional correct goals. This rule hurt C6 (52 against 58), and C8 with it tied C7 (61 against 62).\n"),
 ("The remaining bottleneck is coverage: of the 28 incorrect C6 goals, 21 had no frame showing the target among the ten candidates, and better selection among grounded frames could recover at most a few of the rest.",
  "The remaining bottleneck is retrieval: the memory held the target in every instruction, but the whole-image embedding dilutes small, distant objects, and better selection among grounded frames cannot recover what retrieval did not bring. Indexing frame regions addressed this cause, and the gain in correct goals carried over to navigation in the same proportion; on a chair that cannot reverse, however, the approach side matters as much as the goal."),
 ("The rules, the inventory, the frame selection and the threshold were chosen",
  "The rules, the inventory, the frame selection, region-level retrieval, the approach rule and the threshold were chosen"),
 ("Better selection among grounded frames added a few correct goals but no measurable success, because the memory often holds no frame of the target.",
  "Better selection among grounded frames added a few correct goals, because retrieval often brings no frame of the target although the memory holds one; indexing frame regions raised correct goals and, with the same approach rule, success, without significance at 60 instructions."),
 ("exploration when the memory lacks the target;",
  "region-level retrieval and the choice of approach side in that test;"),
]
for f, reps in R.items():
    s = open(f).read()
    for a, b in reps:
        if s.count(a) != 1:
            sys.exit(f'{f}: {s.count(a)} ocorrências de: {a[:60]}')
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print(f, 'ok', len(reps))
