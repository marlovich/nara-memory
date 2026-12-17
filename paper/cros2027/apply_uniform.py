# Corrige o artigo após a inspeção visual: o ganho da C8 vem em boa parte de recortes uniformes (teto/parede lisa).
import re, sys

def sub_para(s, start, new):
    i = s.index(start); j = s.index('\n', i)
    return s[:i] + new + s[j:]

def rep(s, a, b):
    if s.count(a) != 1:
        sys.exit(f'{s.count(a)} ocorrências: {a[:60]}')
    return s.replace(a, b)

f = 'artigo_pt.tex'; s = open(f).read()
s = rep(s, " Indexar regiões dos quadros elevou as metas corretas para 37 de 60 e, com a mesma regra de aproximação, o sucesso de 52 para 61 de 120 ($p=0{,}12$).",
        " Indexar regiões dos quadros, sem recortes uniformes, elevou o alvo nos dez primeiros de 25 para 31 de 60 na etapa de embeddings; o ganho medido até a navegação veio em boa parte de um artefato desses recortes.")
s = rep(s, "com a busca por regiões avaliada até a navegação;", "com uma avaliação da busca por regiões que expõe um artefato de recortes uniformes;")
s = sub_para(s, "\\textbf{Busca por regiões.}",
 "\\textbf{Busca por regiões.} Na C5, o melhor quadro com o alvo ficou fora dos candidatos da reordenação em 13 instruções (posições 18 a 645), em geral objetos sobre bancadas vistos de longe. A C8 pôs o alvo entre os dez primeiros em 42 instruções (C5: 35) e produziu 37 metas corretas (C6: 32), mas a inspeção das imagens revelou um artefato: recortes uniformes (teto ou parede lisa, em 3\\% das regiões) receberam notas altas para qualquer pedido e levaram os mesmos quadros panorâmicos aos dez primeiros. Em 12 das 42 instruções o alvo só entrou por esses recortes, e 4 das 6 metas corretas a mais vieram deles, porque a ancoragem recorreu ao quadro inteiro. Na etapa de embeddings, sem os recortes uniformes, as regiões elevaram o alvo nos dez primeiros de 25 para 31 instruções em relação à imagem inteira (9 melhores, 3 piores; $p=0{,}15$). Na navegação, a C8 teve 58 de 120, como a C6; com a mesma regra de aproximação nas duas, pelo lado de onde a cadeira parte, 61 contra 52 (18 melhores, 9 piores; $p=0{,}12$), com a mesma taxa de sucesso dada a meta correta (61 de 74 e 52 de 64). Esse ganho, porém, não pode ser atribuído ao foco das regiões no objeto.")
s = rep(s, "Indexar regiões dos quadros atacou essa causa, e o ganho em metas corretas chegou à navegação na mesma proporção; numa cadeira sem ré, porém, o lado de aproximação pesa tanto quanto a meta.",
        "Indexar regiões ataca essa causa na etapa de embeddings, desde que se excluam os recortes uniformes, que sobem para qualquer pedido; numa cadeira sem ré, além disso, o lado de aproximação pesa tanto quanto a meta.")
s = rep(s, "indexar regiões dos quadros elevou as metas corretas e, com a mesma regra de aproximação, o sucesso, sem significância com 60 instruções.",
        "indexar regiões dos quadros melhorou a busca, mas recortes uniformes produziram parte do ganho medido até a navegação.")
open(f, 'w').write(s)

f = 'artigo_en.tex'; s = open(f).read()
s = rep(s, " Indexing frame regions raised correct goals to 37 of 60 and, with the same approach rule, success from 52 to 61 of 120 ($p=0.12$).",
        " Indexing frame regions without uniform crops raised the target among the top ten from 25 to 31 of 60 at the embedding stage; the gain measured down to navigation came largely from an artifact of such crops.")
s = rep(s, "with region-level retrieval evaluated down to navigation;", "with an evaluation of region-level retrieval that exposes a uniform-crop artifact;")
s = sub_para(s, "\\textbf{Region-level retrieval.}",
 "\\textbf{Region-level retrieval.} In C5, the best frame showing the target fell outside the re-ranking candidates in 13 instructions (ranks 18 to 645), mostly objects on counters seen from afar. C8 placed the target among the top ten in 42 instructions (C5: 35) and produced 37 correct goals (C6: 32), but inspecting the images revealed an artifact: uniform crops (ceiling or blank wall, 3\\% of regions) scored high for any request and pulled the same wide-view frames into the top ten. In 12 of the 42 instructions the target entered only through such crops, and 4 of the 6 additional correct goals came from them, because grounding fell back to the full frame. At the embedding stage, without uniform crops, regions raised the target among the top ten from 25 to 31 instructions relative to the whole image (9 better, 3 worse; $p=0.15$). In navigation, C8 reached 58 of 120, like C6; with the same approach rule for both, from the side the chair starts from, 61 against 52 (18 better, 9 worse; $p=0.12$), with the same success given a correct goal (61 of 74 and 52 of 64). This gain, however, cannot be attributed to regions focusing on the object.")
s = rep(s, "Indexing frame regions addressed this cause, and the gain in correct goals carried over to navigation in the same proportion; on a chair that cannot reverse, however, the approach side matters as much as the goal.",
        "Indexing regions addresses this cause at the embedding stage, provided uniform crops, which rise for any request, are excluded; on a chair that cannot reverse, moreover, the approach side matters as much as the goal.")
s = rep(s, "indexing frame regions raised correct goals and, with the same approach rule, success, without significance at 60 instructions.",
        "indexing frame regions improved retrieval, but uniform crops produced part of the gain measured down to navigation.")
open(f, 'w').write(s)
print('ok')
