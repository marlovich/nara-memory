import sys
def rep(s, a, b):
    if s.count(a) != 1: sys.exit(f'{s.count(a)}: {a[:70]}')
    return s.replace(a, b)
def sub_para(s, start, new):
    i = s.index(start); j = s.index('\n', i); return s[:i] + new + s[j:]
f = 'artigo_pt.tex'; s = open(f).read()
s = rep(s, " Indexar regiões dos quadros, sem recortes uniformes, elevou o alvo nos dez primeiros de 25 para 31 de 60 na etapa de embeddings; o ganho medido até a navegação veio em boa parte de um artefato desses recortes.",
 " Indexar regiões dos quadros dobrou o alvo entre os dez primeiros com o OpenCLIP (de 20 para 41 de 60), mas pouco mudou com o embedding do sistema e não alterou significativamente o sucesso.")
s = rep(s, "A escolha da posição e as metas candidatas seguem a C6.", "A escolha da posição e as metas candidatas seguem a C6. Na C8U, recortes quase uniformes (desvio-padrão de cinza abaixo de 3) são excluídos.")
s = rep(s, "C8 & C6 com índice, reordenação e ancoragem por regiões dos quadros \\\\\n", "C8 & C6 com índice, reordenação e ancoragem por regiões dos quadros \\\\\nC8U & C8 sem recortes uniformes \\\\\n")
s = rep(s, "C8\\textsuperscript{P} & árvore & 29 & 32 & 61/120 (0,30--0,68) \\\\\n", "C8\\textsuperscript{P} & árvore & 29 & 32 & 61/120 (0,30--0,68) \\\\\nC8U\\textsuperscript{P} & árvore & 28 & 29 & 57/120 (0,28--0,64) \\\\\n")
s = sub_para(s, "\\textbf{Busca por regiões.}",
 "\\textbf{Busca por regiões.} Na C5, o melhor quadro com o alvo ficou fora dos candidatos da reordenação em 13 instruções (posições 18 a 645). A C8 pôs o alvo entre os dez primeiros em 42 instruções e produziu 37 metas corretas, mas a inspeção das imagens revelou um artefato: recortes uniformes (teto ou parede lisa) recebiam notas altas para qualquer pedido, e deles vieram 12 desses 42 acertos e 4 das 6 metas corretas a mais sobre a C6. Sem eles (3\\% das regiões, critério fixado antes da nova rodada), a C8U teve o alvo entre os dez primeiros em 34 instruções (C5: 35), 35 metas corretas (C6: 32; 5 melhores, 2 piores; $p=0{,}45$) e, com a aproximação pelo lado da partida, 57 sucessos em 120 (C6\\textsuperscript{P}: 52; 14 melhores, 9 piores; $p=0{,}40$). O efeito depende do codificador: só na etapa de embeddings, as regiões elevaram o alvo entre os dez primeiros de 20 para 41 instruções com o OpenCLIP ViT-B/32 (24 melhores, 3 piores; $p<0{,}001$), com ou sem os recortes uniformes, mas só de 25 para 31 com o Qwen3-VL-Embedding ($p=0{,}15$).")
s = rep(s, "Indexar regiões ataca essa causa na etapa de embeddings, desde que se excluam os recortes uniformes, que sobem para qualquer pedido;",
 "Indexar regiões ataca essa causa com um codificador como o CLIP, mas o ganho quase some com o Qwen3-VL-Embedding e a reordenação, e recortes uniformes precisam ser excluídos, porque sobem para qualquer pedido;")
s = rep(s, "indexar regiões dos quadros melhorou a busca, mas recortes uniformes produziram parte do ganho medido até a navegação.",
 "indexar regiões dos quadros dobrou a recuperação com o OpenCLIP, mas não mudou significativamente as metas nem o sucesso no encadeamento completo.")
open(f, 'w').write(s)

f = 'artigo_en.tex'; s = open(f).read()
s = rep(s, " Indexing frame regions without uniform crops raised the target among the top ten from 25 to 31 of 60 at the embedding stage; the gain measured down to navigation came largely from an artifact of such crops.",
 " Indexing frame regions doubled the target among the top ten with OpenCLIP (from 20 to 41 of 60), but changed little with the system's embedding and did not significantly change success.")
s = rep(s, "Position selection and candidate goals follow C6.", "Position selection and candidate goals follow C6. C8U excludes nearly uniform crops (gray-level standard deviation below 3).")
s = rep(s, "C8 & C6 with region-level index, re-ranking and grounding \\\\\n", "C8 & C6 with region-level index, re-ranking and grounding \\\\\nC8U & C8 without uniform crops \\\\\n")
s = rep(s, "C8\\textsuperscript{S} & recovery tree & 29 & 32 & 61/120 (0.30--0.68) \\\\\n", "C8\\textsuperscript{S} & recovery tree & 29 & 32 & 61/120 (0.30--0.68) \\\\\nC8U\\textsuperscript{S} & recovery tree & 28 & 29 & 57/120 (0.28--0.64) \\\\\n")
s = sub_para(s, "\\textbf{Region-level retrieval.}",
 "\\textbf{Region-level retrieval.} In C5, the best frame showing the target fell outside the re-ranking candidates in 13 instructions (ranks 18 to 645). C8 placed the target among the top ten in 42 instructions and produced 37 correct goals, but inspecting the images revealed an artifact: uniform crops (ceiling or blank wall) scored high for any request, and they accounted for 12 of those 42 hits and 4 of the 6 correct goals gained over C6. Without them (3\\% of regions, a criterion fixed before the new run), C8U placed the target among the top ten in 34 instructions (C5: 35), produced 35 correct goals (C6: 32; 5 better, 2 worse; $p=0.45$) and, approaching from the start side, 57 successes in 120 (C6\\textsuperscript{S}: 52; 14 better, 9 worse; $p=0.40$). The effect depends on the encoder: at the embedding stage alone, regions raised the target among the top ten from 20 to 41 instructions with OpenCLIP ViT-B/32 (24 better, 3 worse; $p<0.001$), with or without uniform crops, but only from 25 to 31 with Qwen3-VL-Embedding ($p=0.15$).")
s = rep(s, "Indexing regions addresses this cause at the embedding stage, provided uniform crops, which rise for any request, are excluded;",
 "Indexing regions addresses this cause with a CLIP-like encoder, but the gain nearly vanishes with Qwen3-VL-Embedding and re-ranking, and uniform crops must be excluded because they rise for any request;")
s = rep(s, "indexing frame regions improved retrieval, but uniform crops produced part of the gain measured down to navigation.",
 "indexing frame regions doubled retrieval with OpenCLIP but did not significantly change goals or success in the full pipeline.")
open(f, 'w').write(s)
print('ok')
