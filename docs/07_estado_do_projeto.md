# Estado do projeto em 14/12/2026

**Tudo é simulação.** Relatórios detalhados: `results/pilot/relatorio_piloto_w1.md` e `results/interpretation/relatorio_testes_interp.md`.

## Decisões do mestrando
- **13/12:**
  - Proposta A escolhida (memória espaço-temporal ancorada na NARA). A B fica como trabalho futuro; a C não será seguida agora.
  - Linha de argumento e título aprovados: "LLM-Empowered Embodied Agent for Memory-Augmented Object Search and Navigation in an Autonomous Wheelchair".
  - Perfil `real_re` (REEDS_SHEPP e ré de até 0,3 m/s, só na simulação) e distância de aproximação de 0,3 m.
- **13/12, testes de interpretação:**
  - `guard2` adotada: cômodo só como local do objeto; tempo lido do texto.
  - `repair` adotado para tipos errados no JSON.
  - Modo de pensamento descartado.
- **14/12:**
  - **Configuração fixa do experimento principal: P2 (inventário da memória no prompt) + `guard2`.** O ganho sobre o P0 não foi significativo no piloto (2 melhoram, 0 pioram) e será declarado assim.
  - Código em repositório privado (https://github.com/marlovich/nara-memory), com acesso do orientador como colaborador.

## Resultados do piloto com a configuração adotada (P2 + guard2, 60 instruções)

| Condição | Meta correta | Navegação com sucesso | IC 95% |
|---|---|---|---|
| OR | 60 | 55 | 0,82 a 0,96 |
| C1 a C4 | 0 | — | — |
| C5 | 2 | não rodada | — |
| C6 | 32 | 31 | 0,39 a 0,64 |

- **Recuperação:** algum dos 10 primeiros quadros vê o alvo em 13/60 (C1), 19 (C3), 28 (C4) e 35 (C5).
- **C6:**
  - 30 das 32 metas corretas deram sucesso.
  - Por família: atributo 10/12, classe 7, espaço-temporal 7, espacial 4, indireta 3.
  - Erros de meta (28): busca 21, ancoragem 5, voto de hábito 2.

## Artigo (`paper/artigo.tex`, 30 referências citadas)
- **Redigido:**
  - Introdução;
  - Trabalhos Relacionados;
  - Método, com o estudo de interpretação;
  - Resultados do estudo de interpretação e do piloto;
  - Discussão parcial;
  - disponibilidade do código;
  - declaração de uso de IA.
- **Pendente:**
  - resultados do experimento principal;
  - resumo;
  - conclusão;
  - citações de Qwen3, noblenara e casa AWS;
  - afiliação;
  - local das imagens.
- **Compilação:** verificada com a classe `article`. Falta compilar com IEEEtran.

## Antes de tornar o repositório público ou submeter o artigo
- Avaliar patente ou registro de software com o núcleo de inovação do IFBA.
- Combinar com o GIPAR a publicação do código derivado do noblenara.

## Decisões pendentes para o experimento principal
1. **Desfecho:** C1 a C5 pela recuperação@10; C6, C2 e OR pelo sucesso de navegação.
2. **Os dois locais em que o oráculo falha:** rever ou relatar.
3. **Veículo-alvo e modelo LaTeX.**
4. **C0:** definir o destino padrão.
5. **Imagens da memória:** publicar no Zenodo ou num release do GitHub.
