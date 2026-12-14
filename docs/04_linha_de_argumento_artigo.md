# Linha de argumento do artigo (para aval antes da redação)

**Título proposto:** LLM-Empowered Embodied Agent for Memory-Augmented Object Search and Navigation in an Autonomous Wheelchair

**Idioma e formato:** inglês, IEEEtran de conferência, até o evento ser definido. Uma frase por parágrafo planejado. Números de resultado entram só depois dos ensaios, como [INSERIR RESULTADO].

## I. Introduction

1. Cadeiras de rodas autônomas reduzem o esforço de navegação, mas suas interfaces aceitam destinos fixos, enquanto o usuário se refere a objetos e a fatos passados ("onde deixei a mochila ontem").
2. Agentes corporificados com LLM e memória recuperada (RAG) melhoraram a lembrança de interações passadas no planejamento de tarefas domésticas (Glocker et al.), mas guardavam diálogo, não observações, e o robô não precisava navegar até o alvo.
3. Memórias espaço-temporais para navegação (ReMEmbR, Embodied-RAG, STAR) guardam observações com pose e tempo, mas foram avaliadas em robôs de serviço genéricos, com a meta dada pela posição da observação, sem comparar representações de memória nas mesmas condições.
4. Lacuna: não foram identificados, nas bases e no período consultados, estudos que avaliem memória espaço-temporal numa cadeira de rodas, em que a meta é uma pose de aproximação segura para o passageiro, comparando memória vetorial, hierarquia de cômodos, reordenação e ancoragem 3D sob o mesmo protocolo.
5. Propomos um agente que estende a arquitetura de Glocker et al. da memória de diálogo para a memória de observações, integrado ao ROS 2 e ao Nav2 da cadeira NARA, e o avaliamos em simulação ao longo de 7 dias com objetos que mudam de lugar.
6. Contribuições: (i) o sistema `nara_memory`, aberto e integrado à pilha real da NARA (aplicada); (ii) uma ablação controlada, pareada e com correção para múltiplas comparações, do efeito de cada camada da memória (científica); (iii) um conjunto de dias e instruções espaço-temporais com gabarito, reutilizável; (iv) um protocolo de transferência simulação-realidade, a executar.
7. Organização do texto.

## II. Related Work

1. Agentes LLM para planejamento robótico evoluíram de prompts únicos para arquiteturas multiagente e com ferramentas, mas tratam a memória como histórico de texto (Glocker et al.; SayPlan; ROSA).
2. Memórias corporificadas não paramétricas trocam o histórico de texto por observações com pose e tempo, e divergem em como estruturam e consultam essa memória (vetorial com agente, floresta semântica, laço busca-ação).
3. Grafos de cena 3D de vocabulário aberto dão estrutura espacial à memória, mas exigem mapeamento denso e quase sempre são avaliados offline (ConceptGraphs, HOV-SG, Hydra).
4. Em técnicas de RAG, estruturas em grafo só superam a busca vetorial em raciocínio de vários passos e custam mais tokens, o que orienta a escolha por camadas leves (GraphRAG-Bench, HippoRAG 2, embeddings e reordenadores Qwen3).
5. Interfaces de linguagem para cadeiras e robôs assistivos tratam navegação social, ajuste de planejador ou guias topológicos, sem memória de objetos.
6. Tabela comparativa: memória, estrutura, meta de navegação, robô, simulação ou real, código aberto.

## III. Method

1. Formulação: dada uma instrução e uma memória de observações (imagem, pose, tempo, cômodo), produzir uma pose de aproximação válida no mapa.
2. Arquitetura: gravação de quadros-chave, banco vetorial, agente com ferramentas de busca, ancoragem 3D com Molmo3 e cálculo da pose de aproximação no costmap.
3. Condições comparadas: C0 (sem memória) a C6 (memória completa com ancoragem 3D), cada uma acrescentando uma camada, mais um oráculo de navegação que recebe a posição real do alvo e separa erro de memória de erro de navegação.
4. Simulação: modelo da NARA (GIPAR/noblenara), Gazebo Harmonic, Nav2 com os parâmetros da cadeira real (MPPI, footprint, collision monitor), mundo doméstico e 7 dias com objetos deslocados; a memória é gravada numa ronda guiada (equivalente à volta teleoperada) e só os ensaios avaliados usam o perfil real; os locais dos objetos são filtrados pelo alcance da cadeira, o que excluiu mesas cercadas por cadeiras e vãos estreitos.
5. Instruções e gabarito: cinco famílias, quatro subfamílias temporais, congeladas antes das respostas dos modelos.
6. Métricas e estatística: sucesso pelo critério de contorno a 0,80 m, erro de posição da meta, revocação@k, latência; McNemar e permutação por alvo com correção de Holm; tamanho de amostra a partir da discordância observada no v2.

## IV. Results — [INSERIR RESULTADO] após o experimento

## V. Discussion

1. O que cada camada explica, onde o gargalo está (linguagem, percepção ou navegação), limites da simulação e ameaças à validade.

## VI. Conclusion

1. Resposta à pergunta, contribuição, limites e próximos passos (validação em rosbags reais e piloto na cadeira).
