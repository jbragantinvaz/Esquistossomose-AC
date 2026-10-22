# Modelo Eco-Epidemiológico Integrado da Esquistossomose

Um **Autômato Celular Integrado (ACI)** para simulação espacialmente explícita e estocástica da dinâmica de transmissão da esquistossomose mansônica em comunidades rurais e ribeirinhas.

O modelo acopla hidrologia de cheias, ecologia do vetor (*Biomphalaria*), contaminação ambiental por fases larvais (*miracídeos* e *cercárias*), rede socioespacial de contato humano e a dinâmica de acasalamento e carga parasitária em hospedeiros definitivos.

---

## 📋 Sumário
- [Visão Geral e Submodelos](#-visão-geral-e-submodelos)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Requisitos](#-requisitos)
- [Instalação e Execução](#-instalação-e-execução)
- [Parâmetros Principais](#-parâmetros-principais)
- [Análise Estatística e Monte Carlo](#-análise-estatística-e-monte-carlo)

---

## ⚙️ Configuração Utilizada
- Python 3.10+ (Recomendado)
- Matplotlib
- NumPy
- Pandas (para análise de Monte Carlo)
- Seaborn (para visualização de dados agregados)

---

## 🔬 Visão Geral e Submodelos

O sistema simula a evolução temporal de uma grade bidimensional interligando 5 submodelos dinâmicos:

1. **Hidrologia Fluvial (`rio.py`)**:
   * Modela o transbordamento estocástico do rio na estação chuvosa e a retração na estação seca.
   * Determina dinamicamente as margens do corpo d'água (interface água-terra).

2. **Dinâmica do Vetor Hospedeiro (`caramujo.py`)**:
   * Transição epidemiológica dos caramujos entre Suscetíveis ($S_s$), Latentes ($L_s$) e Infectados ($I_s$).
   * Relocação estocástica de populações desalojadas por mudanças nas margens e manutenção da densidade populacional.
   * Mortalidade natural e sobremortalidade induzida pelo parasita no vetor infectado.

3. **Fase Parasitária Ambiental (`miracideo.py` e `cercaria.py`)**:
   * Liberação de ovos baseada no número de casais de vermes na população humana.
   * Eclosão de miracídeos e emissão de cercárias com difusão aquática ortogonal e decaimento temporal.

4. **Rede Socioespacial e Mobilidade (`transmissao.py` e `cercaria.py`)**:
   * **Matriz STD (Socio-Spatial Distance)**: Pondera distância geográfica, diferença etária e proximidade da margem.
   * **Score TRS (Transmission Risk Score)**: Quantifica a contaminação cruzada enviada aos vizinhos na rede social.
   * **Mobilidade Small-World**: Deslocamento voluntário para a margem do rio e exposição residencial provocada por alagamentos.

5. **Demografia e Parasitologia Humana (`humano.py`)**:
   * Alocação espacial das residências via modelo gravitacional de aglomeração urbana.
   * Aquisição individual de vermes machos e fêmeas por contagem de Poisson e partição Binomial.
   * Desenvolvimento de imunidade crônica e reposição demográfica por nascimentos e mortes.

---

## 📁 Estrutura do Projeto

A arquitetura do projeto foi expandida para suportar tanto análises interativas quanto execução massiva em paralelo:

```text
.
├── run_interativo.py              # Script principal para simulação visual única e animações
├── resultados/                    # Diretório gerado automaticamente para salvar CSVs e Heatmaps
├── scripts/
│   ├── simulacao_monte_carlo.py   # Executa varreduras 2D paralelizadas (Monte Carlo)
│   ├── analise_monte_carlo.py     # Menu CLI para gerar gráficos a partir dos resultados (CSVs)
│   └── retomar_simulacao.py       # Retoma execuções de Monte Carlo incompletas/interrompidas
├── src/
│   ├── parametros.py             # Dicionário Central de Parâmetros (Single Source of Truth)
│   ├── configuracoes.py          # Orquestrador do loop temporal da simulação
│   ├── dinamicas/
│   │   ├── rio.py                
│   │   ├── caramujo.py           
│   │   ├── miracideo.py          
│   │   ├── cercaria.py           
│   │   ├── humano.py             
│   │   └── transmissao.py        
│   └── visualizacao/
│       ├── plots.py              # Animação espacial e séries temporais interativas
│       ├── plotar_caramujo.py    # Gráficos epidemiológicos médios de caramujos
│       ├── plotar_humano.py      # Gráficos epidemiológicos médios de humanos
│       ├── leitor_heatmap.py     # Geração de heatmaps para varreduras (Grade vs População)
│       └── compara_replicas.py   # Análise de erro e convergência entre lotes de réplicas
└── README.md