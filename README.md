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
- [Análise estatística e Diagnóstico](#-análise-estatística-e-diagnóstico)

---

## Configuração Uilizada
- Python 3.14.7
- Matplotlib 3.11.1
- Numpy 2.5.2

---

## 🔬 Visão Geral e Submodelos

O sistema simula a evolução temporal de uma grade bidimensional interligando 5 submodelos dinâmicos:

1. **Hidrologia Fluvial (`rio.py`)**:
   * Modela o transbordamento estocástico do rio na estação chuvosa e a retração na estação seca.
   * Determina dinamicamente as margens do corpo d'água (interface água-terra).

2. **Dinâmica do Vetor Hospedeiro (`caramujo.py`)**:
   * Transição epidemiológica dos caramujos entre Suscetíveis ($S_s$), Latentes ($L_s$) e Infectados ($I_s$).
   * Relocação estocástica de populações desalojadas por mudanças nas margens e manutenção da densidade populacional ($N_{\text{target}}$).
   * Mortalidade natural e sobremortalidade induzida pelo parasita no vetor infectado.

3. **Fase Parasitária Ambiental (`miracideo.py` e `cercaria.py`)**:
   * Liberação de ovos baseada no número de casais de vermes ($\min(W_m, W_f)$) na população humana.
   * Eclosão de miracídeos e emissão de cercárias com difusão aquática ortogonal e decaimento temporal.

4. **Rede Socioespacial e Mobilidade (`transmissao.py` e `cercaria.py`)**:
   * **Matriz STD (Socio-Spatial Distance)**: Pondera distância geográfica, diferença etária e proximidade da margem.
   * **Score TRS (Transmission Risk Score)**: Quantifica a contaminação cruzada enviada aos 4 vizinhos mais próximos na rede social.
   * **Mobilidade Small-World**: Deslocamento voluntário para a margem do rio ($p_{sw}$) e exposição residencial provocada por alagamentos ($\delta$).

5. **Demografia e Parasitologia Humana (`humano.py`)**:
   * Alocação espacial das residências via modelo gravitacional de aglomeração urbana.
   * Aquisição individual de vermes machos ($W_m$) e fêmeas ($W_f$) por contagem de Poisson e partição Binomial.
   * Desenvolvimento de imunidade crônica e reposição demográfica por nascimentos e mortes.

---

## 📁 Estrutura do Projeto

```text
.
├── main.py                        # Script principal com menu CLI e parâmetros
├── src/
│   ├── configuracoes.py          # Orquestrador do loop temporal da simulação
│   ├── dinamicas/
│   │   ├── rio.py                # Autômato celular hidrológico
│   │   ├── caramujo.py           # Compartimentos S-L-I dos caramujos
│   │   ├── miracideo.py          # Eclosão e difusão de miracídeos
│   │   ├── cercaria.py           # Emissão, difusão de cercárias e infecção humana
│   │   ├── humano.py             # Aglomeração, imunidade e demografia humana
│   │   └── transmissao.py        # Matrizes de distância socioespacial (STD/TRS)
│   └── visualizacao/
│       └── plots.py              # Animação espacial e gráficos temporais
└── README.md
