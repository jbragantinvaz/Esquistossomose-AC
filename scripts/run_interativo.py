import sys
import os
# Adiciona a pasta raiz (um nível acima) ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.configuracoes import executar_simulacao
from src.visualizacao.plots import (
    renderizar_animacao, 
    plotar_curva_caramujos, 
    plotar_distribuicao_vermes,
    plotar_curva_humanos
)

# ==============================================================================
# DICIONÁRIO DE PARÂMETROS DA SIMULAÇÃO
# ==============================================================================
# Centraliza todas as constantes e taxas do modelo eco-epidemiológico.
# Permite ajustes rápidos para cenários de intervenção, sensibilidade ou calibração.
PARAMETROS = {
    # --- Configurações Gerais da Simulação ---
    "modo_varredura": False,
    "seed": 42,                   # Semente para geradores de números aleatórios (reprodutibilidade)
    "tamanho_grade": 60,          # Dimensão da grade bidimensional (ex: 60x60 células)
    "passos": 240,                # Duração total da simulação em passos de tempo (ex: dias)

    # --- Dinâmica Hidrológica (Leito do Rio e Enchente) ---
    "prob_alagamento": 0.08,      # Probabilidade de alagamento de uma célula seca vizinha à água
    "prob_secagem": 0.15,         # Probabilidade de secagem de uma célula alagada fora do leito fixo
    "delta": None,                # Controle do alagamento residencial (None = dinâmico pela grade)

    # --- População Humana e Demografia ---
    "num_pessoas": 150,           # Quantidade total de indivíduos na população simulada
    "alpha_aglomeracao": 5.0,     # Peso da atração espacial na criação de aglomerados residenciais
    "raio_influencia": 2,         # Raio de vizinhança para influência da aglomeração urbana
    "expectativa_vida_media": 365,# Expectativa de vida média dos indivíduos (passos/dias)
    "std_expectativa": 50,        # Desvio padrão da expectativa de vida humana
    "mi_h": 0.0001,               # Taxa de mortalidade estocástica diária dos humanos
    "beta_imun": 30,              # Dias contínuos de infecção necessários para desenvolver imunidade

    # --- População de Caramujos (Vetor Biológico) ---
    "densidade_inicial": 0.35,    # Proporção inicial de células de margem ocupadas por caramujos
    "tempo_incubacao_caramujo": 14,# Período de latência/incubação do parasita no caramujo (dias)
    "beta_s": 0.10,               # Taxa de transmissão de miracídeos para caramujos suscetíveis
    "mu_natural": 0.02,           # Taxa de mortalidade natural diária dos caramujos
    "phi_sobremortalidade": 2.0,  # Fator multiplicador de mortalidade em caramujos infectados
    "prob_infec_inicial_caramujo": 0.15, # Proporção inicial de caramujos infectados no início

    # --- Dinâmica de Cercárias (Forma Infectante para Humanos) ---
    "alpha_c": 0.2,               # Coeficiente de difusão aquática das cercárias na grade
    "theta_c": 10.0,              # Taxa diária de liberação de cercárias por caramujo infectado
    "mu_c": 0.1,                  # Taxa diária de decaimento/mortalidade das cercárias
    "beta_h": 0.08,               # Taxa de transmissão de cercárias para humanos suscetíveis
    "gamma": 0.05,                # Peso do fator social no risco de infecção humana
    "p_sw": 0.10,                 # Probabilidade de mobilidade Small-World (visita à margem)

    # --- Parasitologia e Miracídeos (Forma Infectante para Caramujos) ---
    "carga_media_por_infeccao": 5,# Média da distribuição de Poisson para aquisição de vermes
    "lambda_ovos": 15.0,          # Taxa de postura de ovos por casal de vermes adultos por dia
    "taxa_eclosao": 0.8,          # Proporção de ovos que eclodem com sucesso em miracídeos
    "alpha_m": 0.15,              # Coeficiente de difusão aquática dos miracídeos na grade
    "mu_m": 0.2,                  # Taxa diária de decaimento/mortalidade dos miracídeos

    # --- Matriz de Distância Socioespacial (STD) ---
    "w1": 0.33,                   # Peso da proximidade da margem na matriz social
    "w2": 0.33,                   # Peso da distância geográfica entre residências
    "w3": 0.34,                   # Peso da proximidade etária entre indivíduos
}

# ==============================================================================
# PONTO DE ENTRADA PRINCIPAL (EXECUÇÃO E INTERAÇÃO)
# ==============================================================================
if __name__ == "__main__":
    np.random.seed(PARAMETROS["seed"])

    print("Iniciando simulação do Autômato Celular Integrado...")
    historico = executar_simulacao(**PARAMETROS)

    while True:
        print("\n================ MAPA DE VISUALIZAÇÕES ================")
        print("[0] Sair")
        print("[1] Animação Espacial (Enchente e Infecção)")
        print("[2] Séries Temporais: Populacional dos Caramujos (S_s, L_s, I_s)")
        print("[3] Séries Temporais: Populacional dos Humanos (S_h, I_h)")
        print("[4] Distribuição da Carga de Vermes na População (Agregação)")
        
        opcao = input("Escolha o gráfico desejado: ").strip()

        if opcao == '1':
            salvar = input("Deseja salvar a animação como GIF? (s/n): ").strip().lower()
            if salvar == 's':
                nome_gif = input("Digite o nome do arquivo (ou Pressione Enter para usar 'animacao_espacial.gif'): ").strip()
                if not nome_gif:
                    nome_gif = "animacao_espacial.gif"
                if not nome_gif.endswith('.gif'):
                    nome_gif += '.gif'
                
                renderizar_animacao(historico, salvar_gif=True, nome_arquivo=nome_gif)
            else:
                renderizar_animacao(historico, salvar_gif=False)

        elif opcao == '2':
            plotar_curva_caramujos(historico)
        elif opcao == '3':
            plotar_curva_humanos(historico)
        elif opcao == '4':
            plotar_distribuicao_vermes(historico)
        elif opcao == '0':
            print("Encerrando execução.")
            break
        else:
            print("Opção inválida. Tente novamente.")