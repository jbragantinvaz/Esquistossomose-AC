import numpy as np
from src.configuracoes import executar_simulacao
from src.visualizacao.plots import renderizar_animacao, plotar_curva_caramujos

# ==============================================================================
# CENTRALIZAÇÃO DE TODAS AS VARIÁVEIS DO PROJETO 
# ==============================================================================
PARAMETROS = {
    # --- Configurações Gerais da Simulação ---
    "seed": 42,
    "tamanho_grade": 60,
    "passos": 240,

    # --- Dinâmica Hidrológica (Rio / Água) ---
    "prob_alagamento": 0.08,
    "prob_secagem": 0.15,

    # --- População Humana e Demografia ---
    "num_pessoas": 150,
    "alpha_aglomeracao": 5.0,
    "raio_influencia": 2,
    "expectativa_vida_media": 365,
    "std_expectativa": 50,
    "mi_h": 0.0001,             # Taxa de mortalidade natural diária humana
    "beta_imun": 30,            # Dias de infecção para adquirir imunidade parcial

    # --- População de Caramujos Hospedeiros ---
    "densidade_inicial": 0.1,
    "tempo_incubacao_caramujo": 14, # Período pré-patente (dias)
    "beta_s": 0.05,             # Taxa de infecção dos caramujos por miracídeos
    "mu_natural": 0.02,         # Taxa de mortalidade natural dos caramujos
    "phi_sobremortalidade": 2.0,# Sobremortalidade de caramujos infectados
    "prob_infec_inicial_caramujo": 0.10, # Proporção inicial de I_s na semente

    # --- Dinâmica de Cercárias e Transmissão para Humanos ---
    "alpha_c": 0.2,             # Taxa de difusão de cercárias
    "theta_c": 5.0,             # Taxa de liberação de cercárias por caramujo infectado
    "mu_c": 0.1,                # Taxa de mortalidade diária de cercárias
    "beta_h": 0.03,             # Taxa de infecção humana por cercárias
    "gamma": 0.05,              # Modificador social na transmissão
    "p_sw": 0.10,               # Probabilidade de atalho na rede Small-World

    # --- Parasitologia, Ovos e Miracídeos ---
    "carga_media_por_infeccao": 5, # Média de vermes adquiridos por evento (Poisson)
    "lambda_ovos": 10.0,        # Taxa de emissão de ovos por casal de vermes
    "taxa_eclosao": 0.8,        # Taxa de eclosao dos ovos em miracídeos
    "alpha_m": 0.15,            # Taxa de difusão de miracídeos
    "mu_m": 0.2,                # Taxa de mortalidade diária de miracídeos

    # --- Matriz de Distância e Vizinhança Social ---
    "w1": 0.33,                 # Peso da diferença de distância até a água
    "w2": 0.33,                 # Peso da distância física na grade
    "w3": 0.34,                 # Peso da diferença de idade entre indivíduos
}

if __name__ == "__main__":
    np.random.seed(PARAMETROS["seed"])

    print("Iniciando simulação do Autômato Celular Integrado...")
    
    # Executa a simulação passando o dicionário completo de parâmetros
    historico = executar_simulacao(**PARAMETROS)

    # Menu de seleção de plots
    while True:
        print("\n================ MAPA DE VISUALIZAÇÕES ================")
        print("[0] Sair")
        print("[1] Animação Espacial (Enchente e Infecção)")
        print("[2] Séries Temporais: Populacional dos Caramujos (S_s, L_s, I_s)")
        
        opcao = input("Escolha o gráfico desejado: ").strip()

        if opcao == '1':
            renderizar_animacao(historico)
        elif opcao == '2':
            plotar_curva_caramujos(historico)
        elif opcao == '0':
            print("Encerrando execução.")
            break
        else:
            print("Opção inválida. Tente novamente.")