import numpy as np
from src.configuracoes import executar_simulacao
from src.visualizacao.plots import renderizar_animacao, plotar_curva_caramujos, plotar_distribuicao_vermes

PARAMETROS = {
    # --- Configurações Gerais da Simulação ---
    "seed": 42,
    "tamanho_grade": 60,
    "passos": 240,

    # --- Dinâmica Hidrológica ---
    "prob_alagamento": 0.08,
    "prob_secagem": 0.15,
    "delta": None,

    # --- População Humana e Demografia ---
    "num_pessoas": 150,
    "alpha_aglomeracao": 5.0,
    "raio_influencia": 2,
    "expectativa_vida_media": 365,
    "std_expectativa": 50,
    "mi_h": 0.0001,
    "beta_imun": 30,

    # --- População de Caramujos ---
    "densidade_inicial": 0.35,
    "tempo_incubacao_caramujo": 14,
    "beta_s": 0.10,
    "mu_natural": 0.02,
    "phi_sobremortalidade": 2.0,
    "prob_infec_inicial_caramujo": 0.15,

    # --- Dinâmica de Cercárias ---
    "alpha_c": 0.2,
    "theta_c": 10.0,
    "mu_c": 0.1,
    "beta_h": 0.08,
    "gamma": 0.05,
    "p_sw": 0.10,

    # --- Parasitologia e Miracídeos ---
    "carga_media_por_infeccao": 5,
    "lambda_ovos": 15.0,
    "taxa_eclosao": 0.8,
    "alpha_m": 0.15,
    "mu_m": 0.2,

    # --- Matriz de Distância Socioespacial ---
    "w1": 0.33,
    "w2": 0.33,
    "w3": 0.34,
}

if __name__ == "__main__":
    np.random.seed(PARAMETROS["seed"])

    print("Iniciando simulação do Autômato Celular Integrado...")
    historico = executar_simulacao(**PARAMETROS)

    while True:
        print("\n================ MAPA DE VISUALIZAÇÕES ================")
        print("[0] Sair")
        print("[1] Animação Espacial (Enchente e Infecção)")
        print("[2] Séries Temporais: Populacional dos Caramujos (S_s, L_s, I_s)")
        print("[3] Distribuição da Carga de Vermes na População (Agregação)") # NOVA OPÇÃO
        
        opcao = input("Escolha o gráfico desejado: ").strip()

        if opcao == '1':
            renderizar_animacao(historico)
        elif opcao == '2':
            plotar_curva_caramujos(historico)
        elif opcao == '3':  # NOVA CHAMADA
            plotar_distribuicao_vermes(historico)
        elif opcao == '0':
            print("Encerrando execução.")
            break
        else:
            print("Opção inválida. Tente novamente.")