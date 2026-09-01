import numpy as np
# Note que agora incluímos 'src.' no caminho e importamos os gráficos do local correto
from src.configuracoes import executar_simulacao
from src.visualizacao.plots import renderizar_animacao

if __name__ == "__main__":
    np.random.seed(42)

    # Configurações Gerais da Grade e Enchente
    TAMANHO = 60
    PASSOS = 120
    NUM_PESSOAS = 150
    PROB_ALAGAMENTO = 0.08
    PROB_SECAGEM = 0.15

    # População Humana & Mobilidade
    ALPHA_AGLOMERACAO = 5.0
    RAIO_INFLUENCIA = 2
    P_SW = 0.10
    BETA_H = 0.03
    GAMMA = 0.05
    MI_H = 0.0001
    EXPECTATIVA_VIDA_MEDIA = 365
    BETA_IMUN = 30

    # Caramujos e Hospedeiros Intermediários
    DENSIDADE_INICIAL = 0.1
    TEMPO_INCUBACAO_CARAMUJO = 14
    BETA_S = 0.05
    MU_NATURAL_S = 0.02
    ALPHA_SOBREMORTALIDADE = 0.05

    # Parâmetros Biológicos das Cercárias e Miracídeos
    ALPHA_C = 0.2
    THETA_C = 5.0
    MU_C = 0.1
    LAMBDA_OVOS = 10.0
    TAXA_ECLOSAO = 0.8
    ALPHA_M = 0.15
    MU_M = 0.2

    print("Iniciando simulação do Autômato Celular Integrado...")

    h_agua, h_pessoas, h_area, h_afetados, h_cercarias = executar_simulacao(
        tamanho_grade=TAMANHO, 
        passos=PASSOS, 
        num_pessoas=NUM_PESSOAS, 
        prob_alagamento=PROB_ALAGAMENTO, 
        prob_secagem=PROB_SECAGEM,
        alpha_aglomeracao=ALPHA_AGLOMERACAO,
        raio_influencia=RAIO_INFLUENCIA,
        densidade_inicial=DENSIDADE_INICIAL,
        alpha_c=ALPHA_C,
        theta_c=THETA_C,
        mu_c=MU_C,
        tempo_incubacao_caramujo=TEMPO_INCUBACAO_CARAMUJO,
        mi_h=MI_H,
        expectativa_vida_media=EXPECTATIVA_VIDA_MEDIA
    )

    print("Gerando animação gráfica do modelo...")
    renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, h_cercarias, TAMANHO)