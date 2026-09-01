import numpy as np
from configuracoes import executar_simulacao, renderizar_animacao

if __name__ == "__main__":
    np.random.seed(42)

    # Configurações Gerais
    TAMANHO = 60
    PASSOS = 120
    NUM_PESSOAS = 150
    PROB_ALAGAMENTO = 0.08
    PROB_SECAGEM = 0.15

    # População Humana
    ALPHA_AGLOMERACAO = 5.0
    RAIO_INFLUENCIA = 2

    # Parâmetros Biológicos (Caramujos & Cercárias)
    DENSIDADE_INICIAL = 0.1
    ALPHA_C = 0.2
    THETA_C = 5.0
    MU_C = 0.1

    print("Simulando dinâmica com módulos biológicos isolados (AC)...")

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
        mu_c=MU_C
    )

    print("Gerando animação gráfica...")
    renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, h_cercarias, TAMANHO)