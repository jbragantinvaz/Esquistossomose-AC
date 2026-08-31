import numpy as np

from configuracoes import executar_simulacao, renderizar_animacao

if __name__ == "__main__":
    np.random.seed(42)

    # ==========================================
    # VARIÁVEIS DE CONFIGURAÇÃO GERAL
    # ==========================================
    
    # Ambiente (configuracoes.py)
    TAMANHO = 60
    PASSOS = 120
    NUM_PESSOAS = 150
    PROB_ALAGAMENTO = 0.08
    PROB_SECAGEM = 0.15

    # População Humana (dinamica_humano.py)
    ALPHA_AGLOMERACAO = 5.0
    RAIO_INFLUENCIA = 2

    # Biologia e Parasitas (dinamica_parasita.py)
    DENSIDADE_INICIAL = 0.1
    ALPHA_C = 0.2
    THETA_C = 5.0
    MU_C = 0.1

    print("Simulando dinâmica com módulos de infecção CA...")

    # Roda a simulação passando TODAS as variáveis definidas acima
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

    print("Renderizando a animação em janela gráfica...")

    # Passa todos os históricos atualizados para a renderização
    renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, h_cercarias, passos=PASSOS, tamanho_grade=TAMANHO)