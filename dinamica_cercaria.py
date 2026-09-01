import numpy as np

def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    """
    Equações 5, 6 e 7: Liberação, difusão aquática normalizada e mortalidade de Cercárias (C_c).
    """
    # Eq 5: Liberação de cercárias pelos caramujos infectados nas margens
    P_c = matriz_margem * matriz_caramujos_inf * theta_c
    
    # Restringe a massa difusível estritamente ao corpo d'água
    cercarias_aquaticas = matriz_cercarias * matriz_agua
    viz_cercarias = (np.roll(cercarias_aquaticas, 1, 0) + np.roll(cercarias_aquaticas, -1, 0) +
                     np.roll(cercarias_aquaticas, 1, 1) + np.roll(cercarias_aquaticas, -1, 1))
    
    # Contagem dinâmica de vizinhos com presença de água
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    # Eq 6: Difusão normalizada pelo número real de células aquáticas vizinhas
    num_viz_validos = np.maximum(viz_agua, 1)
    termo_difusao = np.where(viz_agua > 0, viz_cercarias / num_viz_validos, 0.0)
    
    D_c = (1.0 - alpha_c) * cercarias_aquaticas + alpha_c * termo_difusao
    
    # Eq 7: Atualização final considerando a mortalidade diária e novas liberações
    nova_cercaria = matriz_agua * ((1.0 - mu_c) * D_c + P_c)
    
    return nova_cercaria

def calcular_risco_humano(matriz_cercarias, matriz_pessoas_susc, matriz_imunidade, matriz_trs, beta_h=0.03, gamma=0.05):
    """
    Equação 9: Inf_h(i,t) = 1 - exp(-beta_c * (1 - p_{i,t}) * C_c * [1 + gamma * sum(Trs_j)])
    """
    fator_suscetibilidade = 1.0 - matriz_imunidade
    fator_social = 1.0 + (gamma * matriz_trs)
    
    # Aplica a Equação 9 do PDF
    prob_infec = 1.0 - np.exp(-beta_h * fator_suscetibilidade * matriz_cercarias * fator_social)
    
    sorteio = np.random.random(matriz_pessoas_susc.shape)
    novos_humanos_inf = (matriz_pessoas_susc == 1) & (sorteio < prob_infec)
    
    return novos_humanos_inf.astype(int)