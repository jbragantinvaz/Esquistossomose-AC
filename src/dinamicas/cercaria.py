import numpy as np

def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, 
                       alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    """
    Equações 5, 6 e 7: Liberação, difusão aquática normalizada e mortalidade de Cercárias (C_c).
    """
    P_c = matriz_margem * matriz_caramujos_inf * theta_c
    
    cercarias_aquaticas = matriz_cercarias * matriz_agua
    viz_cercarias = (np.roll(cercarias_aquaticas, 1, 0) + np.roll(cercarias_aquaticas, -1, 0) +
                     np.roll(cercarias_aquaticas, 1, 1) + np.roll(cercarias_aquaticas, -1, 1))
    
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    num_viz_validos = np.maximum(viz_agua, 1)
    termo_difusao = np.where(viz_agua > 0, viz_cercarias / num_viz_validos, 0.0)
    
    D_c = (1.0 - alpha_c) * cercarias_aquaticas + alpha_c * termo_difusao
    nova_cercaria = matriz_agua * ((1.0 - mu_c) * D_c + P_c)
    
    return nova_cercaria


def aplicar_mobilidade_small_world(coords_pessoas, pos_margin, p_sw=0.10):
    """
    Equações 9 e 10: Determina a posição efetiva de exposição (x_exp, y_exp) 
    para cada indivíduo com base na mobilidade Small-World.
    
    Parâmetros:
        coords_pessoas (np.ndarray): Matriz N x 2 com as coordenadas de residência (x_i, y_i).
        pos_margin (np.ndarray): Matriz N x 2 com a margem d'água mais próxima pos_margin(i,t).
        p_sw (float): Probabilidade diária de deslocamento para a margem (frequência de atalhos).
        
    Retorna:
        coords_exposicao (np.ndarray): Matriz N x 2 com a posição espacial efetiva.
    """
    N = len(coords_pessoas)
    if N == 0:
        return coords_pessoas

    # Equação 9: Variável aleatória de Bernoulli E_i(t) ~ Bernoulli(p_sw)
    E_i = np.random.random(N) < p_sw

    # Equação 10: (x_exp, y_exp) = (1 - E_i(t))(x_i, y_i) + E_i(t) * pos_margin(i,t)
    # Se E_i == 1, o indivíduo vai para a margem; se E_i == 0, permanece em sua residência
    coords_exposicao = np.where(E_i[:, None], pos_margin, coords_pessoas)

    return coords_exposicao


def calcular_risco_humano(matriz_cercarias, matriz_pessoas, matriz_imunidade, matriz_trs, 
                          pos_margin, beta_h=0.03, gamma=0.05, p_sw=0.10):
    """
    Calcula o ajuste da infecção humana Inf_h avaliado nas coordenadas efetivas E_i(t).
    """
    coords_pessoas = np.argwhere(matriz_pessoas == 1)
    N = len(coords_pessoas)
    
    if N == 0:
        return np.zeros_like(matriz_pessoas, dtype=int)

    # 1. Determina as coordenadas efetivas de exposição E_i(t)
    coords_exp = aplicar_mobilidade_small_world(coords_pessoas, pos_margin, p_sw=p_sw)

    # 2. Extrai parâmetros individuais dos pontos de origem (residência)
    imunidade_indiv = matriz_imunidade[matriz_pessoas == 1]
    trs_indiv = matriz_trs[matriz_pessoas == 1]
    
    # 3. Amostra a densidade C_c nas coordenadas efetivas E_i(t)
    cercarias_exposicao = matriz_cercarias[coords_exp[:, 0], coords_exp[:, 1]]

    # 4. Equação de probabilidade de infecção Inf_h(i, t)
    fator_suscetibilidade = 1.0 - imunidade_indiv
    fator_social = 1.0 + (gamma * trs_indiv)
    
    prob_infec = 1.0 - np.exp(-beta_h * fator_suscetibilidade * cercarias_exposicao * fator_social)

    # 5. Processo estocástico de Bernoulli e mapeamento para as residências
    sorteio = np.random.random(N)
    infectados = sorteio < prob_infec

    matriz_novas_infeccoes = np.zeros_like(matriz_pessoas, dtype=int)
    for idx, (r, c) in enumerate(coords_pessoas):
        if infectados[idx]:
            matriz_novas_infeccoes[r, c] = 1

    return matriz_novas_infeccoes