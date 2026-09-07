import numpy as np

def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, 
                       alpha_c=0.2, theta_c=5.0, mu_c=0.1):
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


def aplicar_mobilidade_small_world(humanos, pos_margin, matriz_agua=None, p_sw=0.10, delta=None):
    """
    Calcula a posição efetiva de exposição (x_exp, y_exp) segundo a Equação (10):
    
    (x_exp, y_exp) = delta * (1 - E_i) * (x, y) + (1 - delta) * E_i * pos_margin
    
    - delta: 1 para presença de alagamento residencial, 0 para cenário seco.
             Se delta=None e matriz_agua for informada, delta_i é determinado
             dinamicamente pela presença de água no ponto residencial (x, y).
    - E_i ~ Bernoulli(p_sw): Indicador aleatório de deslocamento para a margem.
    """
    H = len(humanos['id'])
    if H == 0:
        return humanos

    # Sorteio de deslocamento individual: E_i ~ Bernoulli(p_sw)
    E_i = np.random.random(H) < p_sw

    # Determinação do vetor delta_i por indivíduo
    if delta is not None:
        delta_i = np.full(H, delta, dtype=int)
    elif matriz_agua is not None:
        # Avalia se a residência (x, y) do indivíduo i está alagada no tempo t
        delta_i = matriz_agua[humanos['x'], humanos['y']].astype(int)
    else:
        delta_i = np.ones(H, dtype=int)

    # Aplicação da lógica da Equação (10)
    # Se o indivíduo se desloca (E_i == True), o ponto de exposição é a margem.
    # Caso contrário (E_i == False), a exposição só ocorre no domicílio se ele estiver alagado (delta_i == 1).
    exposicao_margem = E_i
    exposicao_domicilio = (~E_i) & (delta_i == 1)

    # Atualiza as coordenadas efetivas
    humanos['x_exp'] = np.where(
        exposicao_margem, 
        pos_margin[:, 0], 
        np.where(exposicao_domicilio, humanos['x'], humanos['x'])
    )
    
    humanos['y_exp'] = np.where(
        exposicao_margem, 
        pos_margin[:, 1], 
        np.where(exposicao_domicilio, humanos['y'], humanos['y'])
    )

    return humanos

def processar_infeccao_cercarias(humanos, matriz_cercarias, trs_vetor, beta_h=0.03, gamma=0.05, carga_media_por_infeccao=5):
    H = len(humanos['id'])
    if H == 0:
        return humanos

    cercarias_locais = matriz_cercarias[humanos['x_exp'], humanos['y_exp']]
    suscetibilidade = np.maximum(0.0, 1.0 - humanos['imunidade'])
    fator_social = 1.0 + (gamma * trs_vetor)

    prob_infec = 1.0 - np.exp(-beta_h * suscetibilidade * cercarias_locais * fator_social)
    infectados = np.random.random(H) < prob_infec

    if np.any(infectados):
        num_inf = np.sum(infectados)
        novos_vermes = np.random.poisson(lam=carga_media_por_infeccao, size=num_inf)
        novas_femeas = np.random.binomial(n=novos_vermes, p=0.5)
        novos_machos = novos_vermes - novas_femeas

        humanos['Wm'][infectados] += novos_machos
        humanos['Wf'][infectados] += novas_femeas

    return humanos