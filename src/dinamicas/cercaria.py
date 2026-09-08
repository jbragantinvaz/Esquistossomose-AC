import numpy as np

def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, 
                       alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    """
    Modela a produção, decaimento e difusão bidimensional de cercárias na água.

    Fórmula:
    C_novo = Agua * [ (1 - mu_c) * ((1 - alpha_c)*C + alpha_c * Difusao) + Producao ]
    """
    # Produção pontual de cercárias nas células de margem contendo caramujos infectados
    P_c = matriz_margem * matriz_caramujos_inf * theta_c
    cercarias_aquaticas = matriz_cercarias * matriz_agua
    
    # Soma da densidade de cercárias nos 4 vizinhos ortogonais via np.roll
    viz_cercarias = (np.roll(cercarias_aquaticas, 1, 0) + np.roll(cercarias_aquaticas, -1, 0) +
                     np.roll(cercarias_aquaticas, 1, 1) + np.roll(cercarias_aquaticas, -1, 1))
    
    # Contagem de células de água vizinhas
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    num_viz_validos = np.maximum(viz_agua, 1)
    # Difusão restrita exclusivamente a células que contêm água
    termo_difusao = np.where(viz_agua > 0, viz_cercarias / num_viz_validos, 0.0)
    
    # Atualização da densidade com taxas de mortalidade (mu_c) e difusão (alpha_c)
    D_c = (1.0 - alpha_c) * cercarias_aquaticas + alpha_c * termo_difusao
    nova_cercaria = matriz_agua * ((1.0 - mu_c) * D_c + P_c)
    
    return nova_cercaria


def aplicar_mobilidade_small_world(humanos, pos_margin, matriz_agua=None, p_sw=0.10, delta=None):
    """
    Determina o ponto de exposição efetivo do humano (x_exp, y_exp).

    Considera dois determinantes:
    1. Deslocamento voluntário à margem do rio (comportamento Small-World com prob. p_sw).
    2. Exposição domiciliar causada pelo alagamento da própria residência (delta_i).
    """
    H = len(humanos['id'])
    if H == 0:
        return humanos

    # Sorteio de deslocamento indivíduo a indivíduo: E_i ~ Bernoulli(p_sw)
    E_i = np.random.random(H) < p_sw

    # Determinação do indicador de alagamento residencial (delta_i)
    if delta is not None:
        delta_i = np.full(H, delta, dtype=int)
    elif matriz_agua is not None:
        delta_i = matriz_agua[humanos['x'], humanos['y']].astype(int)
    else:
        delta_i = np.ones(H, dtype=int)

    # Identifica o local da exposição
    exposicao_margem = E_i
    exposicao_domicilio = (~E_i) & (delta_i == 1)

    # Atualização das coordenadas efetivas de contato com a água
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
    """
    Calcula a probabilidade de infecção humana e adiciona novos vermes machos e fêmeas aos infectados.

    Probabilidade: P = 1 - exp(-beta_h * (1 - imunidade) * C_local * (1 + gamma * TRS))
    A nova carga de vermes é gerada via distribuição de Poisson e dividida entre machos e fêmeas (Binomial p=0.5).
    """
    H = len(humanos['id'])
    if H == 0:
        return humanos

    # Leitura das cercárias no ponto exato de exposição de cada humano
    cercarias_locais = matriz_cercarias[humanos['x_exp'], humanos['y_exp']]
    suscetibilidade = np.maximum(0.0, 1.0 - humanos['imunidade'])
    fator_social = 1.0 + (gamma * trs_vetor)

    # Cálculo da probabilidade estocástica de infecção
    prob_infec = 1.0 - np.exp(-beta_h * suscetibilidade * cercarias_locais * fator_social)
    infectados = np.random.random(H) < prob_infec

    # Processa a carga de novos vermes para os indivíduos infectados neste passo
    if np.any(infectados):
        num_inf = np.sum(infectados)
        novos_vermes = np.random.poisson(lam=carga_media_por_infeccao, size=num_inf)
        novas_femeas = np.random.binomial(n=novos_vermes, p=0.5)
        novos_machos = novos_vermes - novas_femeas

        humanos['Wm'][infectados] += novos_machos
        humanos['Wf'][infectados] += novas_femeas

    return humanos