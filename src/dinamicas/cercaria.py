import numpy as np
from numba import njit

@njit(fastmath=True)
def _difundir_cercarias_kernel(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, alpha_c, theta_c, mu_c):
    """
    Difusão 2D otimizada em Numba. Substitui o np.roll e elimina realocações.
    """
    G = matriz_cercarias.shape[0]
    nova_cercaria = np.zeros((G, G), dtype=np.float64)

    for i in range(G):
        for j in range(G):
            if matriz_agua[i, j] == 1:
                P_c = float(matriz_margem[i, j] * matriz_caramujos_inf[i, j]) * theta_c
                
                # Vizinhos com condição de contorno periódica
                i_up = i - 1 if i > 0 else G - 1
                i_down = i + 1 if i < G - 1 else 0
                j_left = j - 1 if j > 0 else G - 1
                j_right = j + 1 if j < G - 1 else 0

                viz_c = 0.0
                viz_a = 0

                if matriz_agua[i_up, j] == 1:
                    viz_c += matriz_cercarias[i_up, j]
                    viz_a += 1
                if matriz_agua[i_down, j] == 1:
                    viz_c += matriz_cercarias[i_down, j]
                    viz_a += 1
                if matriz_agua[i, j_left] == 1:
                    viz_c += matriz_cercarias[i, j_left]
                    viz_a += 1
                if matriz_agua[i, j_right] == 1:
                    viz_c += matriz_cercarias[i, j_right]
                    viz_a += 1

                termo_difusao = (viz_c / float(viz_a)) if viz_a > 0 else 0.0
                C_curr = matriz_cercarias[i, j]
                D_c = (1.0 - alpha_c) * C_curr + alpha_c * termo_difusao
                nova_cercaria[i, j] = (1.0 - mu_c) * D_c + P_c

    return nova_cercaria


def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, 
                       alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    return _difundir_cercarias_kernel(
        matriz_cercarias.astype(np.float64),
        matriz_agua.astype(np.int64),
        matriz_margem.astype(np.int64),
        matriz_caramujos_inf.astype(np.int64),
        float(alpha_c), float(theta_c), float(mu_c)
    )


def aplicar_mobilidade_small_world(humanos, pos_margin, matriz_agua=None, p_sw=0.10, delta=None):
    H = len(humanos['id'])
    if H == 0:
        return humanos

    E_i = np.random.random(H) < p_sw

    if delta is not None:
        delta_i = np.full(H, delta, dtype=int)
    elif matriz_agua is not None:
        delta_i = matriz_agua[humanos['x'], humanos['y']].astype(int)
    else:
        delta_i = np.ones(H, dtype=int)

    exposicao_margem = E_i
    exposicao_domicilio = (~E_i) & (delta_i == 1)

    humanos['x_exp'] = np.where(exposicao_margem, pos_margin[:, 0], np.where(exposicao_domicilio, humanos['x'], humanos['x']))
    humanos['y_exp'] = np.where(exposicao_margem, pos_margin[:, 1], np.where(exposicao_domicilio, humanos['y'], humanos['y']))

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