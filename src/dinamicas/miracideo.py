import numpy as np
from numba import njit

@njit(fastmath=True)
def _difundir_miracideos_kernel(matriz_miracideos, matriz_agua, emissao_efetiva, taxa_eclosao, alpha_m, mu_m):
    """
    Difusão 2D de miracídeos otimizada em Numba.
    """
    G = matriz_miracideos.shape[0]
    nova_miracideo = np.zeros((G, G), dtype=np.float64)

    for i in range(G):
        for j in range(G):
            if matriz_agua[i, j] == 1:
                P_m = emissao_efetiva[i, j] * taxa_eclosao
                
                i_up = i - 1 if i > 0 else G - 1
                i_down = i + 1 if i < G - 1 else 0
                j_left = j - 1 if j > 0 else G - 1
                j_right = j + 1 if j < G - 1 else 0

                viz_m = 0.0
                viz_a = 0

                if matriz_agua[i_up, j] == 1:
                    viz_m += matriz_miracideos[i_up, j]
                    viz_a += 1
                if matriz_agua[i_down, j] == 1:
                    viz_m += matriz_miracideos[i_down, j]
                    viz_a += 1
                if matriz_agua[i, j_left] == 1:
                    viz_m += matriz_miracideos[i, j_left]
                    viz_a += 1
                if matriz_agua[i, j_right] == 1:
                    viz_m += matriz_miracideos[i, j_right]
                    viz_a += 1

                termo_difusao = (viz_m / float(viz_a)) if viz_a > 0 else 0.0
                M_curr = matriz_miracideos[i, j]
                D_m = (1.0 - alpha_m) * M_curr + alpha_m * termo_difusao
                nova_miracideo[i, j] = (1.0 - mu_m) * D_m + P_m

    return nova_miracideo


def mapear_emissao_efetiva(humanos, tamanho_grade, lambda_ovos=10.0):
    emissao_efetiva = np.zeros((tamanho_grade, tamanho_grade), dtype=float)
    casais = np.minimum(humanos['Wm'], humanos['Wf'])
    ovos_vetor = np.random.poisson(lam=lambda_ovos * casais)
    
    np.add.at(emissao_efetiva, (humanos['x_exp'], humanos['y_exp']), ovos_vetor)
    return emissao_efetiva, ovos_vetor


def difundir_miracideos(matriz_miracideos, matriz_agua, emissao_efetiva, taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2):
    return _difundir_miracideos_kernel(
        matriz_miracideos.astype(np.float64),
        matriz_agua.astype(np.int64),
        emissao_efetiva.astype(np.float64),
        float(taxa_eclosao), float(alpha_m), float(mu_m)
    )