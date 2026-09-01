import numpy as np

def calcular_emissao_ovos(matriz_casais, lambda_ovos=10.0):
    """
    Equação 10: G_i(t) ~ Poisson(lambda * min(W_m, W_f))
    """
    lambda_local = lambda_ovos * matriz_casais
    return np.random.poisson(lam=lambda_local)

def difundir_miracideos(matriz_miracideos, matriz_agua, emissao_ovos, taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2):
    """
    Equações 13, 14 e 15: Liberação local (P_m), Difusão aquática normalizada (D_m) 
    e Concentração Final de Miracídeos.
    """
    # Eq 13: Liberação local baseada na taxa de eclosão (E) onde há água
    P_m = matriz_agua * emissao_ovos * taxa_eclosao
    
    # Restringe a massa de miracídeos ativa ao meio aquático
    miracideos_aquaticos = matriz_miracideos * matriz_agua
    viz_miracideos = (np.roll(miracideos_aquaticos, 1, 0) + np.roll(miracideos_aquaticos, -1, 0) +
                      np.roll(miracideos_aquaticos, 1, 1) + np.roll(miracideos_aquaticos, -1, 1))
    
    # Contagem dinâmica de vizinhos com presença de água
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    # Eq 14: Difusão normalizada evitando dissipação em margens secas
    num_viz_validos = np.maximum(viz_agua, 1)
    termo_difusao = np.where(viz_agua > 0, viz_miracideos / num_viz_validos, 0.0)
    
    D_m = (1.0 - alpha_m) * miracideos_aquaticos + alpha_m * termo_difusao
    
    # Eq 15: Concentração final em t+1
    nova_miracideo = matriz_agua * ((1.0 - mu_m) * D_m + P_m)
    
    return nova_miracideo