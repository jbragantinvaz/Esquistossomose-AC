import numpy as np

def calcular_emissao_ovos(matriz_casais, lambda_ovos=10.0):
    """
    Equação 12: G_i(t) ~ Poisson(lambda * min(W_m, W_f))
    """
    lambda_local = lambda_ovos * matriz_casais
    return np.random.poisson(lam=lambda_local)

def mapear_emissao_efetiva(emissao_ovos_residencia, matriz_pessoas, coords_exp):
    """
    Equação 15: Define o conjunto H_exp(x,y,t) mapeando a carga de ovos eliminada 
    pelos indivíduos presentes efetivamente na célula (x,y) no dia t.
    """
    tamanho_grade = emissao_ovos_residencia.shape
    emissao_efetiva = np.zeros(tamanho_grade, dtype=float)
    
    coords_pessoas = np.argwhere(matriz_pessoas == 1)
    
    if len(coords_pessoas) == 0:
        return emissao_efetiva
        
    # Extrai a quantidade de ovos de cada indivíduo com base em sua residência
    ovos_individuais = emissao_ovos_residencia[coords_pessoas[:, 0], coords_pessoas[:, 1]]
    
    # Acumula os ovos eliminados nas coordenadas efetivas (x_exp, y_exp)
    for idx in range(len(coords_pessoas)):
        r_exp, c_exp = coords_exp[idx]
        emissao_efetiva[r_exp, c_exp] += ovos_individuais[idx]
        
    return emissao_efetiva

def difundir_miracideos(matriz_miracideos, matriz_agua, emissao_efetiva, taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2):
    """
    Equações 16, 17 e 18: Liberação local (P_m), Difusão aquática de Miracídeos (D_m) 
    e Concentração Final em t+1.
    """
    # Eq 16: Liberação local (P_m) filtrada pela presença de água A(x,y,t) 
    # e eclosão (E) sobre os ovos na posição efetiva
    P_m = matriz_agua * emissao_efetiva * taxa_eclosao
    
    # Restringe a massa de miracídeos ativa ao meio aquático
    miracideos_aquaticos = matriz_miracideos * matriz_agua
    viz_miracideos = (np.roll(miracideos_aquaticos, 1, 0) + np.roll(miracideos_aquaticos, -1, 0) +
                      np.roll(miracideos_aquaticos, 1, 1) + np.roll(miracideos_aquaticos, -1, 1))
    
    # Contagem dinâmica de vizinhos com presença de água
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    # Eq 17: Difusão normalizada evitando dissipação em margens secas
    num_viz_validos = np.maximum(viz_agua, 1)
    termo_difusao = np.where(viz_agua > 0, viz_miracideos / num_viz_validos, 0.0)
    
    D_m = (1.0 - alpha_m) * miracideos_aquaticos + alpha_m * termo_difusao
    
    # Eq 18: Concentração final de miracídeos em t+1
    nova_miracideo = matriz_agua * ((1.0 - mu_m) * D_m + P_m)
    
    return nova_miracideo