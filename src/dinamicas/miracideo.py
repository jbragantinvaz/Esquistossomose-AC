import numpy as np

def mapear_emissao_efetiva(humanos, tamanho_grade, lambda_ovos=10.0):
    emissao_efetiva = np.zeros((tamanho_grade, tamanho_grade), dtype=float)
    casais = np.minimum(humanos['Wm'], humanos['Wf'])
    ovos_vetor = np.random.poisson(lam=lambda_ovos * casais)
    
    np.add.at(emissao_efetiva, (humanos['x_exp'], humanos['y_exp']), ovos_vetor)
    
    return emissao_efetiva, ovos_vetor

def difundir_miracideos(matriz_miracideos, matriz_agua, emissao_efetiva, taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2):
    P_m = matriz_agua * emissao_efetiva * taxa_eclosao
    miracideos_aquaticos = matriz_miracideos * matriz_agua
    
    viz_miracideos = (np.roll(miracideos_aquaticos, 1, 0) + np.roll(miracideos_aquaticos, -1, 0) +
                      np.roll(miracideos_aquaticos, 1, 1) + np.roll(miracideos_aquaticos, -1, 1))
    
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    num_viz_validos = np.maximum(viz_agua, 1)
    termo_difusao = np.where(viz_agua > 0, viz_miracideos / num_viz_validos, 0.0)
    
    D_m = (1.0 - alpha_m) * miracideos_aquaticos + alpha_m * termo_difusao
    nova_miracideo = matriz_agua * ((1.0 - mu_m) * D_m + P_m)
    
    return nova_miracideo