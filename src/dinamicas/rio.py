import numpy as np

def criar_leito_rio(tamanho_grade):
    matriz_leito_fixo = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
    centro = tamanho_grade // 2
    matriz_leito_fixo[centro - 2 : centro + 3, :] = 1
    return matriz_leito_fixo

def atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem):
    nova_agua = matriz_agua.copy()
    if passo < tempo_chuva:
        viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                    np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
        gama_agua = 1.0 - (1.0 - prob_alagamento) ** viz_agua
        novo_alagamento = (matriz_agua == 0) & (np.random.random(matriz_agua.shape) < gama_agua)
        nova_agua[novo_alagamento] = 1
    else:
        secar = (matriz_agua == 1) & (matriz_leito_fixo == 0) & (np.random.random(matriz_agua.shape) < prob_secagem)
        nova_agua[secar] = 0
    return nova_agua

def calcular_margem(matriz_agua):
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    matriz_margem = (matriz_agua == 1) & (viz_agua < 4)
    return matriz_margem.astype(int)