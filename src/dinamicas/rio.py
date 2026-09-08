import numpy as np

def criar_leito_rio(tamanho_grade):
    """
    Cria a matriz binária do leito permanente do rio na porção central da grade.

    Returns:
        np.ndarray: Matriz binária contendo 1 na faixa correspondente ao curso do rio.
    """
    matriz_leito_fixo = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
    centro = tamanho_grade // 2
    # Define uma faixa contínua de 5 células de largura na horizontal
    matriz_leito_fixo[centro - 2 : centro + 3, :] = 1
    return matriz_leito_fixo


def atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem):
    """
    Autômato Celular Hidrológico que simula duas fases climáticas alternadas:
    1. Fase de Chuva (passo < tempo_chuva): Expansão estocástica da água para células secas vizinhas.
    2. Fase de Seca (passo >= tempo_chuva): Secagem estocástica do excesso de água, retornando ao leito fixo.
    """
    nova_agua = matriz_agua.copy()
    if passo < tempo_chuva:
        # Conta o número de vizinhos alagados ao redor de cada célula
        viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                    np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
        
        # Probabilidade acumulada de transbordamento baseada na vizinhança
        gama_agua = 1.0 - (1.0 - prob_alagamento) ** viz_agua
        novo_alagamento = (matriz_agua == 0) & (np.random.random(matriz_agua.shape) < gama_agua)
        nova_agua[novo_alagamento] = 1
    else:
        # Processo de drenagem/secagem fora do leito fixo
        secar = (matriz_agua == 1) & (matriz_leito_fixo == 0) & (np.random.random(matriz_agua.shape) < prob_secagem)
        nova_agua[secar] = 0
        
    return nova_agua


def calcular_margem(matriz_agua):
    """
    Identifica as células de margem (interface entre o corpo d'água e a terra seca).

    Uma célula d'água é considerada margem se possuir menos de 4 vizinhos diretos alagados.
    """
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    matriz_margem = (matriz_agua == 1) & (viz_agua < 4)
    return matriz_margem.astype(int)