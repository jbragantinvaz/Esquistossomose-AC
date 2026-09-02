import numpy as np                      # Usado para criar as matrizes (que funcionam como o "tabuleiro" do mapa) e fazer cálculos matemáticos rápidos

# ==========================================
# 1. MÓDULO DO AMBIENTE
# ==========================================
def criar_leito_rio(tamanho_grade):
    """
    Cria o "mapa" inicial do nosso mundo. É uma grade quadrada onde 0 significa terra seca
    e 1 significa o leito original do rio.
    """
    # Cria um tabuleiro de tamanho X por X, preenchido apenas com zeros (terra)
    matriz_leito_fixo = np.zeros((tamanho_grade, tamanho_grade), dtype=int)

    # Encontra o meio do mapa
    centro = tamanho_grade // 2

    # Desenha o rio bem no meio do mapa (uma faixa vertical descendo do topo à base)
    matriz_leito_fixo[centro - 2 : centro + 3, :] = 1

    return matriz_leito_fixo

# ==========================================
# 3. MÓDULO DA ÁGUA
# ==========================================
def atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem):
    """
    Controla como a água se espalha (enchente) e depois como ela recua (seca) a cada "tique" do relógio.
    """
    nova_agua = matriz_agua.copy() # Cria uma cópia do mapa atual de água para calcularmos o próximo momento

    # Se ainda estamos na época de chuvas (primeira metade da simulação)
    if passo < tempo_chuva:
        # FASE DE ALAGAMENTO
        # Olha para os vizinhos (cima, baixo, esquerda, direita) de cada pedacinho do mapa para ver se tem água perto
        viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                    np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))

        # Calcula a chance de um quadrado secar virar alagado. Quanto mais água em volta, maior a chance.
        gama_agua = 1.0 - (1.0 - prob_alagamento) ** viz_agua

        # Aplica a regra: Se não tem água AINDA, faz um "sorteio" pra ver se a água invade com base na chance calculada.
        novo_alagamento = (matriz_agua == 0) & (np.random.random(matriz_agua.shape) < gama_agua)
        nova_agua[novo_alagamento] = 1 # Onde o sorteio ganhou, a água entra!

    else:
        # FASE DE SECAGEM (A chuva parou)
        # Onde tem água (fora do rio principal), a água tem uma chance de secar/evaporar a cada turno.
        secar = (matriz_agua == 1) & (matriz_leito_fixo == 0) & (np.random.random(matriz_agua.shape) < prob_secagem)
        nova_agua[secar] = 0 # Onde secou, volta a ser terra (0)

    return nova_agua


def calcular_margem(matriz_agua):
    """
    Equação 3: Calcula a fronteira entre terra e água (Margem M) de forma contínua.
    M(x,y,t) varia de 0 (terra ou água profunda) até 1 (água altamente isolada).
    """
    # Soma a presença de água nos 4 vizinhos diretos
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    # Equação 3: A(x,y,t) * [1 - (sum(A) / 4)]
    matriz_margem = matriz_agua * (1.0 - (viz_agua / 4.0))
    
    return matriz_margem