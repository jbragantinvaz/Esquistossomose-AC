import numpy as np

def calcular_margem(matriz_agua):
    """
    Equação 3: Calcula a fronteira entre terra e água (Margem M).
    M(x,y,t) = 1 indica margem, 0 indica meio da água ou terra seca.
    """
    # Soma os vizinhos diretos (Neumann)
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    # Se a célula tem água e nem todos os 4 vizinhos têm água, é margem (=1)
    matriz_margem = (matriz_agua == 1) & (viz_agua < 4)
    return matriz_margem.astype(int)

def alocar_caramujos(matriz_margem, densidade_inicial=0.1):
    """
    Equação 4: Presença e Densidade de Caramujos (Hc).
    Caramujos ficam predominantemente nas margens[cite: 11].
    """
    sorteio = np.random.random(matriz_margem.shape)
    matriz_caramujos = (matriz_margem == 1) & (sorteio < densidade_inicial)
    return matriz_caramujos.astype(int)


def difundir_cercarias(matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf, alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    """
    Equações 5, 6 e 7: Dinâmica de liberação e difusão de Cercárias (Cc)[cite: 11].
    """
    # Eq 5: Liberação local (Pc)[cite: 11]
    P_c = matriz_margem * matriz_caramujos_inf * theta_c
    
    # Eq 6: Difusão aquática (Dc)[cite: 11]
    # Simplificação da vizinhança aquática
    viz_cercarias = (np.roll(matriz_cercarias, 1, 0) + np.roll(matriz_cercarias, -1, 0) +
                     np.roll(matriz_cercarias, 1, 1) + np.roll(matriz_cercarias, -1, 1))
    
    D_c = (1 - alpha_c) * matriz_cercarias + alpha_c * (viz_cercarias / 4.0)
    
    # Eq 7: Concentração final em t+1 (apenas onde há água)[cite: 11]
    nova_cercaria = matriz_agua * ((1 - mu_c) * D_c + P_c)
    
    return nova_cercaria


def atualizar_dinamica_caramujos(matriz_caramujos_atual, matriz_margem_nova):
    """
    Faz com que a população existente de caramujos acompanhe a margem dinâmica,
    sobrevivendo de um passo para o outro (Autômato Celular real).
    """
    # 1. SOBREVIVÊNCIA: Caramujos que já estão na margem correta permanecem imóveis
    mantidos = (matriz_caramujos_atual == 1) & (matriz_margem_nova == 1)
    
    # 2. DESALOJADOS: Caramujos que ficaram submersos ou em terra seca após a mudança da água
    desalojados = (matriz_caramujos_atual == 1) & (matriz_margem_nova == 0)
    
    # 3. MIGRAÇÃO: Os desalojados olham para a vizinhança de Neumann (cima, baixo, esq, dir)
    # O operador bitwise OR (|) junta os caramujos que estão fugindo para os lados
    busca_refugio = (np.roll(desalojados, 1, 0) | np.roll(desalojados, -1, 0) |
                     np.roll(desalojados, 1, 1) | np.roll(desalojados, -1, 1))
                     
    # 4. COLONIZAÇÃO: O refúgio só é válido se for uma NOVA margem e se ainda não tiver um caramujo lá
    novos_lares = busca_refugio & (matriz_margem_nova == 1) & (~mantidos)
    
    # 5. POPULAÇÃO FINAL (t+1): Soma dos que ficaram parados com os que conseguiram migrar
    nova_matriz_caramujos = mantidos | novos_lares
    
    return nova_matriz_caramujos.astype(int)