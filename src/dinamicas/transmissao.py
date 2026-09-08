import numpy as np

def calcular_distancia_margem_vetorizada(humanos, matriz_margem):
    """
    Calcula a distância euclidiana da residência de cada humano até o ponto de margem mais próximo.

    Args:
        humanos (dict): Estrutura de dados da população humana.
        matriz_margem (np.ndarray): Matriz binária com valor 1 nas células de margem do rio.

    Returns:
        tuple: (dist2water, max_dist2water, pos_margin)
               - dist2water: Vetor com a menor distância para cada humano.
               - max_dist2water: Distância máxima encontrada na população.
               - pos_margin: Matriz (N, 2) contendo a coordenada da margem mais próxima de cada humano.
    """
    coords_margem = np.argwhere(matriz_margem == 1)
    H = len(humanos['id'])
    
    # Caso não haja margens ou humanos, retorna arrays zerados
    if len(coords_margem) == 0 or H == 0:
        return np.zeros(H), 1.0, np.zeros((H, 2), dtype=int)

    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    
    # Matriz de distância euclidiana broadcasting: (N_humanos, N_margens)
    dists = np.linalg.norm(coords_humanos[:, None, :] - coords_margem[None, :, :], axis=-1)
    
    # Obtém o índice da margem mais próxima para cada humano
    idx_min = np.argmin(dists, axis=1)
    dist2water = dists[np.arange(H), idx_min]
    pos_margin = coords_margem[idx_min]
    max_dist2water = np.max(dist2water) if np.max(dist2water) > 0 else 1.0

    return dist2water, max_dist2water, pos_margin


def calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1=0.33, w2=0.33, w3=0.34):
    """
    Constrói a Matriz de Distância Socioespacial (STD - Socio-Spatial Distance) par a par entre humanos.

    A distância considera 3 fatores normalizados:
    1. Diferença de proximidade em relação à água (|dist2water_i - dist2water_j|)
    2. Distância física entre as residências (dists_grid)
    3. Diferença de idade (|idade_i - idade_j|)

    Returns:
        tuple: (std_matrix, pos_margin)
               - std_matrix: Matriz (H, H) com valores normalizados entre 0 e 1.
               - pos_margin: Posições das margens correspondentes a cada indivíduo.
    """
    H = len(humanos['id'])
    if H <= 1:
        return np.zeros((H, H)), np.zeros((H, 2), dtype=int)

    dist2water, max_dist2water, pos_margin = calcular_distancia_margem_vetorizada(humanos, matriz_margem)
    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    
    # Matriz de distância espacial geográfica entre pessoas (H, H)
    dists_grid = np.linalg.norm(coords_humanos[:, None, :] - coords_humanos[None, :, :], axis=-1)
    max_grid_dist = np.max(dists_grid) if np.max(dists_grid) > 0 else 1.0

    # Matriz de diferença etária entre pessoas (H, H)
    diff_ages = np.abs(humanos['idade'][:, None] - humanos['idade'][None, :])
    max_age_diff = np.max(diff_ages) if np.max(diff_ages) > 0 else 1.0

    # Matriz de diferença de proximidade do rio (H, H)
    diff_dist2water = np.abs(dist2water[:, None] - dist2water[None, :])

    # Combinação ponderada das métricas normalizadas
    std_matrix = (w1 * (diff_dist2water / max_dist2water) +
                  w2 * (dists_grid / max_grid_dist) +
                  w3 * (diff_ages / max_age_diff))

    return std_matrix, pos_margin


def calcular_trs_vetorizado(humanos, matriz_margem, ovos_vetor, w1=0.33, w2=0.33, w3=0.34):
    """
    Calcula o Score de Risco de Transmissão Social (TRS - Transmission Risk Score).

    O TRS de um indivíduo depende da quantidade de ovos excretados pelos seus 4 vizinhos
    socioespaciais mais próximos na rede (menores valores na matriz STD).

    Returns:
        tuple: (trs_vetor, pos_margin)
               - trs_vetor: Array de tamanho H contendo a contaminação recebida da rede social.
               - pos_margin: Posição da margem associada a cada humano.
    """
    H = len(humanos['id'])
    if H == 0:
        return np.zeros(H, dtype=float), np.zeros((H, 2), dtype=int)

    std_matrix, pos_margin = calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1, w2, w3)
    trs_vetor = np.zeros(H, dtype=float)

    if H <= 1:
        return trs_vetor, pos_margin

    # Para cada indivíduo, soma o impacto dos 4 parceiros sociais mais similares
    for i in range(H):
        indices_ordenados = np.argsort(std_matrix[i])
        # Filtra o próprio indivíduo (i != idx) e pega os 4 primeiros vizinhos
        indices_vizinhos = [idx for idx in indices_ordenados if idx != i][:4]
        
        for j in indices_vizinhos:
            # Quanto menor a distância social (STD), maior a afinidade (1 - STD)
            nh_val = 1.0 - std_matrix[i, j]
            trs_vetor[i] += ovos_vetor[j] * nh_val

    return trs_vetor, pos_margin