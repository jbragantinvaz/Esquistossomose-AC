import numpy as np

def calcular_distancia_margem(matriz_pessoas, matriz_margem):
    """
    Calcula Dis2water(i,t) para cada indivíduo humano.
    """
    coords_margem = np.argwhere(matriz_margem == 1)
    coords_pessoas = np.argwhere(matriz_pessoas == 1)
    
    if len(coords_margem) == 0 or len(coords_pessoas) == 0:
        return np.zeros(len(coords_pessoas)), 1.0

    distancias = []
    for p in coords_pessoas:
        dists = np.sqrt(np.sum((coords_margem - p) ** 2, axis=1))
        distancias.append(np.min(dists))
        
    distancias = np.array(distancias)
    max_dist = np.max(distancias) if np.max(distancias) > 0 else 1.0
    return distancias, max_dist


def calcular_std_neighbour(matriz_pessoas, matriz_margem, matriz_idades, w1=0.33, w2=0.33, w3=0.34):
    coords_pessoas = np.argwhere(matriz_pessoas == 1)
    N = len(coords_pessoas)
    if N <= 1:
        return np.zeros((N, N)), coords_pessoas

    dist2water, max_dist2water = calcular_distancia_margem(matriz_pessoas, matriz_margem)
    
    # Vetorização das distâncias na grade
    dists_grid = np.linalg.norm(coords_pessoas[:, None, :] - coords_pessoas[None, :, :], axis=-1)
    max_grid_dist = np.max(dists_grid) if np.max(dists_grid) > 0 else 1.0

    # Vetorização da diferença de idades
    idades = matriz_idades[matriz_pessoas == 1]
    diff_ages = np.abs(idades[:, None] - idades[None, :])
    max_age_diff = np.max(diff_ages) if np.max(diff_ages) > 0 else 1.0

    # Vetorização da diferença de distância da água
    diff_dist2water = np.abs(dist2water[:, None] - dist2water[None, :])

    # Matriz estocástica stdNeighbour
    std_matrix = (w1 * (diff_dist2water / max_dist2water) +
                  w2 * (dists_grid / max_grid_dist) +
                  w3 * (diff_ages / max_age_diff))

    return std_matrix, coords_pessoas

def calcular_matriz_nh_e_trs(emissao_ovos, matriz_pessoas, matriz_margem, matriz_idades):
    """
    Equações 11 e 12: Calcula N_h (vizinhança dos 4 mais próximos) e o Risco Transmitido (Trs_j).
    """
    std_matrix, coords_pessoas = calcular_std_neighbour(matriz_pessoas, matriz_margem, matriz_idades)
    N = len(coords_pessoas)
    
    if N == 0:
        return np.zeros_like(matriz_pessoas, dtype=float)

    ovos_pessoas = emissao_ovos[matriz_pessoas == 1]
    trs_por_pessoa = np.zeros(N)

    for i in range(N):
        indices_ordenados = np.argsort(std_matrix[i])
        indices_ordenados = [idx for idx in indices_ordenados if idx != i][:4]
        
        for j in indices_ordenados:
            nh_val = 1.0 - std_matrix[i, j]
            # A pessoa i recebe a contaminação/risco proporcional aos ovos emitidos pelo vizinho j
            trs_por_pessoa[i] += ovos_pessoas[j] * nh_val

    # Mapeia de volta para a grade espacial do AC
    matriz_trs = np.zeros_like(matriz_pessoas, dtype=float)
    for idx, (r, c) in enumerate(coords_pessoas):
        matriz_trs[r, c] = trs_por_pessoa[idx]

    return matriz_trs