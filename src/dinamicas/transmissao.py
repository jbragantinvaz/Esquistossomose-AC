import numpy as np

def calcular_distancia_margem_vetorizada(humanos, matriz_margem):
    coords_margem = np.argwhere(matriz_margem == 1)
    H = len(humanos['id'])
    
    if len(coords_margem) == 0 or H == 0:
        return np.zeros(H), 1.0, np.zeros((H, 2), dtype=int)

    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    dists = np.linalg.norm(coords_humanos[:, None, :] - coords_margem[None, :, :], axis=-1)
    
    idx_min = np.argmin(dists, axis=1)
    dist2water = dists[np.arange(H), idx_min]
    pos_margin = coords_margem[idx_min]
    max_dist2water = np.max(dist2water) if np.max(dist2water) > 0 else 1.0

    return dist2water, max_dist2water, pos_margin

def calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1=0.33, w2=0.33, w3=0.34):
    H = len(humanos['id'])
    if H <= 1:
        return np.zeros((H, H)), np.zeros((H, 2), dtype=int)

    dist2water, max_dist2water, pos_margin = calcular_distancia_margem_vetorizada(humanos, matriz_margem)
    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    
    dists_grid = np.linalg.norm(coords_humanos[:, None, :] - coords_humanos[None, :, :], axis=-1)
    max_grid_dist = np.max(dists_grid) if np.max(dists_grid) > 0 else 1.0

    diff_ages = np.abs(humanos['idade'][:, None] - humanos['idade'][None, :])
    max_age_diff = np.max(diff_ages) if np.max(diff_ages) > 0 else 1.0

    diff_dist2water = np.abs(dist2water[:, None] - dist2water[None, :])

    std_matrix = (w1 * (diff_dist2water / max_dist2water) +
                  w2 * (dists_grid / max_grid_dist) +
                  w3 * (diff_ages / max_age_diff))

    return std_matrix, pos_margin

def calcular_trs_vetorizado(humanos, matriz_margem, ovos_vetor, w1=0.33, w2=0.33, w3=0.34):
    H = len(humanos['id'])
    if H == 0:
        return np.zeros(H, dtype=float), np.zeros((H, 2), dtype=int)

    std_matrix, pos_margin = calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1, w2, w3)
    trs_vetor = np.zeros(H, dtype=float)

    if H <= 1:
        return trs_vetor, pos_margin

    for i in range(H):
        indices_ordenados = np.argsort(std_matrix[i])
        indices_vizinhos = [idx for idx in indices_ordenados if idx != i][:4]
        
        for j in indices_vizinhos:
            nh_val = 1.0 - std_matrix[i, j]
            trs_vetor[i] += ovos_vetor[j] * nh_val

    return trs_vetor, pos_margin