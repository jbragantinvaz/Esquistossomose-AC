import numpy as np
from numba import njit

@njit(fastmath=True)
def _calcular_distancia_margem_kernel(coords_humanos, coords_margem):
    """
    Kernel compilado Numba para distância mínima à margem sem alocação broadcast.
    """
    H = coords_humanos.shape[0]
    M = coords_margem.shape[0]
    
    dist2water = np.zeros(H, dtype=np.float64)
    pos_margin = np.zeros((H, 2), dtype=np.int64)
    
    if M == 0 or H == 0:
        return dist2water, 1.0, pos_margin

    max_dist = 0.0
    for i in range(H):
        hx, hy = coords_humanos[i, 0], coords_humanos[i, 1]
        min_d = 1e9
        best_idx = 0
        for j in range(M):
            mx, my = coords_margem[j, 0], coords_margem[j, 1]
            dx = float(hx - mx)
            dy = float(hy - my)
            d = np.sqrt(dx*dx + dy*dy)
            if d < min_d:
                min_d = d
                best_idx = j
        
        dist2water[i] = min_d
        pos_margin[i, 0] = coords_margem[best_idx, 0]
        pos_margin[i, 1] = coords_margem[best_idx, 1]
        if min_d > max_dist:
            max_dist = min_d

    max_dist2water = max_dist if max_dist > 0 else 1.0
    return dist2water, max_dist2water, pos_margin


@njit(fastmath=True)
def _calcular_std_matrix_kernel(coords_humanos, idades, dist2water, max_dist2water, w1, w2, w3):
    """
    Kernel compilado Numba para a matriz de Distância Socioespacial (STD).
    Elimina alocações temporárias H x H em memória.
    """
    H = len(idades)
    std_matrix = np.zeros((H, H), dtype=np.float64)
    if H <= 1:
        return std_matrix

    max_grid_dist = 0.0
    max_age_diff = 0.0

    # Busca os máximos em loop compilado
    for i in range(H):
        for j in range(i + 1, H):
            dx = float(coords_humanos[i, 0] - coords_humanos[j, 0])
            dy = float(coords_humanos[i, 1] - coords_humanos[j, 1])
            dist_g = np.sqrt(dx*dx + dy*dy)
            if dist_g > max_grid_dist:
                max_grid_dist = dist_g

            age_d = abs(idades[i] - idades[j])
            if age_d > max_age_diff:
                max_age_diff = age_d

    if max_grid_dist == 0.0: max_grid_dist = 1.0
    if max_age_diff == 0.0: max_age_diff = 1.0
    if max_dist2water == 0.0: max_dist2water = 1.0

    # Preenche a matriz STD
    for i in range(H):
        for j in range(H):
            if i == j:
                continue
            dx = float(coords_humanos[i, 0] - coords_humanos[j, 0])
            dy = float(coords_humanos[i, 1] - coords_humanos[j, 1])
            dist_g = np.sqrt(dx*dx + dy*dy)
            age_d = float(abs(idades[i] - idades[j]))
            diff_w = float(abs(dist2water[i] - dist2water[j]))

            std_matrix[i, j] = (w1 * (diff_w / max_dist2water) +
                                w2 * (dist_g / max_grid_dist) +
                                w3 * (age_d / max_age_diff))

    return std_matrix


@njit(fastmath=True)
def _calcular_trs_kernel(std_matrix, ovos_vetor, H):
    """
    Kernel compilado Numba para o Score de Risco de Transmissão Social (TRS).
    """
    trs_vetor = np.zeros(H, dtype=np.float64)
    if H <= 1:
        return trs_vetor

    for i in range(H):
        row = std_matrix[i]
        indices_ordenados = np.argsort(row)
        
        count = 0
        for idx in range(H):
            j = indices_ordenados[idx]
            if j != i:
                nh_val = 1.0 - row[j]
                trs_vetor[i] += ovos_vetor[j] * nh_val
                count += 1
                if count == 4:
                    break

    return trs_vetor


def calcular_distancia_margem_vetorizada(humanos, matriz_margem):
    coords_margem = np.argwhere(matriz_margem == 1)
    H = len(humanos['id'])
    if len(coords_margem) == 0 or H == 0:
        return np.zeros(H), 1.0, np.zeros((H, 2), dtype=int)

    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    return _calcular_distancia_margem_kernel(coords_humanos, coords_margem)


def calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1=0.33, w2=0.33, w3=0.34):
    H = len(humanos['id'])
    if H <= 1:
        return np.zeros((H, H)), np.zeros((H, 2), dtype=int)

    dist2water, max_dist2water, pos_margin = calcular_distancia_margem_vetorizada(humanos, matriz_margem)
    coords_humanos = np.column_stack((humanos['x'], humanos['y']))
    
    std_matrix = _calcular_std_matrix_kernel(
        coords_humanos, humanos['idade'], dist2water, max_dist2water, w1, w2, w3
    )
    return std_matrix, pos_margin


def calcular_trs_vetorizado(humanos, matriz_margem, ovos_vetor, w1=0.33, w2=0.33, w3=0.34):
    H = len(humanos['id'])
    if H == 0:
        return np.zeros(H, dtype=float), np.zeros((H, 2), dtype=int)

    std_matrix, pos_margin = calcular_std_neighbour_vetorizado(humanos, matriz_margem, w1, w2, w3)
    trs_vetor = _calcular_trs_kernel(std_matrix, ovos_vetor.astype(np.float64), H)

    return trs_vetor, pos_margin