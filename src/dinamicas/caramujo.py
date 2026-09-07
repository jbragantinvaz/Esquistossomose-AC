import numpy as np

def alocar_caramujos(matriz_margem, densidade_inicial=0.35):
    sorteio = np.random.random(matriz_margem.shape)
    matriz_caramujos = (matriz_margem > 0) & (sorteio < densidade_inicial)
    return matriz_caramujos.astype(int)

def realocar_e_manter_populacao_constante(matriz_susc, matriz_lat, matriz_inf, matriz_margem, N_target):
    coords_margem = list(map(tuple, np.argwhere(matriz_margem > 0)))
    num_margem = len(coords_margem)
    
    if num_margem == 0:
        return np.zeros_like(matriz_susc), np.zeros_like(matriz_lat), np.zeros_like(matriz_inf)

    # Identifica caramujos mantidos na margem atual
    susc_validos = list(map(tuple, np.argwhere((matriz_susc == 1) & (matriz_margem > 0))))
    lat_validos = list(map(tuple, np.argwhere((matriz_lat == 1) & (matriz_margem > 0))))
    inf_validos = list(map(tuple, np.argwhere((matriz_inf == 1) & (matriz_margem > 0))))

    # Contagem de desalojados
    num_susc_desalojados = int(np.sum(matriz_susc)) - len(susc_validos)
    num_lat_desalojados = int(np.sum(matriz_lat)) - len(lat_validos)
    num_inf_desalojados = int(np.sum(matriz_inf)) - len(inf_validos)

    nova_susc = np.zeros_like(matriz_susc, dtype=int)
    nova_lat = np.zeros_like(matriz_lat, dtype=int)
    nova_inf = np.zeros_like(matriz_inf, dtype=int)

    for pt in susc_validos: nova_susc[pt[0], pt[1]] = 1
    for pt in lat_validos: nova_lat[pt[0], pt[1]] = 1
    for pt in inf_validos: nova_inf[pt[0], pt[1]] = 1

    # Margens não ocupadas
    ocupados = (nova_susc == 1) | (nova_lat == 1) | (nova_inf == 1)
    coords_livres = list(map(tuple, np.argwhere((matriz_margem > 0) & (~ocupados))))

    def alocar_desalojados(qtd, matriz_dest):
        for _ in range(qtd):
            if len(coords_livres) > 0:
                idx = np.random.choice(len(coords_livres))
                pt = coords_livres.pop(idx)
                matriz_dest[pt[0], pt[1]] = 1

    alocar_desalojados(num_susc_desalojados, nova_susc)
    alocar_desalojados(num_lat_desalojados, nova_lat)
    alocar_desalojados(num_inf_desalojados, nova_inf)

    # Reposição estrita da população constante N_target
    total_atual = int(np.sum(nova_susc) + np.sum(nova_lat) + np.sum(nova_inf))
    deficit = N_target - total_atual

    if deficit > 0:
        for _ in range(deficit):
            if len(coords_livres) > 0:
                idx = np.random.choice(len(coords_livres))
                pt = coords_livres.pop(idx)
                nova_susc[pt[0], pt[1]] = 1
            else:
                idx = np.random.choice(len(coords_margem))
                pt = coords_margem[idx]
                if nova_lat[pt[0], pt[1]] == 0 and nova_inf[pt[0], pt[1]] == 0:
                    nova_susc[pt[0], pt[1]] = 1

    return nova_susc, nova_lat, nova_inf

def infectar_caramujos(matriz_caramujos_susc, matriz_miracideos, beta_s=0.10):
    prob_infec = 1.0 - np.exp(-beta_s * matriz_miracideos)
    sorteio = np.random.random(matriz_caramujos_susc.shape)
    novos_infectados = (matriz_caramujos_susc == 1) & (sorteio < prob_infec)
    return novos_infectados.astype(int)

def atualizar_latencia_caramujos(matriz_caramujos_lat, matriz_timer_lat, tempo_incubacao=14):
    matriz_timer_lat[matriz_caramujos_lat == 1] += 1
    matriz_timer_lat[matriz_caramujos_lat == 0] = 0
    maduros = (matriz_caramujos_lat == 1) & (matriz_timer_lat >= tempo_incubacao)
    novos_infectados = maduros.astype(int)
    matriz_timer_lat[maduros] = 0
    return novos_infectados, matriz_timer_lat

def aplicar_mortalidade_caramujos(matriz_susc, matriz_lat, matriz_inf, matriz_timer_lat, mu_natural=0.02, phi_sobremortalidade=2.0):
    sorteio_susc = np.random.random(matriz_susc.shape)
    sorteio_lat = np.random.random(matriz_lat.shape)
    sorteio_inf = np.random.random(matriz_inf.shape)
    
    mortos_susc = (matriz_susc == 1) & (sorteio_susc <= mu_natural)
    mortos_lat = (matriz_lat == 1) & (sorteio_lat <= mu_natural)
    
    mortalidade_total_inf = phi_sobremortalidade * mu_natural
    mortos_inf = (matriz_inf == 1) & (sorteio_inf <= mortalidade_total_inf)
    
    sobreviventes_susc = (matriz_susc == 1) & (~mortos_susc)
    sobreviventes_lat = (matriz_lat == 1) & (~mortos_lat)
    sobreviventes_inf = (matriz_inf == 1) & (~mortos_inf)
    
    matriz_timer_lat[mortos_lat] = 0
    
    # Substituição imediata dos mortos por Suscetíveis mantendo a soma constante
    novos_suscetiveis = sobreviventes_susc | mortos_susc | mortos_lat | mortos_inf
    
    return novos_suscetiveis.astype(int), sobreviventes_lat.astype(int), sobreviventes_inf.astype(int), matriz_timer_lat