import numpy as np

def alocar_caramujos(matriz_margem, densidade_inicial=0.1):
    sorteio = np.random.random(matriz_margem.shape)
    matriz_caramujos = (matriz_margem > 0) & (sorteio < densidade_inicial)
    return matriz_caramujos.astype(int)

def atualizar_dinamica_caramujos(matriz_caramujos_atual, matriz_margem_nova):
    mantidos = (matriz_caramujos_atual == 1) & (matriz_margem_nova > 0)
    desalojados = (matriz_caramujos_atual == 1) & (matriz_margem_nova == 0)
    busca_refugio = (np.roll(desalojados, 1, 0) | np.roll(desalojados, -1, 0) |
                     np.roll(desalojados, 1, 1) | np.roll(desalojados, -1, 1))
    novos_alocados = (busca_refugio == 1) & (matriz_margem_nova > 0)
    return (mantidos | novos_alocados).astype(int)

def infectar_caramujos(matriz_caramujos_susc, matriz_miracideos, beta_s=0.05):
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
    novos_suscetiveis = sobreviventes_susc | mortos_susc | mortos_lat | mortos_inf
    
    return novos_suscetiveis.astype(int), sobreviventes_lat.astype(int), sobreviventes_inf.astype(int), matriz_timer_lat