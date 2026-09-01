import numpy as np

def calcular_margem(matriz_agua):
    """
    Equação 3: Calcula a fronteira entre terra e água (Margem M).
    M(x,y,t) = 1 indica margem, 0 indica meio da água ou terra seca.
    """
    viz_agua = (np.roll(matriz_agua, 1, 0) + np.roll(matriz_agua, -1, 0) +
                np.roll(matriz_agua, 1, 1) + np.roll(matriz_agua, -1, 1))
    
    matriz_margem = (matriz_agua == 1) & (viz_agua < 4)
    return matriz_margem.astype(int)

def alocar_caramujos(matriz_margem, densidade_inicial=0.1):
    """
    Equação 4: Presença e densidade inicial de caramujos (S_s).
    Caramujos iniciam predominantemente nas margens.
    """
    sorteio = np.random.random(matriz_margem.shape)
    matriz_caramujos = (matriz_margem == 1) & (sorteio < densidade_inicial)
    return matriz_caramujos.astype(int)

def atualizar_dinamica_caramujos(matriz_caramujos_atual, matriz_margem_nova):
    """
    Faz com que a população existente de caramujos acompanhe a margem dinâmica,
    sobrevivendo de um passo para o outro (Autômato Celular real).
    """
    # 1. SOBREVIVÊNCIA: Caramujos que já estão na margem correta permanecem imóveis
    mantidos = (matriz_caramujos_atual == 1) & (matriz_margem_nova == 1)
    
    # 2. DESALOJADOS: Caramujos submersos ou em terra seca após mudança da água
    desalojados = (matriz_caramujos_atual == 1) & (matriz_margem_nova == 0)
    
    # 3. MIGRAÇÃO: Busca por margens vizinhas na vizinhança de Neumann
    busca_refugio = (np.roll(desalojados, 1, 0) | np.roll(desalojados, -1, 0) |
                     np.roll(desalojados, 1, 1) | np.roll(desalojados, -1, 1))
    
    novos_alocados = (busca_refugio == 1) & (matriz_margem_nova == 1)
    
    return (mantidos | novos_alocados).astype(int)

def infectar_caramujos(matriz_caramujos_susc, matriz_miracideos, beta_s=0.05):
    """
    Equação 16: Transição S_s -> L_s devido ao contato com miracídeos no ambiente.
    """
    prob_infec = 1.0 - np.exp(-beta_s * matriz_miracideos)
    sorteio = np.random.random(matriz_caramujos_susc.shape)
    novos_infectados = (matriz_caramujos_susc == 1) & (sorteio < prob_infec)
    return novos_infectados.astype(int)


def atualizar_latencia_caramujos(matriz_caramujos_lat, matriz_timer_lat, tempo_incubacao=14):
    """
    Controla o período pré-patente (latência) dos caramujos infectados.
    Transição: L_s -> I_s.
    """
    # 1. Incrementa o relógio biológico APENAS onde existe um caramujo latente
    matriz_timer_lat[matriz_caramujos_lat == 1] += 1
    
    # 2. Zera o relógio onde não há caramujo latente (para não acumular "lixo" se ele se mover)
    matriz_timer_lat[matriz_caramujos_lat == 0] = 0
    
    # 3. Identifica quais caramujos completaram o período de incubação
    maduros = (matriz_caramujos_lat == 1) & (matriz_timer_lat >= tempo_incubacao)
    novos_infectados = maduros.astype(int)
    
    # 4. Zera o timer dos que acabaram de amadurecer
    matriz_timer_lat[maduros] = 0
    
    return novos_infectados, matriz_timer_lat

def aplicar_mortalidade_caramujos(matriz_susc, matriz_lat, matriz_inf, matriz_timer_lat, mu_natural=0.02, alpha_sobremortalidade=0.05):
    """
    Aplica a mortalidade diária aos caramujos.
    Qualquer caramujo que morrer (S, L ou I) é imediatamente reposto 
    como um novo caramujo Suscetível no mesmo local.
    """
    # Sorteios aleatórios para cada célula do mapa
    sorteio_susc = np.random.random(matriz_susc.shape)
    sorteio_lat = np.random.random(matriz_lat.shape)
    sorteio_inf = np.random.random(matriz_inf.shape)
    
    # 1. Identifica quem morre
    mortos_susc = (matriz_susc == 1) & (sorteio_susc <= mu_natural)
    mortos_lat = (matriz_lat == 1) & (sorteio_lat <= mu_natural)
    
    mortalidade_total_inf = mu_natural + alpha_sobremortalidade
    mortos_inf = (matriz_inf == 1) & (sorteio_inf <= mortalidade_total_inf)
    
    # 2. Identifica quem sobrevive em seus respectivos estados
    sobreviventes_susc = (matriz_susc == 1) & (~mortos_susc)
    sobreviventes_lat = (matriz_lat == 1) & (~mortos_lat)
    sobreviventes_inf = (matriz_inf == 1) & (~mortos_inf)
    
    # Zera o timer dos latentes que morreram para não afetar o novo morador da célula
    matriz_timer_lat[mortos_lat] = 0
    
    # 3. Reposição: A nova matriz de suscetíveis é a soma dos que já eram 
    # suscetíveis e sobreviveram, MAIS todas as "vagas" deixadas pelos mortos
    novos_suscetiveis = sobreviventes_susc | mortos_susc | mortos_lat | mortos_inf
    
    return novos_suscetiveis.astype(int), sobreviventes_lat.astype(int), sobreviventes_inf.astype(int), matriz_timer_lat