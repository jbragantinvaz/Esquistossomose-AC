import numpy as np
import random

def alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao=5.0, raio_influencia=2):
    """
    Aloca residências na grade utilizando um modelo de gravidade/atração espacial.
    
    Cria aglomerados urbanos (vilas/comunidades), aumentando a probabilidade de novas
    casas serem construídas próximas a residências pré-existentes fora do leito do rio.
    """
    tamanho_grade = matriz_leito_fixo.shape[0]
    matriz_pessoas = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
    celulas_validas = [(i, j) for i in range(tamanho_grade) for j in range(tamanho_grade) if matriz_leito_fixo[i, j] == 0]

    mapa_atracao = np.zeros((tamanho_grade, tamanho_grade))
    for (i, j) in celulas_validas:
        mapa_atracao[i, j] = 1.0

    for _ in range(num_pessoas):
        if len(celulas_validas) == 0:
            break

        pesos = np.array([mapa_atracao[i, j] for (i, j) in celulas_validas])
        soma_pesos = pesos.sum()

        if soma_pesos > 0:
            pesos /= soma_pesos
            idx_escolhido = np.random.choice(len(celulas_validas), p=pesos)
            i_escolhido, j_escolhido = celulas_validas[idx_escolhido]

            matriz_pessoas[i_escolhido, j_escolhido] = 1
            celulas_validas.pop(idx_escolhido)
            mapa_atracao[i_escolhido, j_escolhido] = 0.0

            # Aumenta a atração espacial no raio de influência do novo morador
            for di in range(-raio_influencia, raio_influencia + 1):
                for dj in range(-raio_influencia, raio_influencia + 1):
                    ni, nj = i_escolhido + di, j_escolhido + dj
                    if 0 <= ni < tamanho_grade and 0 <= nj < tamanho_grade:
                        if matriz_leito_fixo[ni, nj] == 0 and mapa_atracao[ni, nj] > 0:
                            distancia = max(abs(di), abs(dj))
                            if distancia > 0:
                                mapa_atracao[ni, nj] += alpha_aglomeracao / distancia
        else:
            idx_escolhido = random.randint(0, len(celulas_validas) - 1)
            i_escolhido, j_escolhido = celulas_validas.pop(idx_escolhido)
            matriz_pessoas[i_escolhido, j_escolhido] = 1

    return matriz_pessoas


def inicializar_humanos_vetorizados(coords, num_pessoas, exp_vida=365, std_exp=50, prob_infeccao_inicial=0.20):
    """
    Inicializa a estrutura de dados orientada a arrays (vetorizada) para a população humana.

    Armazena características individuais como idade, expectativa de vida, tempo de infecção,
    nível de imunidade adquirida e contagem individual de vermes (machos Wm e fêmeas Wf).
    """
    max_idades = np.maximum(np.random.normal(exp_vida, std_exp, num_pessoas), 30).astype(int)
    
    Wm = np.zeros(num_pessoas, dtype=int)
    Wf = np.zeros(num_pessoas, dtype=int)
    
    # Prevalência e carga parasitária endêmica inicial na população
    infectados_iniciais = np.random.random(num_pessoas) < prob_infeccao_inicial
    if np.any(infectados_iniciais):
        num_inf = np.sum(infectados_iniciais)
        vermes = np.random.poisson(lam=4, size=num_inf)
        femeas = np.random.binomial(n=vermes, p=0.5)
        machos = vermes - femeas
        Wm[infectados_iniciais] = machos
        Wf[infectados_iniciais] = femeas

    return {
        'id': np.arange(num_pessoas),
        'x': coords[:, 0], 'y': coords[:, 1],
        'x_exp': coords[:, 0].copy(), 'y_exp': coords[:, 1].copy(),
        'idade': np.random.randint(0, max_idades),
        'max_idade': max_idades,
        'tempo_infeccao': np.zeros(num_pessoas, dtype=int),
        'imunidade': np.zeros(num_pessoas, dtype=float),
        'Wm': Wm,
        'Wf': Wf
    }


def atualizar_demografia_imunidade_vetorizada(humanos, mi_h=0.0001, beta_imun=30, expectativa_vida_media=365, std_expectativa=50):
    """
    Atualiza o envelhecimento, aquisição de imunidade parcial e substituição demográfica (morte/nascimento).
    """
    humanos['idade'] += 1
    
    # Atualiza o tempo contínuo de infecção ativa
    infectados = (humanos['Wm'] > 0) | (humanos['Wf'] > 0)
    humanos['tempo_infeccao'][infectados] += 1
    
    # Aquisição de imunidade após exposição crônica (beta_imun passos)
    imunes = humanos['tempo_infeccao'] >= beta_imun
    humanos['imunidade'][imunes] = 0.85
    
    # Avaliação de mortalidade estocástica e velhice
    mortos_estocasticos = np.random.random(len(humanos['id'])) < mi_h
    mortos_velhice = humanos['idade'] >= humanos['max_idade']
    mortos = mortos_estocasticos | mortos_velhice
    
    # Reposição de mortos por novos indivíduos suscetíveis (nascimentos) no mesmo local residencial
    num_mortos = np.sum(mortos)
    if num_mortos > 0:
        humanos['idade'][mortos] = 0
        humanos['tempo_infeccao'][mortos] = 0
        humanos['imunidade'][mortos] = 0.0
        humanos['Wm'][mortos] = 0
        humanos['Wf'][mortos] = 0
        
        novas_max_idades = np.random.normal(loc=expectativa_vida_media, scale=std_expectativa, size=num_mortos)
        humanos['max_idade'][mortos] = np.maximum(novas_max_idades, 30).astype(int)
        
    return humanos