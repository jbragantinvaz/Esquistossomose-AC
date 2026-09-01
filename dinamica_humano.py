# Importando as bibliotecas necessárias para o nosso "laboratório virtual"
import numpy as np                      # Usado para criar as matrizes (que funcionam como o "tabuleiro" do mapa) e fazer cálculos matemáticos rápidos
import random                           # Usado para gerar números aleatórios (ex: sorteios)


# ==========================================
# 2. MÓDULO DA POPULAÇÃO
# ==========================================
def alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao=5.0, raio_influencia=2):
    """
    Coloca as pessoas no mapa. Na vida real, as pessoas tendem a morar perto umas das outras
    (formando vilas e cidades). Essa função simula isso usando regras de "atração".
    """
    tamanho_grade = matriz_leito_fixo.shape[0]

    # Cria um mapa vazio só para as pessoas (0 = vazio, 1 = tem pessoa)
    matriz_pessoas = np.zeros((tamanho_grade, tamanho_grade), dtype=int)

    # Cria uma lista de lugares onde as pessoas PODEM morar (em qualquer lugar, menos dentro do rio)
    celulas_validas = [(i, j) for i in range(tamanho_grade) for j in range(tamanho_grade) if matriz_leito_fixo[i, j] == 0]

    # Cria um "mapa de atratividade". No começo, todos os lugares de terra são igualmente atraentes (nota 1.0).
    mapa_atracao = np.zeros((tamanho_grade, tamanho_grade))
    for (i, j) in celulas_validas:
        mapa_atracao[i, j] = 1.0

    # Vamos colocar uma pessoa de cada vez no mapa
    for _ in range(num_pessoas):
        # Se não tiver mais espaço na terra, para de tentar colocar pessoas
        if len(celulas_validas) == 0:
            break

        # Pega a "nota de atratividade" de todos os lugares ainda vazios
        pesos = np.array([mapa_atracao[i, j] for (i, j) in celulas_validas])
        soma_pesos = pesos.sum()

        if soma_pesos > 0:
            # Transforma as notas em porcentagens (chances de ser escolhido)
            pesos /= soma_pesos

            # Faz um sorteio do lugar! Lugares com nota mais alta têm mais chance de ganhar.
            idx_escolhido = np.random.choice(len(celulas_validas), p=pesos)
            i_escolhido, j_escolhido = celulas_validas[idx_escolhido]

            # Coloca a pessoa no lugar sorteado
            matriz_pessoas[i_escolhido, j_escolhido] = 1

            # Remove esse lugar da lista de "disponíveis" (não pode morar duas pessoas no mesmo quadrado)
            celulas_validas.pop(idx_escolhido)
            mapa_atracao[i_escolhido, j_escolhido] = 0.0 # Esse lugar não atrai mais ninguém (já está ocupado)

            # EFEITO DE AGLOMERAÇÃO: Como alguém acabou de se mudar para cá, os terrenos em volta ficam mais valorizados!
            # Vamos olhar os vizinhos num certo "raio" de distância...
            for di in range(-raio_influencia, raio_influencia + 1):
                for dj in range(-raio_influencia, raio_influencia + 1):
                    ni, nj = i_escolhido + di, j_escolhido + dj

                    # Se o vizinho está dentro do mapa...
                    if 0 <= ni < tamanho_grade and 0 <= nj < tamanho_grade:
                        # E se for um lugar válido (não é rio e está vazio)...
                        if matriz_leito_fixo[ni, nj] == 0 and mapa_atracao[ni, nj] > 0:
                            distancia = max(abs(di), abs(dj)) # Calcula a distância da nova pessoa até este vizinho
                            if distancia > 0:
                                # Aumenta a nota de atratividade desse vizinho. Quanto mais perto, maior o aumento.
                                mapa_atracao[ni, nj] += alpha_aglomeracao / distancia
        else:
            # Se der algum erro e as notas zerarem, escolhe um lugar aleatório como plano B
            idx_escolhido = random.randint(0, len(celulas_validas) - 1)
            i_escolhido, j_escolhido = celulas_validas.pop(idx_escolhido)
            matriz_pessoas[i_escolhido, j_escolhido] = 1

    return matriz_pessoas

def atualizar_carga_parasitaria(matriz_Wm, matriz_Wf, matriz_novas_infeccoes, carga_media_por_infeccao=5):
    """
    Seção 1.4: Acasalamento e aquisição de carga parasitária.
    Quando ocorre a infecção, o humano adquire novos vermes com p=0.5 para cada sexo.
    """
    # Apenas humanos recém-infectados (ou re-infectados) ganham novos parasitas
    onde_infectou = matriz_novas_infeccoes > 0
    num_infectados = np.sum(onde_infectou)
    
    if num_infectados > 0:
        # Sorteia quantos vermes no total entraram em cada pessoa afetada
        novos_vermes = np.random.poisson(lam=carga_media_por_infeccao, size=num_infectados)
        
        # Para cada verme adquirido, sorteia se é macho (0) ou fêmea (1) com p=0.5
        # Usamos binomial onde n = novos_vermes e p = 0.5
        novas_femeas = np.random.binomial(n=novos_vermes, p=0.5)
        novos_machos = novos_vermes - novas_femeas
        
        # Adiciona a carga aos hospedeiros
        matriz_Wm[onde_infectou] += novos_machos
        matriz_Wf[onde_infectou] += novas_femeas
        
    return matriz_Wm, matriz_Wf

def calcular_casais_vermes(matriz_Wm, matriz_Wf):
    """
    O acasalamento ocorre pareando machos e fêmeas (1:1). 
    A quantidade de casais viáveis é o mínimo entre Wm e Wf.
    """
    return np.minimum(matriz_Wm, matriz_Wf)

def inicializar_demografia(matriz_pessoas, expectativa_vida_media=365, std_expectativa=50):
    """
    Atribui para cada indivíduo inicial:
    1. Um limite máximo de vida individual sorteado em torno da expectativa de vida média.
    2. Uma idade inicial aleatória entre 0 e o seu próprio limite individual.
    """
    matriz_idades = np.zeros_like(matriz_pessoas, dtype=int)
    matriz_tempo_infeccao = np.zeros_like(matriz_pessoas, dtype=int)
    matriz_max_idades = np.zeros_like(matriz_pessoas, dtype=int)
    
    onde_pessoas = matriz_pessoas == 1
    num_pessoas = np.sum(onde_pessoas)
    
    if num_pessoas > 0:
        # Sorteia a expectativa de vida máxima individual via distribuição Normal
        max_idades = np.random.normal(loc=expectativa_vida_media, scale=std_expectativa, size=num_pessoas)
        max_idades = np.maximum(max_idades, 30).astype(int) # Garante um limite mínimo razoável
        matriz_max_idades[onde_pessoas] = max_idades
        
        # Sorteia a idade inicial de cada pessoa entre 0 e seu limite individual
        coords = np.where(onde_pessoas)
        for idx in range(num_pessoas):
            r, c = coords[0][idx], coords[1][idx]
            limite_indiv = matriz_max_idades[r, c]
            matriz_idades[r, c] = np.random.randint(0, limite_indiv)
            
    return matriz_idades, matriz_tempo_infeccao, matriz_max_idades


def atualizar_demografia_imunidade(matriz_pessoas, matriz_idades, matriz_tempo_infeccao, 
                                   matriz_max_idades, matriz_Wm, matriz_Wf, 
                                   mi_h=0.0001, beta_imun=30, expectativa_vida_media=365, std_expectativa=50):
    """
    Seções 1.3 e 1.5: Controla envelhecimento, imunidade, mortalidade natural (probabilidade mi_h + limite individual) 
    e reposição populacional instantânea.
    """
    onde_pessoas = matriz_pessoas == 1
    
    # 1. Envelhecimento diário
    matriz_idades[onde_pessoas] += 1
    
    # 2. Tempo de infecção
    infectados = onde_pessoas & ((matriz_Wm > 0) | (matriz_Wf > 0))
    matriz_tempo_infeccao[infectados] += 1
    
    # 3. Aquisição de Imunidade
    matriz_imunidade = np.zeros_like(matriz_pessoas, dtype=float)
    imunes = onde_pessoas & (matriz_tempo_infeccao >= beta_imun)
    matriz_imunidade[imunes] = 0.85
    
    # 4. Mortalidade Natural Humana
    # A) Probabilidade estocástica diária de óbito natural (mi_h)
    sorteio_morte = np.random.random(matriz_pessoas.shape)
    mortos_estocasticos = onde_pessoas & (sorteio_morte < mi_h)
    
    # B) Óbito ao atingir a expectativa de vida máxima individual
    mortos_velhice = onde_pessoas & (matriz_idades >= matriz_max_idades)
    
    mortos = mortos_estocasticos | mortos_velhice
    num_mortos = np.sum(mortos)
    
    # 5. Reposição de indivíduos (População constante)
    if num_mortos > 0:
        # Reseta histórico biológico e carga parasitária para o novo suscetível (idade 0)
        matriz_idades[mortos] = 0
        matriz_tempo_infeccao[mortos] = 0
        matriz_Wm[mortos] = 0
        matriz_Wf[mortos] = 0
        matriz_imunidade[mortos] = 0.0
        
        # Sorteia novos limites máximos de vida para os recém-nascidos/repostos
        novas_max_idades = np.random.normal(loc=expectativa_vida_media, scale=std_expectativa, size=num_mortos)
        matriz_max_idades[mortos] = np.maximum(novas_max_idades, 30).astype(int)
    
    return matriz_idades, matriz_tempo_infeccao, matriz_imunidade, matriz_max_idades, matriz_Wm, matriz_Wf