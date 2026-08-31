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