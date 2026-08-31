import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from dinamica_rio import criar_leito_rio, atualizar_dinamica_agua
from dinamica_humano import alocar_populacao
from dinamica_parasita import calcular_margem, alocar_caramujos, difundir_cercarias, atualizar_dinamica_caramujos

# Atualizamos a assinatura da função para receber as novas variáveis
def executar_simulacao(tamanho_grade=60, passos=120, num_pessoas=150, 
                       prob_alagamento=0.08, prob_secagem=0.15,
                       alpha_aglomeracao=5.0, raio_influencia=2,
                       densidade_inicial=0.1, alpha_c=0.2, theta_c=5.0, mu_c=0.1):
    
    tempo_chuva = passos // 2

    # Cenário inicial
    matriz_leito_fixo = criar_leito_rio(tamanho_grade)
    matriz_agua = matriz_leito_fixo.copy()
    matriz_pessoas = alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao, raio_influencia)
    matriz_margem = calcular_margem(matriz_agua)
    
    # A alocação aleatória acontece APENAS no tempo zero[cite: 17, 18]
    matriz_caramujos = alocar_caramujos(matriz_margem, densidade_inicial)
    matriz_cercarias = np.zeros((tamanho_grade, tamanho_grade))

    # Diários
    h_agua, h_pessoas, h_area, h_afetados, h_cercarias = [], [], [], [], []

    for passo in range(passos):
        # 1. Atualiza a água (enchente/seca)
        matriz_agua = atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem)
        
        # 2. Recalcula onde é a NOVA margem
        matriz_margem = calcular_margem(matriz_agua)
        
        # CORREÇÃO: 3. Move os caramujos existentes baseando-se na transição da margem
        matriz_caramujos = atualizar_dinamica_caramujos(matriz_caramujos, matriz_margem)
        
        # 4. Difunde as cercárias repassando os parâmetros do parasita[cite: 17]
        matriz_cercarias = difundir_cercarias(
            matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos, 
            alpha_c, theta_c, mu_c
        )
        
        area_alagada = np.sum(matriz_agua)
        pessoas_afetadas = np.sum((matriz_agua == 1) & (matriz_pessoas == 1))

        h_area.append(area_alagada)
        h_afetados.append(pessoas_afetadas)
        h_agua.append(matriz_agua.copy())
        h_pessoas.append(matriz_pessoas)
        h_cercarias.append(matriz_cercarias.copy())

    return h_agua, h_pessoas, h_area, h_afetados, h_cercarias


def renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, h_cercarias, passos, tamanho_grade):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Gráfico 1: Linhas
    linha_agua, = ax1.plot([], [], color='cyan', linestyle='-', linewidth=2, label='Área Alagada')
    ax1.set_xlim(0, passos)
    ax1.set_ylim(0, max(h_area) * 1.1)
    ax1.axvline(x=passos//2, color='gray', linestyle=':', label='Fim da Chuva')
    
    ax1_twin = ax1.twinx()
    linha_afetados, = ax1_twin.plot([], [], color='red', linestyle='--', linewidth=2, label='Pessoas Afetadas')
    ax1_twin.set_ylim(0, max(max(h_afetados), 10) * 1.1)
    
    ax1.legend(loc='upper left')

    # Gráfico 2: Mapas
    ax2.axis('off')
    imagem_agua = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Blues', vmin=0, vmax=1, alpha=0.5)
    
    # Nova camada para visualizar o risco de infecção (Cercárias) propostas[cite: 11]
    imagem_cercarias = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Purples', vmin=0, vmax=5, alpha=0.6)
    
    imagem_pessoas = ax2.imshow(np.ma.masked_all((tamanho_grade, tamanho_grade)), cmap='YlOrRd', vmin=0, vmax=1)

    def atualizar_frame(frame):
        linha_agua.set_data(range(frame + 1), h_area[:frame + 1])
        linha_afetados.set_data(range(frame + 1), h_afetados[:frame + 1])
        
        imagem_agua.set_data(h_agua[frame])
        
        # Mostra as cercárias no mapa
        mat_cerc = h_cercarias[frame]
        imagem_cercarias.set_data(np.ma.masked_where(mat_cerc == 0, mat_cerc))
        
        mat_pessoas = h_pessoas[frame]
        imagem_pessoas.set_data(np.ma.masked_where(mat_pessoas == 0, mat_pessoas))

        return linha_agua, linha_afetados, imagem_agua, imagem_cercarias, imagem_pessoas

    animacao = animation.FuncAnimation(fig, atualizar_frame, frames=passos, interval=100, blit=True)
    
    # Substituição fundamental para VSCode: exibe a janela nativa do matplotlib em vez do HTML[cite: 10]
    plt.tight_layout()
    plt.show()