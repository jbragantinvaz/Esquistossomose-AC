import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from dinamica_rio import criar_leito_rio, atualizar_dinamica_agua
from dinamica_humano import (alocar_populacao, atualizar_carga_parasitaria, 
                             calcular_casais_vermes, inicializar_demografia, 
                             atualizar_demografia_imunidade)
from dinamica_caramujo import (calcular_margem, alocar_caramujos, 
                               atualizar_dinamica_caramujos, infectar_caramujos,
                               atualizar_latencia_caramujos, aplicar_mortalidade_caramujos)
from dinamica_cercaria import difundir_cercarias, calcular_risco_humano
from dinamica_miracideo import difundir_miracideos, calcular_emissao_ovos
from dinamica_transmissao import calcular_matriz_nh_e_trs



def executar_simulacao(tamanho_grade=60, passos=120, num_pessoas=150, 
                       prob_alagamento=0.08, prob_secagem=0.15,
                       alpha_aglomeracao=5.0, raio_influencia=2,
                       densidade_inicial=0.1, alpha_c=0.2, theta_c=5.0, mu_c=0.1,
                       tempo_incubacao_caramujo=14,
                       mi_h=0.0001, expectativa_vida_media=365):
    
    tempo_chuva = passos // 2

    # --- Inicializações (Água, Pessoas, etc) ---
    matriz_leito_fixo = criar_leito_rio(tamanho_grade)
    matriz_agua = matriz_leito_fixo.copy()
    matriz_pessoas = alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao, raio_influencia)
    matriz_margem = calcular_margem(matriz_agua)
    
    matriz_idades, matriz_tempo_infeccao, matriz_max_idades = inicializar_demografia(
        matriz_pessoas, expectativa_vida_media=expectativa_vida_media
    )
    matriz_imunidade = np.zeros_like(matriz_pessoas, dtype=float)

    # --- Inicialização dos Caramujos (3 Estados agora) ---
    matriz_caramujos_susc = alocar_caramujos(matriz_margem, densidade_inicial)
    
    # Criamos o estado Latente e o seu Timer (Relógio)
    matriz_caramujos_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)
    matriz_timer_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)

    # Criar semente inicial de infecção (colocando direto em Infectados para gerar cercárias cedo)
    sorteio_inf = np.random.random(matriz_caramujos_susc.shape) < 0.10
    matriz_caramujos_inf = (matriz_caramujos_susc == 1) & sorteio_inf
    matriz_caramujos_susc = (matriz_caramujos_susc == 1) & (~matriz_caramujos_inf)

    matriz_caramujos_susc = matriz_caramujos_susc.astype(int)
    matriz_caramujos_inf = matriz_caramujos_inf.astype(int)

    matriz_cercarias = np.zeros((tamanho_grade, tamanho_grade))
    matriz_miracideos = np.zeros((tamanho_grade, tamanho_grade))
    
    matriz_Wm = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
    matriz_Wf = np.zeros((tamanho_grade, tamanho_grade), dtype=int)

    h_agua, h_pessoas, h_area, h_afetados, h_cercarias = [], [], [], [], []

    for passo in range(passos):
        matriz_agua = atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem)
        matriz_margem = calcular_margem(matriz_agua)
        
        # ==================================================
        # 1. DINÂMICA COMPLETA DOS CARAMUJOS (S_s -> L_s -> I_s)
        # ==================================================
        
        # A) Sobrevivência/Movimentação para todos os 3 compartimentos com a nova margem
        matriz_caramujos_susc = atualizar_dinamica_caramujos(matriz_caramujos_susc, matriz_margem)
        matriz_caramujos_lat = atualizar_dinamica_caramujos(matriz_caramujos_lat, matriz_margem)
        matriz_caramujos_inf = atualizar_dinamica_caramujos(matriz_caramujos_inf, matriz_margem)
        
        # B) Eq 16: Infecção (S_s -> L_s) pelo contato com Miracídeos
        novos_latentes = infectar_caramujos(matriz_caramujos_susc, matriz_miracideos)
        matriz_caramujos_susc -= novos_latentes
        matriz_caramujos_lat += novos_latentes
        
        # C) Transição Pré-Patente (L_s -> I_s) pelo relógio biológico
        novos_infectados, matriz_timer_lat = atualizar_latencia_caramujos(
            matriz_caramujos_lat, matriz_timer_lat, tempo_incubacao=tempo_incubacao_caramujo
        )
        matriz_caramujos_lat -= novos_infectados
        matriz_caramujos_inf += novos_infectados

        # D) Mortalidade Natural e Sobremortalidade <- NOVA ETAPA AQUI
        matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf, matriz_timer_lat = aplicar_mortalidade_caramujos(
            matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf, matriz_timer_lat,
            mu_natural=0.02, alpha_sobremortalidade=0.05
        )
        # ==================================================
        
        # 2. Cercárias (Apenas caramujos I_s liberam cercárias)
        matriz_cercarias = difundir_cercarias(
            matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf,
            alpha_c=alpha_c, theta_c=theta_c, mu_c=mu_c
        )

        # 3. Emissão de Ovos e Risco Transmitido (Trs)
        matriz_casais = calcular_casais_vermes(matriz_Wm, matriz_Wf)
        emissao_local_ovos = calcular_emissao_ovos(matriz_casais)

        # Retorna Trs, coordenadas das pessoas e as coordenadas da margem mais próxima
        matriz_trs, coords_pessoas, pos_margin = calcular_matriz_nh_e_trs(
            emissao_local_ovos, matriz_pessoas, matriz_margem, matriz_idades
        )

        # 4. Novas Infecções Humanas (com Mobilidade Small-World p_sw=0.10)
        novas_infeccoes_humanas = calcular_risco_humano(
            matriz_cercarias=matriz_cercarias,
            matriz_pessoas=matriz_pessoas,
            matriz_imunidade=matriz_imunidade,
            matriz_trs=matriz_trs,
            pos_margin=pos_margin,
            matriz_margem=matriz_margem,
            beta_h=0.03,
            gamma=0.05,
            p_sw=0.10
        )

        # 5. Carga Parasitária, Demografia e Mortalidade Humana
        matriz_Wm, matriz_Wf = atualizar_carga_parasitaria(matriz_Wm, matriz_Wf, novas_infeccoes_humanas)
        
        matriz_idades, matriz_tempo_infeccao, matriz_imunidade, matriz_max_idades, matriz_Wm, matriz_Wf = atualizar_demografia_imunidade(
            matriz_pessoas, matriz_idades, matriz_tempo_infeccao, matriz_max_idades, 
            matriz_Wm, matriz_Wf, mi_h=mi_h, expectativa_vida_media=expectativa_vida_media
        )
        
        # 6. Miracídeos
        matriz_miracideos = difundir_miracideos(matriz_miracideos, matriz_agua, emissao_local_ovos)

        # Registros Gráficos
        area_alagada = np.sum(matriz_agua)
        pessoas_afetadas = np.sum((matriz_agua == 1) & (matriz_pessoas == 1))

        h_agua.append(matriz_agua.copy())
        h_pessoas.append(matriz_pessoas.copy())
        h_cercarias.append(matriz_cercarias.copy())
        h_area.append(area_alagada)
        h_afetados.append(pessoas_afetadas)

    return h_agua, h_pessoas, h_area, h_afetados, h_cercarias

def renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, h_cercarias, tamanho_grade):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.set_title("Evolução Temporal da Enchente")
    ax1.set_xlabel("Passos de Tempo")
    ax1.set_ylabel("Área Alagada (Células)", color='blue')
    linha_agua, = ax1.plot([], [], 'b-', label='Área Alagada')
    ax1.set_xlim(0, len(h_area))
    ax1.set_ylim(0, max(h_area) * 1.1)

    ax1_twin = ax1.twinx()
    ax1_twin.set_ylabel("Pessoas Atingidas", color='red')
    linha_afetados, = ax1_twin.plot([], [], 'r--', label='Pessoas Afetadas')
    ax1_twin.set_ylim(0, max(max(h_afetados), 10) * 1.1)
    
    linhas = [linha_agua, linha_afetados]
    labels = [l.get_label() for l in linhas]
    ax1.legend(linhas, labels, loc='upper left')

    ax2.axis('off')
    imagem_agua = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Blues', vmin=0, vmax=1, alpha=0.5)
    imagem_cercarias = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Purples', vmin=0, vmax=5, alpha=0.6)
    imagem_pessoas = ax2.imshow(np.ma.masked_all((tamanho_grade, tamanho_grade)), cmap='YlOrRd', vmin=0, vmax=1)

    def atualizar_frame(frame):
        linha_agua.set_data(range(frame + 1), h_area[:frame + 1])
        linha_afetados.set_data(range(frame + 1), h_afetados[:frame + 1])
        
        imagem_agua.set_data(h_agua[frame])
        
        mat_cerc = h_cercarias[frame]
        imagem_cercarias.set_data(np.ma.masked_where(mat_cerc < 0.01, mat_cerc))
        
        mat_pessoas = h_pessoas[frame]
        imagem_pessoas.set_data(np.ma.masked_where(mat_pessoas == 0, mat_pessoas))

        return linha_agua, linha_afetados, imagem_agua, imagem_cercarias, imagem_pessoas

    ani = animation.FuncAnimation(fig, atualizar_frame, frames=len(h_area), interval=100, blit=True)
    plt.tight_layout()
    plt.show()