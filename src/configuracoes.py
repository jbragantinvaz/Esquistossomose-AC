import numpy as np

from src.dinamicas.rio import criar_leito_rio, atualizar_dinamica_agua, calcular_margem
from src.dinamicas.humano import (alocar_populacao, atualizar_carga_parasitaria, 
                             calcular_casais_vermes, inicializar_demografia, 
                             atualizar_demografia_imunidade)
from src.dinamicas.caramujo import (alocar_caramujos, 
                               atualizar_dinamica_caramujos, infectar_caramujos,
                               atualizar_latencia_caramujos, aplicar_mortalidade_caramujos)
from src.dinamicas.cercaria import difundir_cercarias, calcular_risco_humano
from src.dinamicas.miracideo import difundir_miracideos, calcular_emissao_ovos
from src.dinamicas.transmissao import calcular_matriz_nh_e_trs

def executar_simulacao(tamanho_grade=60, passos=240, num_pessoas=150, 
                       prob_alagamento=0.08, prob_secagem=0.15,
                       alpha_aglomeracao=5.0, raio_influencia=2,
                       expectativa_vida_media=365, std_expectativa=50,
                       mi_h=0.0001, beta_imun=30,
                       densidade_inicial=0.1, tempo_incubacao_caramujo=14,
                       beta_s=0.05, mu_natural=0.02, phi_sobremortalidade=2.0,
                       prob_infec_inicial_caramujo=0.10,
                       alpha_c=0.2, theta_c=5.0, mu_c=0.1,
                       beta_h=0.03, gamma=0.05, p_sw=0.10,
                       carga_media_por_infeccao=5, lambda_ovos=10.0,
                       taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2,
                       w1=0.33, w2=0.33, w3=0.34, seed=42):
    
    tempo_chuva = passos // 2

    # --- Inicializações (Água, Pessoas, Demografia) ---
    matriz_leito_fixo = criar_leito_rio(tamanho_grade)
    matriz_agua = matriz_leito_fixo.copy()
    matriz_pessoas = alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao, raio_influencia)
    matriz_margem = calcular_margem(matriz_agua)
    
    matriz_idades, matriz_tempo_infeccao, matriz_max_idades = inicializar_demografia(
        matriz_pessoas, expectativa_vida_media=expectativa_vida_media, std_expectativa=std_expectativa
    )
    matriz_imunidade = np.zeros_like(matriz_pessoas, dtype=float)

    # --- Inicialização dos Caramujos (S_s, L_s, I_s) ---
    matriz_caramujos_susc = alocar_caramujos(matriz_margem, densidade_inicial)
    matriz_caramujos_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)
    matriz_timer_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)

    # Semente inicial de caramujos infectados
    sorteio_inf = np.random.random(matriz_caramujos_susc.shape) < prob_infec_inicial_caramujo
    matriz_caramujos_inf = (matriz_caramujos_susc == 1) & sorteio_inf
    matriz_caramujos_susc = (matriz_caramujos_susc == 1) & (~matriz_caramujos_inf)

    matriz_caramujos_susc = matriz_caramujos_susc.astype(int)
    matriz_caramujos_inf = matriz_caramujos_inf.astype(int)

    # Matrizes de Parasitas e Cargas
    matriz_cercarias = np.zeros((tamanho_grade, tamanho_grade))
    matriz_miracideos = np.zeros((tamanho_grade, tamanho_grade))
    matriz_Wm = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
    matriz_Wf = np.zeros((tamanho_grade, tamanho_grade), dtype=int)

    # Históricos para posterior renderização
    h_agua, h_pessoas, h_area, h_afetados, h_cercarias = [], [], [], [], []
    h_susc, h_lat, h_inf = [], [], []

    # --- LOOP TEMPORAL DA SIMULAÇÃO ---
    for passo in range(passos):
        matriz_agua = atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem)
        matriz_margem = calcular_margem(matriz_agua)
        
        # 1. Dinâmica dos Caramujos (S_s -> L_s -> I_s)
        matriz_caramujos_susc = atualizar_dinamica_caramujos(matriz_caramujos_susc, matriz_margem)
        matriz_caramujos_lat = atualizar_dinamica_caramujos(matriz_caramujos_lat, matriz_margem)
        matriz_caramujos_inf = atualizar_dinamica_caramujos(matriz_caramujos_inf, matriz_margem)
        
        novos_latentes = infectar_caramujos(matriz_caramujos_susc, matriz_miracideos, beta_s=beta_s)
        matriz_caramujos_susc -= novos_latentes
        matriz_caramujos_lat += novos_latentes
        
        novos_infectados, matriz_timer_lat = atualizar_latencia_caramujos(
            matriz_caramujos_lat, matriz_timer_lat, tempo_incubacao=tempo_incubacao_caramujo
        )
        matriz_caramujos_lat -= novos_infectados
        matriz_caramujos_inf += novos_infectados

        matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf, matriz_timer_lat = aplicar_mortalidade_caramujos(
            matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf, matriz_timer_lat,
            mu_natural=mu_natural, phi_sobremortalidade=phi_sobremortalidade
        )
        
        # 2. Difusão de Cercárias (C_c)
        matriz_cercarias = difundir_cercarias(
            matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf,
            alpha_c=alpha_c, theta_c=theta_c, mu_c=mu_c
        )

        # 3. Emissão de Ovos e Risco Transmitido (Trs)
        matriz_casais = calcular_casais_vermes(matriz_Wm, matriz_Wf)
        emissao_local_ovos = calcular_emissao_ovos(matriz_casais, lambda_ovos=lambda_ovos)

        matriz_trs, coords_pessoas, pos_margin = calcular_matriz_nh_e_trs(
            emissao_local_ovos, matriz_pessoas, matriz_margem, matriz_idades,
            w1=w1, w2=w2, w3=w3
        )

        # 4. Infecção Humana
        novas_infeccoes_humanas = calcular_risco_humano(
            matriz_cercarias=matriz_cercarias,
            matriz_pessoas=matriz_pessoas,
            matriz_imunidade=matriz_imunidade,
            matriz_trs=matriz_trs,
            pos_margin=pos_margin,
            beta_h=beta_h,
            gamma=gamma,
            p_sw=p_sw
        )

        # 5. Carga Parasitária e Demografia Humana
        matriz_Wm, matriz_Wf = atualizar_carga_parasitaria(
            matriz_Wm, matriz_Wf, novas_infeccoes_humanas, carga_media_por_infeccao=carga_media_por_infeccao
        )
        
        matriz_idades, matriz_tempo_infeccao, matriz_imunidade, matriz_max_idades, matriz_Wm, matriz_Wf = atualizar_demografia_imunidade(
            matriz_pessoas, matriz_idades, matriz_tempo_infeccao, matriz_max_idades, 
            matriz_Wm, matriz_Wf, mi_h=mi_h, beta_imun=beta_imun,
            expectativa_vida_media=expectativa_vida_media, std_expectativa=std_expectativa
        )
        
        # 6. Difusão de Miracídeos (M_m)
        matriz_miracideos = difundir_miracideos(
            matriz_miracideos, matriz_agua, emissao_local_ovos,
            taxa_eclosao=taxa_eclosao, alpha_m=alpha_m, mu_m=mu_m
        )

        # Armazenamento dos Estados
        area_alagada = np.sum(matriz_agua)
        pessoas_afetadas = np.sum((matriz_agua == 1) & (matriz_pessoas == 1))

        h_agua.append(matriz_agua.copy())
        h_pessoas.append(matriz_pessoas.copy())
        h_cercarias.append(matriz_cercarias.copy())
        h_area.append(area_alagada)
        h_afetados.append(pessoas_afetadas)

        h_susc.append(np.sum(matriz_caramujos_susc))
        h_lat.append(np.sum(matriz_caramujos_lat))
        h_inf.append(np.sum(matriz_caramujos_inf))

    return {
        'agua': h_agua,
        'pessoas': h_pessoas,
        'area': h_area,
        'afetados': h_afetados,
        'cercarias': h_cercarias,
        'caramujos_susc': h_susc,
        'caramujos_lat': h_lat,
        'caramujos_inf': h_inf,
        'tamanho_grade': tamanho_grade
    }