import numpy as np

from src.dinamicas.rio import criar_leito_rio, atualizar_dinamica_agua, calcular_margem
from src.dinamicas.humano import (alocar_populacao, inicializar_humanos_vetorizados, 
                             atualizar_demografia_imunidade_vetorizada)
from src.dinamicas.caramujo import (alocar_caramujos, realocar_e_manter_populacao_constante, 
                               infectar_caramujos, atualizar_latencia_caramujos, 
                               aplicar_mortalidade_caramujos)
from src.dinamicas.cercaria import difundir_cercarias, aplicar_mobilidade_small_world, processar_infeccao_cercarias
from src.dinamicas.miracideo import difundir_miracideos, mapear_emissao_efetiva
from src.dinamicas.transmissao import calcular_trs_vetorizado

def executar_simulacao(tamanho_grade=60, passos=240, num_pessoas=150, 
                       prob_alagamento=0.08, prob_secagem=0.15,
                       alpha_aglomeracao=5.0, raio_influencia=2,
                       expectativa_vida_media=365, std_expectativa=50,
                       mi_h=0.0001, beta_imun=30,
                       densidade_inicial=0.35, tempo_incubacao_caramujo=14,
                       beta_s=0.10, mu_natural=0.02, phi_sobremortalidade=2.0,
                       prob_infec_inicial_caramujo=0.15,
                       alpha_c=0.2, theta_c=10.0, mu_c=0.1,
                       beta_h=0.08, gamma=0.05, p_sw=0.10,
                       carga_media_por_infeccao=5, lambda_ovos=15.0,
                       taxa_eclosao=0.8, alpha_m=0.15, mu_m=0.2,
                       w1=0.33, w2=0.33, w3=0.34, delta=None, seed=42):
    
    tempo_chuva = passos // 2

    # --- Inicialização Ambiental e Demográfica ---
    matriz_leito_fixo = criar_leito_rio(tamanho_grade)
    matriz_agua = matriz_leito_fixo.copy()
    matriz_pessoas = alocar_populacao(matriz_leito_fixo, num_pessoas, alpha_aglomeracao, raio_influencia)
    matriz_margem = calcular_margem(matriz_agua)
    
    coords_humanos = np.argwhere(matriz_pessoas == 1)
    humanos = inicializar_humanos_vetorizados(
        coords_humanos, num_pessoas, exp_vida=expectativa_vida_media, std_exp=std_expectativa, prob_infeccao_inicial=0.20
    )

    # --- Inicialização dos Caramujos (S_s, L_s, I_s) ---
    matriz_caramujos_susc = alocar_caramujos(matriz_margem, densidade_inicial)
    matriz_caramujos_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)
    matriz_timer_lat = np.zeros_like(matriz_caramujos_susc, dtype=int)

    sorteio_inf = np.random.random(matriz_caramujos_susc.shape) < prob_infec_inicial_caramujo
    matriz_caramujos_inf = (matriz_caramujos_susc == 1) & sorteio_inf
    matriz_caramujos_susc = (matriz_caramujos_susc == 1) & (~matriz_caramujos_inf)

    matriz_caramujos_susc = matriz_caramujos_susc.astype(int)
    matriz_caramujos_inf = matriz_caramujos_inf.astype(int)

    # Definição do N_target constante
    N_target_caramujos = int(np.sum(matriz_caramujos_susc) + np.sum(matriz_caramujos_inf))

    # --- Matrizes de Parasitas ---
    matriz_cercarias = np.zeros((tamanho_grade, tamanho_grade))
    matriz_miracideos = np.zeros((tamanho_grade, tamanho_grade))

    # Historical Logging
    h_agua, h_pessoas, h_area, h_afetados, h_cercarias = [], [], [], [], []
    h_susc, h_lat, h_inf = [], [], []

    # --- LOOP TEMPORAL ---
    for passo in range(passos):
        matriz_agua = atualizar_dinamica_agua(matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem)
        matriz_margem = calcular_margem(matriz_agua)
        
        # 1. Caramujos: Manutenção rigorosa de N_target e realocação
        matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf = realocar_e_manter_populacao_constante(
            matriz_caramujos_susc, matriz_caramujos_lat, matriz_caramujos_inf, matriz_margem, N_target_caramujos
        )
        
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
        
        # 2. Difusão de Cercárias
        matriz_cercarias = difundir_cercarias(
            matriz_cercarias, matriz_agua, matriz_margem, matriz_caramujos_inf,
            alpha_c=alpha_c, theta_c=theta_c, mu_c=mu_c
        )

        # 3. Transmissão e Exposição Humana
        emissao_efetiva, ovos_vetor = mapear_emissao_efetiva(humanos, tamanho_grade, lambda_ovos=lambda_ovos)
        trs_vetor, pos_margin = calcular_trs_vetorizado(humanos, matriz_margem, ovos_vetor, w1=w1, w2=w2, w3=w3)
        humanos = aplicar_mobilidade_small_world(humanos, pos_margin, matriz_agua=matriz_agua, p_sw=p_sw, delta=delta)

        # 4. Infecção e Demografia
        humanos = processar_infeccao_cercarias(
            humanos, matriz_cercarias, trs_vetor, beta_h=beta_h, gamma=gamma, carga_media_por_infeccao=carga_media_por_infeccao
        )
        humanos = atualizar_demografia_imunidade_vetorizada(
            humanos, mi_h=mi_h, beta_imun=beta_imun, expectativa_vida_media=expectativa_vida_media, std_expectativa=std_expectativa
        )
        
        # 5. Difusão de Miracídeos
        matriz_miracideos = difundir_miracideos(
            matriz_miracideos, matriz_agua, emissao_efetiva,
            taxa_eclosao=taxa_eclosao, alpha_m=alpha_m, mu_m=mu_m
        )

        matriz_pessoas_snap = np.zeros((tamanho_grade, tamanho_grade), dtype=int)
        matriz_pessoas_snap[humanos['x'], humanos['y']] = 1

        area_alagada = np.sum(matriz_agua)
        pessoas_afetadas = np.sum((matriz_agua == 1) & (matriz_pessoas_snap == 1))

        h_agua.append(matriz_agua.copy())
        h_pessoas.append(matriz_pessoas_snap.copy())
        h_cercarias.append(matriz_cercarias.copy())
        h_area.append(area_alagada)
        h_afetados.append(pessoas_afetadas)

        h_susc.append(np.sum(matriz_caramujos_susc))
        h_lat.append(np.sum(matriz_caramujos_lat))
        h_inf.append(np.sum(matriz_caramujos_inf))

    # --- NOVO: Capturar a carga final de vermes ---
    carga_vermes_final = humanos['Wm'] + humanos['Wf']

    return {
        'agua': h_agua,
        'pessoas': h_pessoas,
        'area': h_area,
        'afetados': h_afetados,
        'cercarias': h_cercarias,
        'caramujos_susc': h_susc,
        'caramujos_lat': h_lat,
        'caramujos_inf': h_inf,
        'carga_vermes_final': carga_vermes_final,  # Nova linha adicionada
        'tamanho_grade': tamanho_grade
    }