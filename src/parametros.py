# ==============================================================================
# DICIONÁRIO CENTRAL DE PARÂMETROS DA SIMULAÇÃO
# ==============================================================================
# Centraliza todas as constantes e taxas do modelo eco-epidemiológico.
# Permite ajustes rápidos para cenários de intervenção, sensibilidade ou calibração.

PARAMETROS_BASE = {
    # --- Configurações Gerais da Simulação ---
    "modo_varredura": False,      # False para visualização/interativo, True para Monte Carlo
    "seed": 42,                   # Semente padrão (será sobrescrita no Monte Carlo)
    "tamanho_grade": 60,          # Dimensão da grade bidimensional (ex: 60x60 células)
    "passos": 240,                # Duração total da simulação em passos de tempo (ex: dias)

    # --- Dinâmica Hidrológica (Leito do Rio e Enchente) ---
    "prob_alagamento": 0.08,      # Probabilidade de alagamento de uma célula seca vizinha à água
    "prob_secagem": 0.15,         # Probabilidade de secagem de uma célula alagada fora do leito fixo
    "delta": None,                # Controle do alagamento residencial (None = dinâmico pela grade)

    # --- População Humana e Demografia ---
    "num_pessoas": 150,           # Quantidade total de indivíduos na população simulada
    "alpha_aglomeracao": 5.0,     # Peso da atração espacial na criação de aglomerados residenciais
    "raio_influencia": 2,         # Raio de vizinhança para influência da aglomeração urbana
    "expectativa_vida_media": 365,# Expectativa de vida média dos indivíduos (passos/dias)
    "std_expectativa": 50,        # Desvio padrão da expectativa de vida humana
    "mi_h": 0.0001,               # Taxa de mortalidade estocástica diária dos humanos
    "beta_imun": 30,              # Dias contínuos de infecção necessários para desenvolver imunidade

    # --- População de Caramujos (Vetor Biológico) ---
    "densidade_inicial": 0.35,    # Proporção inicial de células de margem ocupadas por caramujos
    "tempo_incubacao_caramujo": 14, # Período de latência/incubação do parasita no caramujo (dias)
    "beta_s": 0.10,               # Taxa de transmissão de miracídeos para caramujos suscetíveis
    "mu_natural": 0.02,           # Taxa de mortalidade natural diária dos caramujos
    "phi_sobremortalidade": 2.0,  # Fator multiplicador de mortalidade em caramujos infectados
    "prob_infec_inicial_caramujo": 0.15, # Proporção inicial de caramujos infectados no início

    # --- Dinâmica de Cercárias (Forma Infectante para Humanos) ---
    "alpha_c": 0.2,               # Coeficiente de difusão aquática das cercárias na grade
    "theta_c": 10.0,              # Taxa diária de liberação de cercárias por caramujo infectado
    "mu_c": 0.1,                  # Taxa diária de decaimento/mortalidade das cercárias
    "beta_h": 0.08,               # Taxa de transmissão de cercárias para humanos suscetíveis
    "gamma": 0.05,                # Peso do fator social no risco de infecção humana
    "p_sw": 0.10,                 # Probabilidade de mobilidade Small-World (visita à margem)

    # --- Parasitologia e Miracídeos (Forma Infectante para Caramujos) ---
    "carga_media_por_infeccao": 5,# Média da distribuição de Poisson para aquisição de vermes
    "lambda_ovos": 15.0,          # Taxa de postura de ovos por casal de vermes adultos por dia
    "taxa_eclosao": 0.8,          # Proporção de ovos que eclodem com sucesso em miracídeos
    "alpha_m": 0.15,              # Coeficiente de difusão aquática dos miracídeos na grade
    "mu_m": 0.2,                  # Taxa diária de decaimento/mortalidade dos miracídeos

    # --- Matriz de Distância Socioespacial (STD) ---
    "w1": 0.33,                   # Peso da proximidade da margem na matriz social
    "w2": 0.33,                   # Peso da distância geográfica entre residências
    "w3": 0.34,                   # Peso da proximidade etária entre indivíduos
}