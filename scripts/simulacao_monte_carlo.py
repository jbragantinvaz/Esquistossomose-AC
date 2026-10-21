import sys
import os
import numpy as np
import csv
import time
import datetime
import concurrent.futures

# Adiciona a pasta raiz (projetoACPython) ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.configuracoes import executar_simulacao

# ==============================================================================
# DICIONÁRIO DE PARÂMETROS DA SIMULAÇÃO (BASE)
# ==============================================================================
PARAMETROS_BASE = {
    "modo_varredura": True,
    "passos": 240,                

    "prob_alagamento": 0.08,      
    "prob_secagem": 0.15,         
    "delta": None,                

    "alpha_aglomeracao": 5.0,     
    "raio_influencia": 2,         
    "expectativa_vida_media": 365,
    "std_expectativa": 50,        
    "mi_h": 0.0001,               
    "beta_imun": 30,              

    "densidade_inicial": 0.35,    
    "tempo_incubacao_caramujo": 14,
    "beta_s": 0.10,               
    "mu_natural": 0.02,           
    "phi_sobremortalidade": 2.0,  
    "prob_infec_inicial_caramujo": 0.15, 

    "alpha_c": 0.2,               
    "theta_c": 10.0,              
    "mu_c": 0.1,                  
    "beta_h": 0.08,               
    "gamma": 0.05,                
    "p_sw": 0.10,                 

    "carga_media_por_infeccao": 5,
    "lambda_ovos": 15.0,          
    "taxa_eclosao": 0.8,          
    "alpha_m": 0.15,              
    "mu_m": 0.2,                  

    "w1": 0.33,                   
    "w2": 0.33,                   
    "w3": 0.34,                   
}

# ==============================================================================
# FUNÇÃO OPERÁRIA (WORKER) PARA PARALELISMO
# ==============================================================================
def rodar_simulacao_worker(args):
    """
    Função isolada que roda em um núcleo separado.
    Fixa a seed específica da réplica para garantir reprodutibilidade.
    """
    t_grade, n_pessoas, replica_id, seed_replica, params_dict = args
    tempo_inicio = time.time()
    
    # Fixa a seed estocástica única desta réplica no gerador do NumPy
    np.random.seed(seed_replica)
    
    # Roda a simulação
    historico = executar_simulacao(**params_dict)
    
    # Extração dos dados
    carga_vermes = historico['carga_vermes_final']
    carga_media = np.mean(carga_vermes) if len(carga_vermes) > 0 else 0
    
    humanos_susc = historico['humanos_susc'][-1]
    humanos_inf = historico['humanos_inf'][-1]
    
    caramujos_susc = historico['caramujos_susc'][-1]
    caramujos_lat = historico['caramujos_lat'][-1]
    caramujos_inf = historico['caramujos_inf'][-1]
    
    tempo_exec = time.time() - tempo_inicio
    
    linha_csv = [
        t_grade, n_pessoas, replica_id, seed_replica, f"{carga_media:.4f}", 
        humanos_susc, humanos_inf, 
        caramujos_susc, caramujos_lat, caramujos_inf
    ]
    
    log_info = f"Grade: {t_grade:3d} | Pop: {n_pessoas:4d} | Rep: {replica_id:3d}/{REPLICAS} | Seed: {seed_replica} | Vermes: {carga_media:5.2f} | Tempo: {tempo_exec:.2f}s"
    
    return linha_csv, log_info

# ==============================================================================
# EXECUÇÃO AUTOMATIZADA - SIMULAÇÃO DE MONTE CARLO
# ==============================================================================
if __name__ == "__main__":
    NUCLEOS = 12          # Número de núcleos de CPU
    REPLICAS = 500       # Réplicas estocásticas por ponto de parâmetro
    SEED_BASE = 1000     # Seed base para geração de seeds determinísticas

    # Faixas de varredura
    valores_grade = range(60, 260, 20)       
    valores_populacao = range(150, 3150, 150) 
    
    # Prepara as tarefas com seeds determinísticas únicas por réplica
    tarefas = []
    task_id = 0
    for t_grade in valores_grade:
        for n_pessoas in valores_populacao:
            for rep in range(1, REPLICAS + 1):
                task_id += 1
                seed_replica = SEED_BASE + task_id
                
                params = PARAMETROS_BASE.copy()
                params["tamanho_grade"] = t_grade
                params["num_pessoas"] = n_pessoas
                
                tarefas.append((t_grade, n_pessoas, rep, seed_replica, params))
            
    total_simulacoes = len(tarefas)
    
    # ==========================================================================
    # CONFIGURAÇÃO DE SAÍDA: projetoACPython/resultados/monte_carlo/
    # ==========================================================================
    pasta_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pasta_resultados = os.path.join(pasta_raiz, "resultados", f"sensibilidade_{REPLICAS}")
    os.makedirs(pasta_resultados, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo_saida = os.path.join(pasta_resultados, f"exp_mc_grade_pop_{timestamp}.csv")
    
    print("="*65)
    print("INICIANDO EXPERIMENTO DE MONTE CARLO (VARREDURA 2D)")
    print(f"Combinações de Parâmetros: {len(valores_grade) * len(valores_populacao)}")
    print(f"Réplicas por ponto: {REPLICAS}")
    print(f"Total de simulações agendadas: {total_simulacoes}")
    print(f"Diretório de saída: {pasta_resultados}")
    print(f"Arquivo de saída: {arquivo_saida}")
    print("="*65)

    with open(arquivo_saida, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        # Cabeçalho de Metadados
        writer.writerow(["# METADADOS DO EXPERIMENTO MONTE CARLO"])
        writer.writerow([f"# REPLICAS_POR_PONTO: {REPLICAS}"])
        writer.writerow([f"# SEED_BASE: {SEED_BASE}"])
        for chave, valor in PARAMETROS_BASE.items():
            writer.writerow([f"# {chave}: {valor}"])
            
        # Cabeçalho dos Dados (inclui 'replica' e 'seed')
        writer.writerow([
            "tamanho_grade", "num_pessoas", "replica", "seed", "carga_media_vermes", 
            "humanos_suscetiveis", "humanos_infectados", 
            "caramujos_suscetiveis", "caramujos_latentes", "caramujos_infectados"
        ])

        contador = 0
        
        # Execução Paralela
        with concurrent.futures.ProcessPoolExecutor(max_workers=NUCLEOS) as executor:
            futuros = {executor.submit(rodar_simulacao_worker, tarefa): tarefa for tarefa in tarefas}
            
            for futuro in concurrent.futures.as_completed(futuros):
                contador += 1
                try:
                    linha_csv, log_info = futuro.result()
                    writer.writerow(linha_csv)
                    
                    if contador % 50 == 0:
                        file.flush()
                        
                    print(f"[{contador}/{total_simulacoes}] {log_info}")
                except Exception as exc:
                    print(f"[{contador}/{total_simulacoes}] Erro na execução: {exc}")

    print("\nSimulação de Monte Carlo finalizada com sucesso!")