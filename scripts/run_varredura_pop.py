import sys
import os
import numpy as np
import csv
import time
import datetime
import concurrent.futures

# Adiciona a pasta raiz ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.configuracoes import executar_simulacao

# ==============================================================================
# DICIONÁRIO DE PARÂMETROS DA SIMULAÇÃO (BASE)
# ==============================================================================
PARAMETROS_BASE = {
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
    Recebe os parâmetros, executa o modelo e devolve apenas os resultados finais.
    """
    t_grade, n_pessoas, params_dict = args
    tempo_inicio = time.time()
    
    # Roda a simulação com os parâmetros injetados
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
    
    # Retorna uma tupla com os dados formatados para o CSV e metadados de log
    linha_csv = [
        t_grade, n_pessoas, f"{carga_media:.4f}", 
        humanos_susc, humanos_inf, 
        caramujos_susc, caramujos_lat, caramujos_inf
    ]
    
    log_info = f"Grade: {t_grade:3d} | Pop: {n_pessoas:4d} | I_h: {humanos_inf:4d} | Vermes: {carga_media:5.2f} | Tempo: {tempo_exec:.2f}s"
    
    return linha_csv, log_info

# ==============================================================================
# EXECUÇÃO AUTOMATIZADA PARA O CLUSTER (MULTIPROCESSAMENTO)
# ==============================================================================
if __name__ == "__main__":
    # --- CONFIGURAÇÃO DE PARALELISMO ---
    # Use max_workers = None para usar todos os núcleos disponíveis do PC/Cluster.
    # Ou defina um número inteiro (ex: 8) para limitar o uso.
    NUCLEOS = 8 

    # Faixas de varredura
    valores_grade = range(60, 260, 20)       
    valores_populacao = range(150, 3150, 150) 
    
    # Prepara a lista de tarefas (todas as combinações)
    tarefas = []
    for t_grade in valores_grade:
        for n_pessoas in valores_populacao:
            # Cria uma cópia independente dos parâmetros para evitar conflitos de memória
            params = PARAMETROS_BASE.copy()
            params["tamanho_grade"] = t_grade
            params["num_pessoas"] = n_pessoas
            tarefas.append((t_grade, n_pessoas, params))
            
    total_simulacoes = len(tarefas)
    
    # Configuração de arquivos
    pasta_resultados = "resultados"
    os.makedirs(pasta_resultados, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    arquivo_saida = os.path.join(pasta_resultados, f"exp_heatmap_grade_pop_{timestamp}.csv")
    
    print("="*65)
    print("INICIANDO VARREDURA 2D PARALELIZADA")
    print(f"Total de simulações agendadas: {total_simulacoes}")
    print(f"Arquivo de saída: {arquivo_saida}")
    print("="*65)

    with open(arquivo_saida, mode='w', newline='') as file:
        writer = csv.writer(file)
        
        writer.writerow(["# METADADOS DO EXPERIMENTO"])
        for chave, valor in PARAMETROS_BASE.items():
            writer.writerow([f"# {chave}: {valor}"])
            
        writer.writerow([
            "tamanho_grade", "num_pessoas", "carga_media_vermes", 
            "humanos_suscetiveis", "humanos_infectados", 
            "caramujos_suscetiveis", "caramujos_latentes", "caramujos_infectados"
        ])

        contador = 0
        
        # Inicia o Pool de Processos
        with concurrent.futures.ProcessPoolExecutor(max_workers=NUCLEOS) as executor:
            # Submete todas as tarefas para os núcleos disponíveis
            futuros = {executor.submit(rodar_simulacao_worker, tarefa): tarefa for tarefa in tarefas}
            
            # as_completed processa os resultados assim que cada simulação termina (fora de ordem)
            for futuro in concurrent.futures.as_completed(futuros):
                contador += 1
                try:
                    linha_csv, log_info = futuro.result()
                    writer.writerow(linha_csv)
                    
                    # Força a escrita no disco periodicamente
                    if contador % 10 == 0:
                        file.flush()
                        
                    print(f"[{contador}/{total_simulacoes}] {log_info}")
                except Exception as exc:
                    print(f"[{contador}/{total_simulacoes}] A simulação gerou um erro: {exc}")

    print("\nVarredura paralelizada finalizada com sucesso!")