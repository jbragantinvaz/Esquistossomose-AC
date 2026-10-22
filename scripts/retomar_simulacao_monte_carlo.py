import sys
import os
import pandas as pd
import numpy as np
import csv
import time
import concurrent.futures

# Adiciona a pasta raiz (projetoACPython) ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.configuracoes import executar_simulacao
from scripts.simulacao_monte_carlo import PARAMETROS_BASE

def listar_arquivos_csv_recursivo(pasta_base):
    """Varre a pasta base e subpastas procurando arquivos .csv."""
    arquivos_encontrados = []
    for raiz, _, arquivos in os.walk(pasta_base):
        for arq in arquivos:
            if arq.endswith('.csv'):
                caminho_completo = os.path.join(raiz, arq)
                caminho_relativo = os.path.relpath(caminho_completo, pasta_base)
                arquivos_encontrados.append((caminho_relativo, caminho_completo))
    
    arquivos_encontrados.sort(key=lambda x: x[0])
    return arquivos_encontrados

def selecionar_arquivo(arquivos_csv):
    """Exibe os arquivos disponíveis e retorna o caminho completo do escolhido."""
    print("\n================ ARQUIVOS INCOMPLETOS DISPONÍVEIS ================")
    for i, (rel_path, _) in enumerate(arquivos_csv):
        print(f"[{i}] {rel_path}")
        
    try:
        escolha = int(input("\nDigite o número do arquivo que deseja continuar: "))
        if 0 <= escolha < len(arquivos_csv):
            return arquivos_csv[escolha][1]
        else:
            print("Escolha inválida.")
            return None
    except ValueError:
        print("Por favor, digite um número válido.")
        return None

# ==============================================================================
# FUNÇÃO OPERÁRIA (WORKER) ISOLADA E CORRIGIDA
# ==============================================================================
def rodar_simulacao_worker_retomada(args):
    """
    Função worker autocontida para evitar dependência de variáveis globais importadas.
    """
    t_grade, n_pessoas, replica_id, seed_replica, params_dict = args
    tempo_inicio = time.time()
    
    # Fixa a semente estocástica
    np.random.seed(seed_replica)
    
    # Executa a simulação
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
    
    log_info = f"Grade: {t_grade:3d} | Pop: {n_pessoas:4d} | Rep: {replica_id:3d}/500 | Seed: {seed_replica} | Vermes: {carga_media:5.2f} | Tempo: {tempo_exec:.2f}s"
    
    return linha_csv, log_info

# ==============================================================================
# RETOMADA AUTOMATIZADA
# ==============================================================================
if __name__ == "__main__":
    NUCLEOS = 12          # Número de núcleos de CPU
    REPLICAS = 500        # Total de réplicas por ponto
    SEED_BASE = 1000      # Seed base determinística

    # Caminho base
    pasta_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pasta_resultados = os.path.join(pasta_raiz, "resultados")
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada.")
        sys.exit(1)

    # Lista e seleciona o arquivo interativamente
    arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
    if not arquivos:
        print("Nenhum arquivo CSV encontrado na pasta resultados.")
        sys.exit(1)

    arquivo_saida = selecionar_arquivo(arquivos)
    if not arquivo_saida:
        sys.exit(1)

    print("\n" + "="*65)
    print("ANALISANDO ARQUIVO INCOMPLETO DE MONTE CARLO...")
    print(f"Arquivo: {arquivo_saida}")

    # 1. Lê os dados já executados para mapear as sementes concluídas
    df_existente = pd.read_csv(arquivo_saida, comment='#')
    seeds_executadas = set(df_existente['seed'].unique())
    
    print(f"Simulações já concluídas no CSV: {len(seeds_executadas)} / 100000 ({len(seeds_executadas)/1000:.1f}%)")

    # 2. Reconstrói a grade completa de tarefas e filtra apenas as pendentes
    valores_grade = range(60, 260, 20)       
    valores_populacao = range(150, 3150, 150) 
    
    tarefas_pendentes = []
    task_id = 0
    for t_grade in valores_grade:
        for n_pessoas in valores_populacao:
            for rep in range(1, REPLICAS + 1):
                task_id += 1
                seed_replica = SEED_BASE + task_id
                
                # Se a semente ainda não foi processada, adiciona à fila
                if seed_replica not in seeds_executadas:
                    params = PARAMETROS_BASE.copy()
                    params["modo_varredura"] = True # Força o modo de varredura (sem prints)
                    params["tamanho_grade"] = t_grade
                    params["num_pessoas"] = n_pessoas
                    tarefas_pendentes.append((t_grade, n_pessoas, rep, seed_replica, params))

    total_pendentes = len(tarefas_pendentes)
    print(f"Simulações pendentes a executar: {total_pendentes}")
    print("="*65)

    if total_pendentes == 0:
        print("O arquivo já contém todas as 100.000 simulações completas!")
        sys.exit(0)

    # 3. Abre o arquivo existente em modo append ('a') e grava os pendentes
    with open(arquivo_saida, mode='a', newline='') as file:
        writer = csv.writer(file)
        contador = 0
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=NUCLEOS) as executor:
            futuros = {executor.submit(rodar_simulacao_worker_retomada, t): t for t in tarefas_pendentes}
            
            for futuro in concurrent.futures.as_completed(futuros):
                contador += 1
                try:
                    linha_csv, log_info = futuro.result()
                    writer.writerow(linha_csv)
                    
                    if contador % 50 == 0:
                        file.flush()
                        
                    print(f"[{contador}/{total_pendentes}] (Progresso Geral: {len(seeds_executadas) + contador}/100000) | {log_info}")
                except Exception as exc:
                    print(f"[{contador}/{total_pendentes}] Erro no worker: {exc}")

    print("\nSimulação retomada e finalizada com sucesso!")