import sys
import os
import pandas as pd
import numpy as np
import csv
import time
import concurrent.futures

# Adiciona a pasta raiz ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.configuracoes import executar_simulacao
from src.parametros import PARAMETROS_BASE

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
    print("\n================ ARQUIVOS CSV DISPONÍVEIS ================")
    for i, (rel_path, _) in enumerate(arquivos_csv):
        print(f"[{i}] {rel_path}")
        
    try:
        escolha = int(input("\nDigite o número do arquivo que deseja expandir/continuar: "))
        if 0 <= escolha < len(arquivos_csv):
            return arquivos_csv[escolha][1]
        else:
            print("Escolha inválida.")
            return None
    except ValueError:
        print("Por favor, digite um número válido.")
        return None

def gerar_seed_deterministica(t_grade, n_pessoas, replica_id, seed_base=1000):
    """
    Gera uma seed única e determinística baseada nos parâmetros exatos,
    evitando colisões mesmo quando os limites do range da grade são expandidos.
    """
    return seed_base + (t_grade * 100000) + (n_pessoas * 100) + replica_id

# ==============================================================================
# FUNÇÃO OPERÁRIA (WORKER) ISOLADA
# ==============================================================================
def rodar_simulacao_worker_expansao(args):
    t_grade, n_pessoas, replica_id, total_replicas, seed_replica, params_dict = args
    tempo_inicio = time.time()
    
    np.random.seed(seed_replica)
    historico = executar_simulacao(**params_dict)
    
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
    
    log_info = (f"Grade: {t_grade:3d} | Pop: {n_pessoas:4d} | "
                f"Rep: {replica_id:3d}/{total_replicas} | Seed: {seed_replica} | "
                f"Vermes: {carga_media:5.2f} | Tempo: {tempo_exec:.2f}s")
    
    return linha_csv, log_info

# ==============================================================================
# EXPANSÃO E RETOMADA AUTOMATIZADA
# ==============================================================================
if __name__ == "__main__":
    NUCLEOS = 12          # Número de núcleos de CPU
    SEED_BASE = 1000      # Seed base

    pasta_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pasta_resultados = os.path.join(pasta_raiz, "resultados")
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada.")
        sys.exit(1)

    # 1. Seleção do arquivo existente
    arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
    if not arquivos:
        print("Nenhum arquivo CSV encontrado na pasta resultados.")
        sys.exit(1)

    arquivo_saida = selecionar_arquivo(arquivos)
    if not arquivo_saida:
        sys.exit(1)

    # 2. Definição interativa do número de réplicas de Monte Carlo
    try:
        REPLICAS = int(input("Digite o número total de réplicas de Monte Carlo desejado por ponto (ex: 100, 200, 500): "))
        if REPLICAS <= 0:
            raise ValueError
    except ValueError:
        print("Número de réplicas inválido.")
        sys.exit(1)

    print("\n" + "="*65)
    print("ANALISANDO ARQUIVO EXISTENTE PARA EXPANSÃO DE GRADE (ATÉ 350)...")
    print(f"Arquivo: {arquivo_saida}")

    # Lê os dados já executados e cria um conjunto de tuplas (grade, pop, replica) concluídas
    df_existente = pd.read_csv(arquivo_saida, comment='#')
    combinacoes_concluidas = set(
        zip(df_existente['tamanho_grade'], df_existente['num_pessoas'], df_existente['replica'])
    )
    
    print(f"Registros já presentes no CSV: {len(combinacoes_concluidas)}")

    # 3. Define a nova grade expandida até 350
    # Mantém o passo de 20 (60 a 340) e adiciona o 350 explicitamente no final
    valores_grade = list(range(60, 360, 20))
    if 350 not in valores_grade:
        valores_grade.append(350)
        
    valores_populacao = list(range(150, 3150, 150))
    
    tarefas_pendentes = []
    for t_grade in valores_grade:
        for n_pessoas in valores_populacao:
            for rep in range(1, REPLICAS + 1):
                # Verifica se esta exata combinação já está salva no CSV
                if (t_grade, n_pessoas, rep) not in combinacoes_concluidas:
                    seed_replica = gerar_seed_deterministica(t_grade, n_pessoas, rep, SEED_BASE)
                    
                    params = PARAMETROS_BASE.copy()
                    params["modo_varredura"] = True
                    params["tamanho_grade"] = t_grade
                    params["num_pessoas"] = n_pessoas
                    
                    tarefas_pendentes.append((t_grade, n_pessoas, rep, REPLICAS, seed_replica, params))

    total_pendentes = len(tarefas_pendentes)
    total_esperado = len(valores_grade) * len(valores_populacao) * REPLICAS
    
    print(f"Grades configuradas: {valores_grade}")
    print(f"Total esperado na matriz completa: {total_esperado} simulações")
    print(f"Simulações pendentes a executar agora: {total_pendentes}")
    print("="*65)

    if total_pendentes == 0:
        print("Todas as combinações até a grade 350 com esse número de réplicas já estão completas no arquivo!")
        sys.exit(0)

    # 4. Abre o arquivo existente em modo append ('a') e grava os novos resultados
    with open(arquivo_saida, mode='a', newline='') as file:
        writer = csv.writer(file)
        contador = 0
        
        with concurrent.futures.ProcessPoolExecutor(max_workers=NUCLEOS) as executor:
            futuros = {executor.submit(rodar_simulacao_worker_expansao, t): t for t in tarefas_pendentes}
            
            for futuro in concurrent.futures.as_completed(futuros):
                contador += 1
                try:
                    linha_csv, log_info = futuro.result()
                    writer.writerow(linha_csv)
                    
                    if contador % 50 == 0:
                        file.flush()
                        
                    print(f"[{contador}/{total_pendentes}] {log_info}")
                except Exception as exc:
                    print(f"[{contador}/{total_pendentes}] Erro no worker: {exc}")

    print("\nExpansão de grade finalizada e salva com sucesso!")