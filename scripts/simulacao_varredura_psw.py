import sys
import os
import random
import numpy as np
import csv
import time
import datetime
import concurrent.futures

# Adiciona a pasta raiz (projetoACPython) ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.configuracoes import executar_simulacao
from src.parametros import PARAMETROS_BASE


# ==============================================================================
# FUNÇÕES AUXILIARES DE ENTRADA INTERATIVA
# ==============================================================================
def ler_inteiro_positivo(mensagem, padrao=None):
    while True:
        sufixo = f" [Padrão: {padrao}]" if padrao is not None else ""
        entrada = input(f"{mensagem}{sufixo}: ").strip()
        if not entrada and padrao is not None:
            return padrao
        try:
            valor = int(entrada)
            if valor > 0:
                return valor
            print("Aviso: O valor deve ser maior que zero.")
        except ValueError:
            print("Entrada inválida. Digite um número inteiro.")


def ler_float_intervalo(mensagem, minimo=0.0, maximo=1.0, padrao=None):
    while True:
        sufixo = f" [Padrão: {padrao}]" if padrao is not None else ""
        entrada = input(f"{mensagem}{sufixo}: ").strip().replace(',', '.')
        if not entrada and padrao is not None:
            return padrao
        try:
            valor = float(entrada)
            if minimo <= valor <= maximo:
                return valor
            print(f"Aviso: O valor deve estar entre {minimo} e {maximo}.")
        except ValueError:
            print("Entrada inválida. Digite um número decimal (ex: 0.05).")


def ler_sim_nao(mensagem, padrao=True):
    padrao_str = "s" if padrao else "n"
    while True:
        entrada = input(f"{mensagem} (s/n) [Padrão: {padrao_str}]: ").strip().lower()
        if not entrada:
            return padrao
        if entrada in ("s", "sim", "y", "yes"):
            return True
        if entrada in ("n", "nao", "não", "no"):
            return False
        print("Entrada inválida. Digite 's' para sim ou 'n' para não.")


# ==============================================================================
# FUNÇÃO OPERÁRIA (WORKER) PARA PARALELISMO
# ==============================================================================
def rodar_simulacao_worker_psw(args):
    """
    Executa uma réplica isolada em um núcleo separado para um dado valor de p_sw.
    Totalmente autocontida (sem dependência de variáveis globais).
    """
    p_sw_val, t_grade, n_pessoas, replica_id, total_replicas, seed_replica, params_dict = args
    tempo_inicio = time.time()

    # Fixa a seed estocástica única desta réplica
    np.random.seed(seed_replica)
    random.seed(seed_replica)

    # Executa a simulação
    historico = executar_simulacao(**params_dict)

    # Extração dos dados finais (mesma estrutura de simulacao_monte_carlo.py)
    carga_vermes = historico['carga_vermes_final']
    carga_media = np.mean(carga_vermes) if len(carga_vermes) > 0 else 0.0

    humanos_susc = historico['humanos_susc'][-1]
    humanos_inf = historico['humanos_inf'][-1]

    caramujos_susc = historico['caramujos_susc'][-1]
    caramujos_lat = historico['caramujos_lat'][-1]
    caramujos_inf = historico['caramujos_inf'][-1]

    tempo_exec = time.time() - tempo_inicio

    linha_csv = [
        f"{p_sw_val:.6f}", t_grade, n_pessoas, replica_id, seed_replica,
        f"{carga_media:.4f}", humanos_susc, humanos_inf,
        caramujos_susc, caramujos_lat, caramujos_inf
    ]

    log_info = (
        f"p_sw: {p_sw_val:6.4f} | Grade: {t_grade:3d} | Pop: {n_pessoas:4d} | "
        f"Rep: {replica_id:3d}/{total_replicas} | Seed: {seed_replica} | "
        f"Vermes: {carga_media:5.2f} | Tempo: {tempo_exec:.2f}s"
    )

    return linha_csv, log_info


# ==============================================================================
# EXECUÇÃO AUTOMATIZADA - VARREDURA 1D DE p_sw (MONTE CARLO)
# ==============================================================================
if __name__ == "__main__":
    print("=" * 68)
    print("   CONFIGURAÇÃO DA VARREDURA DE MONTE CARLO — PARÂMETRO p_sw")
    print("=" * 68)

    # 1. Definição interativa de hardware, malha, população, réplicas e alagamento
    cpus_disponiveis = os.cpu_count() or 12
    nucleos = ler_inteiro_positivo(
        f"Digite a quantidade de núcleos de CPU a utilizar (disponíveis: {cpus_disponiveis})",
        padrao=cpus_disponiveis
    )
    t_grade = ler_inteiro_positivo("Digite o tamanho da malha (tamanho_grade)", padrao=200)
    n_pessoas = ler_inteiro_positivo("Digite a quantidade de pessoas (num_pessoas)", padrao=450)
    replicas = ler_inteiro_positivo("Digite o número de réplicas de Monte Carlo por ponto", padrao=100)
    com_alagamento = ler_sim_nao("Haverá alagamento na simulação?", padrao=True)
    prob_alagamento_atual = PARAMETROS_BASE["prob_alagamento"] if com_alagamento else 0.0

    # 2. Definição interativa da faixa e passo de p_sw
    print("\n--- Faixa de Variação de p_sw (Domínio: 0.0 a 1.0) ---")
    p_sw_min = ler_float_intervalo("Valor inicial de p_sw", minimo=0.0, maximo=1.0, padrao=0.0)
    p_sw_max = ler_float_intervalo("Valor final de p_sw", minimo=p_sw_min, maximo=1.0, padrao=1.0)

    if p_sw_max > p_sw_min:
        while True:
            passo_psw = ler_float_intervalo(
                "Passo de incremento de p_sw",
                minimo=1e-6,
                maximo=(p_sw_max - p_sw_min),
                padrao=round(min(0.05, p_sw_max - p_sw_min), 6)
            )
            if passo_psw > 0:
                break
        # Gera sequência exata sem acúmulo de erro de ponto flutuante
        n_pontos = int(np.floor((p_sw_max - p_sw_min) / passo_psw + 1e-9)) + 1
        valores_psw = [round(p_sw_min + i * passo_psw, 6) for i in range(n_pontos)]
        valores_psw = [v for v in valores_psw if v <= p_sw_max + 1e-9]
    else:
        passo_psw = 0.0
        valores_psw = [round(p_sw_min, 6)]

    # 3. Definição da seed base (manual ou aleatória)
    seed_input = input("\nDigite a seed base (ou pressione Enter para gerar aleatória): ").strip()
    if seed_input:
        try:
            seed_base = int(seed_input)
            origem_seed = "manual"
        except ValueError:
            seed_base = random.SystemRandom().randint(1000, 999999)
            origem_seed = "aleatoria_fallback"
            print(f"Aviso: Seed não numérica informada. Usando seed aleatória: {seed_base}")
    else:
        seed_base = random.SystemRandom().randint(1000, 999999)
        origem_seed = "aleatoria"

    # 4. Prepara a fila de tarefas com seeds determinísticas únicas por réplica
    tarefas = []
    task_id = 0
    for p_val in valores_psw:
        for rep in range(1, replicas + 1):
            task_id += 1
            seed_replica = seed_base + task_id

            params = PARAMETROS_BASE.copy()
            params["modo_varredura"] = True
            params["tamanho_grade"] = t_grade
            params["num_pessoas"] = n_pessoas
            params["prob_alagamento"] = prob_alagamento_atual
            params["p_sw"] = p_val

            tarefas.append((p_val, t_grade, n_pessoas, rep, replicas, seed_replica, params))

    total_simulacoes = len(tarefas)

    # 5. Configuração da subpasta e nome descritivo do arquivo CSV
    pasta_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pasta_resultados = os.path.join(pasta_raiz, "resultados", "varredura_psw")
    os.makedirs(pasta_resultados, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_alag = "com_alag" if com_alagamento else "sem_alag"
    nome_arquivo = f"exp_mc_psw_{tag_alag}_grade{t_grade}_pop{n_pessoas}_seed{seed_base}_{timestamp}.csv"
    arquivo_saida = os.path.join(pasta_resultados, nome_arquivo)

    print("\n" + "=" * 68)
    print("INICIANDO EXPERIMENTO DE MONTE CARLO — VARREDURA DE p_sw")
    print(f"Núcleos de CPU: {nucleos} | Malha Espacial: {t_grade}x{t_grade} | População: {n_pessoas}")
    print(f"Alagamento: {'SIM' if com_alagamento else 'NÃO'} (prob_alagamento = {prob_alagamento_atual})")
    print(f"Valores de p_sw ({len(valores_psw)} pontos): {valores_psw}")
    print(f"Réplicas por ponto: {replicas} | Total de simulações: {total_simulacoes}")
    print(f"Seed Base: {seed_base} ({origem_seed})")
    print(f"Diretório de saída: {pasta_resultados}")
    print(f"Arquivo de saída: {nome_arquivo}")
    print("=" * 68)

    with open(arquivo_saida, mode='w', newline='') as file:
        writer = csv.writer(file)

        # Cabeçalho de Metadados (padrão compatível com comment='#')
        writer.writerow(["# METADADOS DO EXPERIMENTO MONTE CARLO - VARREDURA p_sw"])
        writer.writerow([f"# NUCLEOS_CPU: {nucleos}"])
        writer.writerow([f"# REPLICAS_POR_PONTO: {replicas}"])
        writer.writerow([f"# ALAGAMENTO: {'SIM' if com_alagamento else 'NAO'}"])
        writer.writerow([f"# SEED_BASE: {seed_base} ({origem_seed})"])
        writer.writerow([f"# P_SW_MIN: {p_sw_min}"])
        writer.writerow([f"# P_SW_MAX: {p_sw_max}"])
        writer.writerow([f"# P_SW_PASSO: {passo_psw}"])
        for chave, valor in PARAMETROS_BASE.items():
            if chave == "tamanho_grade":
                writer.writerow([f"# {chave}: {t_grade}"])
            elif chave == "num_pessoas":
                writer.writerow([f"# {chave}: {n_pessoas}"])
            elif chave == "prob_alagamento":
                writer.writerow([f"# {chave}: {prob_alagamento_atual}"])
            elif chave == "p_sw":
                writer.writerow([f"# {chave}: VARIADO ({p_sw_min} a {p_sw_max}, passo {passo_psw})"])
            else:
                writer.writerow([f"# {chave}: {valor}"])

        # Cabeçalho dos Dados
        writer.writerow([
            "p_sw", "tamanho_grade", "num_pessoas", "replica", "seed",
            "carga_media_vermes", "humanos_suscetiveis", "humanos_infectados",
            "caramujos_suscetiveis", "caramujos_latentes", "caramujos_infectados"
        ])

        contador = 0

        # Execução Paralela
        with concurrent.futures.ProcessPoolExecutor(max_workers=nucleos) as executor:
            futuros = {executor.submit(rodar_simulacao_worker_psw, tarefa): tarefa for tarefa in tarefas}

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

    print("\nVarredura de p_sw finalizada com sucesso!")
    print(f"Arquivo salvo em: {arquivo_saida}")