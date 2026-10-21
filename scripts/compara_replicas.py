import sys
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def carregar_dados_replicas(pasta_resultados):
    """
    Busca e carrega os arquivos CSV de 100, 200 e 500 réplicas.
    """
    padroes = {
        100: os.path.join(pasta_resultados, "*100*", "*.csv"),
        200: os.path.join(pasta_resultados, "*200*", "*.csv"),
        500: os.path.join(pasta_resultados, "*500*", "*.csv")
    }
    
    # Se não encontrar por pasta, tenta buscar pelo nome do arquivo ou conteúdo
    dfs = {}
    
    for n_rep, padrao in padroes.items():
        arquivos = glob.glob(padrao)
        if not arquivos:
            # Busca alternativa recursiva na pasta de resultados
            for raiz, _, arqs in os.walk(pasta_resultados):
                for a in arqs:
                    if a.endswith('.csv') and f"_{n_rep}_" in a or f"sensibilidade_{n_rep}" in raiz:
                        arquivos.append(os.path.join(raiz, a))
                        
        if arquivos:
            caminho_arq = arquivos[0]
            print(f"-> Encontrado arquivo para {n_rep} réplicas: {os.path.relpath(caminho_arq, pasta_resultados)}")
            df = pd.read_csv(caminho_arq, comment='#')
            
            # Garantia de tipos e cálculo da prevalência %
            df['tamanho_grade'] = pd.to_numeric(df['tamanho_grade'], errors='coerce')
            df['num_pessoas'] = pd.to_numeric(df['num_pessoas'], errors='coerce')
            df['carga_media_vermes'] = pd.to_numeric(df['carga_media_vermes'], errors='coerce')
            df['humanos_infectados'] = pd.to_numeric(df['humanos_infectados'], errors='coerce')
            df['prevalencia_pct'] = (df['humanos_infectados'] / df['num_pessoas']) * 100
            
            dfs[n_rep] = df
        else:
            print(f"[!] AVISO: Nenhum arquivo CSV encontrado para o experimento de {n_rep} réplicas.")

    return dfs

def calcular_estatisticas_ponto(df_sub):
    """
    Calcula Média, Desvio Padrão, Erro Padrão da Média (SEM) e Intervalo de Confiança (95%).
    """
    N = len(df_sub)
    if N == 0:
        return {}
        
    # Prevalência
    mean_prev = df_sub['prevalencia_pct'].mean()
    std_prev = df_sub['prevalencia_pct'].std()
    sem_prev = std_prev / np.sqrt(N)
    ic_prev = 1.96 * sem_prev  # IC 95%
    
    # Carga Parasitária
    mean_carga = df_sub['carga_media_vermes'].mean()
    std_carga = df_sub['carga_media_vermes'].std()
    sem_carga = std_carga / np.sqrt(N)
    ic_carga = 1.96 * sem_carga # IC 95%
    
    return {
        'N': N,
        'prev_media': mean_prev,
        'prev_std': std_prev,
        'prev_sem': sem_prev,
        'prev_ic95': ic_prev,
        'carga_media': mean_carga,
        'carga_std': std_carga,
        'carga_sem': sem_carga,
        'carga_ic95': ic_carga
    }

def comparar_ponto_especifico(dfs, grade_alvo, pop_alvo):
    """
    Gera relatório numérico e gráficos de convergência/estabilidade para um ponto fixo.
    """
    print("\n" + "="*75)
    print(f" ANÁLISE DE CONVERGÊNCIA: Grade = {grade_alvo} x {grade_alvo} | População = {pop_alvo} pessoas")
    print("="*75)
    
    resumo = []
    
    for n_rep, df in sorted(dfs.items()):
        sub = df[(df['tamanho_grade'] == grade_alvo) & (df['num_pessoas'] == pop_alvo)]
        stats = calcular_estatisticas_ponto(sub)
        
        if stats:
            resumo.append({
                'Réplicas (N)': n_rep,
                'Prevalência Média (%)': f"{stats['prev_media']:.3f}% ± {stats['prev_ic95']:.3f}%",
                'SEM Prevalência': f"{stats['prev_sem']:.4f}",
                'Carga Média Vermes': f"{stats['carga_media']:.3f} ± {stats['carga_ic95']:.3f}",
                'SEM Carga': f"{stats['carga_sem']:.4f}"
            })

    df_resumo = pd.DataFrame(resumo)
    print(df_resumo.to_string(index=False))
    print("="*75)
    print("* NOTA: IC 95% = Intervalo de Confiança de 95%. SEM = Erro Padrão da Média.")
    print("  Quanto MENOR o Erro Padrão (SEM), mais precisa é a estimativa do experimento.\n")

    # =====================================================================
    # GRÁFICOS COMPARATIVOS
    # =====================================================================
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Prepara dados concatenados para Boxplot / Violinplot
    dados_combinados = []
    for n_rep, df in sorted(dfs.items()):
        sub = df[(df['tamanho_grade'] == grade_alvo) & (df['num_pessoas'] == pop_alvo)].copy()
        sub['Configuração'] = f"{n_rep} Réplicas"
        dados_combinados.append(sub)
        
    if not dados_combinados:
        print("Erro: Sem dados para plotar o gráfico.")
        return
        
    df_plot = pd.concat(dados_combinados)

    # --- Gráfico 1: Estabilidade da Prevalência (%) ---
    sns.boxplot(data=df_plot, x='Configuração', y='prevalencia_pct', ax=axes[0], palette="Set2", width=0.4)
    sns.stripplot(data=df_plot, x='Configuração', y='prevalencia_pct', ax=axes[0], color='black', alpha=0.15, jitter=0.2)
    axes[0].set_title(f"Distribuição da Prevalência Humana (%)\n(Grade: {grade_alvo}, População: {pop_alvo})", fontsize=12)
    axes[0].set_ylabel("Prevalência (%)")
    axes[0].set_xlabel("")

    # --- Gráfico 2: Estabilidade da Carga Média de Vermes ---
    sns.boxplot(data=df_plot, x='Configuração', y='carga_media_vermes', ax=axes[1], palette="Set3", width=0.4)
    sns.stripplot(data=df_plot, x='Configuração', y='carga_media_vermes', ax=axes[1], color='black', alpha=0.15, jitter=0.2)
    axes[1].set_title(f"Distribuição da Carga Média de Vermes\n(Grade: {grade_alvo}, População: {pop_alvo})", fontsize=12)
    axes[1].set_ylabel("Carga Média de Vermes / Hospedeiro")
    axes[1].set_xlabel("")

    plt.tight_layout()
    plt.show()

def comparar_erro_global(dfs):
    """
    Avalia a diferença global (em toda a grade 2D) entre usar 100, 200 ou 500 réplicas.
    """
    print("\n" + "="*75)
    print(" AVALIAÇÃO DE ERRO GLOBAL (TODA A VARREDURA 2D DE PARÂMETROS)")
    print("="*75)
    
    # Consideramos o conjunto de 500 réplicas como o "Ground Truth" (Valor Verdadeiro)
    if 500 not in dfs:
        print("O arquivo de 500 réplicas é necessário como referência para a comparação global.")
        return

    df500 = dfs[500].groupby(['tamanho_grade', 'num_pessoas'], as_index=False).agg({
        'prevalencia_pct': 'mean',
        'carga_media_vermes': 'mean'
    }).rename(columns={'prevalencia_pct': 'prev_500', 'carga_media_vermes': 'carga_500'})

    for n_rep in [100, 200]:
        if n_rep not in dfs:
            continue
            
        df_curr = dfs[n_rep].groupby(['tamanho_grade', 'num_pessoas'], as_index=False).agg({
            'prevalencia_pct': 'mean',
            'carga_media_vermes': 'mean'
        }).rename(columns={'prevalencia_pct': f'prev_{n_rep}', 'carga_media_vermes': f'carga_{n_rep}'})

        merged = pd.merge(df500, df_curr, on=['tamanho_grade', 'num_pessoas'])
        
        # Erro Absoluto Médio (MAE) em relação às 500 réplicas
        mae_prev = np.mean(np.abs(merged[f'prev_{n_rep}'] - merged['prev_500']))
        mae_carga = np.mean(np.abs(merged[f'carga_{n_rep}'] - merged['carga_500']))
        
        # Erro Percentual Médio
        mape_prev = np.mean(np.abs((merged[f'prev_{n_rep}'] - merged['prev_500']) / merged['prev_500'])) * 100
        mape_carga = np.mean(np.abs((merged[f'carga_{n_rep}'] - merged['carga_500']) / merged['carga_500'])) * 100

        print(f"-> Comparação {n_rep} Réplicas vs 500 Réplicas (Referência):")
        print(f"   • Diferença Média na Prevalência: {mae_prev:.3f}% (Erro Relativo: {mape_prev:.2f}%)")
        print(f"   • Diferença Média na Carga de Vermes: {mae_carga:.3f} vermes (Erro Relativo: {mape_carga:.2f}%)")
        print("-" * 75)

if __name__ == "__main__":
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'resultados'))
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada. Execute os experimentos no cluster primeiro.")
        sys.exit()

    print("Carregando dados dos experimentos...")
    dfs = carregar_dados_replicas(pasta_resultados)

    if not dfs:
        print("Nenhum dado encontrado para comparação.")
        sys.exit()

    # Pega valores disponíveis do primeiro dataframe carregado
    df_ref = list(dfs.values())[0]
    grades_disponiveis = sorted(df_ref['tamanho_grade'].unique())
    pops_disponiveis = sorted(df_ref['num_pessoas'].unique())

    while True:
        print("\n================ MENU DE ANÁLISE COMPARATIVA DE RÉPLICAS ================")
        print("[1] Analisar Ponto Específico (Grade x População)")
        print("[2] Avaliação de Erro Global (Compara 100 e 200 réplicas contra 500)")
        print("[0] Sair")
        
        opcao = input("Escolha uma opção: ").strip()

        if opcao == '1':
            print(f"\nGrades disponíveis: {grades_disponiveis}")
            print(f"Populações disponíveis: {pops_disponiveis}")
            try:
                g_escolhida = int(input("Digite o tamanho da grade desejado (ex: 100): "))
                p_escolhida = int(input("Digite o número de pessoas desejado (ex: 600): "))
                
                if g_escolhida in grades_disponiveis and p_escolhida in pops_disponiveis:
                    comparar_ponto_especifico(dfs, g_escolhida, p_escolhida)
                else:
                    print("Valores de parâmetro fora da lista disponível.")
            except ValueError:
                print("Entrada inválida. Digite valores numéricos inteiros.")

        elif opcao == '2':
            comparar_erro_global(dfs)

        elif opcao == '0':
            print("Encerrando leitor de comparação.")
            break
        else:
            print("Opção inválida.")