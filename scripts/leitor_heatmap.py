import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def analisar_dados_2d_heatmap(caminho_csv):
    """
    Lê o CSV da varredura 2D (Grade vs População), calcula a média das réplicas
    de Monte Carlo para cada par (tamanho_grade, num_pessoas) e gera os Mapas de Calor.
    """
    try:
        # Lê o CSV ignorando as linhas comentadas (metadados do cluster)
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    # Garante a conversão para tipos numéricos
    colunas_numericas = ['tamanho_grade', 'num_pessoas', 'carga_media_vermes', 
                         'humanos_suscetiveis', 'humanos_infectados']
    for col in colunas_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Calcula a Prevalência Epidemiológica individual (%) de cada réplica
    df['prevalencia_humana_pct'] = (df['humanos_infectados'] / df['num_pessoas']) * 100

    # Identifica a quantidade de réplicas rodadas por ponto de parâmetro
    replicas_por_ponto = df.groupby(['tamanho_grade', 'num_pessoas']).size().max()

    # =====================================================================
    # AGROUPAMENTO E MÉDIA DAS RÉPLICAS DE MONTE CARLO
    # =====================================================================
    # Agrupa por (tamanho_grade, num_pessoas) e tira a média de todas as réplicas
    df_media = df.groupby(['tamanho_grade', 'num_pessoas'], as_index=False).agg({
        'prevalencia_humana_pct': 'mean',
        'carga_media_vermes': 'mean'
    })

    # =====================================================================
    # TRANSFORMAÇÃO DOS DADOS EM MATRIZ 2D (PIVOT)
    # =====================================================================
    matriz_prevalencia = df_media.pivot(index='tamanho_grade', columns='num_pessoas', values='prevalencia_humana_pct')
    matriz_carga = df_media.pivot(index='tamanho_grade', columns='num_pessoas', values='carga_media_vermes')

    # Inverte o eixo Y para que grades menores fiquem na base do gráfico
    matriz_prevalencia = matriz_prevalencia.sort_index(ascending=False)
    matriz_carga = matriz_carga.sort_index(ascending=False)

    # =====================================================================
    # CRIAÇÃO DOS GRÁFICOS (HEATMAPS)
    # =====================================================================
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    nome_arquivo = os.path.basename(caminho_csv)

    # --- Heatmap 1: Prevalência Humana Média (%) ---
    sns.heatmap(matriz_prevalencia, cmap='YlOrRd', ax=axes[0], 
                cbar_kws={'label': 'Prevalência Média (%)'})
    
    axes[0].set_title(f"Prevalência Humana Média ({replicas_por_ponto} Réplicas)\n{nome_arquivo}", fontsize=12, pad=12)
    axes[0].set_xlabel("Número de Pessoas (Densidade Populacional)", fontsize=11)
    axes[0].set_ylabel("Tamanho da Grade Espacial", fontsize=11)

    # --- Heatmap 2: Carga Média de Vermes ---
    sns.heatmap(matriz_carga, cmap='viridis', ax=axes[1], 
                cbar_kws={'label': 'Média de Vermes / Hospedeiro'})
    
    axes[1].set_title(f"Carga Média de Vermes ({replicas_por_ponto} Réplicas)\n{nome_arquivo}", fontsize=12, pad=12)
    axes[1].set_xlabel("Número de Pessoas (Densidade Populacional)", fontsize=11)
    axes[1].set_ylabel("Tamanho da Grade Espacial", fontsize=11)

    plt.tight_layout()
    plt.show()

def listar_arquivos_csv_recursivo(pasta_base):
    """
    Varre recursivamente a pasta base e subpastas procurando arquivos .csv.
    """
    arquivos_encontrados = []
    for raiz, _, arquivos in os.walk(pasta_base):
        for arq in arquivos:
            if arq.endswith('.csv'):
                caminho_completo = os.path.join(raiz, arq)
                caminho_relativo = os.path.relpath(caminho_completo, pasta_base)
                arquivos_encontrados.append((caminho_relativo, caminho_completo))
    
    arquivos_encontrados.sort(key=lambda x: x[0])
    return arquivos_encontrados

if __name__ == "__main__":
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'resultados'))
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada. Rode os scripts do cluster primeiro.")
        sys.exit()
        
    arquivos_csv = listar_arquivos_csv_recursivo(pasta_resultados)
    
    if not arquivos_csv:
        print("Nenhum arquivo '.csv' encontrado na pasta 'resultados' ou subpastas.")
    else:
        print("================ ARQUIVOS DE RESULTADOS DISPONÍVEIS ================")
        for i, (rel_path, _) in enumerate(arquivos_csv):
            print(f"[{i}] {rel_path}")
            
        try:
            escolha = int(input("\nDigite o número do arquivo que deseja analisar: "))
            if 0 <= escolha < len(arquivos_csv):
                rel_path, caminho_completo = arquivos_csv[escolha]
                print(f"\nGerando Heatmaps agregados para: {rel_path}...")
                analisar_dados_2d_heatmap(caminho_completo)
            else:
                print("Escolha inválida.")
        except ValueError:
            print("Por favor, digite um número válido.")