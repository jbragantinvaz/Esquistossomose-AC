import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def analisar_dados_2d_heatmap(caminho_csv):
    """
    Lê o CSV da varredura 2D (Grade vs População) e gera os Mapas de Calor.
    """
    try:
        # Lê o CSV ignorando as linhas comentadas (metadados do cluster)
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    # Calcula a Prevalência Epidemiológica (Porcentagem de Humanos Infectados)
    df['prevalencia_humana_pct'] = (df['humanos_infectados'] / df['num_pessoas']) * 100

    # =====================================================================
    # TRANSFORMAÇÃO DOS DADOS EM MATRIZ 2D (PIVOT)
    # =====================================================================
    # As linhas (index) serão o tamanho da grade (Eixo Y)
    # As colunas (columns) serão o número de pessoas (Eixo X)
    
    matriz_prevalencia = df.pivot(index='tamanho_grade', columns='num_pessoas', values='prevalencia_humana_pct')
    matriz_carga = df.pivot(index='tamanho_grade', columns='num_pessoas', values='carga_media_vermes')

    # Inverte o eixo Y para que grades menores fiquem na base do gráfico (Padrão cartesiano)
    matriz_prevalencia = matriz_prevalencia.sort_index(ascending=False)
    matriz_carga = matriz_carga.sort_index(ascending=False)

    # =====================================================================
    # CRIAÇÃO DOS GRÁFICOS (HEATMAPS)
    # =====================================================================
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Heatmap 1: Prevalência Humana (%) ---
    # cmap="YlOrRd" vai do Amarelo (Baixo) para o Vermelho Escuro (Alto)
    sns.heatmap(matriz_prevalencia, cmap='YlOrRd', ax=axes[0], 
                cbar_kws={'label': 'Prevalência (%)'})
    
    axes[0].set_title("Mapa de Calor: Prevalência Humana", fontsize=15, pad=15)
    axes[0].set_xlabel("Número de Pessoas (Densidade Populacional)", fontsize=12)
    axes[0].set_ylabel("Tamanho da Grade Espacial", fontsize=12)

    # --- Heatmap 2: Carga Média de Vermes ---
    # cmap="viridis" é excelente para visualização científica e daltônicos
    sns.heatmap(matriz_carga, cmap='viridis', ax=axes[1], 
                cbar_kws={'label': 'Média de Vermes / Hospedeiro'})
    
    axes[1].set_title("Mapa de Calor: Carga Média de Vermes", fontsize=15, pad=15)
    axes[1].set_xlabel("Número de Pessoas (Densidade Populacional)", fontsize=12)
    axes[1].set_ylabel("Tamanho da Grade Espacial", fontsize=12)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Caminho dinâmico para a pasta 'resultados'
    pasta_resultados = os.path.join(os.path.dirname(__file__), '..', 'resultados')
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada. Rode o script do cluster primeiro.")
        sys.exit()
        
    # Lista apenas os arquivos CSV de heatmap gerados pelo cluster
    arquivos = sorted([f for f in os.listdir(pasta_resultados) if f.startswith('exp_heatmap') and f.endswith('.csv')])
    
    if not arquivos:
        print("Nenhum arquivo 'exp_heatmap_*.csv' encontrado na pasta 'resultados'.")
    else:
        print("================ ARQUIVOS DE HEATMAP DISPONÍVEIS ================")
        for i, arq in enumerate(arquivos):
            print(f"[{i}] {arq}")
            
        try:
            escolha = int(input("\nDigite o número do arquivo que deseja analisar: "))
            if 0 <= escolha < len(arquivos):
                caminho_completo = os.path.join(pasta_resultados, arquivos[escolha])
                print(f"\nGerando Heatmaps para: {arquivos[escolha]}...")
                analisar_dados_2d_heatmap(caminho_completo)
            else:
                print("Escolha inválida.")
        except ValueError:
            print("Por favor, digite um número válido.")