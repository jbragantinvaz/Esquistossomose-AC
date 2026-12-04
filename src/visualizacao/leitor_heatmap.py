import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# =====================================================================
# CONFIGURAÇÕES VISUAIS (PADRÃO ACADÊMICO / ABNT)
# =====================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def _fmt_abnt(val, pos=None):
    return f"{round(val, 4):g}".replace(".", ",")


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

    # Mantém inteiros nos eixos da grade e população para evitar ".0" nos rótulos
    for col in ['tamanho_grade', 'num_pessoas']:
        if col in df.columns and df[col].notna().all() and (df[col] % 1 == 0).all():
            df[col] = df[col].astype(int)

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
    sns.set_theme(style="white", rc={
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # --- Heatmap 1: Prevalência Humana Média (%) ---
    sns.heatmap(
        matriz_prevalencia,
        cmap='YlOrRd',
        ax=axes[0],
        cbar_kws={'label': 'Taxa de ataque (%)'}
    )
    axes[0].set_title("(a) Taxa de Ataque Média Humana", fontweight="bold", pad=8)
    axes[0].set_xlabel("Número de pessoas (densidade populacional)", fontsize=10)
    axes[0].set_ylabel("Tamanho da grade espacial", fontsize=10)
    axes[0].tick_params(axis='both', labelsize=8.5)

    cbar0 = axes[0].collections[0].colorbar
    cbar0.ax.yaxis.set_major_formatter(FuncFormatter(_fmt_abnt))
    cbar0.ax.tick_params(labelsize=8.5)
    cbar0.set_label('Taxa de ataque (%)', fontsize=9.5)

    # --- Heatmap 2: Carga Média de Vermes ---
    sns.heatmap(
        matriz_carga,
        cmap='viridis',
        ax=axes[1],
        cbar_kws={'label': 'Média de vermes / hospedeiro'}
    )
    axes[1].set_title("(b) Carga Média de Vermes", fontweight="bold", pad=8)
    axes[1].set_xlabel("Número de pessoas (densidade populacional)", fontsize=10)
    axes[1].set_ylabel("Tamanho da grade espacial", fontsize=10)
    axes[1].tick_params(axis='both', labelsize=8.5)

    cbar1 = axes[1].collections[0].colorbar
    cbar1.ax.yaxis.set_major_formatter(FuncFormatter(_fmt_abnt))
    cbar1.ax.tick_params(labelsize=8.5)
    cbar1.set_label('Média de vermes / hospedeiro', fontsize=9.5)

    plt.tight_layout()

    # Salva versões em alta resolução (PDF vetorial e PNG 300 DPI) na pasta do CSV
    pasta_saida = os.path.dirname(os.path.abspath(caminho_csv))
    nome_base = f"heatmap_{replicas_por_ponto}_replicas"
    fig.savefig(os.path.join(pasta_saida, f"{nome_base}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(pasta_saida, f"{nome_base}.png"), dpi=300, bbox_inches="tight")

    plt.show()