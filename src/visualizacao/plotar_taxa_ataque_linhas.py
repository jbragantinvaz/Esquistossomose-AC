import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# ==============================================================================
# CONFIGURAÇÃO GLOBAL DE ESTILO (PADRÃO ABNT)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def _fmt_abnt(val, pos=None):
    """Formata valores numéricos com vírgula decimal (padrão ABNT)."""
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val))}"
    return f"{round(val, 4):g}".replace(".", ",")


# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def gerar_grafico_linhas_taxa_ataque(caminho_csv, pasta_saida=None):
    """
    Lê um CSV de varredura Monte Carlo, calcula a taxa de ataque média por
    (tamanho_grade, num_pessoas) e gera um gráfico de linhas no padrão ABNT,
    onde cada curva representa um tamanho de grade espacial.
    """
    print(f"\nCarregando dados de: {os.path.basename(caminho_csv)}...")
    try:
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    colunas_necessarias = ['tamanho_grade', 'num_pessoas', 'humanos_infectados']
    for col in colunas_necessarias:
        if col not in df.columns:
            print(f"Erro: A coluna obrigatória '{col}' não foi encontrada no CSV.")
            return
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove linhas inválidas
    df = df.dropna(subset=colunas_necessarias).copy()

    # Calcula a taxa de ataque percentual em cada réplica
    df['taxa_ataque'] = (df['humanos_infectados'] / df['num_pessoas']) * 100.0

    # Agrupa por tamanho de grade e número de pessoas, tirando a média entre réplicas
    df_agrupado = (
        df.groupby(['tamanho_grade', 'num_pessoas'], as_index=False)['taxa_ataque']
        .mean()
        .sort_values(by=['tamanho_grade', 'num_pessoas'])
    )

    # Converte tamanho_grade para string/categoria para legenda discreta e ordenada
    grades_ordenadas = sorted(df_agrupado['tamanho_grade'].unique())
    df_agrupado['Grade_Label'] = df_agrupado['tamanho_grade'].astype(int).astype(str)
    ordem_legenda = [str(int(g)) for g in grades_ordenadas]

    # Configuração visual (padrão ABNT)
    sns.set_theme(style="whitegrid", rc={
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
    })
    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    sns.lineplot(
        data=df_agrupado,
        x='num_pessoas',
        y='taxa_ataque',
        hue='Grade_Label',
        hue_order=ordem_legenda,
        palette='viridis',
        marker='o',
        linewidth=2,
        markersize=5,
        ax=ax
    )

    # Na ABNT NBR 14724, figuras de painel único não levam título interno
    # (o título e o nome do cenário ficam na legenda externa acima da figura).
    ax.set_xlabel("Número de pessoas (população total)", fontsize=10, labelpad=6)
    ax.set_ylabel("Prevalência humana média (%)", fontsize=10, labelpad=6)
    ax.set_ylim(-2, 105)
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_abnt))
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_abnt))
    ax.tick_params(axis='both', labelsize=9)

    ax.legend(
        title="Tamanho da grade",
        title_fontsize=9.5,
        fontsize=9,
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        borderaxespad=0.,
        frameon=True,
        edgecolor="#CCCCCC"
    )

    sns.despine()
    plt.tight_layout()

    if pasta_saida:
        os.makedirs(pasta_saida, exist_ok=True)
        nome_base = os.path.splitext(os.path.basename(caminho_csv))[0]
        fig.savefig(os.path.join(pasta_saida, f"taxa_ataque_{nome_base}.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(pasta_saida, f"taxa_ataque_{nome_base}.png"), dpi=300, bbox_inches="tight")

    plt.show()


# ==============================================================================
# BLOCO DE EXECUÇÃO DIRETA
# ==============================================================================
if __name__ == "__main__":
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'resultados'))

    if not os.path.exists(pasta_resultados):
        print(f"Pasta 'resultados' não encontrada em: {pasta_resultados}")
        sys.exit(1)

    arquivos_csv = []
    for raiz, _, arquivos in os.walk(pasta_resultados):
        for arq in arquivos:
            if arq.endswith('.csv'):
                caminho_completo = os.path.join(raiz, arq)
                caminho_relativo = os.path.relpath(caminho_completo, pasta_resultados)
                arquivos_csv.append((caminho_relativo, caminho_completo))

    arquivos_csv.sort(key=lambda x: x[0])

    if not arquivos_csv:
        print("Nenhum arquivo .csv encontrado na pasta resultados.")
        sys.exit(1)

    print("\n================ SELECIONE O ARQUIVO CSV ================")
    for i, (rel_path, _) in enumerate(arquivos_csv):
        print(f"[{i}] {rel_path}")

    try:
        escolha = int(input("\nDigite o número do arquivo desejado: "))
        if 0 <= escolha < len(arquivos_csv):
            gerar_grafico_linhas_taxa_ataque(arquivos_csv[escolha][1])
        else:
            print("Escolha inválida.")
    except ValueError:
        print("Por favor, digite um número válido.")