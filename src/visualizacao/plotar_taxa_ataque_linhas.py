import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def gerar_grafico_linhas_taxa_ataque(caminho_csv):
    """
    Lê um CSV de varredura Monte Carlo, calcula a taxa de ataque média por
    (tamanho_grade, num_pessoas) e gera um gráfico de linhas onde cada curva
    representa um tamanho de grade espacial.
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

    # Configuração visual
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6.5))

    ax = sns.lineplot(
        data=df_agrupado,
        x='num_pessoas',
        y='taxa_ataque',
        hue='Grade_Label',
        hue_order=ordem_legenda,
        palette='viridis',
        marker='o',
        linewidth=2,
        markersize=5
    )

    plt.title(f"Taxa de Ataque Média vs. População por Tamanho de Grade\n({os.path.basename(caminho_csv)})", fontsize=13, pad=15)
    plt.xlabel("Número de Pessoas (População Total)", fontsize=12)
    plt.ylabel("Taxa de Ataque Média (%)", fontsize=12)
    plt.ylim(-2, 105)
    plt.legend(
        title="Tamanho da Grade",
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        borderaxespad=0.
    )

    plt.tight_layout()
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