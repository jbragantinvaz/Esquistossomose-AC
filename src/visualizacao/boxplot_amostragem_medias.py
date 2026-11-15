import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def gerar_boxplot_amostragem_medias(caminho_csv):
    """
    Lê um CSV de varredura Monte Carlo, sorteia X réplicas COM REPOSIÇÃO (permitindo
    repetições) para cada combinação de (tamanho_grade, num_pessoas), calcula a média
    de cada combinação e plota o boxplot da distribuição dessas médias.
    """
    print(f"\nCarregando dados de: {os.path.basename(caminho_csv)}...")
    try:
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    colunas_necessarias = ['tamanho_grade', 'num_pessoas', 'humanos_infectados', 'carga_media_vermes']
    for col in colunas_necessarias:
        if col not in df.columns:
            print(f"Erro: A coluna obrigatória '{col}' não foi encontrada no CSV.")
            return
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove eventuais linhas corrompidas
    df = df.dropna(subset=colunas_necessarias).copy()

    # Calcula a taxa de ataque percentual em cada réplica
    df['taxa_ataque'] = (df['humanos_infectados'] / df['num_pessoas']) * 100.0

    # Verifica quantas réplicas originais existem disponíveis por combinação
    min_replicas = df.groupby(['tamanho_grade', 'num_pessoas']).size().min()
    max_replicas = df.groupby(['tamanho_grade', 'num_pessoas']).size().max()

    print(f"Réplicas originais no CSV por conjunto: mín = {min_replicas}, máx = {max_replicas}")

    try:
        x_amostras = int(input("Digite o número X de réplicas a sortear (com reposição) por conjunto: "))
        if x_amostras <= 0:
            print("Aviso: O valor de X deve ser maior que zero.")
            return
    except ValueError:
        print("Por favor, digite um número inteiro válido.")
        return

    seed_input = input("Digite uma seed para o sorteio (ou pressione Enter para aleatório): ").strip()
    seed_sorteio = int(seed_input) if seed_input.isdigit() else None

    # Sorteia X réplicas aleatoriamente COM REPOSIÇÃO (replace=True)
    df_sorteado = (
        df.groupby(['tamanho_grade', 'num_pessoas'], group_keys=False)
        .sample(n=x_amostras, replace=True, random_state=seed_sorteio)
    )

    # Calcula a média das X réplicas sorteadas para cada conjunto de parâmetros
    df_medias = df_sorteado.groupby(['tamanho_grade', 'num_pessoas'], as_index=False).agg({
        'taxa_ataque': 'mean',
        'carga_media_vermes': 'mean'
    })

    print(f"\nTotal de conjuntos de parâmetros avaliados: {len(df_medias)}")
    print(f"Taxa de Ataque (entre conjuntos): {df_medias['taxa_ataque'].mean():.2f}% (Mediana: {df_medias['taxa_ataque'].median():.2f}%)")
    print(f"Carga de Vermes Média (entre conjuntos): {df_medias['carga_media_vermes'].mean():.2f} (Mediana: {df_medias['carga_media_vermes'].median():.2f})")

    # Pergunta o formato de visualização do Boxplot
    print("\nComo deseja visualizar os Boxplots das médias?")
    print("[1] Distribuição Global (Todas as combinações de Grade x População juntas)")
    print("[2] Agrupado por Tamanho da Grade (Um boxplot para cada Grade)")
    modo_plot = input("Escolha (1 ou 2): ").strip()

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    if modo_plot == '2':
        # Boxplot separado por tamanho_grade no eixo X
        sns.boxplot(data=df_medias, x='tamanho_grade', y='taxa_ataque', ax=axes[0], palette="Set2")
        axes[0].set_title(f"Taxa de Ataque por Grade\n(Amostra com Reposição: X = {x_amostras}/ponto)", fontsize=12)
        axes[0].set_xlabel("Tamanho da Grade Espacial", fontsize=11)
        axes[0].set_ylabel("Taxa de Ataque (%)", fontsize=11)
        axes[0].tick_params(axis='x', rotation=45)

        sns.boxplot(data=df_medias, x='tamanho_grade', y='carga_media_vermes', ax=axes[1], palette="Set3")
        axes[1].set_title(f"Médias da Carga de Vermes por Grade\n(Amostra com Reposição: X = {x_amostras}/ponto)", fontsize=12)
        axes[1].set_xlabel("Tamanho da Grade Espacial", fontsize=11)
        axes[1].set_ylabel("Carga Média de Vermes / Hospedeiro", fontsize=11)
        axes[1].tick_params(axis='x', rotation=45)
    else:
        # Boxplot global consolidando todos os pontos da varredura 2D (somente boxplot)
        sns.boxplot(y=df_medias['taxa_ataque'], ax=axes[0], color="#66c2a5", width=0.35)
        axes[0].set_title(f"Distribuição Global da Taxa de Ataque\n(X = {x_amostras} sorteios com reposição por conjunto)", fontsize=12)
        axes[0].set_ylabel("Taxa de Ataque (%)", fontsize=11)
        axes[0].set_xlabel(f"Todos os {len(df_medias)} Conjuntos (Grade x População)", fontsize=11)

        sns.boxplot(y=df_medias['carga_media_vermes'], ax=axes[1], color="#8da0cb", width=0.35)
        axes[1].set_title(f"Distribuição Global das Médias de Carga de Vermes\n(X = {x_amostras} sorteios com reposição por conjunto)", fontsize=12)
        axes[1].set_ylabel("Carga Média de Vermes / Hospedeiro", fontsize=11)
        axes[1].set_xlabel(f"Todos os {len(df_medias)} Conjuntos (Grade x População)", fontsize=11)

    plt.suptitle(f"Análise Bootstrap (Com Reposição) — {os.path.basename(caminho_csv)}", fontsize=14, y=1.02)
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
            gerar_boxplot_amostragem_medias(arquivos_csv[escolha][1])
        else:
            print("Escolha inválida.")
    except ValueError:
        print("Por favor, digite um número válido.")