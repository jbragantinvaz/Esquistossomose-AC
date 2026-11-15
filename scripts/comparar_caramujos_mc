import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# CONFIGURAÇÃO DE ARQUITETURA (Permite rodar de dentro da pasta 'scripts')
# ==============================================================================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def load_and_process_data(file_paths, labels):
    """
    Lê os arquivos CSV das simulações, ignora o cabeçalho de metadados 
    e concatena os dados adicionando uma coluna com o número de réplicas.
    """
    dfs = []
    for filepath, label in zip(file_paths, labels):
        if not os.path.exists(filepath):
            print(f"Aviso: Arquivo não encontrado -> {filepath}")
            continue
            
        # Lê o CSV ignorando as linhas de comentários que começam com '#'
        df = pd.read_csv(filepath, comment='#')
        df['Replicas'] = label
        dfs.append(df)
        
    if not dfs:
        raise ValueError("Nenhum arquivo válido foi carregado.")
        
    return pd.concat(dfs, ignore_index=True)


def plot_caramujo_states(df, output_path):
    """
    Gera um gráfico de barras agrupadas comparando os estados médios dos caramujos
    (Suscetíveis, Latentes, Infectados) nas diferentes simulações.
    """
    # Calcula a média geral das variáveis por grupo de simulação (réplicas)
    colunas_alvo = ['caramujos_suscetiveis', 'caramujos_latentes', 'caramujos_infectados']
    df_grouped = df.groupby('Replicas')[colunas_alvo].mean().reset_index()

    # Transforma o dataframe para o formato "long" (ideal para o Seaborn)
    df_melted = df_grouped.melt(
        id_vars='Replicas', 
        value_vars=colunas_alvo,
        var_name='Estado_Vetor', 
        value_name='Quantidade_Media'
    )

    # Renomeia os estados para melhor apresentação no gráfico
    mapeamento_nomes = {
        'caramujos_suscetiveis': 'Suscetível',
        'caramujos_latentes': 'Latente',
        'caramujos_infectados': 'Infectado'
    }
    df_melted['Estado_Vetor'] = df_melted['Estado_Vetor'].map(mapeamento_nomes)

    # Configuração do gráfico
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Cria o gráfico de barras agrupadas
    ax = sns.barplot(
        data=df_melted, 
        x='Replicas', 
        y='Quantidade_Media', 
        hue='Estado_Vetor',
        palette="Set2"
    )

    plt.title('Comparativo dos Estados dos Caramujos por Número de Réplicas', fontsize=14, pad=15)
    plt.xlabel('Número de Réplicas da Simulação (Monte Carlo)', fontsize=12)
    plt.ylabel('Quantidade Média de Caramujos', fontsize=12)
    plt.legend(title='Estado do Vetor', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Ajusta o layout para não cortar a legenda
    plt.tight_layout()
    
    # Salva a figura
    plt.savefig(output_path, dpi=300)
    print(f"Gráfico gerado e salvo com sucesso em:\n{output_path}")
    plt.show()


if __name__ == "__main__":
    # 1. Mapeia a pasta 'resultados' de forma dinâmica usando a estrutura do projeto
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'resultados'))
    
    if not os.path.exists(pasta_resultados):
        print(f"Pasta de resultados não encontrada em: {pasta_resultados}")
        sys.exit(1)
    
    # Se os seus arquivos estiverem dentro de subpastas como 'sensibilidade_100', 
    # basta adicionar a subpasta ao os.path.join abaixo. 
    arquivos_simulacoes = [
        os.path.join(pasta_resultados, "sensibilidade_100/exp_mc_grade_pop_20261014_235206.csv"),
        os.path.join(pasta_resultados, "sensibilidade_200/exp_mc_grade_pop_20261014_235406.csv"),
        os.path.join(pasta_resultados, "sensibilidade_500/exp_mc_grade_pop_20261014_235519.csv")
    ]
    
    # Rótulos para identificar os cenários (100, 200 e 500 réplicas)
    labels_replicas = [100, 200, 500]
    
    # Define o caminho de saída da imagem dentro da pasta resultados
    caminho_imagem = os.path.join(pasta_resultados, "comparativo_estados_caramujos.png")

    # 2. Execução do pipeline
    print("="*60)
    print("INICIANDO COMPARAÇÃO DOS ESTADOS DOS CARAMUJOS (100 vs 200 vs 500)")
    print("="*60)
    
    try:
        df_completo = load_and_process_data(arquivos_simulacoes, labels_replicas)
        plot_caramujo_states(df_completo, output_path=caminho_imagem)
    except Exception as e:
        print(f"Erro ao processar os dados: {e}")