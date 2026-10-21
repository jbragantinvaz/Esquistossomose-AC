import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def gerar_grafico_humanos(caminho_csv):
    """Lê os dados da simulação e plota as curvas epidemiológicas dos humanos."""
    print(f"\nCarregando dados de: {os.path.basename(caminho_csv)}...")
    try:
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    # Garante a conversão para tipos numéricos
    colunas_necessarias = ['tamanho_grade', 'num_pessoas', 'humanos_suscetiveis', 'humanos_infectados']
    for col in colunas_necessarias:
        if col not in df.columns:
            # Caso o nome da coluna no seu CSV seja ligeiramente diferente (ex: humanos_susc)
            # tenta fazer o fallback, senão exibe erro
            if col == 'humanos_suscetiveis' and 'humanos_susc' in df.columns:
                df.rename(columns={'humanos_susc': 'humanos_suscetiveis'}, inplace=True)
            elif col == 'humanos_infectados' and 'humanos_inf' in df.columns:
                df.rename(columns={'humanos_inf': 'humanos_infectados'}, inplace=True)
            else:
                print(f"Erro: A coluna obrigatória '{col}' não foi encontrada no CSV.")
                return
                
        df[col] = pd.to_numeric(df[col], errors='coerce')

    grades_disponiveis = sorted(df['tamanho_grade'].dropna().unique())
    
    if not grades_disponiveis:
        print("Nenhum dado válido de 'tamanho_grade' encontrado.")
        return

    print(f"\nGrades espaciais disponíveis no arquivo: {grades_disponiveis}")
    try:
        g_escolhida = float(input("Digite o tamanho da grade desejado para fixar a capacidade do ambiente (ex: 60): "))
        if g_escolhida not in grades_disponiveis:
            print("Valor de grade não existe nos dados. Usando a menor grade disponível.")
            g_escolhida = grades_disponiveis[0]
    except ValueError:
        g_escolhida = grades_disponiveis[0]
        print(f"Entrada inválida. Usando a grade padrão: {g_escolhida}")

    # Filtra pela grade e calcula a média do Monte Carlo
    df_filtrado = df[df['tamanho_grade'] == g_escolhida]
    df_media = df_filtrado.groupby('num_pessoas', as_index=False).agg({
        'humanos_suscetiveis': 'mean',
        'humanos_infectados': 'mean'
    })

    # Gráfico
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    sns.lineplot(data=df_media, x='num_pessoas', y='humanos_suscetiveis', 
                 label='Suscetíveis', color='blue', marker='o')
    sns.lineplot(data=df_media, x='num_pessoas', y='humanos_infectados', 
                 label='Infectados', color='red', marker='X')

    plt.title(f'Dinâmica Epidemiológica Média de Humanos\n(Grade Fixada: {int(g_escolhida)}x{int(g_escolhida)})', fontsize=14)
    plt.xlabel('População Humana Total (num_pessoas)', fontsize=12)
    plt.ylabel('Média de Pessoas', fontsize=12)
    plt.legend(title='Estado do Humano', title_fontsize='11', fontsize='10')
    plt.tight_layout()
    plt.show()