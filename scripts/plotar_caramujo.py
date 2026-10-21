import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python para manter o padrão do projeto
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def listar_arquivos_csv_recursivo(pasta_base):
    """Varre a pasta base procurando arquivos .csv."""
    arquivos_encontrados = []
    for raiz, _, arquivos in os.walk(pasta_base):
        for arq in arquivos:
            if arq.endswith('.csv'):
                caminho_completo = os.path.join(raiz, arq)
                caminho_relativo = os.path.relpath(caminho_completo, pasta_base)
                arquivos_encontrados.append((caminho_relativo, caminho_completo))
    
    arquivos_encontrados.sort(key=lambda x: x[0])
    return arquivos_encontrados

def gerar_grafico_caramujos(caminho_csv):
    """Lê os dados da simulação e plota as curvas dos caramujos."""
    print(f"\nCarregando dados de: {os.path.basename(caminho_csv)}...")
    try:
        # Lê o CSV ignorando as linhas comentadas de metadados
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    # Garante a conversão para tipos numéricos
    colunas_necessarias = ['tamanho_grade', 'num_pessoas', 'caramujos_suscetiveis', 'caramujos_latentes', 'caramujos_infectados']
    for col in colunas_necessarias:
        if col not in df.columns:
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

    # Filtra pela grade escolhida e tira a média das réplicas (Monte Carlo) para cada tamanho de população
    df_filtrado = df[df['tamanho_grade'] == g_escolhida]
    df_media = df_filtrado.groupby('num_pessoas', as_index=False).agg({
        'caramujos_suscetiveis': 'mean',
        'caramujos_latentes': 'mean',
        'caramujos_infectados': 'mean'
    })

    # Construção do gráfico
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    sns.lineplot(data=df_media, x='num_pessoas', y='caramujos_suscetiveis', 
                 label='Suscetíveis (S_s)', color='green', marker='o')
    sns.lineplot(data=df_media, x='num_pessoas', y='caramujos_latentes', 
                 label='Latentes (L_s)', color='orange', marker='s')
    sns.lineplot(data=df_media, x='num_pessoas', y='caramujos_infectados', 
                 label='Infectados (I_s)', color='red', marker='^')

    plt.title(f'Dinâmica Populacional Média de Caramujos por Estado de Infecção\n(Grade Fixada: {int(g_escolhida)}x{int(g_escolhida)})', fontsize=14)
    plt.xlabel('População Humana (num_pessoas)', fontsize=12)
    plt.ylabel('Média de Caramujos', fontsize=12)
    plt.legend(title='Estado do Caramujo', title_fontsize='11', fontsize='10')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'resultados'))
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada. Certifique-se de estar rodando no diretório correto.")
        sys.exit()
        
    arquivos_csv = listar_arquivos_csv_recursivo(pasta_resultados)
    
    if not arquivos_csv:
        print("Nenhum arquivo '.csv' encontrado na pasta 'resultados'.")
    else:
        print("================ ARQUIVOS DE RESULTADOS DISPONÍVEIS ================")
        for i, (rel_path, _) in enumerate(arquivos_csv):
            print(f"[{i}] {rel_path}")
            
        try:
            escolha = int(input("\nDigite o número do arquivo que deseja analisar: "))
            if 0 <= escolha < len(arquivos_csv):
                rel_path, caminho_completo = arquivos_csv[escolha]
                gerar_grafico_caramujos(caminho_completo)
            else:
                print("Escolha inválida.")
        except ValueError:
            print("Por favor, digite um número válido.")