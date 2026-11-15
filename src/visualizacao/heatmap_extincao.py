import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def gerar_heatmap_extincao(caminho_csv):
    """
    Lê o CSV da varredura 2D e gera um Heatmap de Probabilidade de Extinção.
    A extinção é definida quando não há nem humanos nem caramujos infectados no passo final.
    """
    print(f"\nCarregando dados de: {os.path.basename(caminho_csv)}...")
    try:
        df = pd.read_csv(caminho_csv, comment='#')
    except Exception as e:
        print(f"Erro ao ler o arquivo: {e}")
        return

    # Garante a conversão para tipos numéricos
    colunas_necessarias = ['tamanho_grade', 'num_pessoas', 'humanos_infectados', 'caramujos_infectados']
    for col in colunas_necessarias:
        if col not in df.columns:
            print(f"Erro: A coluna obrigatória '{col}' não foi encontrada no CSV.")
            return
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Identifica as réplicas onde o parasita foi completamente extinto
    # (Zero humanos infectados E zero caramujos infectados)
    df['extinto'] = ((df['humanos_infectados'] == 0) & (df['caramujos_infectados'] == 0)).astype(int) * 100

    replicas_por_ponto = df.groupby(['tamanho_grade', 'num_pessoas']).size().max()

    # Calcula a porcentagem de extinção (média da coluna binária x 100)
    df_prob = df.groupby(['tamanho_grade', 'num_pessoas'], as_index=False).agg({
        'extinto': 'mean'
    })

    # Transforma em Matriz 2D
    matriz_extincao = df_prob.pivot(index='tamanho_grade', columns='num_pessoas', values='extinto')
    matriz_extincao = matriz_extincao.sort_index(ascending=False)

    # Plotagem do Heatmap
    sns.set_theme(style="white")
    plt.figure(figsize=(12, 7))

    # Utilizamos o colormap 'Blues', onde azul mais escuro = maior chance de extinção
    sns.heatmap(matriz_extincao, cmap='Blues', annot=True, fmt=".0f", 
                cbar_kws={'label': 'Probabilidade de Extinção (%)'})
    
    plt.title(f"Mapa de Risco: Probabilidade de Extinção da Esquistossomose ({replicas_por_ponto} Réplicas)\n(Zero Infecções Humanas e Vetoriais no Passo Final)", fontsize=14, pad=15)
    plt.xlabel("Número de Pessoas (Densidade Populacional)", fontsize=12)
    plt.ylabel("Tamanho da Grade Espacial", fontsize=12)

    plt.tight_layout()
    plt.show()