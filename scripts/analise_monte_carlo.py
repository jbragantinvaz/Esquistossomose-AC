import sys
import os

# Adiciona a pasta raiz ao caminho do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Importa as funções lógicas dos módulos de src/visualizacao
from src.visualizacao.leitor_heatmap import analisar_dados_2d_heatmap
from src.visualizacao.plot_varredura_psw import menu_varredura_psw
from src.visualizacao.heatmap_extincao import gerar_heatmap_extincao
from src.visualizacao.plotar_caramujo import gerar_grafico_caramujos
from src.visualizacao.plotar_humano import gerar_grafico_humanos
from src.visualizacao.compara_replicas import carregar_dados_replicas, comparar_ponto_especifico, comparar_erro_global
from src.visualizacao.plotar_taxa_ataque_linhas import gerar_grafico_linhas_taxa_ataque
from src.visualizacao.boxplot_amostragem_medias import gerar_boxplot_amostragem_medias
from src.visualizacao.plotar_carga_vermes_linhas import gerar_grafico_linhas_carga_vermes

def listar_arquivos_csv_recursivo(pasta_base):
    """Varre recursivamente a pasta base e subpastas procurando arquivos .csv."""
    arquivos_encontrados = []
    for raiz, _, arquivos in os.walk(pasta_base):
        for arq in arquivos:
            if arq.endswith('.csv'):
                caminho_completo = os.path.join(raiz, arq)
                caminho_relativo = os.path.relpath(caminho_completo, pasta_base)
                arquivos_encontrados.append((caminho_relativo, caminho_completo))
    
    arquivos_encontrados.sort(key=lambda x: x[0])
    return arquivos_encontrados

def selecionar_arquivo(arquivos_csv):
    """Exibe os arquivos disponíveis e retorna o caminho completo do escolhido."""
    print("\n================ ARQUIVOS DE RESULTADOS ====================")
    for i, (rel_path, _) in enumerate(arquivos_csv):
        print(f"[{i}] {rel_path}")
        
    try:
        escolha = int(input("\nDigite o número do arquivo desejado: "))
        if 0 <= escolha < len(arquivos_csv):
            return arquivos_csv[escolha][1]
        else:
            print("Escolha inválida.")
            return None
    except ValueError:
        print("Por favor, digite um número válido.")
        return None

if __name__ == "__main__":
    pasta_resultados = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'resultados'))
    
    if not os.path.exists(pasta_resultados):
        print("Pasta 'resultados' não encontrada.")
        sys.exit()

    while True:
        print("\n" + "="*55)
        print("    MENU DE ANÁLISE DE MONTE CARLO E VARREDURAS")
        print("="*55)
        print("[1] Gerar Heatmaps 2D (Varredura Espacial x Populacional)")
        print("[2] Análise de Convergência de Réplicas (100, 200 vs 500)")
        print("[3] Dinâmica Populacional Média de Caramujos")
        print("[4] Dinâmica Epidemiológica Média de Humanos")
        print("[5] Mapa de Probabilidade de Extinção (Fade-out)")
        print("[6] Boxplot das Médias (Amostragem Bootstrap de X Réplicas)")
        print("[7] Gráfico de Linhas: População vs. Taxa de Ataque (por Grade)")
        print("[8] Gráfico de Linhas: População vs. Carga Média de Vermes (por Grade)")
        print("[9] Gráficos e Análise da Varredura de p_sw")
        print("[0] Sair")
        
        opcao = input("\nEscolha o tipo de análise: ").strip()

        if opcao == '0':
            print("Encerrando o analisador.")
            break

        elif opcao == '1':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                analisar_dados_2d_heatmap(caminho)

        elif opcao == '2':
            print("\nBuscando múltiplos experimentos na pasta resultados...")
            dfs = carregar_dados_replicas(pasta_resultados)
            if not dfs:
                print("Nenhum conjunto de réplicas encontrado.")
                continue
                
            df_ref = list(dfs.values())[0]
            grades = sorted(df_ref['tamanho_grade'].unique())
            pops = sorted(df_ref['num_pessoas'].unique())
            
            print(f"\n[Submenu] Comparação de Réplicas")
            print("[A] Analisar Ponto Específico")
            print("[B] Avaliação de Erro Global")
            sub_opcao = input("Opção: ").strip().upper()
            
            if sub_opcao == 'A':
                print(f"Grades disponíveis: {grades}")
                print(f"Populações disponíveis: {pops}")
                try:
                    g = int(input("Tamanho da grade: "))
                    p = int(input("Número de pessoas: "))
                    comparar_ponto_especifico(dfs, g, p)
                except ValueError:
                    print("Valores inválidos.")
            elif sub_opcao == 'B':
                comparar_erro_global(dfs)

        elif opcao == '3':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_grafico_caramujos(caminho)

        elif opcao == '4':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_grafico_humanos(caminho)

        elif opcao == '5':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_heatmap_extincao(caminho)

        elif opcao == '6':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_boxplot_amostragem_medias(caminho)

        elif opcao == '7':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_grafico_linhas_taxa_ataque(caminho)

        elif opcao == '8':
            arquivos = listar_arquivos_csv_recursivo(pasta_resultados)
            if not arquivos:
                print("Nenhum CSV encontrado.")
                continue
            caminho = selecionar_arquivo(arquivos)
            if caminho:
                gerar_grafico_linhas_carga_vermes(caminho)

        elif opcao == "9":
            menu_varredura_psw()
                
        else:
            print("Opção inválida.")