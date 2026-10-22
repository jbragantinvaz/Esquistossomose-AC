import sys
import os
# Adiciona a pasta raiz (um nível acima) ao caminho de módulos do Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.configuracoes import executar_simulacao
from src.parametros import PARAMETROS_BASE  # <-- Nova importação
from src.visualizacao.plots import (
    renderizar_animacao, 
    plotar_curva_caramujos, 
    plotar_distribuicao_vermes,
    plotar_curva_humanos
)

# ==============================================================================
# PONTO DE ENTRADA PRINCIPAL (EXECUÇÃO E INTERAÇÃO)
# ==============================================================================
if __name__ == "__main__":
    # Faz uma cópia para o modo interativo
    parametros = PARAMETROS_BASE.copy()
    parametros["modo_varredura"] = False 

    np.random.seed(parametros["seed"])

    print("Iniciando simulação do Autômato Celular Integrado...")
    historico = executar_simulacao(**parametros)

    while True:
        print("\n================ MAPA DE VISUALIZAÇÕES ================")
        print("[0] Sair")
        print("[1] Animação Espacial (Enchente e Infecção)")
        print("[2] Séries Temporais: Populacional dos Caramujos (S_s, L_s, I_s)")
        print("[3] Séries Temporais: Populacional dos Humanos (S_h, I_h)")
        print("[4] Distribuição da Carga de Vermes na População (Agregação)")
        
        opcao = input("Escolha o gráfico desejado: ").strip()

        if opcao == '1':
            salvar = input("Deseja salvar a animação como GIF? (s/n): ").strip().lower()
            if salvar == 's':
                nome_gif = input("Digite o nome do arquivo (ou Pressione Enter para usar 'animacao_espacial.gif'): ").strip()
                if not nome_gif:
                    nome_gif = "animacao_espacial.gif"
                if not nome_gif.endswith('.gif'):
                    nome_gif += '.gif'
                
                renderizar_animacao(historico, salvar_gif=True, nome_arquivo=nome_gif)
            else:
                renderizar_animacao(historico, salvar_gif=False)

        elif opcao == '2':
            plotar_curva_caramujos(historico)
        elif opcao == '3':
            plotar_curva_humanos(historico)
        elif opcao == '4':
            plotar_distribuicao_vermes(historico)
        elif opcao == '0':
            print("Encerrando execução.")
            break
        else:
            print("Opção inválida. Tente novamente.")