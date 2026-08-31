# Importando as bibliotecas necessárias para o nosso "laboratório virtual"
import numpy as np                      # Usado para criar as matrizes (que funcionam como o "tabuleiro" do mapa) e fazer cálculos matemáticos rápidos
import matplotlib.pyplot as plt         # Usado para desenhar os gráficos e o mapa visual
import matplotlib.animation as animation # Usado para criar a animação do tempo passando
#from IPython.display import HTML, display # Usado para exibir a animação se você estiver usando um Jupyter Notebook / Google Colab
import random                           # Usado para gerar números aleatórios (ex: sorteios)

from configuracoes import executar_simulacao, renderizar_animacao

# ==========================================
# EXECUÇÃO DO PROGRAMA
# ==========================================
# Este bloco diz: "Se você rodar este arquivo diretamente, execute os comandos abaixo"
if __name__ == "__main__":

    # O seed garante que os números "aleatórios" serão sempre os mesmos se você rodar o código de novo.
    # É útil para testes científicos, assim você consegue reproduzir o exato mesmo resultado.
    np.random.seed(42)

    # Configurações do tamanho da simulação
    TAMANHO = 60 # O mapa terá 60x60 quadradinhos
    PASSOS = 120 # O tempo terá 120 rodadas

    print("Simulando dinâmica com módulos isolados...")

    # Roda a simulação e guarda os históricos
    historicos = executar_simulacao(tamanho_grade=TAMANHO, passos=PASSOS)

    print("Renderizando a animação...")

    # Passa os históricos para desenhar a animação.
    # O '*historicos' desempacota as 4 variáveis que vieram da simulação automaticamente.
    renderizar_animacao(*historicos, passos=PASSOS, tamanho_grade=TAMANHO)