# Importando as bibliotecas necessárias para o nosso "laboratório virtual"
import numpy as np                      # Usado para criar as matrizes (que funcionam como o "tabuleiro" do mapa) e fazer cálculos matemáticos rápidos
import matplotlib.pyplot as plt         # Usado para desenhar os gráficos e o mapa visual
import matplotlib.animation as animation # Usado para criar a animação do tempo passando
from IPython.display import HTML, display # Usado para exibir a animação se você estiver usando um Jupyter Notebook / Google Colab

from dinamica_rio import criar_leito_rio, atualizar_dinamica_agua
from dinamica_humano import alocar_populacao


# ==========================================
# 4. ORQUESTRADOR DA SIMULAÇÃO
# ==========================================
def executar_simulacao(tamanho_grade=60, passos=120, num_pessoas=150,
                       prob_alagamento=0.08, prob_secagem=0.15):
    """
    Esta é a função "Diretora". Ela chama a criação do mundo, bota as pessoas nele e então
    faz o tempo passar (loop), anotando o que acontece a cada momento para depois fazermos o filme (animação).
    """
    # A chuva dura exatamente metade do tempo total da simulação
    tempo_chuva = passos // 2

    # Prepara o cenário inicial (Ato 1)
    matriz_leito_fixo = criar_leito_rio(tamanho_grade)
    matriz_agua = matriz_leito_fixo.copy()
    matriz_pessoas = alocar_populacao(matriz_leito_fixo, num_pessoas)

    # Essas listas vazias vão servir como "diários" para anotar a história passo a passo
    h_agua = []
    h_pessoas = []
    h_area = []
    h_afetados = []

    # Aqui o tempo começa a passar (Ato 2)
    for passo in range(passos):
        # Manda o módulo da água calcular onde vai ter água neste turno
        matriz_agua = atualizar_dinamica_agua(
            matriz_agua, matriz_leito_fixo, passo, tempo_chuva, prob_alagamento, prob_secagem
        )

        # --- Medição de Impacto (A contabilidade do desastre) ---
        # Conta quantos quadrados totais do mapa estão cobertos por água
        area_alagada = np.sum(matriz_agua)

        # Conta as pessoas afetadas: o segredo aqui é ver se no mesmo quadrado (i, j) a água é igual a 1 E a pessoa é igual a 1
        pessoas_afetadas = np.sum((matriz_agua == 1) & (matriz_pessoas == 1))

        # Salva o resultado deste turno nos diários
        h_area.append(area_alagada)
        h_afetados.append(pessoas_afetadas)
        h_agua.append(matriz_agua.copy())
        h_pessoas.append(matriz_pessoas) # A matriz de pessoas entra igual em todo turno, pois elas não fogem nesta versão

    # Devolve todos os diários preenchidos no final
    return h_agua, h_pessoas, h_area, h_afetados


# ==========================================
# 5. MÓDULO DE RENDERIZAÇÃO E ANIMAÇÃO
# ==========================================
def renderizar_animacao(h_agua, h_pessoas, h_area, h_afetados, passos, tamanho_grade):
    """
    Pega os "diários" preenchidos pelo simulador e transforma isso num vídeo bonito e gráficos de linha.
    """
    # Cria uma janela com dois espaços (1 linha, 2 colunas)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- Configurando o Gráfico da Esquerda (Linhas de evolução) ---
    # Linha da área alagada (Ciano/Azul claro)
    linha_agua, = ax1.plot([], [], color='cyan', linestyle='-', linewidth=2, label='Área Alagada')
    ax1.set_xlim(0, passos) # O eixo X vai do tempo 0 até o final
    ax1.set_ylim(0, max(h_area) * 1.1) # O eixo Y vai até o pico máximo de alagamento + 10% de folga

    # Desenha uma linha vertical cinza para marcar exatamente quando para de chover
    linha_chuva = ax1.axvline(x=passos//2, color='gray', linestyle=':', label='Fim da Chuva')

    ax1.set_title("Evolução do Alagamento e Impacto")
    ax1.set_xlabel("Passos de Tempo")
    ax1.set_ylabel("Células com Água", color='c')
    ax1.tick_params(axis='y', labelcolor='c')
    ax1.grid(True)

    # Como o número de pessoas é pequeno e a área de água é grande, usamos um EIXO Y SECUNDÁRIO (do lado direito)
    # para a curva das pessoas afetadas. Assim o gráfico não fica achatado.
    ax1_twin = ax1.twinx()
    linha_afetados, = ax1_twin.plot([], [], color='red', linestyle='--', linewidth=2, label='Pessoas Afetadas')

    max_afetados = max(h_afetados) if max(h_afetados) > 0 else 10
    ax1_twin.set_ylim(0, max_afetados * 1.1)
    ax1_twin.set_ylabel("Número de Indivíduos Atingidos", color='red')
    ax1_twin.tick_params(axis='y', labelcolor='red')

    # Junta as legendas das linhas que criamos
    linhas = [linha_agua, linha_afetados, linha_chuva]
    labels = [l.get_label() for l in linhas]
    ax1.legend(linhas, labels, loc='upper left')

    # --- Configurando o Gráfico da Direita (Visão de Cima do Mapa) ---
    ax2.set_title("Alagamento sobre População Estática")
    ax2.axis('off') # Esconde os números das bordas

    # Prepara as "camadas" de imagem: Uma camada para água e outra para as pessoas
    imagem_agua = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Blues', vmin=0, vmax=1, alpha=0.6)
    imagem_pessoas = ax2.imshow(np.ma.masked_all((tamanho_grade, tamanho_grade)), cmap='YlOrRd', vmin=0, vmax=1)

    # Esta função é chamada repetidamente para desenhar cada quadro (frame) da animação
    def atualizar_frame(frame):
        # Atualiza as linhas do gráfico da esquerda até o momento atual
        linha_agua.set_data(range(frame + 1), h_area[:frame + 1])
        linha_afetados.set_data(range(frame + 1), h_afetados[:frame + 1])

        # Atualiza a camada de água do quadro atual no mapa da direita
        imagem_agua.set_data(h_agua[frame])

        # Atualiza as pessoas. Usamos 'masked_where' para tornar invisível as áreas onde NÃO tem pessoas
        # (assim a gente consegue ver a água por baixo das pessoas).
        mat_pessoas = h_pessoas[frame]
        imagem_pessoas.set_data(np.ma.masked_where(mat_pessoas == 0, mat_pessoas))

        return linha_agua, linha_afetados, imagem_agua, imagem_pessoas

    # Cria o "motor" da animação juntando tudo
    animacao = animation.FuncAnimation(fig, atualizar_frame, frames=passos, interval=100, blit=True)
    plt.close(fig) # Fecha o gráfico estático para evitar que ele seja impresso duplicado no final
    display(HTML(animacao.to_jshtml())) # Mostra o player de vídeo na tela