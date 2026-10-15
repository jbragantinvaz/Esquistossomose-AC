import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches

def plotar_curva_caramujos(historico):
    """
    Gera o gráfico de linhas temporal do vetor biológico (Caramujos Biomphalaria).
    Exibe a evolução dos compartimentos epidemiológicos S_s, L_s, I_s e total N_s.
    """
    passos = range(len(historico['caramujos_susc']))
    susc = np.array(historico['caramujos_susc'])
    lat = np.array(historico['caramujos_lat'])
    inf = np.array(historico['caramujos_inf'])
    total = susc + lat + inf

    plt.figure(figsize=(10, 5))
    plt.plot(passos, susc, label='Suscetíveis ($S_s$)', color='green', linewidth=2)
    plt.plot(passos, lat, label='Latentes ($L_s$)', color='orange', linewidth=2)
    plt.plot(passos, inf, label='Infectados ($I_s$)', color='red', linewidth=2)
    plt.plot(passos, total, label='População Total ($N_s$)', color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    plt.title('Dinâmica Populacional dos Caramujos Hospedeiros (População Constante)')
    plt.xlabel('Passos de Tempo (Dias)')
    plt.ylabel('População Total de Caramujos')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


def renderizar_animacao(historico, salvar_gif=False, nome_arquivo="animacao_espacial.gif"):
    """
    Renderiza animação em painel duplo:
    - Painel Esquerdo: Curvas temporais de evolução da área alagada x pessoas atingidas.
    - Painel Direito: Representação espacial 2D sobreposta (Água, Cercárias e Humanos).
    - Opção de salvar em formato GIF usando o Pillow.
    """
    tamanho_grade = historico['tamanho_grade']
    h_area = historico['area']
    h_afetados = historico['afetados']
    h_agua = historico['agua']
    h_cercarias = historico['cercarias']
    h_pessoas = historico['pessoas']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Configuração do gráfico temporal (Painel 1)
    ax1.set_title("Evolução Temporal da Enchente")
    ax1.set_xlabel("Passos de Tempo")
    ax1.set_ylabel("Área Alagada (Células)", color='blue')
    linha_agua, = ax1.plot([], [], 'b-', label='Área Alagada')
    ax1.set_xlim(0, len(h_area))
    ax1.set_ylim(0, max(h_area) * 1.1)

    ax1_twin = ax1.twinx()
    ax1_twin.set_ylabel("Pessoas Atingidas", color='red')
    linha_afetados, = ax1_twin.plot([], [], 'r--', label='Pessoas Afetadas')
    ax1_twin.set_ylim(0, max(max(h_afetados), 10) * 1.1)
    
    linhas = [linha_agua, linha_afetados]
    labels = [l.get_label() for l in linhas]
    ax1.legend(linhas, labels, loc='upper left')

    # Configuração da visualização espacial 2D (Painel 2)
    ax2.axis('off')
    imagem_agua = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Blues', vmin=0, vmax=1, alpha=0.5)
    imagem_cercarias = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Purples', vmin=0, vmax=5, alpha=0.6)
    imagem_pessoas = ax2.imshow(np.ma.masked_all((tamanho_grade, tamanho_grade)), cmap='YlOrRd', vmin=0, vmax=1)

    # Legenda do painel 2
    legenda_agua = mpatches.Patch(color='steelblue', alpha=0.5, label='Água (Alagamento)')
    legenda_cercaria = mpatches.Patch(color='indigo', alpha=0.6, label='Cercárias (Infecção)')
    legenda_pessoa = mpatches.Patch(color='darkred', label='Pessoas / Casas')
    ax2.legend(handles=[legenda_agua, legenda_cercaria, legenda_pessoa], loc='upper right', bbox_to_anchor=(1.05, 1.0))

    # Função interna para atualizar cada quadro (frame) da animação
    def atualizar_frame(frame):
        linha_agua.set_data(range(frame + 1), h_area[:frame + 1])
        linha_afetados.set_data(range(frame + 1), h_afetados[:frame + 1])
        
        imagem_agua.set_data(h_agua[frame])
        
        mat_cerc = h_cercarias[frame]
        imagem_cercarias.set_data(np.ma.masked_where(mat_cerc < 0.01, mat_cerc))
        
        mat_pessoas = h_pessoas[frame]
        imagem_pessoas.set_data(np.ma.masked_where(mat_pessoas == 0, mat_pessoas))

        return linha_agua, linha_afetados, imagem_agua, imagem_cercarias, imagem_pessoas

    # Criação do objeto de animação
    anim = animation.FuncAnimation(fig, atualizar_frame, frames=len(h_area), interval=100, blit=True)

    # ==========================================================================
    # USO DO PILLOW PARA SALVAR O GIF
    # ==========================================================================
    if salvar_gif:
        print(f"Gerando e salvando GIF em '{nome_arquivo}'... Por favor, aguarde.")
        # writer='pillow' faz o Matplotlib usar o Pillow para renderizar o GIF frame a frame
        anim.save(nome_arquivo, writer='pillow', fps=10, dpi=120)
        print(f"GIF salvo com sucesso em '{nome_arquivo}'!")

    plt.tight_layout()
    plt.show()


def plotar_distribuicao_vermes(historico):
    """
    Exibe o histograma da carga de vermes final na população humana.
    Calcula a média e variância para diagnosticar o fenômeno de agregação parasitária (sobredispersão).
    """
    if 'carga_vermes_final' not in historico:
        print("Dados de carga de vermes não encontrados no histórico.")
        return

    carga = historico['carga_vermes_final']
    
    # Cálculo das métricas estatísticas essenciais
    media = np.mean(carga)
    variancia = np.var(carga)
    
    plt.figure(figsize=(9, 5))
    
    # Ajuste dos intervalos (bins) para dados discretos de contagem de vermes
    max_vermes = max(carga) if len(carga) > 0 else 0
    bins = np.arange(0, max_vermes + 2) - 0.5 
    
    plt.hist(carga, bins=bins, color='purple', edgecolor='black', alpha=0.75)
    
    plt.title('Distribuição da Carga de Vermes na População Humana\n(Agregação Parasitária)')
    plt.xlabel('Número Total de Vermes no Hospedeiro (Carga Parasitária)')
    plt.ylabel('Frequência (Número de Pessoas)')
    
    # Caixa informativa contendo Média, Variância e verificação de Agregação (Variância > Média)
    info_text = f"Média: {media:.2f}\nVariância: {variancia:.2f}\n"
    if variancia > media:
        info_text += "(Distribuição Agregada / Sobredispersa)"
    else:
        info_text += "(Distribuição Não-Agregada)"
        
    plt.text(0.95, 0.95, info_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


def plotar_curva_humanos(historico):
    """
    Gera o gráfico de linhas temporal da população humana.
    Exibe a evolução dos compartimentos epidemiológicos S_h e I_h.
    """
    if 'humanos_susc' not in historico or 'humanos_inf' not in historico:
        print("Dados temporais humanos ausentes. Atualize 'configuracoes_9.py'.")
        return

    passos = range(len(historico['humanos_susc']))
    susc = np.array(historico['humanos_susc'])
    inf = np.array(historico['humanos_inf'])
    total = susc + inf

    plt.figure(figsize=(10, 5))
    plt.plot(passos, susc, label='Suscetíveis ($S_h$)', color='green', linewidth=2)
    plt.plot(passos, inf, label='Infectados ($I_h$)', color='red', linewidth=2)
    plt.plot(passos, total, label='População Total ($N_h$)', color='black', linestyle='--', linewidth=1.5, alpha=0.7)

    plt.title('Dinâmica Populacional dos Humanos Hospedeiros (População Constante)')
    plt.xlabel('Passos de Tempo (Dias)')
    plt.ylabel('População Total de Humanos')
    plt.legend(loc='center right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()