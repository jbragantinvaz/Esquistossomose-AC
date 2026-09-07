import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def plotar_curva_caramujos(historico):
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

def renderizar_animacao(historico):
    tamanho_grade = historico['tamanho_grade']
    h_area = historico['area']
    h_afetados = historico['afetados']
    h_agua = historico['agua']
    h_cercarias = historico['cercarias']
    h_pessoas = historico['pessoas']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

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

    ax2.axis('off')
    imagem_agua = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Blues', vmin=0, vmax=1, alpha=0.5)
    imagem_cercarias = ax2.imshow(np.zeros((tamanho_grade, tamanho_grade)), cmap='Purples', vmin=0, vmax=5, alpha=0.6)
    imagem_pessoas = ax2.imshow(np.ma.masked_all((tamanho_grade, tamanho_grade)), cmap='YlOrRd', vmin=0, vmax=1)

    def atualizar_frame(frame):
        linha_agua.set_data(range(frame + 1), h_area[:frame + 1])
        linha_afetados.set_data(range(frame + 1), h_afetados[:frame + 1])
        
        imagem_agua.set_data(h_agua[frame])
        
        mat_cerc = h_cercarias[frame]
        imagem_cercarias.set_data(np.ma.masked_where(mat_cerc < 0.01, mat_cerc))
        
        mat_pessoas = h_pessoas[frame]
        imagem_pessoas.set_data(np.ma.masked_where(mat_pessoas == 0, mat_pessoas))

        return linha_agua, linha_afetados, imagem_agua, imagem_cercarias, imagem_pessoas

    _ = animation.FuncAnimation(fig, atualizar_frame, frames=len(h_area), interval=100, blit=True)
    plt.tight_layout()
    plt.show()