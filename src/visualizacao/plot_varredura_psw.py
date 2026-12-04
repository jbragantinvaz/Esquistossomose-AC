import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from scipy.stats import mannwhitneyu


# ==============================================================================
# CONFIGURAÇÕES VISUAIS (PADRÃO ACADÊMICO / ABNT) E CAMINHOS
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

# Paleta Okabe-Ito (alto contraste e segura para daltonismo)
CORES = {
    "Com Alagamento": "#0072B2",
    "Sem Alagamento": "#D55E00",
}

MARCADORES = {
    "Com Alagamento": "s",
    "Sem Alagamento": "o",
}

PASTA_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PASTA_DADOS = os.path.join(PASTA_RAIZ, "resultados", "varredura_psw")
PASTA_GRAFICOS = os.path.join(PASTA_DADOS, "graficos")


def _fmt_virgula(casas=2):
    return FuncFormatter(lambda val, pos: f"{val:.{casas}f}".replace(".", ","))


def _estilizar_eixo(ax, fmt_x=None, fmt_y=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5, color="#888888")
    if fmt_x is not None:
        ax.xaxis.set_major_formatter(fmt_x)
    if fmt_y is not None:
        ax.yaxis.set_major_formatter(fmt_y)


def _salvar_figura(fig, nome_base):
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)
    caminho_pdf = os.path.join(PASTA_GRAFICOS, f"{nome_base}.pdf")
    caminho_png = os.path.join(PASTA_GRAFICOS, f"{nome_base}.png")
    fig.savefig(caminho_pdf, bbox_inches="tight")
    fig.savefig(caminho_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Salvo: {caminho_pdf}")
    print(f"Salvo: {caminho_png}")


# ==============================================================================
# LEITURA, SELEÇÃO E PREPARAÇÃO DOS DADOS
# ==============================================================================
def listar_csvs_varredura():
    if not os.path.isdir(PASTA_DADOS):
        return []
    arquivos = glob.glob(os.path.join(PASTA_DADOS, "*.csv"))
    return sorted(arquivos, key=os.path.getmtime, reverse=True)


def inferir_rotulo_cenario(caminho_csv):
    nome = os.path.basename(caminho_csv).lower()
    if "com_alag" in nome:
        return "Com Alagamento"
    if "sem_alag" in nome:
        return "Sem Alagamento"
    return os.path.splitext(os.path.basename(caminho_csv))[0]


def selecionar_arquivos_csv(exigir_dois=False):
    arquivos = listar_csvs_varredura()
    if not arquivos:
        print(f"\nNenhum arquivo .csv encontrado em: {PASTA_DADOS}")
        return []

    print(f"\nArquivos disponíveis em resultados/varredura_psw:")
    for idx, arq in enumerate(arquivos, start=1):
        rotulo = inferir_rotulo_cenario(arq)
        print(f"  [{idx}] {os.path.basename(arq)}  ({rotulo})")

    if exigir_dois:
        print("\nSelecione EXATAMENTE 2 arquivos separados por vírgula (ex: 1,2)")
        print("Ou pressione Enter para usar o par mais recente (Com vs. Sem Alagamento).")
    else:
        print("\nSelecione 1 ou mais arquivos separados por vírgula (ex: 1 ou 1,2)")
        print("Ou pressione Enter para usar o par mais recente (Com vs. Sem Alagamento).")

    escolha = input("Arquivo(s): ").strip()

    if not escolha:
        csv_com = next((a for a in arquivos if "com_alag" in os.path.basename(a).lower()), None)
        csv_sem = next((a for a in arquivos if "sem_alag" in os.path.basename(a).lower()), None)
        selecionados = [a for a in (csv_com, csv_sem) if a is not None]

        if exigir_dois and len(selecionados) < 2:
            print("Não foi encontrado um par automático (com_alag e sem_alag). Selecione manualmente.")
            return []
        if not selecionados:
            selecionados = [arquivos[0]]
        return selecionados

    try:
        indices = [int(x.strip()) for x in escolha.split(",") if x.strip()]
        selecionados = []
        for i in indices:
            if 1 <= i <= len(arquivos):
                selecionados.append(arquivos[i - 1])
            else:
                print(f"Índice inválido: {i}")
                return []
    except ValueError:
        print("Entrada inválida. Use apenas números separados por vírgula (ex: 1,2).")
        return []

    if exigir_dois and len(selecionados) != 2:
        print("Esta análise exige exatamente 2 arquivos para comparação.")
        return []

    return selecionados


def _encontrar_linha_cabecalho(caminho_csv):
    with open(caminho_csv, "r", encoding="utf-8") as f:
        for idx, linha in enumerate(f):
            limpa = linha.strip().lstrip('"').lstrip("'")
            if limpa and not limpa.startswith("#"):
                return idx
    return 0


def carregar_cenario(caminho_csv, rotulo=None):
    skip = _encontrar_linha_cabecalho(caminho_csv)
    df = pd.read_csv(caminho_csv, skiprows=skip)
    df["cenario"] = rotulo or inferir_rotulo_cenario(caminho_csv)

    df["prev_humana"] = df["humanos_infectados"] / df["num_pessoas"]
    total_caramujos = (
        df["caramujos_suscetiveis"]
        + df["caramujos_latentes"]
        + df["caramujos_infectados"]
    )
    df["prev_caramujos_inf"] = np.where(
        total_caramujos > 0, df["caramujos_infectados"] / total_caramujos, 0.0
    )
    df["prev_caramujos_lat_inf"] = np.where(
        total_caramujos > 0,
        (df["caramujos_latentes"] + df["caramujos_infectados"]) / total_caramujos,
        0.0,
    )
    df["persistente"] = (df["humanos_infectados"] > 0).astype(int)
    return df


def carregar_selecionados(caminhos):
    dfs = []
    rotulos_usados = {}
    for caminho in caminhos:
        rotulo_base = inferir_rotulo_cenario(caminho)
        if rotulo_base in rotulos_usados:
            rotulos_usados[rotulo_base] += 1
            rotulo = f"{rotulo_base} ({rotulos_usados[rotulo_base]})"
        else:
            rotulos_usados[rotulo_base] = 1
            rotulo = rotulo_base

        print(f"Carregando: {os.path.basename(caminho)} -> [{rotulo}]")
        dfs.append(carregar_cenario(caminho, rotulo))
    return dfs


def resumir_por_psw(df):
    return (
        df.groupby(["cenario", "p_sw"])
        .agg(
            vermes_mediana=("carga_media_vermes", "median"),
            vermes_q25=("carga_media_vermes", lambda x: np.percentile(x, 25)),
            vermes_q75=("carga_media_vermes", lambda x: np.percentile(x, 75)),
            vermes_media=("carga_media_vermes", "mean"),
            vermes_var=("carga_media_vermes", "var"),
            prev_h_mediana=("prev_humana", "median"),
            prev_h_q25=("prev_humana", lambda x: np.percentile(x, 25)),
            prev_h_q75=("prev_humana", lambda x: np.percentile(x, 75)),
            prev_c_mediana=("prev_caramujos_inf", "median"),
            prev_c_q25=("prev_caramujos_inf", lambda x: np.percentile(x, 25)),
            prev_c_q75=("prev_caramujos_inf", lambda x: np.percentile(x, 75)),
            prev_c_lat_inf_mediana=("prev_caramujos_lat_inf", "median"),
            prob_persistencia=("persistente", "mean"),
        )
        .reset_index()
    )


def _obter_paleta(cenarios):
    paleta_padrao = ["#009E73", "#CC79A7", "#56B4E9", "#E69F00", "#000000"]
    mapa = {}
    for idx, cen in enumerate(cenarios):
        mapa[cen] = CORES.get(cen, paleta_padrao[idx % len(paleta_padrao)])
    return mapa


def _obter_marcadores(cenarios):
    marcadores_padrao = ["^", "D", "v", "P", "X"]
    mapa = {}
    for idx, cen in enumerate(cenarios):
        mapa[cen] = MARCADORES.get(cen, marcadores_padrao[idx % len(marcadores_padrao)])
    return mapa


# ==============================================================================
# GRÁFICOS (PADRÃO ACADÊMICO PARA LATEX / ABNT)
# ==============================================================================
def plot_tendencia_e_dispersao(resumo):
    cenarios_unicos = resumo["cenario"].unique()
    paleta = _obter_paleta(cenarios_unicos)
    marcadores = _obter_marcadores(cenarios_unicos)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharex=True)
    metricas = [
        ("vermes", "(a) Carga Média de Vermes", "Vermes / hospedeiro", _fmt_virgula(0)),
        ("prev_h", "(b) Prevalência Humana", "Fração infectada", _fmt_virgula(1)),
        ("prev_c", "(c) Prevalência em Caramujos", "Fração infectada", _fmt_virgula(1)),
    ]

    handles_leg, labels_leg = [], []
    for idx_ax, (ax, (prefixo, titulo, ylabel, fmt_y)) in enumerate(zip(axes, metricas)):
        for cenario, grp in resumo.groupby("cenario"):
            grp = grp.sort_values("p_sw")
            cor = paleta[cenario]
            marc = marcadores[cenario]

            ax.fill_between(
                grp["p_sw"],
                grp[f"{prefixo}_q25"],
                grp[f"{prefixo}_q75"],
                color=cor,
                alpha=0.18,
                linewidth=0,
            )
            linha, = ax.plot(
                grp["p_sw"],
                grp[f"{prefixo}_mediana"],
                marker=marc,
                markersize=3.2,
                linewidth=1.4,
                color=cor,
            )

            if idx_ax == 0:
                handles_leg.append(linha)
                labels_leg.append(f"{cenario} (Mediana e IQR)")

        ax.set_title(titulo, fontweight="bold", pad=8)
        ax.set_xlabel(r"Mobilidade $\it{Small\mathrm{-}World}$ ($p_{sw}$)")
        ax.set_ylabel(ylabel)
        _estilizar_eixo(ax, fmt_x=_fmt_virgula(3), fmt_y=fmt_y)

    fig.legend(
        handles_leg,
        labels_leg,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels_leg),
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="white",
    )
    plt.tight_layout()
    _salvar_figura(fig, "01_tendencia_e_dispersao")


def plot_transicao_fase(resumo):
    cenarios_unicos = resumo["cenario"].unique()
    paleta = _obter_paleta(cenarios_unicos)
    marcadores = _obter_marcadores(cenarios_unicos)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), sharex=True)

    handles_leg, labels_leg = [], []
    for cenario, grp in resumo.groupby("cenario"):
        grp = grp.sort_values("p_sw")
        cor = paleta[cenario]
        marc = marcadores[cenario]

        linha, = ax1.plot(
            grp["p_sw"],
            grp["prob_persistencia"],
            marker=marc,
            markersize=3.2,
            linewidth=1.4,
            color=cor,
        )
        ax2.plot(
            grp["p_sw"],
            grp["vermes_var"].fillna(0),
            marker=marc,
            markersize=3.2,
            linewidth=1.4,
            color=cor,
        )
        handles_leg.append(linha)
        labels_leg.append(cenario)

    ax1.set_title("(a) Probabilidade de Persistência Epidêmica", fontweight="bold", pad=8)
    ax1.set_xlabel(r"Mobilidade $\it{Small\mathrm{-}World}$ ($p_{sw}$)")
    ax1.set_ylabel("Fração de réplicas ativas")
    ax1.set_ylim(-0.05, 1.08)
    ax1.axhline(0.5, color="#666666", linestyle=":", linewidth=1)
    _estilizar_eixo(ax1, fmt_x=_fmt_virgula(3), fmt_y=_fmt_virgula(1))

    ax2.set_title("(b) Variância da Carga de Vermes", fontweight="bold", pad=8)
    ax2.set_xlabel(r"Mobilidade $\it{Small\mathrm{-}World}$ ($p_{sw}$)")
    ax2.set_ylabel("Variância entre réplicas")
    _estilizar_eixo(ax2, fmt_x=_fmt_virgula(3), fmt_y=_fmt_virgula(0))

    fig.legend(
        handles_leg,
        labels_leg,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels_leg),
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="white",
    )
    plt.tight_layout()
    _salvar_figura(fig, "02_transicao_fase_limiar")


def plot_distribuicao_replicas(df_total):
    paleta = _obter_paleta(df_total["cenario"].unique())
    valores_unicos = np.sort(df_total["p_sw"].unique())
    if len(valores_unicos) > 8:
        indices = np.linspace(0, len(valores_unicos) - 1, 8, dtype=int)
        selecionados = valores_unicos[indices]
    else:
        selecionados = valores_unicos

    df_sub = df_total[df_total["p_sw"].isin(selecionados)].copy()
    df_sub["p_sw_str"] = df_sub["p_sw"].map(lambda v: f"{v:.2f}".replace(".", ","))

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    sns.boxplot(
        data=df_sub,
        x="p_sw_str",
        y="carga_media_vermes",
        hue="cenario",
        palette=paleta,
        showfliers=False,
        width=0.6,
        boxprops={"alpha": 0.45, "linewidth": 0.9},
        ax=ax,
    )
    sns.stripplot(
        data=df_sub,
        x="p_sw_str",
        y="carga_media_vermes",
        hue="cenario",
        palette=paleta,
        dodge=True,
        alpha=0.35,
        size=2.8,
        legend=False,
        ax=ax,
    )

    ax.set_xlabel(r"Mobilidade $\it{Small\mathrm{-}World}$ ($p_{sw}$)")
    ax.set_ylabel("Carga média de vermes")
    _estilizar_eixo(ax, fmt_y=_fmt_virgula(0))

    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels),
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="white",
    )
    plt.tight_layout()
    _salvar_figura(fig, "03_distribuicao_replicas")


def plot_acoplamento_humanos_caramujos(resumo):
    cenarios = resumo["cenario"].unique()
    fig, axes = plt.subplots(1, len(cenarios), figsize=(5.4 * len(cenarios), 3.8), sharey=True)
    if len(cenarios) == 1:
        axes = [axes]

    letras = ["(a)", "(b)", "(c)", "(d)"]
    handles_leg, labels_leg = [], []

    for idx_ax, (ax, cenario) in enumerate(zip(axes, cenarios)):
        grp = resumo[resumo["cenario"] == cenario].sort_values("p_sw")
        l1, = ax.plot(
            grp["p_sw"],
            grp["prev_h_mediana"],
            marker="o",
            markersize=3.2,
            linewidth=1.4,
            color="#009E73",
        )
        l2, = ax.plot(
            grp["p_sw"],
            grp["prev_c_lat_inf_mediana"],
            marker="^",
            markersize=3.4,
            linewidth=1.4,
            color="#CC79A7",
        )
        l3, = ax.plot(
            grp["p_sw"],
            grp["prev_c_mediana"],
            marker="s",
            markersize=3.0,
            linewidth=1.4,
            linestyle="--",
            color="#E69F00",
        )

        if idx_ax == 0:
            handles_leg = [l1, l2, l3]
            labels_leg = [
                "Humanos infectados",
                "Caramujos (latentes + infectados)",
                "Caramujos (apenas infectados)",
            ]

        prefixo_letra = letras[idx_ax] if idx_ax < len(letras) else ""
        ax.set_title(f"{prefixo_letra} {cenario}".strip(), fontweight="bold", pad=8)
        ax.set_xlabel(r"Mobilidade $\it{Small\mathrm{-}World}$ ($p_{sw}$)")
        if idx_ax == 0:
            ax.set_ylabel("Fração da população (mediana)")
        ax.set_ylim(-0.02, 1.05)
        _estilizar_eixo(ax, fmt_x=_fmt_virgula(3), fmt_y=_fmt_virgula(1))

    fig.legend(
        handles_leg,
        labels_leg,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        edgecolor="#CCCCCC",
        facecolor="white",
    )
    plt.tight_layout()
    _salvar_figura(fig, "04_acoplamento_humanos_caramujos")


# ==============================================================================
# TESTE ESTATÍSTICO (MANN-WHITNEY U)
# ==============================================================================
def comparar_cenarios_mann_whitney(df_a, df_b):
    os.makedirs(PASTA_GRAFICOS, exist_ok=True)
    rotulo_a = df_a["cenario"].iloc[0]
    rotulo_b = df_b["cenario"].iloc[0]

    psw_comuns = sorted(set(df_a["p_sw"]).intersection(set(df_b["p_sw"])))
    if not psw_comuns:
        print("\nAviso: Não há valores de p_sw em comum entre os cenários para o teste estatístico.")
        return

    registros = []
    for p in psw_comuns:
        v_a = df_a.loc[df_a["p_sw"] == p, "carga_media_vermes"]
        v_b = df_b.loc[df_b["p_sw"] == p, "carga_media_vermes"]

        _, p_val = mannwhitneyu(v_a, v_b, alternative="two-sided")
        registros.append(
            {
                "p_sw": p,
                f"mediana_{rotulo_a}": v_a.median(),
                f"mediana_{rotulo_b}": v_b.median(),
                "diff_mediana": v_a.median() - v_b.median(),
                "p_valor_mann_whitney": p_val,
                "significativo_5pct": p_val < 0.05,
            }
        )

    df_teste = pd.DataFrame(registros)
    caminho_csv = os.path.join(PASTA_GRAFICOS, "teste_mann_whitney.csv")
    df_teste.to_csv(caminho_csv, index=False)

    print(f"\n--- Teste de Mann-Whitney U (Carga Média de Vermes: {rotulo_a} vs. {rotulo_b}) ---")
    print(df_teste.to_string(index=False))
    print(f"\nTabela estatística salva em: {caminho_csv}")


# ==============================================================================
# SUBMENU INTERATIVO
# ==============================================================================
def menu_varredura_psw():
    while True:
        print("\n" + "=" * 60)
        print("  ANÁLISE E GRÁFICOS — VARREDURA DE p_sw")
        print("=" * 60)
        print("  [1] Tendência e Dispersão (Mediana + IQR)")
        print("  [2] Transição de Fase e Limiar Crítico (p_sw*)")
        print("  [3] Distribuição das Réplicas (Boxplot + Stripplot)")
        print("  [4] Acoplamento Humanos vs. Caramujos")
        print("  [5] Teste Estatístico de Mann-Whitney U (2 cenários)")
        print("  [6] Gerar TODOS os gráficos (+ Mann-Whitney se 2 cenários)")
        print("  [0] Voltar")
        print("=" * 60)

        opcao = input("Escolha uma opção: ").strip()
        if opcao == "0":
            break
        if opcao not in {"1", "2", "3", "4", "5", "6"}:
            print("Opção inválida.")
            continue

        exigir_dois = opcao == "5"
        caminhos = selecionar_arquivos_csv(exigir_dois=exigir_dois)
        if not caminhos:
            continue

        dfs = carregar_selecionados(caminhos)
        df_total = pd.concat(dfs, ignore_index=True)
        resumo = resumir_por_psw(df_total)

        if opcao == "1":
            plot_tendencia_e_dispersao(resumo)
        elif opcao == "2":
            plot_transicao_fase(resumo)
        elif opcao == "3":
            plot_distribuicao_replicas(df_total)
        elif opcao == "4":
            plot_acoplamento_humanos_caramujos(resumo)
        elif opcao == "5":
            comparar_cenarios_mann_whitney(dfs[0], dfs[1])
        elif opcao == "6":
            plot_tendencia_e_dispersao(resumo)
            plot_transicao_fase(resumo)
            plot_distribuicao_replicas(df_total)
            plot_acoplamento_humanos_caramujos(resumo)
            if len(dfs) == 2:
                comparar_cenarios_mann_whitney(dfs[0], dfs[1])

        print("\nOperação concluída!")


if __name__ == "__main__":
    menu_varredura_psw()