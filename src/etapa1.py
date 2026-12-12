# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 1: auditoria, elegibilidade, conferência e figuras
"""Etapa 1 — Os dados contam a história que pensamos?

Executada por ``run_all.py`` (sem rede), a partir dos dados congelados:

    python run_all.py           # ou, isoladamente: python -m src.etapa1

Saídas:

* ``results/e1_auditoria.csv`` — por município: semanas esperadas e
  observadas, lacunas, duplicatas, transições válidas, semanas em cada nível,
  versões do modelo, população do Censo 2022 e elegibilidade;
* ``results/tabelas/e1_escolha_municipio.csv`` — critérios de elegibilidade
  de Serra e do município escolhido;
* ``results/tabelas/e1_canal2_sorteio.csv`` e ``e1_canal2_conferencia.csv`` —
  10 semanas sorteadas (``default_rng(2026)``) por município e a comparação
  com o nível lido na página do InfoDengue (Canal 2);
* ``results/tabelas/e1_canal3_serra_anual.csv`` e ``e1_canal3_conferencia.csv``
  — totais anuais de Serra na API e a comparação com o boletim da Sesa (Canal 3);
* ``results/tabelas/e1_fracao_nivel_ge3.csv`` — fração de semanas com nível
  >= 3 por município e ano (dados do mapa de calor);
* ``results/tabelas/e1_versoes_modelo.csv`` e ``e1_nivel_x_indicadores.csv``
  — apoio à interpretação (versões do modelo; nível × indicadores do InfoDengue);
* ``results/tabelas/e1_duplicatas_descartadas.csv``;
* ``results/tabelas/verificacao_e1.csv`` — verificações obrigatórias com dois
  ou três caminhos e a discrepância de cada uma;
* ``results/figuras/e1_serra_niveis.{pdf,png}`` e
  ``results/figuras/e1_mapa_calor_nivel_ge3.{pdf,png}``.

Conferência manual (Canais 2 e 3): os registros do autor ficam em
``data/conferencia/`` (entradas; ``run_all.py`` nunca escreve em ``data/``).
Os modelos vazios são criados uma vez com::

    python -m src.etapa1 --criar-modelos-conferencia

O modelo do Canal 2 **não** mostra o nível congelado (conferência às cegas).
Enquanto não forem preenchidos, as tabelas de conferência saem com
``pendente``; a etapa não falha.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib

matplotlib.use("Agg")  # sem janela: run_all roda sem display

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if __package__ in (None, ""):  # execução como script: python src/etapa1.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import markov as ref  # noqa: E402

MIN_SEMANAS_NIVEL = 5     # elegibilidade: >= 5 semanas em cada nível
MIN_TRANSICOES = 400      # elegibilidade: >= 400 transições válidas
N_SORTEIO = 10            # Canal 2: semanas sorteadas por município
NIVEL_ALTO = 3            # mapa de calor: fração de semanas com nível >= 3
ROTULOS_NIVEL = {1: "1 verde", 2: "2 amarelo", 3: "3 laranja", 4: "4 vermelho"}
PAPEL = {comum.GEOCODE_SERRA: "comum", comum.GEOCODE_ESCOLHIDO: "escolhido"}
ORDEM_SORTEIO = (comum.GEOCODE_SERRA, comum.GEOCODE_ESCOLHIDO)

COLUNAS_CANAL2_MODELO = ("geocode", "municipio", "SE", "data_iniSE", "nivel_pagina", "data_consulta", "observacao")
COLUNAS_CANAL3_MODELO = ("ano", "total_boletim", "definicao_boletim", "documento", "url", "pagina_ou_tabela",
                         "data_consulta", "observacao")


# ------------------------------------------------------------ contagens

def trechos(posicoes: np.ndarray) -> int:
    """Nº de trechos maximais de inteiros consecutivos em um vetor estritamente crescente."""
    posicoes = np.asarray(posicoes)
    return 0 if posicoes.size == 0 else 1 + int(np.count_nonzero(np.diff(posicoes) != 1))


def transicoes_por_trechos(ordinal: np.ndarray, nivel: np.ndarray) -> int:
    """Terceiro caminho para o nº de transições válidas (Eq. E1.5).

    Restrita às semanas com nível, a série se parte em trechos de semanas
    consecutivas; um trecho de comprimento L tem L − 1 transições válidas, logo
    N = (nº de semanas com nível) − (nº de trechos).
    """
    pos = np.asarray(ordinal)[np.asarray(nivel) >= 1]
    return int(pos.size - trechos(pos))


def lacunas(ordinal: np.ndarray, n_calendario: int) -> tuple[int, int]:
    """(nº de SE do calendário ausentes, nº de trechos de semanas ausentes)."""
    falta = np.setdiff1d(np.arange(n_calendario), np.asarray(ordinal))
    return int(falta.size), trechos(falta)


def contabilidade_pares(ordinal: np.ndarray, nivel: np.ndarray) -> dict[str, int]:
    """Classifica cada par de linhas adjacentes do arquivo (já ordenado).

    Todo par é exatamente um de: separado por lacuna (ordinais não
    consecutivos); consecutivo com algum nível ausente; transição válida.
    """
    o, lv = np.asarray(ordinal), np.asarray(nivel)
    consecutivo = np.diff(o) == 1
    com_nivel = (lv[:-1] >= 1) & (lv[1:] >= 1)
    return {"pares": int(max(o.size - 1, 0)),
            "lacuna": int(np.count_nonzero(~consecutivo)),
            "sem_nivel": int(np.count_nonzero(consecutivo & ~com_nivel)),
            "validos": int(np.count_nonzero(consecutivo & com_nivel))}


# ------------------------------------------------------------ auditoria

def _verificacao(verificacao: str, escopo: object, caminho_1: str, caminho_2: str, valor_1: object,
                 valor_2: object, tolerancia: float = 0.0) -> dict[str, object]:
    if isinstance(valor_1, (int, float, np.integer, np.floating)) and isinstance(valor_2, (int, float, np.integer, np.floating)):
        disc = abs(float(valor_1) - float(valor_2))
    else:
        disc = 0.0 if valor_1 == valor_2 else 1.0
    return {"verificacao": verificacao, "escopo": escopo, "caminho_1": caminho_1, "caminho_2": caminho_2,
            "valor_1": valor_1, "valor_2": valor_2, "discrepancia": disc, "tolerancia": tolerancia,
            "aprovado": "sim" if disc <= tolerancia else "nao"}


def auditar_serie(serie: comum.Serie, n_calendario: int, populacao: int | None,
                  sha_manifesto: str, sha_arquivo: str) -> tuple[dict[str, object], np.ndarray, list[dict[str, object]]]:
    """Linha de ``e1_auditoria.csv``, matriz de contagens (caminho C) e verificações de um município."""
    df = serie.dados
    ordinal = df["ordinal"].to_numpy(np.int64)
    nivel = df["nivel"].to_numpy(np.int64)
    C_c, n_c = cbind.count_transitions(nivel, ordinal)
    C_np, n_np = ref.contar_transicoes(nivel, ordinal)
    n_trechos = transicoes_por_trechos(ordinal, nivel)
    pares = contabilidade_pares(ordinal, nivel)
    ausentes, trechos_lacuna = lacunas(ordinal, n_calendario)
    por_nivel = {k: int(np.count_nonzero(nivel == k)) for k in comum.NIVEIS}
    sem_nivel = int(np.count_nonzero(nivel == 0))
    versoes = sorted(df["versao_modelo"].unique())
    elegivel = min(por_nivel.values()) >= MIN_SEMANAS_NIVEL and n_c >= MIN_TRANSICOES
    linha = {
        "geocode": serie.geocode, "municipio": serie.municipio, "papel": PAPEL.get(serie.geocode, ""),
        "populacao_censo2022": populacao,
        "semanas_esperadas": n_calendario, "semanas_observadas": len(df),
        "semanas_ausentes": ausentes, "trechos_de_lacuna": trechos_lacuna,
        "linhas_recebidas": serie.linhas_recebidas, "duplicatas_descartadas": len(serie.descartadas),
        "semanas_sem_nivel": sem_nivel,
        **{f"semanas_nivel_{k}": por_nivel[k] for k in comum.NIVEIS},
        "transicoes_validas": n_c,
        "versoes_modelo": len(versoes), "versao_modelo_min": versoes[0], "versao_modelo_max": versoes[-1],
        "elegivel": "sim" if elegivel else "nao",
    }
    g = serie.geocode
    verif = [
        _verificacao("SHA-256 do arquivo = manifesto", g, "manifesto", "arquivo", sha_manifesto, sha_arquivo),
        _verificacao("soma das semanas por nível (1-4 e sem nível) = semanas observadas", g,
                     "soma dos níveis", "semanas observadas", sum(por_nivel.values()) + sem_nivel, len(df)),
        _verificacao("transições válidas", g, "C mk_count_transitions", "numpy markov.contar_transicoes", n_c, n_np),
        _verificacao("transições válidas", g, "C mk_count_transitions",
                     "semanas com nível - nº de trechos (E1.5)", n_c, n_trechos),
        _verificacao("matriz de contagens: max |C_C - C_numpy|", g, "C mk_count_transitions",
                     "numpy markov.contar_transicoes", float(np.max(np.abs(C_c - C_np))), 0.0),
        _verificacao("soma de C = transições válidas", g, "soma de C (C)", "transições válidas (C)",
                     float(C_c.sum()), n_c),
        _verificacao("pares adjacentes: válidos + lacuna + sem nível = observadas - 1", g,
                     "classificação dos pares", "semanas observadas - 1",
                     pares["validos"] + pares["lacuna"] + pares["sem_nivel"], max(len(df) - 1, 0)),
        _verificacao("nenhuma transição atravessa lacuna: contadas = pares consecutivos com nível", g,
                     "C mk_count_transitions", "pares consecutivos com nível", n_c, pares["validos"]),
    ]
    return linha, C_c, verif


def escolha_municipio(auditoria: pd.DataFrame) -> pd.DataFrame:
    """Critérios de elegibilidade (Seção 5) para Serra e o município escolhido."""
    linhas = []
    for geo in ORDEM_SORTEIO:
        a = auditoria.loc[auditoria["geocode"] == geo].iloc[0]
        for k in comum.NIVEIS:
            v = int(a[f"semanas_nivel_{k}"])
            linhas.append({"geocode": geo, "municipio": a["municipio"], "papel": a["papel"],
                           "criterio": f"semanas no nível {ROTULOS_NIVEL[k]}", "valor": v,
                           "limiar_minimo": MIN_SEMANAS_NIVEL, "atende": "sim" if v >= MIN_SEMANAS_NIVEL else "nao"})
        v = int(a["transicoes_validas"])
        linhas.append({"geocode": geo, "municipio": a["municipio"], "papel": a["papel"],
                       "criterio": "transições válidas", "valor": v, "limiar_minimo": MIN_TRANSICOES,
                       "atende": "sim" if v >= MIN_TRANSICOES else "nao"})
    return pd.DataFrame(linhas)


# ------------------------------------------------------------ Canal 2

def sortear_canal2(series: Mapping[int, comum.Serie]) -> pd.DataFrame:
    """Sorteia N_SORTEIO semanas com nível por município, com ``default_rng(2026)``.

    Um único gerador, usado na ordem fixa :data:`ORDEM_SORTEIO` (Serra, depois
    o escolhido), sem reposição; as semanas saem em ordem cronológica.
    """
    rng = np.random.default_rng(comum.SEMENTE)
    linhas = []
    for geo in ORDEM_SORTEIO:
        s = series[geo]
        com_nivel = s.dados.loc[s.dados["nivel"] >= 1].reset_index(drop=True)
        idx = np.sort(rng.choice(len(com_nivel), size=N_SORTEIO, replace=False))
        for _, r in com_nivel.iloc[idx].iterrows():
            linhas.append({"geocode": geo, "municipio": s.municipio, "SE": int(r["SE"]),
                           "data_iniSE": r["data_iniSE"], "nivel_congelado": int(r["nivel"]),
                           "versao_modelo": r["versao_modelo"]})
    return pd.DataFrame(linhas)


def conferir_canal2(sorteio: pd.DataFrame, registro: Path) -> pd.DataFrame:
    """Junta o sorteio ao registro manual do autor (nível lido na página do InfoDengue).

    Raises:
        ValueError: se as semanas registradas diferem das sorteadas (a amostra
            não pode ser trocada) ou se um nível lido não está em 1..4.
    """
    saida = sorteio.copy()
    saida["nivel_pagina"] = ""
    saida["data_consulta"] = ""
    saida["observacao"] = ""
    if not registro.is_file():
        saida["confere"] = "pendente"
        return saida
    reg = pd.read_csv(registro, dtype=str, keep_default_na=False)
    chave_reg = set(zip(reg["geocode"].astype(int), reg["SE"].astype(int)))
    chave_sort = set(zip(sorteio["geocode"], sorteio["SE"]))
    if chave_reg != chave_sort:
        raise ValueError(f"{registro}: semanas registradas diferem das sorteadas "
                         f"(faltam {sorted(chave_sort - chave_reg)}, sobram {sorted(chave_reg - chave_sort)})")
    lido = {(int(r["geocode"]), int(r["SE"])): r for _, r in reg.iterrows()}
    confere = []
    for i, r in saida.iterrows():
        x = lido[(r["geocode"], r["SE"])]
        nivel = x["nivel_pagina"].strip()
        if nivel and nivel not in {str(k) for k in comum.NIVEIS}:
            raise ValueError(f"{registro}: nivel_pagina {nivel!r} fora de 1..4 (SE {r['SE']})")
        saida.at[i, "nivel_pagina"] = nivel
        saida.at[i, "data_consulta"] = x["data_consulta"].strip()
        saida.at[i, "observacao"] = x["observacao"].strip()
        confere.append("pendente" if not nivel else ("sim" if int(nivel) == r["nivel_congelado"] else "nao"))
    saida["confere"] = confere
    return saida


# ------------------------------------------------------------ Canal 3

def anual(serie: comum.Serie) -> pd.DataFrame:
    """Totais por ano epidemiológico: casos notificados e casos prováveis (``casprov``)."""
    df = serie.dados.assign(ano=serie.dados["SE"] // 100)
    g = df.groupby("ano")
    return pd.DataFrame({
        "geocode": serie.geocode, "municipio": serie.municipio,
        "semanas": g.size(), "casos_notificados_api": g["casos"].sum(min_count=1),
        "casos_provaveis_api": g["casprov"].sum(min_count=1),
        "semanas_com_casprov": g["casprov"].count(),
    }).reset_index()


def conferir_canal3(anual_serra: pd.DataFrame, registro: Path) -> pd.DataFrame:
    """Compara os totais anuais da API com os do boletim da Sesa registrados pelo autor."""
    colunas = ["ano", "casos_notificados_api", "casos_provaveis_api", "total_boletim", "definicao_boletim",
               "razao_notificados_boletim", "razao_provaveis_boletim", "documento", "url", "pagina_ou_tabela",
               "data_consulta", "observacao", "situacao"]
    reg = (pd.read_csv(registro, dtype=str, keep_default_na=False) if registro.is_file()
           else pd.DataFrame(columns=COLUNAS_CANAL3_MODELO))
    reg = reg[(reg["ano"].str.strip() != "") & (reg["total_boletim"].str.strip() != "")]
    if reg.empty:
        return pd.DataFrame([{**{c: "" for c in colunas}, "situacao": "pendente"}], columns=colunas)
    linhas = []
    for _, r in reg.iterrows():
        bruto = r["total_boletim"].strip().replace(" ", "")
        # Inteiro puro (21345) ou com ponto de milhar bem formado (21.345); "1600.5" é recusado,
        # para que um decimal nunca seja lido como milhar.
        if not re.fullmatch(r"\d+|\d{1,3}(?:\.\d{3})+", bruto):
            raise ValueError(f"{registro}: total_boletim {r['total_boletim']!r} não é um inteiro")
        ano, total = int(r["ano"]), float(bruto.replace(".", ""))
        api = anual_serra.loc[anual_serra["ano"] == ano]
        if api.empty:
            raise ValueError(f"{registro}: ano {ano} fora do período {comum.ANO_INICIO}-{comum.ANO_FIM}")
        notif, prov = float(api["casos_notificados_api"].iloc[0]), float(api["casos_provaveis_api"].iloc[0])
        linhas.append({"ano": ano, "casos_notificados_api": notif, "casos_provaveis_api": prov,
                       "total_boletim": total, "definicao_boletim": r["definicao_boletim"],
                       "razao_notificados_boletim": notif / total, "razao_provaveis_boletim": prov / total,
                       "documento": r["documento"], "url": r["url"], "pagina_ou_tabela": r["pagina_ou_tabela"],
                       "data_consulta": r["data_consulta"], "observacao": r["observacao"], "situacao": "registrado"})
    return pd.DataFrame(linhas, columns=colunas)


def criar_modelos_conferencia(series: Mapping[int, comum.Serie], destino: Path = comum.DIR_CONFERENCIA) -> list[Path]:
    """Cria os modelos vazios dos Canais 2 e 3 em ``data/conferencia/`` (nunca sobrescreve)."""
    destino.mkdir(parents=True, exist_ok=True)
    criados = []
    c2 = destino / "canal2_infodengue.csv"
    if not c2.exists():
        s = sortear_canal2(series)
        modelo = s[["geocode", "municipio", "SE", "data_iniSE"]].assign(nivel_pagina="", data_consulta="", observacao="")
        modelo.to_csv(c2, index=False, lineterminator="\n")
        criados.append(c2)
    c3 = destino / "canal3_sesa.csv"
    if not c3.exists():
        pd.DataFrame([{c: "" for c in COLUNAS_CANAL3_MODELO}]).to_csv(c3, index=False, lineterminator="\n")
        criados.append(c3)
    return criados


# ------------------------------------------------------------ tabelas de apoio

def fracao_nivel_alto(series: Mapping[int, comum.Serie]) -> pd.DataFrame:
    """f(m, a) = #{semanas de a com nível >= 3} / #{semanas de a com nível} (Eq. E1.6)."""
    anos = list(range(comum.ANO_INICIO, comum.ANO_FIM + 1))
    linhas = []
    for geo, s in series.items():
        df = s.dados.loc[s.dados["nivel"] >= 1]
        ano = df["SE"] // 100
        alto = (df["nivel"] >= NIVEL_ALTO).groupby(ano).mean()
        linhas.append({"geocode": geo, "municipio": s.municipio, **{str(a): alto.get(a, np.nan) for a in anos}})
    return pd.DataFrame(linhas)


def versoes_modelo(series: Mapping[int, comum.Serie]) -> pd.DataFrame:
    """Para cada ``versao_modelo``: nº de municípios, de linhas e faixa de SE calculadas com ela."""
    df = pd.concat([s.dados.assign(geocode=g) for g, s in series.items()], ignore_index=True)
    g = df.groupby("versao_modelo")
    return pd.DataFrame({"municipios": g["geocode"].nunique(), "linhas": g.size(),
                         "se_min": g["SE"].min(), "se_max": g["SE"].max()}).reset_index()


def nivel_x_indicadores(series: Mapping[int, comum.Serie]) -> pd.DataFrame:
    """Tabelas cruzadas nível × ``receptivo``, ``transmissao`` e ``nivel_inc`` (todos os municípios)."""
    df = pd.concat([s.dados for s in series.values()], ignore_index=True)
    blocos = []
    for ind in ("receptivo", "transmissao", "nivel_inc"):
        tab = pd.crosstab(df[ind].replace("", "vazio"), df["nivel"])
        tab = tab.reindex(columns=[0, *comum.NIVEIS], fill_value=0)
        tab.columns = ["sem_nivel", *[f"nivel_{k}" for k in comum.NIVEIS]]
        tab["total"] = tab.sum(axis=1)
        blocos.append(tab.reset_index(names="valor").assign(indicador=ind))
    saida = pd.concat(blocos, ignore_index=True)
    return saida[["indicador", "valor", "sem_nivel", *[f"nivel_{k}" for k in comum.NIVEIS], "total"]]


# ------------------------------------------------------------ figuras

ESTILO = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
}


def salvar_figura(fig: plt.Figure, base: Path) -> list[Path]:
    """Grava ``base.pdf`` e ``base.png`` (300 dpi) sem data de criação (arquivos reprodutíveis)."""
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = base.with_suffix(".pdf"), base.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]


def _inicios_de_ano() -> tuple[list[pd.Timestamp], list[str]]:
    anos = range(comum.ANO_INICIO, comum.ANO_FIM + 2)
    return [pd.Timestamp(comum.inicio_ano_epidemiologico(a)) for a in anos], [str(a) for a in anos]


def figura_niveis(serie: comum.Serie, base: Path) -> list[Path]:
    """Sequência semanal de níveis (degraus pretos sobre área cinza); lacunas interrompem a linha."""
    cal = comum.calendario_se()
    datas = pd.DatetimeIndex([pd.Timestamp(d) for d in cal.values()])
    y = np.full(len(cal), np.nan)
    df = serie.dados.loc[serie.dados["nivel"] >= 1]
    y[df["ordinal"].to_numpy()] = df["nivel"].to_numpy()
    x = datas.append(pd.DatetimeIndex([datas[-1] + pd.Timedelta(days=7)]))  # fecha o último degrau
    y = np.append(y, y[-1])
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(6.3, 2.3))
        for k in comum.NIVEIS:
            ax.axhline(k, color="0.88", linewidth=0.4, zorder=0)
        inicios, rotulos = _inicios_de_ano()
        for t in inicios:
            ax.axvline(t, color="0.92", linewidth=0.4, zorder=0)
        ax.fill_between(x, 1, y, step="post", where=~np.isnan(y), color="0.80", linewidth=0, zorder=1)
        ax.step(x, y, where="post", color="black", linewidth=0.6, zorder=2)
        ax.set_yticks(list(comum.NIVEIS), [ROTULOS_NIVEL[k] for k in comum.NIVEIS])
        ax.set_ylim(0.75, 4.25)
        meio = [a + (b - a) / 2 for a, b in zip(inicios[:-1], inicios[1:])]
        ax.set_xticks(meio, rotulos[:-1])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("Ano epidemiológico")
        ax.set_ylabel("Nível de alerta")
        return salvar_figura(fig, base)


def figura_mapa_calor(fracoes: pd.DataFrame, destaque: Iterable[int], base: Path) -> list[Path]:
    """Mapa de calor município × ano da fração de semanas com nível >= 3 (escala de cinza)."""
    tab = fracoes.assign(_ordem=fracoes["municipio"].map(comum.normalizar_nome)).sort_values("_ordem")
    anos = [c for c in fracoes.columns if c.isdigit()]
    M = tab[anos].to_numpy(dtype=float)
    destaque = set(destaque)
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(6.3, 9.4))
        im = ax.imshow(np.nan_to_num(M, nan=0.0), cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto",
                       interpolation="nearest")
        for i, j in zip(*np.where(np.isnan(M))):  # ano sem semanas com nível: marcado, não pintado de 0
            ax.text(j, i, "×", ha="center", va="center", fontsize=5)
        ax.set_xticks(range(len(anos)), anos)
        ax.set_yticks(range(len(tab)), tab["municipio"])
        ax.tick_params(axis="y", labelsize=5.5, length=0)
        ax.tick_params(axis="x", length=0, top=True, labeltop=True)
        for rotulo, geo in zip(ax.get_yticklabels(), tab["geocode"]):
            if geo in destaque:
                rotulo.set_fontweight("bold")
        ax.set_xticks(np.arange(-0.5, len(anos)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tab)), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.4)
        ax.tick_params(which="minor", length=0)
        for lado in ax.spines.values():
            lado.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, aspect=40)
        cb.set_label("Fração de semanas com nível ≥ 3 (laranja ou vermelho)")
        cb.outline.set_linewidth(0.4)
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.6f")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, conferencia: Path = comum.DIR_CONFERENCIA,
         manifesto: Path = comum.MANIFESTO, raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 1 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    series = comum.carregar_series(manifesto, raiz)
    regs = {int(r["geocode"]): r for r in comum.registros_manifesto("infodengue_alertcity", manifesto)}
    pop = comum.populacao_censo2022(manifesto, raiz)
    n_cal = len(comum.calendario_se())

    auditoria, verificacoes, descartadas = [], [], []
    for geo, s in series.items():
        sha = hashlib.sha256((raiz / regs[geo]["arquivo"]).read_bytes()).hexdigest()
        linha, _, verif = auditar_serie(s, n_cal, pop.get(geo), regs[geo]["sha256"], sha)
        auditoria.append(linha)
        verificacoes += verif
        descartadas += [{"geocode": geo, **d} for d in s.descartadas]
    aud = pd.DataFrame(auditoria)
    _csv(aud, destino / "e1_auditoria.csv")
    _csv(escolha_municipio(aud), tabelas / "e1_escolha_municipio.csv")
    _csv(pd.DataFrame(descartadas, columns=["geocode", "SE", "versao_modelo", "criterio"]),
         tabelas / "e1_duplicatas_descartadas.csv")

    sorteio = sortear_canal2(series)
    _csv(sorteio, tabelas / "e1_canal2_sorteio.csv")
    canal2 = conferir_canal2(sorteio, conferencia / "canal2_infodengue.csv")
    _csv(canal2, tabelas / "e1_canal2_conferencia.csv")
    anual_serra = anual(series[comum.GEOCODE_SERRA])
    _csv(anual_serra, tabelas / "e1_canal3_serra_anual.csv")
    canal3 = conferir_canal3(anual_serra, conferencia / "canal3_sesa.csv")
    _csv(canal3, tabelas / "e1_canal3_conferencia.csv")

    fracoes = fracao_nivel_alto(series)
    _csv(fracoes, tabelas / "e1_fracao_nivel_ge3.csv")
    _csv(versoes_modelo(series), tabelas / "e1_versoes_modelo.csv")
    _csv(nivel_x_indicadores(series), tabelas / "e1_nivel_x_indicadores.csv")

    ver = pd.DataFrame(verificacoes)
    _csv(ver, tabelas / "verificacao_e1.csv")
    figura_niveis(series[comum.GEOCODE_SERRA], figuras / "e1_serra_niveis")
    figura_mapa_calor(fracoes, ORDEM_SORTEIO, figuras / "e1_mapa_calor_nivel_ge3")

    resumo = {
        "municipios": len(aud), "elegiveis": int((aud["elegivel"] == "sim").sum()),
        "verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
        "canal2_pendentes": int((canal2["confere"] == "pendente").sum()),
        "canal2_divergentes": int((canal2["confere"] == "nao").sum()),
        "canal3": "pendente" if (canal3["situacao"] == "pendente").all() else "registrado",
    }
    print(f"[etapa1] {resumo['municipios']} municípios auditados; {resumo['elegiveis']} elegíveis; "
          f"{resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas.")
    print(f"[etapa1] Canal 2: {resumo['canal2_pendentes']} semanas pendentes de conferência, "
          f"{resumo['canal2_divergentes']} divergentes; Canal 3: {resumo['canal3']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 1: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e1.csv)")
    return resumo


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Etapa 1: auditoria, conferência e figuras.")
    parser.add_argument("--criar-modelos-conferencia", action="store_true",
                        help="cria data/conferencia/canal2_infodengue.csv e canal3_sesa.csv (se não existirem)")
    args = parser.parse_args(argv)
    if args.criar_modelos_conferencia:
        criados = criar_modelos_conferencia(comum.carregar_series())
        print("\n".join(f"criado: {p.relative_to(comum.RAIZ)}" for p in criados) or "modelos já existem; nada criado")
        return 0
    main()
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
# [/IA]
