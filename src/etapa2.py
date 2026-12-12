# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 2: contagens, P̂ por máxima verossimilhança, erros-padrão e suavização de Laplace
"""Etapa 2 — Como estimar a matriz e quanto confiar nela?

Executada por ``run_all.py`` depois da Etapa 1 (usa ``results/e1_auditoria.csv``
para conferir a soma de C). Três matrizes: Serra, o município escolhido
(Vitória) e o ES agregado, cuja matriz de contagens é a soma das 78 matrizes
municipais (Seção 5).

Saídas:

* ``results/tabelas/e2_matrizes.csv`` — por matriz e entrada (i, j): n_ij,
  n_i, p̂_ij, erro-padrão, limite superior de 95% quando n_ij = 0, p̂_ij^(α)
  com α = 0,5 e a diferença;
* ``results/tabelas/e2_resumo.csv`` — N, n_i, nº de zeros, π e π^(α),
  ||π − π^(α)||_1 e a massa atribuída pela suavização a transições não
  observadas;
* ``results/tabelas/e2_sensibilidade_alpha.csv`` — ||π − π^(α)||_1 para
  α em 0,1; 0,25; 0,5; 1; 2 (apoio à discussão; α = 0,5 é o valor pedido);
* ``results/tabelas/e2_movimentos.csv`` — por linha: probabilidade de
  descer, ficar e subir, e salto médio E[X_{t+1} − X_t | X_t = i];
* ``results/tabelas/e2_fluxos_corte.csv`` — subidas e descidas através de
  cada corte {1..k} | {k+1..4};
* ``results/tabelas/e2_saltos_grandes.csv`` — SE das transições de Serra e
  do escolhido com |salto| >= 2 níveis (rastreia as entradas raras de P̂);
* ``results/tabelas/verificacao_e2.csv``;
* ``results/figuras/e2_P_estimadas.{pdf,png}`` — mapas de calor das três P̂
  com erros-padrão.

Métodos das bibliotecas usadas como segundo caminho: ``markov.estimar_P``
(broadcasting do numpy, mesma fórmula); ``markov.estacionaria_autovetor``
(``numpy.linalg.eig`` sobre Pᵀ, LAPACK ``dgeev``: Hessenberg + QR com
deslocamentos), contra o caminho C ``mk_stationary_solve`` (eliminação
gaussiana com pivotamento parcial).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # execução como script: python src/etapa2.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import markov as ref  # noqa: E402
from src.etapa1 import trechos  # noqa: E402
from src.graficos import ESTILO, formatador_virgula, milhar, plt, salvar_figura, virgula  # noqa: E402

MATRIZES = ("serra", "vitoria", "es")
NOMES = {"serra": "Serra", "vitoria": "Vitória", "es": "ES agregado"}
GEOCODES = {"serra": comum.GEOCODE_SERRA, "vitoria": comum.GEOCODE_ESCOLHIDO}
N_ESTADOS = len(comum.NIVEIS)
ALPHA = 0.5
ALPHAS_SENSIBILIDADE = (0.1, 0.25, 0.5, 1.0, 2.0)
CONFIANCA_ZERO = 0.95
TOL_ESTOCASTICA = 1e-12   # enunciado: P̂ >= 0 e P̂1 = 1 com tolerância 1e-12
TOL_P = 1e-15             # C × numpy para P̂ (mesma fórmula, mesma ordem de soma)
TOL_PI = 1e-10            # π por dois métodos (mesmo critério da Etapa 3)


@dataclass(frozen=True)
class Contagem:
    """Matriz de contagens de uma das três matrizes, pelos dois caminhos.

    Attributes:
        C: contagens pelo caminho C (``mk_count_transitions``, somadas no ES).
        C_numpy: contagens pelo caminho numpy (``markov.contar_transicoes``).
        trechos: nº de trechos de semanas consecutivas com nível (limita o
            fluxo líquido através de um corte).
    """

    C: np.ndarray
    C_numpy: np.ndarray
    trechos: int


def contagens(series: Mapping[int, comum.Serie]) -> dict[str, Contagem]:
    """C de Serra, do escolhido e do ES (soma das 78 matrizes municipais)."""
    por_mun = {}
    for geo, s in series.items():
        o = s.dados["ordinal"].to_numpy(np.int64)
        nv = s.dados["nivel"].to_numpy(np.int64)
        Cc, _ = cbind.count_transitions(nv, o)
        Cn, _ = ref.contar_transicoes(nv, o)
        por_mun[geo] = Contagem(Cc, Cn, trechos(o[nv >= 1]))
    saida = {nome: por_mun[geo] for nome, geo in GEOCODES.items()}
    saida["es"] = Contagem(np.sum([c.C for c in por_mun.values()], axis=0),
                           np.sum([c.C_numpy for c in por_mun.values()], axis=0),
                           sum(c.trechos for c in por_mun.values()))
    return saida


# ------------------------------------------------------------ fórmulas

def erro_padrao(P: np.ndarray, n_linha: np.ndarray) -> np.ndarray:
    """EP(p̂_ij) ≈ sqrt(p̂_ij (1 − p̂_ij) / n_i) (Eq. E2.3; Anderson e Goodman, 1957)."""
    return np.sqrt(P * (1.0 - P) / n_linha[:, None])


def limite_superior_zero(n_linha: np.ndarray, confianca: float = CONFIANCA_ZERO) -> np.ndarray:
    """Maior p compatível com 0 ocorrências em n_i tentativas: 1 − (1 − confiança)^(1/n_i) (Eq. E2.4).

    Vem de Pr(0 ocorrências | p) = (1 − p)^{n_i} >= 1 − confiança (limite
    exato unilateral de Clopper–Pearson; ≈ 3/n_i, a "regra do três").
    """
    return 1.0 - (1.0 - confianca) ** (1.0 / n_linha)


def movimentos(P: np.ndarray) -> pd.DataFrame:
    """Por linha i: Pr(descer), Pr(ficar), Pr(subir) e salto médio Σ_j (j − i) p_ij."""
    n = P.shape[0]
    j_menos_i = np.arange(n)[None, :] - np.arange(n)[:, None]
    return pd.DataFrame({
        "de": np.arange(1, n + 1),
        "p_descer": np.where(j_menos_i < 0, P, 0.0).sum(axis=1),
        "p_ficar": np.diag(P),
        "p_subir": np.where(j_menos_i > 0, P, 0.0).sum(axis=1),
        "salto_medio": (j_menos_i * P).sum(axis=1),
    })


def fluxos_corte(C: np.ndarray) -> pd.DataFrame:
    """Subidas e descidas através de cada corte {1..k} | {k+1..n} (Eq. E2.6).

    Em um trecho de semanas consecutivas, cada travessia para cima é seguida
    de uma para baixo antes da próxima para cima; logo |subidas − descidas|
    <= 1 por trecho e o desequilíbrio total é limitado pelo nº de trechos.
    """
    n = C.shape[0]
    linhas = []
    for k in range(1, n):
        subidas = float(C[:k, k:].sum())
        descidas = float(C[k:, :k].sum())
        linhas.append({"corte": f"{{1..{k}}}|{{{k + 1}..{n}}}", "subidas": subidas, "descidas": descidas,
                       "diferenca": subidas - descidas})
    return pd.DataFrame(linhas)


def saltos_grandes(serie: comum.Serie, minimo: int = 2) -> pd.DataFrame:
    """Transições válidas com |nível em t+1 − nível em t| >= ``minimo``, com as SE envolvidas.

    Caminho independente de C (percorre a série); o nº de linhas deve
    igualar Σ_{|i−j| >= minimo} n_ij.
    """
    d = serie.dados
    o, nv, se = d["ordinal"].to_numpy(), d["nivel"].to_numpy(), d["SE"].to_numpy()
    valido = (np.diff(o) == 1) & (nv[:-1] >= 1) & (nv[1:] >= 1)
    idx = np.flatnonzero(valido & (np.abs(np.diff(nv)) >= minimo))
    return pd.DataFrame({"SE_t": se[idx], "SE_t1": se[idx + 1], "de": nv[idx], "para": nv[idx + 1],
                         "salto": nv[idx + 1] - nv[idx]})


def estimar(C: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """P̂^(α) pelos caminhos C (``mk_estimate_P``) e numpy (``markov.estimar_P``)."""
    return cbind.estimate_P(C, alpha), ref.estimar_P(C, alpha)


def estacionaria(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """π por sistema linear em C (``mk_stationary_solve``) e por autovetor no numpy."""
    return cbind.stationary_solve(P), ref.estacionaria_autovetor(P)


# ------------------------------------------------------------ análise de uma matriz

def _texto_vetor(x: np.ndarray) -> str:
    """Vetor como texto "a; b; c; d" (17 algarismos significativos), para a tabela de verificação."""
    return "; ".join(f"{float(v):.17g}" for v in x)


def analisar(nome: str, cont: Contagem, transicoes_e1: int) -> dict[str, object]:
    """Todas as grandezas e verificações da Etapa 2 para uma matriz."""
    C = cont.C
    n_linha = C.sum(axis=1)
    P_c, P_np = estimar(C, 0.0)
    Pa_c, Pa_np = estimar(C, ALPHA)
    ep = erro_padrao(P_c, n_linha)
    lim = limite_superior_zero(n_linha)
    pi_c, pi_np = estacionaria(P_c)
    pia_c, pia_np = estacionaria(Pa_c)
    zeros = C == 0
    massa_inventada = np.where(zeros, Pa_c, 0.0).sum(axis=1)

    entradas = []
    for i in range(N_ESTADOS):
        for j in range(N_ESTADOS):
            entradas.append({"matriz": nome, "de": i + 1, "para": j + 1, "n_ij": int(C[i, j]),
                             "n_i": int(n_linha[i]), "p_hat": P_c[i, j], "erro_padrao": ep[i, j],
                             "lim_sup_95_se_zero": lim[i] if zeros[i, j] else np.nan,
                             "p_alpha": Pa_c[i, j], "p_alpha_menos_p_hat": Pa_c[i, j] - P_c[i, j]})
    resumo = {"matriz": nome, "transicoes": int(C.sum()),
              **{f"n_{i + 1}": int(n_linha[i]) for i in range(N_ESTADOS)},
              "zeros": int(zeros.sum()),
              **{f"pi_{i + 1}": pi_c[i] for i in range(N_ESTADOS)},
              **{f"pi_alpha_{i + 1}": pia_c[i] for i in range(N_ESTADOS)},
              "dist_l1_pi_pi_alpha": float(np.abs(pi_c - pia_c).sum()),
              "massa_inventada_max_linha": float(massa_inventada.max()),
              "massa_inventada_total": float(massa_inventada.sum())}
    sens = []
    for a in ALPHAS_SENSIBILIDADE:
        pa_c, pa_np = estacionaria(cbind.estimate_P(C, a))
        sens.append({"matriz": nome, "alpha": a, "dist_l1_C": float(np.abs(pi_c - pa_c).sum()),
                     "dist_l1_numpy": float(np.abs(pi_np - pa_np).sum())})
    mov = movimentos(P_c).assign(matriz=nome)
    cortes = fluxos_corte(C).assign(matriz=nome, trechos=cont.trechos)

    v = comum.linha_verificacao
    ok_c, err_c, min_c = cbind.check_stochastic(P_c, TOL_ESTOCASTICA)
    ok_n, err_n, min_n = ref.eh_estocastica(P_np, TOL_ESTOCASTICA)
    oka_c, erra_c, mina_c = cbind.check_stochastic(Pa_c, TOL_ESTOCASTICA)
    oka_n, erra_n, mina_n = ref.eh_estocastica(Pa_np, TOL_ESTOCASTICA)
    verif = [
        v("soma de C = transições válidas da Etapa 1", nome, "soma de C (Etapa 2)", "e1_auditoria.csv",
          float(C.sum()), transicoes_e1),
        v("C: max |C_C − C_numpy|", nome, "C mk_count_transitions", "numpy markov.contar_transicoes",
          float(np.max(np.abs(C - cont.C_numpy))), 0.0),
        v("P̂ (α = 0): max |P_C − P_numpy|", nome, "C mk_estimate_P", "numpy markov.estimar_P",
          float(np.max(np.abs(P_c - P_np))), 0.0, TOL_P),
        v(f"P̂ (α = {ALPHA:g}): max |P_C − P_numpy|", nome, "C mk_estimate_P", "numpy markov.estimar_P",
          float(np.max(np.abs(Pa_c - Pa_np))), 0.0, TOL_P),
        v("P̂ (α = 0) >= 0: menor entrada", nome, "C mk_check_stochastic", "numpy eh_estocastica",
          min_c, min_n, 0.0, discrepancia=max(0.0, -min(min_c, min_n))),
        v("P̂ (α = 0): max_i |soma da linha − 1|", nome, "C mk_check_stochastic", "numpy eh_estocastica",
          err_c, err_n, TOL_ESTOCASTICA, discrepancia=max(err_c, err_n)),
        v(f"P̂ (α = {ALPHA:g}) >= 0: menor entrada", nome, "C mk_check_stochastic", "numpy eh_estocastica",
          mina_c, mina_n, 0.0, discrepancia=max(0.0, -min(mina_c, mina_n))),
        v(f"P̂ (α = {ALPHA:g}): max_i |soma da linha − 1|", nome, "C mk_check_stochastic",
          "numpy eh_estocastica", erra_c, erra_n, TOL_ESTOCASTICA, discrepancia=max(erra_c, erra_n)),
        v("π (α = 0): ||π_C − π_numpy||_1", nome, "C mk_stationary_solve (sistema)",
          "numpy estacionaria_autovetor (eig)", _texto_vetor(pi_c), _texto_vetor(pi_np), TOL_PI,
          discrepancia=float(np.abs(pi_c - pi_np).sum())),
        v(f"π (α = {ALPHA:g}): ||π_C − π_numpy||_1", nome, "C mk_stationary_solve (sistema)",
          "numpy estacionaria_autovetor (eig)", _texto_vetor(pia_c), _texto_vetor(pia_np), TOL_PI,
          discrepancia=float(np.abs(pia_c - pia_np).sum())),
        *[v(f"fluxo líquido no corte {r['corte']}: |subidas − descidas| <= nº de trechos", nome,
            "|subidas − descidas|", "nº de trechos", abs(r["diferenca"]), cont.trechos, 0.0,
            discrepancia=max(0.0, abs(r["diferenca"]) - cont.trechos)) for _, r in cortes.iterrows()],
    ]
    if not (ok_c and ok_n and oka_c and oka_n):
        verif.append(v("matriz estocástica (C e numpy)", nome, "C", "numpy", int(ok_c and oka_c),
                       int(ok_n and oka_n), 0.0, discrepancia=1.0))
    return {"entradas": entradas, "resumo": resumo, "sensibilidade": sens, "movimentos": mov,
            "cortes": cortes, "verificacoes": verif, "P": P_c, "ep": ep, "lim": lim, "C": C}


# ------------------------------------------------------------ figura

def rotulo_numero(x: float, para_cima: bool = False) -> str:
    """Número em [0, 1] com vírgula: 3 casas, ou 4 se x < 0,001 (evita "0,000" para EP pequenos).

    Com ``para_cima`` o arredondamento é para cima (teto), de modo que
    "< rótulo" continue sendo um limite superior válido.
    """
    casas = 3 if x >= 1e-3 else 4
    if para_cima:
        x = math.ceil(x * 10 ** casas - 1e-9) / 10 ** casas
    return virgula(f"{x:.{casas}f}")


def figura_matrizes(analises: Mapping[str, Mapping[str, object]], base: Path) -> list[Path]:
    """Três mapas de calor 4×4 (P̂ em cinza) com p̂_ij e, entre parênteses, o erro-padrão.

    Para n_ij = 0 a célula mostra 0 e, entre parênteses, o limite superior
    unilateral de 95% (Eq. E2.4), em vez do erro-padrão nulo.
    """
    rotulos = [str(k) for k in comum.NIVEIS]
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.55), constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            a = analises[nome]
            P, ep, lim, C = a["P"], a["ep"], a["lim"], a["C"]
            im = ax.imshow(P, cmap="Greys", vmin=0.0, vmax=1.0)
            for i in range(N_ESTADOS):
                for j in range(N_ESTADOS):
                    if C[i, j] == 0:
                        texto = f"0\n(< {rotulo_numero(lim[i], para_cima=True)})"
                    else:
                        texto = f"{rotulo_numero(P[i, j])}\n({rotulo_numero(ep[i, j])})"
                    ax.text(j, i, texto, ha="center", va="center", fontsize=5.3, linespacing=1.15,
                            color="white" if P[i, j] > 0.5 else "black")
            ax.set_xticks(range(N_ESTADOS), rotulos)
            ax.set_yticks(range(N_ESTADOS), rotulos)
            ax.set_xticks(np.arange(-0.5, N_ESTADOS), minor=True)
            ax.set_yticks(np.arange(-0.5, N_ESTADOS), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.8)
            ax.tick_params(which="both", length=0)
            for lado in ax.spines.values():
                lado.set_visible(False)
            ax.set_title(f"{NOMES[nome]} (N = {milhar(int(C.sum()))})")
            ax.set_xlabel("nível em t + 1")
        eixos[0].set_ylabel("nível em t")
        cb = fig.colorbar(im, ax=list(eixos), fraction=0.03, pad=0.02, aspect=25)
        cb.set_label(r"$\hat{p}_{ij}$")
        cb.ax.yaxis.set_major_formatter(formatador_virgula(1))
        cb.outline.set_linewidth(0.4)
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def transicoes_etapa1(destino: Path) -> dict[str, int]:
    """Nº de transições válidas da Etapa 1 para as três matrizes (lido de ``e1_auditoria.csv``)."""
    caminho = destino / "e1_auditoria.csv"
    if not caminho.is_file():
        raise FileNotFoundError(f"{caminho} não existe: execute a Etapa 1 antes (python run_all.py)")
    aud = pd.read_csv(caminho)
    por_geo = dict(zip(aud["geocode"], aud["transicoes_validas"]))
    return {"serra": int(por_geo[comum.GEOCODE_SERRA]), "vitoria": int(por_geo[comum.GEOCODE_ESCOLHIDO]),
            "es": int(aud["transicoes_validas"].sum())}


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 2 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    n_e1 = transicoes_etapa1(destino)
    series = comum.carregar_series(manifesto, raiz)
    cont = contagens(series)
    analises = {nome: analisar(nome, cont[nome], n_e1[nome]) for nome in MATRIZES}

    saltos, ver_saltos = [], []
    fora_da_faixa = np.abs(np.subtract.outer(np.arange(N_ESTADOS), np.arange(N_ESTADOS))) >= 2
    for nome, geo in GEOCODES.items():
        tab = saltos_grandes(series[geo])
        saltos.append(tab.assign(matriz=nome))
        ver_saltos.append(comum.linha_verificacao(
            "transições com |salto| >= 2: lista da série = soma de C fora da faixa tridiagonal", nome,
            "saltos_grandes (série)", "Σ_{|i−j|>=2} n_ij (C)", len(tab), float(cont[nome].C[fora_da_faixa].sum())))
    _csv(pd.concat(saltos, ignore_index=True)[["matriz", "SE_t", "SE_t1", "de", "para", "salto"]],
         tabelas / "e2_saltos_grandes.csv")

    _csv(pd.DataFrame([e for a in analises.values() for e in a["entradas"]]), tabelas / "e2_matrizes.csv")
    _csv(pd.DataFrame([a["resumo"] for a in analises.values()]), tabelas / "e2_resumo.csv")
    _csv(pd.DataFrame([s for a in analises.values() for s in a["sensibilidade"]]),
         tabelas / "e2_sensibilidade_alpha.csv")
    _csv(pd.concat([a["movimentos"] for a in analises.values()], ignore_index=True)
         [["matriz", "de", "p_descer", "p_ficar", "p_subir", "salto_medio"]], tabelas / "e2_movimentos.csv")
    _csv(pd.concat([a["cortes"] for a in analises.values()], ignore_index=True)
         [["matriz", "corte", "subidas", "descidas", "diferenca", "trechos"]], tabelas / "e2_fluxos_corte.csv")
    ver = pd.DataFrame([x for a in analises.values() for x in a["verificacoes"]] + ver_saltos,
                       columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e2.csv")
    figura_matrizes(analises, figuras / "e2_P_estimadas")

    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "zeros": {n: a["resumo"]["zeros"] for n, a in analises.items()},
              "dist_l1_pi_alpha": {n: a["resumo"]["dist_l1_pi_pi_alpha"] for n, a in analises.items()}}
    print(f"[etapa2] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"zeros em C: {resumo['zeros']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 2: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e2.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
