# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 4: espectro, meia-vida, diagonalização, P̂^52 e decaimento para π
"""Etapa 4 — Por quanto tempo o presente informa o futuro?

Executada por ``run_all.py`` depois das Etapas 1–3. Usa P̂ de máxima
verossimilhança (α = 0, decisão A19) de Serra, do escolhido (Vitória) e do
ES agregado.

Métodos de biblioteca e segundos caminhos:

* espectro: ``numpy.linalg.eig`` (LAPACK ``dgeev``: balanceamento, redução a
  Hessenberg por refletores de Householder e iteração QR com deslocamentos)
  contra as raízes do polinômio característico obtido por Faddeev–LeVerrier
  (produtos matriciais em C, ``mk_matmul``; raízes por ``numpy.roots``, que
  calcula os autovalores da matriz companheira);
* P̂^52: quadrados sucessivos em C (``mk_matpow``, laço explícito sobre os
  bits de 52) contra VΛ^52V⁻¹ (numpy), produto repetido em C
  (``mk_matpow_repeated``) e ``numpy.linalg.matrix_power``;
* ||e_i P̂^n − π||_1: iteração vetorial em C (``mk_evolve``) contra
  e_i VΛ^nV⁻¹ (numpy);
* det P̂: ``mk_det`` (eliminação gaussiana) contra ``numpy.linalg.det``
  (fatoração LU do LAPACK) e o produto dos autovalores.

Saídas:

* ``results/tabelas/e4_espectro.csv`` — autovalores (parte real e imaginária,
  módulo, argumento) pelos dois caminhos;
* ``results/tabelas/e4_polinomio.csv`` — coeficientes do polinômio
  característico det(λI − P̂);
* ``results/tabelas/e4_resumo.csv`` — |λ2|, meia-vida, período de oscilação
  (se λ2 é complexo), horizontes n_0,1 e n_0,01, κ1(V), diferenças entre os
  caminhos para P̂^52 e memória restante após 52 semanas;
* ``results/tabelas/e4_P52.csv`` — P̂^52 (quadrados sucessivos);
* ``results/tabelas/e4_distancia_pi.csv`` — ||e_i P̂^n − π||_1 e a cota
  C_i|λ2|^n, n = 0..156 (dados da figura);
* ``results/tabelas/verificacao_e4.csv``;
* ``results/figuras/e4_distancia_pi.{pdf,png}``.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # execução como script: python src/etapa4.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import etapa3 as e3  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, plt, salvar_figura, virgula  # noqa: E402

MATRIZES = e2.MATRIZES
NOMES = e2.NOMES
N_ESTADOS = len(comum.NIVEIS)
K_ANO = 52
N_CURVA = 156                 # três anos de semanas na figura
JANELA_AJUSTE = (52, 156)     # trecho da curva usado para estimar a taxa de decaimento
HORIZONTES = (0.1, 0.01)      # n_ε = menor n com max_i ||e_i P̂^n − π||_1 < ε
TOL_ENUNCIADO = 1e-10         # Σλ = traço e Πλ = det (enunciado)
TOL_CAMINHOS = 1e-10          # P̂^52 e espectro por caminhos diferentes (decisão do projeto, A23)
TOL_IDENTIDADE = 1e-12        # λ1 = 1, P̂^52 estocástica, VΛV⁻¹ = P̂, curvas C × numpy, cota
TOL_TAXA = 1e-2               # taxa ajustada da curva × |λ2| (a curva mistura λ2, λ3, λ4)
TOL_TABELA1 = e3.TOL_TABELA1

# Tabela 1 do enunciado (P_ref fictícia): espectro, meia-vida, e1 P^4 e ||e1 P^20 − π||_1.
ESPECTRO_TABELA1 = np.array([1.0, 0.869971, 0.618816, 0.461213])
MEIA_VIDA_TABELA1 = 4.976086
E1_P4_TABELA1 = np.array([0.728667, 0.172331, 0.077617, 0.021385])
DIST_E1_P20_TABELA1 = 0.045556


# ------------------------------------------------------------ espectro e diagonalização

def ordenar(w: np.ndarray) -> np.ndarray:
    """Índices que ordenam autovalores por módulo decrescente e, no empate, parte imaginária decrescente."""
    return np.lexsort((-np.imag(w), -np.abs(w)))


def diagonalizacao(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """P̂ = VΛV⁻¹ com os autovalores ordenados (Λ = diag(w)); colunas de V com ||·||_2 = 1 (numpy)."""
    w, V, Vi = ref.diagonalizar(P)
    o = ordenar(w)
    return w[o], V[:, o], Vi[o, :]


def faddeev_leverrier(A: np.ndarray) -> np.ndarray:
    """Coeficientes c_0..c_n de det(λI − A) = Σ c_k λ^k (c_n = 1), por Faddeev–LeVerrier.

    M_0 = 0; para k = 1..n: M_k = A M_{k−1} + c_{n−k+1} I e
    c_{n−k} = −tr(A M_k)/k. Os produtos A·M usam ``mk_matmul`` (C). Em
    particular c_{n−1} = −tr A e c_0 = (−1)^n det A.
    """
    n = A.shape[0]
    c = np.zeros(n + 1)
    c[n] = 1.0
    M = np.zeros((n, n))
    for k in range(1, n + 1):
        M = cbind.matmul(A, M) + c[n - k + 1] * np.eye(n)
        c[n - k] = -float(np.trace(cbind.matmul(A, M))) / k
    return c


def emparelhar(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Permutação de ``b`` mais próxima de ``a`` (menor max |a_k − b_σ(k)|) e essa distância."""
    melhor, perm = np.inf, None
    for p in itertools.permutations(range(len(b))):
        d = float(np.max(np.abs(a - b[list(p)])))
        if d < melhor:
            melhor, perm = d, p
    return b[list(perm)], melhor


def constantes_cota(V: np.ndarray, Vi: np.ndarray) -> np.ndarray:
    """C_i = Σ_{k>=2} |V_ik| · ||w_k||_1 (w_k = linha k de V⁻¹), para ||e_i P^n − π||_1 <= C_i |λ2|^n (Eq. E4.4)."""
    return np.array([sum(abs(V[i, k]) * float(np.abs(Vi[k]).sum()) for k in range(1, V.shape[0]))
                     for i in range(V.shape[0])])


def curvas_distancia(P: np.ndarray, pi: np.ndarray, n_max: int) -> tuple[np.ndarray, np.ndarray]:
    """||e_i P^n − π||_1 para i = 1..n_estados e n = 0..n_max por dois caminhos.

    Returns:
        (curvas por ``mk_evolve`` em C, curvas por e_i VΛ^nV⁻¹ em numpy),
        cada uma com forma (n_estados, n_max + 1).
    """
    n = P.shape[0]
    c = np.array([np.abs(cbind.evolve(P, np.eye(n)[i], n_max) - pi).sum(axis=1) for i in range(n)])
    w, V, Vi = diagonalizacao(P)
    pot = w[None, :] ** np.arange(n_max + 1)[:, None]                  # (n_max+1, n)
    linhas = np.einsum("ik,tk,kj->itj", V, pot, Vi).real                # e_i V Λ^t V⁻¹
    d = np.abs(linhas - pi[None, None, :]).sum(axis=2)
    return c, d


def taxa_ajustada(curva: np.ndarray, janela: tuple[int, int] = JANELA_AJUSTE) -> float:
    """exp da inclinação de mínimos quadrados de ln ||e_i P^n − π||_1 contra n na janela."""
    n = np.arange(janela[0], janela[1] + 1)
    inclinacao = np.polyfit(n, np.log(curva[janela[0]:janela[1] + 1]), 1)[0]
    return float(np.exp(inclinacao))


def horizonte(curvas: np.ndarray, eps: float) -> int | None:
    """Menor n com max_i ||e_i P^n − π||_1 < eps (None se não ocorrer até o fim das curvas)."""
    abaixo = np.flatnonzero(curvas.max(axis=0) < eps)
    return int(abaixo[0]) if abaixo.size else None


# ------------------------------------------------------------ análise de uma matriz

def analisar(nome: str, P: np.ndarray) -> dict[str, object]:
    """Espectro, meia-vida, diagonalização, P̂^52 e curvas de decaimento de uma matriz."""
    v = comum.linha_verificacao
    w, V, Vi = diagonalizacao(P)
    coef = faddeev_leverrier(P)
    raizes, dist_raizes = emparelhar(w, np.roots(coef[::-1]).astype(complex))  # numpy.roots: maior grau primeiro
    lam2 = float(abs(w[1]))
    theta = float(abs(np.angle(w[1])))
    pi = cbind.stationary_solve(P)

    P52, n_mult = cbind.matpow(P, K_ANO)
    P52_rep = cbind.matpow_repeated(P, K_ANO)
    P52_np = ref.potencia_numpy(P, K_ANO)
    P52_diag_c = (V * w ** K_ANO) @ Vi
    P52_diag = P52_diag_c.real
    imag_residual = float(np.max(np.abs(P52_diag_c.imag)))
    reconstrucao = ((V * w) @ Vi).real
    kappa = ref.kappa1(V)
    det_c, det_np = cbind.det(P), float(np.linalg.det(P))
    _, err52, min52 = cbind.check_stochastic(P52, TOL_IDENTIDADE)

    curvas_c, curvas_d = curvas_distancia(P, pi, N_CURVA)
    Ci = constantes_cota(V, Vi)
    cota = Ci[:, None] * lam2 ** np.arange(N_CURVA + 1)[None, :]
    taxas = np.array([taxa_ajustada(c) for c in curvas_c])
    hz = {eps: horizonte(curvas_c, eps) for eps in HORIZONTES}

    espectro = pd.DataFrame({"matriz": nome, "k": np.arange(1, N_ESTADOS + 1), "re": w.real, "im": w.imag,
                             "modulo": np.abs(w), "argumento": np.angle(w), "raiz_polinomio_re": raizes.real,
                             "raiz_polinomio_im": raizes.imag, "dist_eig_raiz": np.abs(w - raizes)})
    polinomio = pd.DataFrame([{"matriz": nome, **{f"c{k}": coef[k] for k in range(N_ESTADOS + 1)}}])
    resumo = {"matriz": nome, "lambda2_re": float(w[1].real), "lambda2_im": float(w[1].imag),
              "lambda2_modulo": lam2, "lambda2_complexo": bool(abs(w[1].imag) > 0),
              "periodo_oscilacao_semanas": 2 * np.pi / theta if theta > 0 else np.nan,
              "meia_vida_semanas": float(np.log(0.5) / np.log(lam2)),
              "taxa_ajustada_min": float(taxas.min()), "taxa_ajustada_max": float(taxas.max()),
              **{f"horizonte_{str(eps).replace('.', '_')}": hz[eps] for eps in HORIZONTES},
              "traco": float(np.trace(P)), "soma_autovalores": float(w.sum().real),
              "det_C": det_c, "produto_autovalores": float(np.prod(w).real), "kappa1_V": kappa,
              "produtos_matriciais_quadrados": n_mult,
              "dif_P52_quadrados_diagonalizacao": cbind.norm1(P52 - P52_diag),
              "dif_P52_quadrados_repetido": cbind.norm1(P52 - P52_rep),
              "dif_P52_quadrados_numpy": cbind.norm1(P52 - P52_np),
              "imag_residual_diagonalizacao": imag_residual,
              "memoria_52_max_i": float(np.abs(P52 - pi).sum(axis=1).max()),
              "memoria_52_min_i": float(np.abs(P52 - pi).sum(axis=1).min())}
    p52 = pd.DataFrame([{"matriz": nome, "de": i + 1, "para": j + 1, "p52": P52[i, j], "pi_j": pi[j]}
                        for i in range(N_ESTADOS) for j in range(N_ESTADOS)])
    curvas = pd.concat([pd.DataFrame({"matriz": nome, "partida": f"e{i + 1}", "n": np.arange(N_CURVA + 1),
                                      "distancia": curvas_c[i], "cota": cota[i]}) for i in range(N_ESTADOS)],
                       ignore_index=True)

    verif = [
        v("Σλ = traço de P̂", nome, "Σ autovalores (numpy eig)", "traço", float(w.sum().real), float(np.trace(P)),
          TOL_ENUNCIADO, discrepancia=float(abs(w.sum() - np.trace(P)))),
        v("Πλ = det P̂", nome, "Π autovalores (numpy eig)", "C mk_det", float(np.prod(w).real), det_c,
          TOL_ENUNCIADO, discrepancia=float(abs(np.prod(w) - det_c))),
        v("det P̂: C × numpy", nome, "C mk_det", "numpy.linalg.det", det_c, det_np, TOL_IDENTIDADE),
        v("espectro: eig × raízes do polinômio característico", nome, "numpy eig (QR em Hessenberg)",
          "Faddeev–LeVerrier (C mk_matmul) + numpy.roots", e2._texto_vetor(np.abs(w)),
          e2._texto_vetor(np.abs(raizes)), TOL_CAMINHOS, discrepancia=dist_raizes),
        v("λ1 = 1", nome, "numpy eig", "1", float(w[0].real), 1.0, TOL_IDENTIDADE,
          discrepancia=float(abs(w[0] - 1.0))),
        v("|λ| <= 1 para todo autovalor (Proposição 2)", nome, "max |λ|", "1", float(np.abs(w).max()), 1.0,
          TOL_IDENTIDADE, discrepancia=max(0.0, float(np.abs(w).max()) - 1.0)),
        v("|λ2| < 1 (P̂ primitiva)", nome, "|λ2|", "1", lam2, 1.0, 0.0,
          discrepancia=0.0 if lam2 < 1.0 - TOL_IDENTIDADE else 1.0),
        v("VΛV⁻¹ = P̂: ||·||_1 da diferença", nome, "numpy eig + inv", "P̂", cbind.norm1(reconstrucao - P), 0.0,
          TOL_IDENTIDADE),
        v("κ1(V) = ||V||_1 ||V⁻¹||_1: markov.kappa1 × numpy.linalg.cond", nome, "markov.kappa1",
          "numpy.linalg.cond(V, 1)", kappa, float(np.linalg.cond(V, 1)), TOL_IDENTIDADE * kappa),
        v("P̂^52: quadrados sucessivos × VΛ^52V⁻¹ (||·||_1)", nome, "C mk_matpow", "numpy VΛ^52V⁻¹",
          resumo["dif_P52_quadrados_diagonalizacao"], 0.0, TOL_CAMINHOS),
        v("P̂^52: quadrados sucessivos × produto repetido (||·||_1)", nome, "C mk_matpow", "C mk_matpow_repeated",
          resumo["dif_P52_quadrados_repetido"], 0.0, TOL_CAMINHOS),
        v("P̂^52: quadrados sucessivos × numpy (||·||_1)", nome, "C mk_matpow", "numpy.linalg.matrix_power",
          resumo["dif_P52_quadrados_numpy"], 0.0, TOL_CAMINHOS),
        v("P̂^52: nº de produtos = ⌊log2 52⌋ + popcount(52) − 1", nome, "C mk_matpow", "5 + 3 − 1",
          n_mult, int(np.floor(np.log2(K_ANO))) + bin(K_ANO).count("1") - 1),
        v("P̂^52: parte imaginária residual de VΛ^52V⁻¹", nome, "numpy", "0", imag_residual, 0.0, TOL_CAMINHOS),
        v("P̂^52 estocástica (Proposição 1): max |linha − 1|", nome, "C mk_check_stochastic", "1", err52, 0.0,
          TOL_IDENTIDADE, discrepancia=max(err52, -min52)),
        v("||e_i P̂^n − π||_1, n <= 156: C × diagonalização", nome, "C mk_evolve", "numpy e_i VΛ^nV⁻¹",
          float(curvas_c.max()), float(curvas_d.max()), TOL_IDENTIDADE,
          discrepancia=float(np.max(np.abs(curvas_c - curvas_d)))),
        v("||e_i P̂^n − π||_1 <= C_i |λ2|^n (Proposição 3), n <= 156", nome, "curvas (C)", "cota",
          float(np.max(curvas_c - cota)), 0.0, TOL_IDENTIDADE,
          discrepancia=max(0.0, float(np.max(curvas_c - cota)))),
        v("taxa ajustada das curvas (n = 52..156) × |λ2|", nome, "mínimos quadrados em ln", "|λ2| (eig)",
          e2._texto_vetor(taxas), lam2, TOL_TAXA, discrepancia=float(np.max(np.abs(taxas - lam2)))),
    ]
    return {"espectro": espectro, "polinomio": polinomio, "resumo": resumo, "p52": p52, "curvas": curvas,
            "verificacoes": verif, "lam2": lam2, "Cmax": float(Ci.max())}


def verificar_tabela1() -> list[dict[str, object]]:
    """Espectro, meia-vida, e1 P^4 e ||e1 P^20 − π||_1 da Tabela 1 (P_ref fictícia)."""
    v = comum.linha_verificacao
    w = np.sort(np.abs(np.linalg.eigvals(e3.P_REF)))[::-1]
    P4, _ = cbind.matpow(e3.P_REF, 4)
    P20, _ = cbind.matpow(e3.P_REF, 20)
    pi = cbind.stationary_solve(e3.P_REF)
    meia = float(np.log(0.5) / np.log(w[1]))
    dist20 = float(np.abs(P20[0] - pi).sum())
    raizes = np.sort(np.abs(np.roots(faddeev_leverrier(e3.P_REF)[::-1])))[::-1]
    return [
        v("Tabela 1: espectro (numpy eig)", "pref", "numpy eig", "Tabela 1", e2._texto_vetor(w),
          e2._texto_vetor(ESPECTRO_TABELA1), TOL_TABELA1, discrepancia=float(np.max(np.abs(w - ESPECTRO_TABELA1)))),
        v("Tabela 1: espectro (Faddeev–LeVerrier)", "pref", "polinômio característico", "Tabela 1",
          e2._texto_vetor(raizes), e2._texto_vetor(ESPECTRO_TABELA1), TOL_TABELA1,
          discrepancia=float(np.max(np.abs(raizes - ESPECTRO_TABELA1)))),
        v("Tabela 1: meia-vida", "pref", "ln(1/2)/ln|λ2|", "Tabela 1", meia, MEIA_VIDA_TABELA1, TOL_TABELA1),
        v("Tabela 1: e1 P^4 (quadrados sucessivos)", "pref", "C mk_matpow", "Tabela 1", e2._texto_vetor(P4[0]),
          e2._texto_vetor(E1_P4_TABELA1), TOL_TABELA1, discrepancia=float(np.max(np.abs(P4[0] - E1_P4_TABELA1)))),
        v("Tabela 1: ||e1 P^20 − π||_1", "pref", "C mk_matpow", "Tabela 1", dist20, DIST_E1_P20_TABELA1,
          TOL_TABELA1),
    ]


# ------------------------------------------------------------ figura

ESTILOS_PARTIDA = {"e1": {"linestyle": "-", "marker": "o"}, "e2": {"linestyle": "--", "marker": "s"},
                   "e3": {"linestyle": ":", "marker": "^"}, "e4": {"linestyle": (0, (5, 1, 1, 1)), "marker": "D"}}


def figura_distancia(curvas: pd.DataFrame, analises: Mapping[str, Mapping[str, object]], base: Path) -> list[Path]:
    """||e_i P̂^n − π||_1 (escala log) por nível inicial, com a cota C|λ2|^n e a marca de 52 semanas."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.4), sharey=True, constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            sub = curvas[curvas["matriz"] == nome]
            for p, estilo in ESTILOS_PARTIDA.items():
                s = sub[sub["partida"] == p]
                ax.semilogy(s["n"], s["distancia"], color="black", linewidth=0.8, markersize=2.8, markevery=13,
                            markerfacecolor="white", label=f"$e_{p[1]}$ (nível {p[1]})", **estilo)
            a = analises[nome]
            n = np.arange(N_CURVA + 1)
            ax.semilogy(n, a["Cmax"] * a["lam2"] ** n, color="0.6", linewidth=1.8, zorder=0,
                        label=r"cota $C\,|\lambda_2|^n$")
            ax.axvline(K_ANO, color="0.4", linewidth=0.6, linestyle=":")
            ax.text(K_ANO + 2, 3.0, "52 semanas", fontsize=6, color="0.3", va="top")
            mv = virgula(f"{a['resumo']['meia_vida_semanas']:.1f}")
            ax.set_title(f"{NOMES[nome]} ($n_{{1/2}}$ = {mv} sem.)")
            ax.set_xlabel("semanas n")
            ax.set_ylim(1e-8, 5.0)
        eixos[0].set_ylabel(r"$\|e_i \hat{P}^{\,n} - \pi\|_1$")
        fig.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=6, ncol=5, loc="outside lower center")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 4 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    cont = e2.contagens(comum.carregar_series(manifesto, raiz))
    analises = {nome: analisar(nome, cbind.estimate_P(cont[nome].C, 0.0)) for nome in MATRIZES}

    _csv(pd.concat([a["espectro"] for a in analises.values()], ignore_index=True), tabelas / "e4_espectro.csv")
    _csv(pd.concat([a["polinomio"] for a in analises.values()], ignore_index=True), tabelas / "e4_polinomio.csv")
    _csv(pd.DataFrame([a["resumo"] for a in analises.values()]), tabelas / "e4_resumo.csv")
    _csv(pd.concat([a["p52"] for a in analises.values()], ignore_index=True), tabelas / "e4_P52.csv")
    curvas = pd.concat([a["curvas"] for a in analises.values()], ignore_index=True)
    _csv(curvas, tabelas / "e4_distancia_pi.csv")
    ver = pd.DataFrame([x for a in analises.values() for x in a["verificacoes"]] + verificar_tabela1(),
                       columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e4.csv")
    figura_distancia(curvas, analises, figuras / "e4_distancia_pi")

    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "meia_vida": {n: round(a["resumo"]["meia_vida_semanas"], 3) for n, a in analises.items()},
              "kappa1": {n: round(a["resumo"]["kappa1_V"], 3) for n, a in analises.items()}}
    print(f"[etapa4] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"meia-vida (semanas): {resumo['meia_vida']}; κ1(V): {resumo['kappa1']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 4: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e4.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
