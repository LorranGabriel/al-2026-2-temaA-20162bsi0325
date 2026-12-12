# [IA] Claude Code (claude-opus-5-5) – 2026-12-12 – Etapa 3: π por três métodos, método das potências, primitividade e ocupação
"""Etapa 3 — Para onde a cadeia vai no longo prazo?

Executada por ``run_all.py`` depois das Etapas 1 e 2. Usa P̂ de máxima
verossimilhança (α = 0, decisão A19) de Serra, do escolhido (Vitória) e do
ES agregado, recalculada dos dados congelados pelas funções da Etapa 2.

Métodos para π (Seção 6):

i. sistema linear (Pᵀ − I)πᵀ = 0 com a última equação trocada por π·1 = 1:
   ``mk_stationary_solve`` (C, eliminação gaussiana com pivotamento parcial) e,
   como conferência, ``numpy.linalg.solve`` (LAPACK ``dgesv``, fatoração LU com
   pivotamento parcial);
ii. método das potências escrito explicitamente, π(k+1) = π(k)P̂, a partir de
   e1, e4 e da distribuição uniforme, até ||π(k+1) − π(k)||_1 < 10⁻¹²:
   ``mk_power_method`` (laço em C) e :func:`potencias_python` (laço em Python);
iii. autovetor à esquerda de λ = 1: ``numpy.linalg.eig`` sobre P̂ᵀ (LAPACK
   ``dgeev``: redução a Hessenberg e iteração QR com deslocamentos).

Saídas:

* ``results/tabelas/e3_estacionaria.csv`` — π por método e partida, |Σπ − 1|,
  resíduo ||πP̂ − π||_1 e distância ao sistema linear em C;
* ``results/tabelas/e3_potencias.csv`` — iterações (C e Python), |λ2|, taxa
  empírica de contração, iterações e erro previstos a partir de |λ2|;
* ``results/tabelas/e3_convergencia_potencias.csv`` — ||π(k) − π(k−1)||_1 por
  iteração (dados da figura);
* ``results/tabelas/e3_primitividade.csv`` — menor k com P̂^k > 0 por três
  caminhos e limite de Wielandt (n − 1)² + 1;
* ``results/tabelas/e3_ocupacao.csv`` — π contra a frequência de ocupação de
  cada nível e contra a frequência dos estados de origem das transições;
* ``results/tabelas/e3_ocupacao_anual.csv`` e ``e3_simulacao_anual.csv`` —
  ocupação por ano epidemiológico, ||f_ano − π||_1 e, para Serra e o
  escolhido, a faixa de 95% da mesma distância em anos simulados da cadeia
  estacionária (``default_rng(2026)``);
* ``results/tabelas/verificacao_e3.csv``;
* ``results/figuras/e3_convergencia_potencias.{pdf,png}`` e
  ``e3_ocupacao_anual.{pdf,png}``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

if __package__ in (None, ""):  # execução como script: python src/etapa3.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cbind, comum  # noqa: E402
from src import etapa2 as e2  # noqa: E402
from src import markov as ref  # noqa: E402
from src.graficos import ESTILO, formatador_virgula, plt, salvar_figura, virgula  # noqa: E402

MATRIZES = e2.MATRIZES
NOMES = e2.NOMES
N_ESTADOS = len(comum.NIVEIS)
TOL_METODOS = 1e-10      # enunciado: concordância entre os três métodos
TOL_POTENCIAS = 1e-12    # enunciado: critério de parada do método das potências
TOL_RESIDUO = 1e-10      # resíduo ||πP̂ − π||_1: o enunciado pede o registro; tolerância do projeto = a da concordância (A21)
TOL_SOMA = 1e-12
TOL_ITERACOES = 1        # C × Python: ordens de soma diferentes podem antecipar/atrasar o critério em 1
TOL_IDENTIDADE = 1e-9    # identidades exatas em aritmética de ponto flutuante (contagens até 44.694)
TOL_TABELA1 = 1e-6       # enunciado: valores da Tabela 1 com erro absoluto < 10⁻⁶
MAX_ITER = 100_000
PARTIDAS = {"e1": np.eye(N_ESTADOS)[0], "e4": np.eye(N_ESTADOS)[N_ESTADOS - 1],
            "uniforme": np.full(N_ESTADOS, 1.0 / N_ESTADOS)}
N_SIMULACAO = 5000
SEMANAS_SIMULADAS = 52
MATRIZES_SIMULADAS = ("serra", "vitoria")  # séries únicas; o ES agrega 78 séries correlacionadas (A20)

# Matriz de referência e valores da Tabela 1 do enunciado (dados fictícios).
P_REF = np.array([[0.90, 0.08, 0.02, 0.00],
                  [0.20, 0.65, 0.13, 0.02],
                  [0.05, 0.15, 0.65, 0.15],
                  [0.00, 0.05, 0.20, 0.75]])
PI_TABELA1 = np.array([0.498970, 0.205954, 0.174125, 0.120951])
K_TABELA1 = 2


# ------------------------------------------------------------ métodos

def potencias_python(P: np.ndarray, pi0: np.ndarray, tol: float = TOL_POTENCIAS,
                     max_iter: int = MAX_ITER) -> tuple[np.ndarray, int, np.ndarray]:
    """Segundo caminho do método das potências: o mesmo laço de ``mk_power_method`` em Python.

    π(k+1) = π(k)P até ||π(k+1) − π(k)||_1 < tol, sem renormalizar.

    Returns:
        (último iterado, nº de produtos vetor×matriz, diferenças por iteração).

    Raises:
        RuntimeError: se ``max_iter`` for atingido sem convergência.
    """
    x = np.asarray(pi0, dtype=np.float64).copy()
    P = np.asarray(P, dtype=np.float64)
    difs = []
    for k in range(1, max_iter + 1):
        y = x @ P
        difs.append(float(np.abs(y - x).sum()))
        x = y
        if difs[-1] < tol:
            return x, k, np.array(difs)
    raise RuntimeError(f"método das potências (Python) sem convergência em {max_iter} iterações")


def taxa_empirica(difs: np.ndarray) -> float:
    """Contração média por iteração na segunda metade: (d_K / d_m)^(1/(K − m)), m = ⌈K/2⌉.

    Se d_k ≈ c|λ2|^k (Eq. E3.4), a taxa estima |λ2|.
    """
    K = len(difs)
    m = (K + 1) // 2
    return float((difs[K - 1] / difs[m - 1]) ** (1.0 / (K - m)))


def menor_k_numerico(P: np.ndarray, kmax: int) -> int | None:
    """Terceiro caminho para o índice de primitividade: potências numéricas P^k (numpy).

    Com P >= 0 não há cancelamento: (P^k)_ij é soma de produtos não negativos,
    nula exatamente quando nenhum caminho de comprimento k liga i a j (sem
    underflow para as matrizes do trabalho, cujas menores entradas positivas
    são da ordem de 10⁻⁵).
    """
    for k in range(1, kmax + 1):
        if np.all(np.linalg.matrix_power(P, k) > 0):
            return k
    return None


def fronteiras(serie: comum.Serie) -> tuple[np.ndarray, np.ndarray]:
    """Nº de trechos (com pelo menos uma transição) que começam e que terminam em cada nível."""
    d = serie.dados
    com_nivel = d[d["nivel"] >= 1]
    o, nv = com_nivel["ordinal"].to_numpy(), com_nivel["nivel"].to_numpy()
    inicios, fins = np.zeros(N_ESTADOS), np.zeros(N_ESTADOS)
    if o.size == 0:
        return inicios, fins
    cortes = np.flatnonzero(np.diff(o) != 1)
    comeco = np.concatenate(([0], cortes + 1))
    fim = np.concatenate((cortes, [o.size - 1]))
    for a, b in zip(comeco, fim):
        if b > a:
            inicios[nv[a] - 1] += 1
            fins[nv[b] - 1] += 1
    return inicios, fins


def ocupacao(series: list[comum.Serie]) -> np.ndarray:
    """Semanas em cada nível (somadas nas séries dadas)."""
    nv = np.concatenate([s.dados["nivel"].to_numpy() for s in series])
    return np.array([np.count_nonzero(nv == k) for k in comum.NIVEIS], dtype=np.float64)


def ocupacao_anual(series: list[comum.Serie]) -> pd.DataFrame:
    """Semanas em cada nível por ano epidemiológico (ano = SE // 100)."""
    d = pd.concat([s.dados[["SE", "nivel"]] for s in series], ignore_index=True)
    d = d[d["nivel"] >= 1].assign(ano=lambda x: x["SE"] // 100)
    tab = pd.crosstab(d["ano"], d["nivel"]).reindex(columns=list(comum.NIVEIS), fill_value=0)
    tab.columns = [f"semanas_{k}" for k in comum.NIVEIS]
    return tab.reset_index()


def simular_distancias(P: np.ndarray, pi: np.ndarray, semanas: int, n_sim: int,
                       rng: np.random.Generator) -> np.ndarray:
    """||f − π||_1 em ``n_sim`` anos simulados de ``semanas`` semanas da cadeia estacionária.

    X_0 ~ π e X_{t+1} ~ linha X_t de P (sorteio pela função de distribuição
    acumulada da linha); f = fração das semanas do ano em cada nível.
    """
    acum = np.cumsum(P, axis=1)
    acum[:, -1] = 1.0
    x = np.minimum(np.searchsorted(np.cumsum(pi), rng.random(n_sim), side="right"), N_ESTADOS - 1)
    contagem = np.zeros((n_sim, N_ESTADOS))
    linhas = np.arange(n_sim)
    for _ in range(semanas):
        contagem[linhas, x] += 1
        u = rng.random(n_sim)
        x = np.minimum((u[:, None] >= acum[x]).sum(axis=1), N_ESTADOS - 1)
    return np.abs(contagem / semanas - pi).sum(axis=1)


def estacionarias(P: np.ndarray) -> dict[str, object]:
    """π pelos três métodos (e conferências), com as saídas do método das potências."""
    pot_c = {nome: cbind.power_method(P, x0, TOL_POTENCIAS, MAX_ITER) for nome, x0 in PARTIDAS.items()}
    for nome, r in pot_c.items():
        if not r.convergiu:
            raise RuntimeError(f"mk_power_method sem convergência a partir de {nome}")
    pot_py = {nome: potencias_python(P, x0) for nome, x0 in PARTIDAS.items()}
    return {"sistema_C": cbind.stationary_solve(P), "sistema_numpy": ref.estacionaria_sistema(P),
            "autovetor": ref.estacionaria_autovetor(P), "potencias_C": pot_c, "potencias_py": pot_py}


# ------------------------------------------------------------ análise de uma matriz

def _residuo(pi: np.ndarray, P: np.ndarray) -> float:
    """||πP − π||_1 com o produto vetor×matriz do núcleo C."""
    return cbind.dist1(cbind.vecmat(pi, P), pi)


def analisar(nome: str, P: np.ndarray) -> dict[str, object]:
    """π por três métodos, potências e primitividade de uma matriz (sem os dados da série)."""
    est = estacionarias(P)
    pi = est["sistema_C"]
    lam = ref.espectro(P)
    lam2 = float(np.abs(lam[1]))
    v = comum.linha_verificacao

    metodos = [("sistema linear", "C mk_stationary_solve", "", pi),
               ("sistema linear", "numpy.linalg.solve", "", est["sistema_numpy"]),
               ("autovetor de P̂ᵀ", "numpy.linalg.eig", "", est["autovetor"])]
    metodos += [("potências", "C mk_power_method", p, r.pi) for p, r in est["potencias_C"].items()]
    metodos += [("potências", "Python (laço explícito)", p, r[0]) for p, r in est["potencias_py"].items()]
    linhas_pi = [{"matriz": nome, "metodo": m, "implementacao": impl, "partida": part,
                  **{f"pi_{i + 1}": x[i] for i in range(N_ESTADOS)},
                  "soma_menos_1": float(x.sum() - 1.0), "residuo_l1": _residuo(x, P),
                  "dist_l1_sistema_C": float(np.abs(x - pi).sum())} for m, impl, part, x in metodos]

    linhas_pot, conv = [], []
    for p in PARTIDAS:
        rc, (x_py, it_py, d_py) = est["potencias_C"][p], est["potencias_py"][p]
        rho = taxa_empirica(rc.diferencas)
        d1, dK = float(rc.diferencas[0]), float(rc.diferencas[-1])
        linhas_pot.append({"matriz": nome, "partida": p, "iteracoes_C": rc.iteracoes, "iteracoes_python": it_py,
                           "primeira_diferenca": d1, "ultima_diferenca": dK, "lambda2_modulo": lam2,
                           "taxa_empirica": rho,
                           "iteracoes_previstas": 1.0 + np.log(TOL_POTENCIAS / d1) / np.log(lam2),
                           "erro_observado": float(np.abs(rc.pi - pi).sum()),
                           "erro_previsto": dK * lam2 / (1.0 - lam2)})
        conv.append(pd.DataFrame({"matriz": nome, "partida": p, "k": np.arange(1, rc.iteracoes + 1),
                                  "diferenca": rc.diferencas}))

    W = cbind.wielandt(N_ESTADOS)
    k_c, k_np, k_num = cbind.primitivity_index(P), ref.indice_primitividade(P), menor_k_numerico(P, W)
    zeros_ant = int(np.count_nonzero(np.linalg.matrix_power(P, k_c - 1) == 0)) if k_c and k_c > 1 else 0
    prim = {"matriz": nome, "zeros_P": int(np.count_nonzero(P == 0)), "diagonal_positiva": bool(np.all(np.diag(P) > 0)),
            "menor_k_C_booleano": k_c, "menor_k_numpy_booleano": k_np, "menor_k_numerico": k_num,
            "wielandt": W, "zeros_P_k_menos_1": zeros_ant, "lambda2_modulo": lam2}

    verif = [v("π: autovetor × sistema linear", nome, "numpy eig (autovetor de P̂ᵀ)", "C mk_stationary_solve",
               e2._texto_vetor(est["autovetor"]), e2._texto_vetor(pi), TOL_METODOS,
               discrepancia=float(np.abs(est["autovetor"] - pi).sum())),
             v("π: sistema linear numpy × C", nome, "numpy.linalg.solve", "C mk_stationary_solve",
               e2._texto_vetor(est["sistema_numpy"]), e2._texto_vetor(pi), TOL_METODOS,
               discrepancia=float(np.abs(est["sistema_numpy"] - pi).sum()))]
    for p, r in est["potencias_C"].items():
        verif.append(v(f"π: potências (partida {p}) × sistema linear", nome, "C mk_power_method",
                       "C mk_stationary_solve", e2._texto_vetor(r.pi), e2._texto_vetor(pi), TOL_METODOS,
                       discrepancia=float(np.abs(r.pi - pi).sum())))
    for p in PARTIDAS:
        verif.append(v(f"potências (partida {p}): nº de iterações C × Python", nome, "C mk_power_method",
                       "Python potencias_python", est["potencias_C"][p].iteracoes, est["potencias_py"][p][1],
                       TOL_ITERACOES))
    tab_pi = pd.DataFrame(linhas_pi)
    verif += [
        v("resíduo ||πP̂ − π||_1: máximo entre os métodos", nome, "C mk_vecmat + mk_dist1", "0",
          float(tab_pi["residuo_l1"].max()), 0.0, TOL_RESIDUO),
        v("|Σπ − 1|: máximo entre os métodos", nome, "todos os métodos", "1",
          float(tab_pi["soma_menos_1"].abs().max()), 0.0, TOL_SOMA),
        v("π >= 0: menor entrada entre os métodos", nome, "todos os métodos", "0",
          float(tab_pi[[f"pi_{i + 1}" for i in range(N_ESTADOS)]].min().min()), 0.0, 0.0,
          discrepancia=max(0.0, -float(tab_pi[[f"pi_{i + 1}" for i in range(N_ESTADOS)]].min().min()))),
        v("menor k com P̂^k > 0: C booleano × numpy booleano", nome, "C mk_primitivity_index",
          "numpy indice_primitividade", k_c, k_np),
        v("menor k com P̂^k > 0: C booleano × potências numéricas", nome, "C mk_primitivity_index",
          "numpy matrix_power", k_c, k_num),
        v("menor k <= limite de Wielandt (n − 1)² + 1", nome, "menor k", "Wielandt", k_c, W, 0.0,
          discrepancia=1.0 if k_c is None else float(max(0, k_c - W))),
    ]
    return {"pi": pi, "lambda2": lam2, "estacionaria": tab_pi, "potencias": pd.DataFrame(linhas_pot),
            "convergencia": pd.concat(conv, ignore_index=True), "primitividade": prim, "verificacoes": verif}


def analisar_ocupacao(nome: str, P: np.ndarray, C: np.ndarray, pi: np.ndarray, series: list[comum.Serie],
                      semanas_e1: np.ndarray) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """π contra as frequências empíricas, com as identidades de fronteira (Eqs. E3.5–E3.7)."""
    v = comum.linha_verificacao
    semanas = ocupacao(series)
    n_i = C.sum(axis=1)
    N = float(n_i.sum())
    r = n_i / N
    inicios = np.sum([fronteiras(s)[0] for s in series], axis=0)
    fins = np.sum([fronteiras(s)[1] for s in series], axis=0)
    defeito = r - r @ P                       # r − rP̂ = (início − fim)/N  (E3.5)
    Z = cbind.inverse(np.eye(N_ESTADOS) - P + np.outer(np.ones(N_ESTADOS), pi))
    norma_Z = float(np.abs(Z).sum(axis=1).max())
    tab = pd.DataFrame({"matriz": nome, "nivel": list(comum.NIVEIS), "pi": pi, "semanas": semanas,
                        "freq_semanas": semanas / semanas.sum(), "n_i": n_i, "freq_origens": r,
                        "inicios_trecho": inicios, "fins_trecho": fins,
                        "pi_menos_freq_semanas": pi - semanas / semanas.sum(), "pi_menos_freq_origens": pi - r})
    verif = [
        v("semanas por nível: recontagem × Etapa 1", nome, "séries congeladas", "e1_auditoria.csv",
          e2._texto_vetor(semanas), e2._texto_vetor(semanas_e1), 0.0,
          discrepancia=float(np.abs(semanas - semanas_e1).max())),
        v("N(r − r P̂) = inícios − fins de trecho", nome, "matriz (r, P̂)", "série (trechos)",
          e2._texto_vetor(N * defeito), e2._texto_vetor(inicios - fins), TOL_IDENTIDADE,
          discrepancia=float(np.abs(N * defeito - (inicios - fins)).max())),
        v("r − π = (r − r P̂) Z, Z = (I − P̂ + 1π)⁻¹", nome, "r − π", "(r − r P̂) Z (C mk_inverse)",
          e2._texto_vetor(r - pi), e2._texto_vetor(defeito @ Z), TOL_IDENTIDADE,
          discrepancia=float(np.abs((r - pi) - defeito @ Z).sum())),
        v("||π − r||_1 <= ||r − r P̂||_1 · ||Z||_∞", nome, "||π − r||_1", "||r − r P̂||_1 · ||Z||_∞",
          float(np.abs(pi - r).sum()), float(np.abs(defeito).sum() * norma_Z), TOL_IDENTIDADE,  # folga de arredondamento
          discrepancia=max(0.0, float(np.abs(pi - r).sum() - np.abs(defeito).sum() * norma_Z))),
    ]
    return tab, verif


def verificar_tabela1() -> list[dict[str, object]]:
    """Os três métodos e o índice de primitividade reproduzem a Tabela 1 (P_ref fictícia)."""
    v = comum.linha_verificacao
    est = estacionarias(P_REF)
    alvo = e2._texto_vetor(PI_TABELA1)
    linhas = [v("Tabela 1: π (sistema linear C)", "pref", "C mk_stationary_solve", "Tabela 1",
                e2._texto_vetor(est["sistema_C"]), alvo, TOL_TABELA1,
                discrepancia=float(np.abs(est["sistema_C"] - PI_TABELA1).max())),
              v("Tabela 1: π (autovetor numpy)", "pref", "numpy eig", "Tabela 1",
                e2._texto_vetor(est["autovetor"]), alvo, TOL_TABELA1,
                discrepancia=float(np.abs(est["autovetor"] - PI_TABELA1).max()))]
    for p, r in est["potencias_C"].items():
        linhas.append(v(f"Tabela 1: π (potências C, partida {p})", "pref", "C mk_power_method", "Tabela 1",
                        e2._texto_vetor(r.pi), alvo, TOL_TABELA1, discrepancia=float(np.abs(r.pi - PI_TABELA1).max())))
    linhas += [v("Tabela 1: menor k com P^k > 0 (C)", "pref", "C mk_primitivity_index", "Tabela 1",
                 cbind.primitivity_index(P_REF), K_TABELA1),
               v("Tabela 1: menor k com P^k > 0 (numpy)", "pref", "numpy indice_primitividade", "Tabela 1",
                 ref.indice_primitividade(P_REF), K_TABELA1)]
    return linhas


# ------------------------------------------------------------ figuras

ESTILOS_PARTIDA = {"e1": {"linestyle": "-", "marker": "o"}, "e4": {"linestyle": "--", "marker": "s"},
                   "uniforme": {"linestyle": ":", "marker": "^"}}
ROTULOS_PARTIDA = {"e1": r"$\pi^{(0)} = e_1$", "e4": r"$\pi^{(0)} = e_4$", "uniforme": r"$\pi^{(0)}$ uniforme"}


def figura_convergencia(conv: pd.DataFrame, lam2: Mapping[str, float], base: Path) -> list[Path]:
    """||π(k) − π(k−1)||_1 em escala log, por partida, com a reta c|λ2|^k e a tolerância."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.3), sharey=True, constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            sub = conv[conv["matriz"] == nome]
            for p in PARTIDAS:
                s = sub[sub["partida"] == p]
                ax.semilogy(s["k"], s["diferenca"], color="black", linewidth=0.8, markersize=3,
                            markevery=max(1, len(s) // 6), markerfacecolor="white", label=ROTULOS_PARTIDA[p],
                            **ESTILOS_PARTIDA[p])
            u = sub[sub["partida"] == "uniforme"]
            k_meio = int(u["k"].iloc[len(u) // 2])
            c = float(u["diferenca"].iloc[len(u) // 2]) / lam2[nome] ** k_meio
            k = np.arange(1, int(sub["k"].max()) + 1)
            ax.semilogy(k, c * lam2[nome] ** k, color="0.55", linewidth=1.6, linestyle="-.", zorder=0,
                        label=r"$c\,|\lambda_2|^k$")
            ax.axhline(TOL_POTENCIAS, color="0.4", linewidth=0.6)
            ax.set_title(f"{NOMES[nome]} (|λ₂| = {virgula(f'{lam2[nome]:.3f}')})")
            ax.set_xlabel("iteração k")
        eixos[0].set_ylabel(r"$\|\pi^{(k)} - \pi^{(k-1)}\|_1$")
        eixos[0].text(2, TOL_POTENCIAS * 1.8, "tolerância 10⁻¹²", fontsize=6, color="0.3")
        eixos[0].legend(frameon=False, fontsize=6, loc="upper right")
        return salvar_figura(fig, base)


def figura_ocupacao_anual(anual: pd.DataFrame, sim: pd.DataFrame, base: Path) -> list[Path]:
    """||f_ano − π||_1 por ano (barras) e, para séries únicas, o quantil 95% simulado (tracejado)."""
    with plt.rc_context(ESTILO):
        fig, eixos = plt.subplots(1, len(MATRIZES), figsize=(6.3, 2.2), sharey=True, constrained_layout=True)
        for ax, nome in zip(eixos, MATRIZES):
            sub = anual[anual["matriz"] == nome]
            ax.bar(sub["ano"], sub["dist_l1_pi"], color="0.6", edgecolor="black", linewidth=0.4, width=0.75)
            q = sim.loc[sim["matriz"] == nome, "q95"]
            if len(q):
                ax.axhline(float(q.iloc[0]), color="black", linestyle="--", linewidth=0.8,
                           label="quantil 95% de anos simulados da cadeia estacionária")
            else:
                ax.text(0.5, 0.97, "sem faixa simulada: soma de\n78 séries correlacionadas", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6, color="0.3")
            ax.set_title(NOMES[nome])
            ax.set_xticks(sub["ano"], [str(a) for a in sub["ano"]], rotation=90)
            ax.yaxis.set_major_locator(MultipleLocator(0.2))  # passos exatos em 1 casa decimal
            ax.yaxis.set_major_formatter(formatador_virgula(1))
        topo = max(float(anual["dist_l1_pi"].max()), float(sim["q95"].max()) if len(sim) else 0.0)
        eixos[0].set_ylim(0.0, 1.35 * topo)
        eixos[0].set_ylabel(r"$\|f_{\mathrm{ano}} - \pi\|_1$")
        fig.legend(*eixos[0].get_legend_handles_labels(), frameon=False, fontsize=6, loc="outside lower center")
        return salvar_figura(fig, base)


# ------------------------------------------------------------ execução

def semanas_etapa1(destino: Path) -> dict[str, np.ndarray]:
    """Semanas em cada nível segundo ``e1_auditoria.csv`` (Serra, escolhido e soma do ES)."""
    caminho = destino / "e1_auditoria.csv"
    if not caminho.is_file():
        raise FileNotFoundError(f"{caminho} não existe: execute a Etapa 1 antes (python run_all.py)")
    aud = pd.read_csv(caminho).set_index("geocode")
    cols = [f"semanas_nivel_{k}" for k in comum.NIVEIS]
    return {"serra": aud.loc[comum.GEOCODE_SERRA, cols].to_numpy(np.float64),
            "vitoria": aud.loc[comum.GEOCODE_ESCOLHIDO, cols].to_numpy(np.float64),
            "es": aud[cols].sum().to_numpy(np.float64)}


def _csv(df: pd.DataFrame, caminho: Path) -> Path:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, lineterminator="\n", float_format="%.12g")
    return caminho


def main(destino: Path = comum.DIR_RESULTS, manifesto: Path = comum.MANIFESTO,
         raiz: Path = comum.RAIZ) -> dict[str, object]:
    """Gera todas as saídas da Etapa 3 em ``destino`` e devolve um resumo."""
    tabelas, figuras = destino / "tabelas", destino / "figuras"
    sem_e1 = semanas_etapa1(destino)
    series = comum.carregar_series(manifesto, raiz)
    cont = e2.contagens(series)
    grupos = {"serra": [series[comum.GEOCODE_SERRA]], "vitoria": [series[comum.GEOCODE_ESCOLHIDO]],
              "es": list(series.values())}
    rng = np.random.default_rng(comum.SEMENTE)

    analises, ocup, anuais, sims, verif = {}, [], [], [], []
    for nome in MATRIZES:
        C = cont[nome].C
        P = cbind.estimate_P(C, 0.0)
        a = analisar(nome, P)
        analises[nome] = a
        tab_oc, ver_oc = analisar_ocupacao(nome, P, C, a["pi"], grupos[nome], sem_e1[nome])
        ocup.append(tab_oc)
        verif += a["verificacoes"] + ver_oc
        an = ocupacao_anual(grupos[nome])
        sem = an[[f"semanas_{k}" for k in comum.NIVEIS]].to_numpy(np.float64)
        f = sem / sem.sum(axis=1, keepdims=True)
        an = an.assign(matriz=nome, semanas_com_nivel=sem.sum(axis=1),
                       **{f"f_{k}": f[:, k - 1] for k in comum.NIVEIS},
                       dist_l1_pi=np.abs(f - a["pi"]).sum(axis=1))
        anuais.append(an)
        if nome in MATRIZES_SIMULADAS:  # ordem fixa: Serra, depois o escolhido, com o mesmo gerador
            d = simular_distancias(P, a["pi"], SEMANAS_SIMULADAS, N_SIMULACAO, rng)
            sims.append({"matriz": nome, "anos_simulados": N_SIMULACAO, "semanas_por_ano": SEMANAS_SIMULADAS,
                         "media": float(d.mean()), "q50": float(np.quantile(d, 0.50)),
                         "q95": float(np.quantile(d, 0.95)), "q99": float(np.quantile(d, 0.99)),
                         "anos_observados": len(an), "anos_acima_q95": int((an["dist_l1_pi"] > np.quantile(d, 0.95)).sum())})
    verif += verificar_tabela1()

    _csv(pd.concat([a["estacionaria"] for a in analises.values()], ignore_index=True), tabelas / "e3_estacionaria.csv")
    _csv(pd.concat([a["potencias"] for a in analises.values()], ignore_index=True), tabelas / "e3_potencias.csv")
    conv = pd.concat([a["convergencia"] for a in analises.values()], ignore_index=True)
    _csv(conv, tabelas / "e3_convergencia_potencias.csv")
    _csv(pd.DataFrame([a["primitividade"] for a in analises.values()]), tabelas / "e3_primitividade.csv")
    _csv(pd.concat(ocup, ignore_index=True), tabelas / "e3_ocupacao.csv")
    anual = pd.concat(anuais, ignore_index=True)
    colunas_anual = (["matriz", "ano", "semanas_com_nivel"] + [f"semanas_{k}" for k in comum.NIVEIS]
                     + [f"f_{k}" for k in comum.NIVEIS] + ["dist_l1_pi"])
    _csv(anual[colunas_anual], tabelas / "e3_ocupacao_anual.csv")
    sim = pd.DataFrame(sims)
    _csv(sim, tabelas / "e3_simulacao_anual.csv")
    ver = pd.DataFrame(verif, columns=comum.COLUNAS_VERIFICACAO)
    _csv(ver, tabelas / "verificacao_e3.csv")
    figura_convergencia(conv, {n: a["lambda2"] for n, a in analises.items()}, figuras / "e3_convergencia_potencias")
    figura_ocupacao_anual(anual, sim, figuras / "e3_ocupacao_anual")

    resumo = {"verificacoes": len(ver), "reprovadas": int((ver["aprovado"] != "sim").sum()),
              "menor_k": {n: a["primitividade"]["menor_k_C_booleano"] for n, a in analises.items()},
              "iteracoes": {n: a["potencias"]["iteracoes_C"].tolist() for n, a in analises.items()}}
    print(f"[etapa3] {resumo['verificacoes']} verificações, {resumo['reprovadas']} reprovadas; "
          f"menor k com P̂^k > 0: {resumo['menor_k']}; iterações (e1, e4, uniforme): {resumo['iteracoes']}.")
    if resumo["reprovadas"]:
        raise RuntimeError(f"Etapa 3: {resumo['reprovadas']} verificações reprovadas (ver verificacao_e3.csv)")
    return resumo


if __name__ == "__main__":
    main()
# [/IA]
