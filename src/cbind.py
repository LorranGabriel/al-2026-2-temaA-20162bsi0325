# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – ponte ctypes para libmarkov (caminho C)
"""Ponte Python ↔ C (ctypes) para a biblioteca ``libmarkov``.

Este módulo é o **caminho C** das verificações independentes; o caminho
numpy está em :mod:`src.markov`.

Convenções (espelham ``src/c/markov.h``):

* matrizes são convertidas para ``float64`` contíguo em ordem C (row-major)
  com :func:`numpy.ascontiguousarray`; vetores inteiros para ``numpy.intc``;
* toda saída é um array numpy **novo**, alocado aqui e entregue ao C como
  buffer; a memória pertence ao Python (coletor de lixo do numpy) e o C nunca
  a libera. Por isso não há aliasing entre entradas e saídas;
* um código de retorno diferente de ``MK_OK`` vira :class:`MarkovError`, com
  as exceções documentadas em :func:`power_method`, :func:`check_stochastic`
  e :func:`primitivity_index`, em que o "erro" é um resultado a analisar.

A biblioteca é carregada na primeira chamada; se não existir, é compilada
com ``make lib``. A versão de ABI é conferida no carregamento.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
ABI_ESPERADA = 1

# Códigos de mk_status (src/c/markov.h).
MK_OK = 0
MK_ERR_NULL = -1
MK_ERR_DIM = -2
MK_ERR_ARG = -3
MK_ERR_ALIAS = -4
MK_ERR_ALLOC = -5
MK_ERR_SINGULAR = -6
MK_ERR_ZERO_ROW = -7
MK_ERR_NOT_STOCHASTIC = -8
MK_ERR_NO_CONVERGENCE = -9
MK_ERR_NOT_PRIMITIVE = -10


class MarkovError(RuntimeError):
    """Erro devolvido por uma função de ``libmarkov``.

    Attributes:
        funcao: nome da função C chamada.
        codigo: código ``mk_status`` (negativo).
    """

    def __init__(self, funcao: str, codigo: int) -> None:
        self.funcao = funcao
        self.codigo = codigo
        super().__init__(f"{funcao}: código {codigo} ({mensagem_erro(codigo)})")


# ------------------------------------------------------------------ carga

def caminho_biblioteca() -> Path:
    """Caminho da biblioteca compartilhada gerada por ``make lib``."""
    if sys.platform.startswith("win"):
        ext = "dll"
    elif sys.platform == "darwin":
        ext = "dylib"
    else:
        ext = "so"
    return RAIZ / "build" / f"libmarkov.{ext}"


def compilar_biblioteca(somente_se_ausente: bool = True) -> Path:
    """Executa ``make lib`` na raiz do repositório.

    Args:
        somente_se_ausente: se ``True``, não faz nada quando a biblioteca já
            existe (comportamento do ``run_all.py``). Se ``False``, chama o
            ``make`` sempre; ele recompila apenas se ``markov.c``/``markov.h``
            forem mais novos que a biblioteca (comportamento do pytest).

    Returns:
        Caminho da biblioteca.

    Raises:
        RuntimeError: se ``make`` não existe e a biblioteca também não, ou se
            a compilação falha (a saída do compilador vai na mensagem).
    """
    lib = caminho_biblioteca()
    if somente_se_ausente and lib.is_file():
        return lib
    if shutil.which("make") is None:
        if lib.is_file():
            return lib
        raise RuntimeError("'make' não encontrado e build/libmarkov ausente. "
                           "Instale gcc e make (Ubuntu: sudo apt install build-essential).")
    proc = subprocess.run(["make", "lib"], cwd=RAIZ, capture_output=True, text=True)
    if proc.returncode != 0 or not lib.is_file():
        raise RuntimeError(f"'make lib' falhou (código {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return lib


_D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_I = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
_c_int = ctypes.c_int
_c_double = ctypes.c_double
_pint = ctypes.POINTER(ctypes.c_int)
_pdouble = ctypes.POINTER(ctypes.c_double)

# nome: (tipo de retorno, tipos dos argumentos) — igual a markov.h.
_ASSINATURAS: dict[str, tuple[object, list[object]]] = {
    "mk_abi_version": (_c_int, []),
    "mk_strerror": (ctypes.c_char_p, [_c_int]),
    "mk_count_transitions": (_c_int, [_I, _I, _c_int, _c_int, _D, _pint]),
    "mk_estimate_P": (_c_int, [_D, _c_int, _c_double, _D]),
    "mk_check_stochastic": (_c_int, [_D, _c_int, _c_double, _pdouble, _pdouble]),
    "mk_matmul": (_c_int, [_D, _D, _c_int, _c_int, _c_int, _D]),
    "mk_vecmat": (_c_int, [_D, _D, _c_int, _D]),
    "mk_norm1": (_c_int, [_D, _c_int, _c_int, _pdouble]),
    "mk_norminf": (_c_int, [_D, _c_int, _c_int, _pdouble]),
    "mk_dist1": (_c_int, [_D, _D, _c_int, _pdouble]),
    "mk_solve": (_c_int, [_D, _D, _c_int, _c_int, _D]),
    "mk_inverse": (_c_int, [_D, _c_int, _D]),
    "mk_det": (_c_int, [_D, _c_int, _pdouble]),
    "mk_stationary_solve": (_c_int, [_D, _c_int, _D]),
    "mk_power_method": (_c_int, [_D, _c_int, _D, _c_double, _c_int, _D, _pint, _D]),
    "mk_evolve": (_c_int, [_D, _c_int, _D, _c_int, _D]),
    "mk_matpow": (_c_int, [_D, _c_int, _c_int, _D, _pint]),
    "mk_matpow_repeated": (_c_int, [_D, _c_int, _c_int, _D]),
    "mk_primitivity_index": (_c_int, [_D, _c_int, _c_int, _pint]),
    "mk_first_passage": (_c_int, [_D, _c_int, _D]),
    "mk_kac_check": (_c_int, [_D, _D, _c_int, _pdouble]),
    "mk_absorbing_split": (_c_int, [_D, _c_int, _I, _D, _D]),
    "mk_fundamental": (_c_int, [_D, _c_int, _D]),
    "mk_absorption_time": (_c_int, [_D, _c_int, _D, _D]),
    "mk_absorption_prob": (_c_int, [_D, _D, _c_int, _c_int, _D]),
    "mk_neumann_partial": (_c_int, [_D, _c_int, _c_int, _D, _pdouble]),
}

_lib: ctypes.CDLL | None = None


def biblioteca() -> ctypes.CDLL:
    """Carrega (uma vez) a biblioteca, declara as assinaturas e confere a ABI.

    Raises:
        RuntimeError: se a ABI compilada difere de :data:`ABI_ESPERADA`.
    """
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(compilar_biblioteca(somente_se_ausente=True)))
        for nome, (restype, argtypes) in _ASSINATURAS.items():
            f = getattr(lib, nome)
            f.restype = restype
            f.argtypes = argtypes
        abi = lib.mk_abi_version()
        if abi != ABI_ESPERADA:
            raise RuntimeError(f"libmarkov com ABI {abi}; cbind.py espera {ABI_ESPERADA}. Rode 'make clean lib'.")
        _lib = lib
    return _lib


def mensagem_erro(codigo: int) -> str:
    """Mensagem de ``mk_strerror`` para um código de status."""
    return biblioteca().mk_strerror(codigo).decode("utf-8")


# ------------------------------------------------------------- conversões

def _matriz(A: object, nome: str = "A") -> np.ndarray:
    a = np.ascontiguousarray(A, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{nome} deve ser 2-D; recebido shape {a.shape}")
    return a


def _quadrada(A: object, nome: str = "P") -> np.ndarray:
    a = _matriz(A, nome)
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"{nome} deve ser quadrada; recebido shape {a.shape}")
    return a


def _vetor(x: object, n: int | None = None, nome: str = "x") -> np.ndarray:
    v = np.ascontiguousarray(x, dtype=np.float64)
    if v.ndim != 1 or (n is not None and v.shape[0] != n):
        raise ValueError(f"{nome} deve ser 1-D de tamanho {n}; recebido shape {v.shape}")
    return v


def _verificar(nome: str, codigo: int) -> None:
    if codigo != MK_OK:
        raise MarkovError(nome, codigo)


# ------------------------------------------------ 1. contagens e estimação

def count_transitions(level: object, week_ord: object, n: int = 4) -> tuple[np.ndarray, int]:
    """Matriz de contagens C (n×n) e nº de transições válidas (``mk_count_transitions``).

    Args:
        level: níveis 1..n por registro; qualquer outro valor = sem nível.
        week_ord: ordinal da semana epidemiológica, estritamente crescente.
        n: número de estados.
    """
    lv = np.ascontiguousarray(level, dtype=np.intc)
    wo = np.ascontiguousarray(week_ord, dtype=np.intc)
    if lv.ndim != 1 or lv.shape != wo.shape:
        raise ValueError("level e week_ord devem ser 1-D e do mesmo tamanho")
    C = np.empty((n, n))
    nv = _c_int(0)
    _verificar("mk_count_transitions",
               biblioteca().mk_count_transitions(lv, wo, lv.shape[0], n, C, ctypes.byref(nv)))
    return C, nv.value


def estimate_P(C: object, alpha: float = 0.0) -> np.ndarray:
    """P̂ com p_ij = (n_ij + α)/(n_i + nα) (``mk_estimate_P``)."""
    c = _quadrada(C, "C")
    P = np.empty_like(c)
    _verificar("mk_estimate_P", biblioteca().mk_estimate_P(c, c.shape[0], float(alpha), P))
    return P


def check_stochastic(P: object, tol: float = 1e-12) -> tuple[bool, float, float]:
    """Verifica P ≥ 0 e |P·1 − 1| ≤ tol (``mk_check_stochastic``).

    Returns:
        (estocástica?, max_i |soma da linha i − 1|, menor entrada). Não lança
        exceção quando a matriz reprova: a reprovação é o resultado.
    """
    p = _quadrada(P)
    err, menor = _c_double(0.0), _c_double(0.0)
    st = biblioteca().mk_check_stochastic(p, p.shape[0], float(tol), ctypes.byref(err), ctypes.byref(menor))
    if st not in (MK_OK, MK_ERR_NOT_STOCHASTIC):
        raise MarkovError("mk_check_stochastic", st)
    return st == MK_OK, err.value, menor.value


# ----------------------------------------------------- 3. produtos e normas

def matmul(A: object, B: object) -> np.ndarray:
    """C = A·B para A (m×k) e B (k×p) (``mk_matmul``)."""
    a, b = _matriz(A, "A"), _matriz(B, "B")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"dimensões incompatíveis: {a.shape} · {b.shape}")
    C = np.empty((a.shape[0], b.shape[1]))
    _verificar("mk_matmul", biblioteca().mk_matmul(a, b, a.shape[0], a.shape[1], b.shape[1], C))
    return C


def vecmat(x: object, A: object) -> np.ndarray:
    """y = x·A com x vetor-linha (``mk_vecmat``)."""
    a = _quadrada(A, "A")
    v = _vetor(x, a.shape[0])
    y = np.empty(a.shape[0])
    _verificar("mk_vecmat", biblioteca().mk_vecmat(v, a, a.shape[0], y))
    return y


def norm1(A: object) -> float:
    """||A||_1 = máxima soma absoluta de coluna (``mk_norm1``)."""
    a = _matriz(A)
    out = _c_double(0.0)
    _verificar("mk_norm1", biblioteca().mk_norm1(a, a.shape[0], a.shape[1], ctypes.byref(out)))
    return out.value


def norminf(A: object) -> float:
    """||A||_∞ = máxima soma absoluta de linha (``mk_norminf``)."""
    a = _matriz(A)
    out = _c_double(0.0)
    _verificar("mk_norminf", biblioteca().mk_norminf(a, a.shape[0], a.shape[1], ctypes.byref(out)))
    return out.value


def dist1(x: object, y: object) -> float:
    """||x − y||_1 (``mk_dist1``); aceita vetores ou matrizes de mesmo formato."""
    a = np.ascontiguousarray(x, dtype=np.float64).ravel()
    b = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("x e y devem ter o mesmo número de entradas")
    out = _c_double(0.0)
    _verificar("mk_dist1", biblioteca().mk_dist1(a, b, a.shape[0], ctypes.byref(out)))
    return out.value


# ------------------------------------------------ 4. eliminação gaussiana

def solve(A: object, B: object) -> np.ndarray:
    """Resolve A·X = B por eliminação gaussiana com pivotamento parcial (``mk_solve``).

    B pode ser vetor (devolve vetor) ou matriz n×nrhs.
    """
    a = _quadrada(A, "A")
    b = np.ascontiguousarray(B, dtype=np.float64)
    vetor = b.ndim == 1
    b2 = np.ascontiguousarray(b.reshape(-1, 1) if vetor else b)
    if b2.ndim != 2 or b2.shape[0] != a.shape[0]:
        raise ValueError(f"B incompatível com A: {b.shape} vs {a.shape}")
    X = np.empty_like(b2)
    _verificar("mk_solve", biblioteca().mk_solve(a, b2, a.shape[0], b2.shape[1], X))
    return X.ravel() if vetor else X


def inverse(A: object) -> np.ndarray:
    """A^{-1} resolvendo A·X = I (``mk_inverse``)."""
    a = _quadrada(A, "A")
    X = np.empty_like(a)
    _verificar("mk_inverse", biblioteca().mk_inverse(a, a.shape[0], X))
    return X


def det(A: object) -> float:
    """det A pelo produto dos pivôs com sinal das trocas (``mk_det``)."""
    a = _quadrada(A, "A")
    out = _c_double(0.0)
    _verificar("mk_det", biblioteca().mk_det(a, a.shape[0], ctypes.byref(out)))
    return out.value


# ------------------------------------------ 5. distribuição estacionária

def stationary_solve(P: object) -> np.ndarray:
    """π por (Pᵀ − I)πᵀ = 0 com a última equação trocada por π·1 = 1 (``mk_stationary_solve``)."""
    p = _quadrada(P)
    pi = np.empty(p.shape[0])
    _verificar("mk_stationary_solve", biblioteca().mk_stationary_solve(p, p.shape[0], pi))
    return pi


@dataclass(frozen=True)
class ResultadoPotencias:
    """Resultado do método das potências.

    Attributes:
        pi: último iterado π(k).
        iteracoes: nº de produtos vetor×matriz efetuados.
        diferencas: ||π(k) − π(k−1)||_1 para k = 1..iteracoes.
        convergiu: se o critério ||π(k) − π(k−1)||_1 < tol foi atingido.
    """

    pi: np.ndarray
    iteracoes: int
    diferencas: np.ndarray
    convergiu: bool


def power_method(P: object, pi0: object, tol: float = 1e-12, max_iter: int = 100_000) -> ResultadoPotencias:
    """Iteração explícita π(k+1) = π(k)·P até ||π(k+1) − π(k)||_1 < tol (``mk_power_method``).

    Não lança exceção quando ``max_iter`` é atingido: devolve
    ``convergiu=False`` com o último iterado, para análise.
    """
    p = _quadrada(P)
    n = p.shape[0]
    x0 = _vetor(pi0, n, "pi0")
    pi = np.empty(n)
    hist = np.empty(max_iter)
    it = _c_int(0)
    st = biblioteca().mk_power_method(p, n, x0, float(tol), int(max_iter), pi, ctypes.byref(it), hist)
    if st not in (MK_OK, MK_ERR_NO_CONVERGENCE):
        raise MarkovError("mk_power_method", st)
    return ResultadoPotencias(pi, it.value, hist[: it.value].copy(), st == MK_OK)


def evolve(P: object, pi0: object, steps: int) -> np.ndarray:
    """Trajetória π(t) = π(t−1)·P, t = 0..steps, em uma matriz (steps+1)×n (``mk_evolve``)."""
    p = _quadrada(P)
    n = p.shape[0]
    x0 = _vetor(pi0, n, "pi0")
    traj = np.empty((int(steps) + 1, n))
    _verificar("mk_evolve", biblioteca().mk_evolve(p, n, x0, int(steps), traj))
    return traj


# ---------------------------------------------- 6. potências e primitividade

def matpow(P: object, k: int) -> tuple[np.ndarray, int]:
    """P^k por quadrados sucessivos (``mk_matpow``).

    Returns:
        (P^k, nº de produtos matriciais efetuados).
    """
    p = _quadrada(P)
    Pk = np.empty_like(p)
    mult = _c_int(0)
    _verificar("mk_matpow", biblioteca().mk_matpow(p, p.shape[0], int(k), Pk, ctypes.byref(mult)))
    return Pk, mult.value


def matpow_repeated(P: object, k: int) -> np.ndarray:
    """P^k por k−1 produtos sucessivos (``mk_matpow_repeated``)."""
    p = _quadrada(P)
    Pk = np.empty_like(p)
    _verificar("mk_matpow_repeated", biblioteca().mk_matpow_repeated(p, p.shape[0], int(k), Pk))
    return Pk


def primitivity_index(P: object, kmax: int = 0) -> int | None:
    """Menor k ≤ kmax com P^k > 0 (``mk_primitivity_index``).

    ``kmax <= 0`` usa o limite de Wielandt (n−1)²+1. Devolve ``None`` se
    nenhum k ≤ kmax serve (com o limite de Wielandt: P não é primitiva).
    """
    p = _quadrada(P)
    k = _c_int(0)
    st = biblioteca().mk_primitivity_index(p, p.shape[0], int(kmax), ctypes.byref(k))
    if st == MK_ERR_NOT_PRIMITIVE:
        return None
    _verificar("mk_primitivity_index", st)
    return k.value


def wielandt(n: int) -> int:
    """Limite de Wielandt (n−1)²+1 para o índice de primitividade."""
    return (n - 1) ** 2 + 1


# ------------------------------------------------------ 7. primeira passagem

def first_passage(P: object) -> np.ndarray:
    """Matriz M de tempos médios de primeira passagem (``mk_first_passage``)."""
    p = _quadrada(P)
    M = np.empty_like(p)
    _verificar("mk_first_passage", biblioteca().mk_first_passage(p, p.shape[0], M))
    return M


def kac_check(M: object, pi: object) -> float:
    """max_j |m_jj − 1/π_j| (``mk_kac_check``)."""
    m = _quadrada(M, "M")
    v = _vetor(pi, m.shape[0], "pi")
    out = _c_double(0.0)
    _verificar("mk_kac_check", biblioteca().mk_kac_check(m, v, m.shape[0], ctypes.byref(out)))
    return out.value


# ------------------------------------------------------ 8. cadeia absorvente

def _mascara(absorvente: object, n: int) -> np.ndarray:
    m = np.ascontiguousarray(absorvente, dtype=np.intc)
    if m.shape != (n,):
        raise ValueError(f"máscara de absorventes deve ter tamanho {n}")
    return m


def absorbing_split(P: object, absorvente: object) -> tuple[np.ndarray, np.ndarray]:
    """Blocos Q (transientes) e R (transientes→absorventes) de P (``mk_absorbing_split``).

    Args:
        absorvente: máscara 0/1 de tamanho n (1 = estado tornado absorvente).
    """
    p = _quadrada(P)
    n = p.shape[0]
    m = _mascara(absorvente, n)
    na = int(np.count_nonzero(m == 1))
    nt = n - na
    Q = np.empty((nt, nt))
    R = np.empty((nt, na))
    _verificar("mk_absorbing_split", biblioteca().mk_absorbing_split(p, n, m, Q, R))
    return Q, R


def fundamental(Q: object) -> np.ndarray:
    """N = (I − Q)^{-1} (``mk_fundamental``)."""
    q = _quadrada(Q, "Q")
    N = np.empty_like(q)
    _verificar("mk_fundamental", biblioteca().mk_fundamental(q, q.shape[0], N))
    return N


def absorption_time(N: object) -> tuple[np.ndarray, np.ndarray]:
    """t = N·1 e Var = (2N − I)t − t∘t (``mk_absorption_time``)."""
    nm = _quadrada(N, "N")
    t = np.empty(nm.shape[0])
    var = np.empty(nm.shape[0])
    _verificar("mk_absorption_time", biblioteca().mk_absorption_time(nm, nm.shape[0], t, var))
    return t, var


def absorption_prob(N: object, R: object) -> np.ndarray:
    """B = N·R (``mk_absorption_prob``)."""
    nm = _quadrada(N, "N")
    r = _matriz(R, "R")
    if r.shape[0] != nm.shape[0]:
        raise ValueError(f"R deve ter {nm.shape[0]} linhas")
    B = np.empty((nm.shape[0], r.shape[1]))
    _verificar("mk_absorption_prob", biblioteca().mk_absorption_prob(nm, r, nm.shape[0], r.shape[1], B))
    return B


def neumann_partial(Q: object, K: int) -> tuple[np.ndarray, float]:
    """S_K = Σ_{k=0..K} Q^k e ||Q^K||_∞ (``mk_neumann_partial``)."""
    q = _quadrada(Q, "Q")
    S = np.empty_like(q)
    qk = _c_double(0.0)
    _verificar("mk_neumann_partial", biblioteca().mk_neumann_partial(q, q.shape[0], int(K), S, ctypes.byref(qk)))
    return S, qk.value


def absorbing_chain(P: object, absorvente: object) -> dict[str, np.ndarray]:
    """Encadeia split → N → (t, Var) → B para uma máscara de absorventes.

    Returns:
        Dicionário com Q, R, N, t, var e B (estados em ordem crescente).
    """
    Q, R = absorbing_split(P, absorvente)
    N = fundamental(Q)
    t, var = absorption_time(N)
    return {"Q": Q, "R": R, "N": N, "t": t, "var": var, "B": absorption_prob(N, R)}
# [/IA]
