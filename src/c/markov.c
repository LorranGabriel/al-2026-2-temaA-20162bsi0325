/* [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – implementação do núcleo numérico markov.c */
/*
 * markov.c — implementação das funções declaradas em markov.h.
 *
 * Os contratos (pré e pós-condições, códigos de erro, quem aloca e quem
 * libera) estão no header; aqui os comentários descrevem o algoritmo.
 *
 * Memória: toda alocação interna usa malloc e é liberada antes do retorno,
 * inclusive nos caminhos de erro. Nenhuma função guarda estado global.
 */
#include "markov.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================ auxiliares */

/* Índice row-major da entrada (i,j) de uma matriz com p colunas. size_t
 * evita estouro de int em produtos como (steps+1)*n. */
#define IDX(i, j, p) ((size_t)(i) * (size_t)(p) + (size_t)(j))

static int dim_ok(int n) { return n >= 1 && n <= MK_MAX_DIM; }

static double *novo_vetor(size_t quantidade)
{
    return (double *)malloc(quantidade * sizeof(double));
}

static void identidade(double *A, int n)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A[IDX(i, j, n)] = (i == j) ? 1.0 : 0.0;
}

/* C(m×p) = A(m×k)·B(k×p), sem verificações (uso interno).
 * Laço i-l-j: a linha i de C acumula a_il vezes a linha l de B, o que
 * percorre B e C de forma contígua na memória (row-major). */
static void matmul_bruto(const double *A, const double *B, int m, int k, int p,
                         double *C)
{
    for (int i = 0; i < m; i++) {
        double *ci = C + IDX(i, 0, p);
        for (int j = 0; j < p; j++)
            ci[j] = 0.0;
        for (int l = 0; l < k; l++) {
            const double a = A[IDX(i, l, k)];
            const double *bl = B + IDX(l, 0, p);
            for (int j = 0; j < p; j++)
                ci[j] += a * bl[j];
        }
    }
}

/* y = x·A (vetor-linha à esquerda), sem verificações:
 * y é a combinação linear das LINHAS de A com pesos x_i. */
static void vecmat_bruto(const double *x, const double *A, int n, double *y)
{
    for (int j = 0; j < n; j++)
        y[j] = 0.0;
    for (int i = 0; i < n; i++) {
        const double xi = x[i];
        const double *ai = A + IDX(i, 0, n);
        for (int j = 0; j < n; j++)
            y[j] += xi * ai[j];
    }
}

static double dist1_bruto(const double *x, const double *y, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += fabs(x[i] - y[i]);
    return s;
}

/* ||A||_inf = máxima soma absoluta de linha. */
static double norminf_bruto(const double *A, int m, int p)
{
    double maior = 0.0;
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < p; j++)
            s += fabs(A[IDX(i, j, p)]);
        if (s > maior)
            maior = s;
    }
    return maior;
}

/*
 * Eliminação gaussiana com pivotamento parcial sobre a matriz aumentada
 * [a | x], no próprio buffer:
 *   - a (n×n) é reduzida à triangular superior U;
 *   - x (n×nrhs) recebe as mesmas operações de linha, isto é, x <- L^{-1}·P·x
 *     (a substituição progressiva com L acontece junto com a eliminação).
 *   x pode ser NULL quando nrhs == 0 (uso em mk_det).
 * Pivô da coluna k: a linha r >= k de maior |a_rk|. Se esse máximo não
 * supera `limiar`, retorna MK_ERR_SINGULAR. `trocas` (opcional) recebe o
 * número de trocas de linha, que define o sinal do determinante.
 * Custo: (2/3)n³ flops em a e n²·nrhs flops em x.
 */
static int eliminar(double *a, int n, double *x, int nrhs, double limiar,
                    int *trocas)
{
    int s = 0;
    for (int k = 0; k < n; k++) {
        int r = k;
        double maior = fabs(a[IDX(k, k, n)]);
        for (int i = k + 1; i < n; i++) {
            const double v = fabs(a[IDX(i, k, n)]);
            if (v > maior) {
                maior = v;
                r = i;
            }
        }
        if (!(maior > limiar)) { /* também captura NaN */
            if (trocas)
                *trocas = s;
            return MK_ERR_SINGULAR;
        }
        if (r != k) {
            for (int j = 0; j < n; j++) {
                const double t = a[IDX(k, j, n)];
                a[IDX(k, j, n)] = a[IDX(r, j, n)];
                a[IDX(r, j, n)] = t;
            }
            for (int c = 0; c < nrhs; c++) {
                const double t = x[IDX(k, c, nrhs)];
                x[IDX(k, c, nrhs)] = x[IDX(r, c, nrhs)];
                x[IDX(r, c, nrhs)] = t;
            }
            s++;
        }
        const double piv = a[IDX(k, k, n)];
        for (int i = k + 1; i < n; i++) {
            const double l = a[IDX(i, k, n)] / piv; /* multiplicador l_ik */
            a[IDX(i, k, n)] = 0.0;
            for (int j = k + 1; j < n; j++)
                a[IDX(i, j, n)] -= l * a[IDX(k, j, n)];
            for (int c = 0; c < nrhs; c++)
                x[IDX(i, c, nrhs)] -= l * x[IDX(k, c, nrhs)];
        }
    }
    if (trocas)
        *trocas = s;
    return MK_OK;
}

/* Substituição regressiva U·X = Y, no lugar (x entra Y e sai X).
 * Pré: diagonal de u sem zeros (garantido por eliminar). Custo n²·nrhs. */
static void substituir_regressiva(const double *u, int n, double *x, int nrhs)
{
    for (int i = n - 1; i >= 0; i--) {
        const double uii = u[IDX(i, i, n)];
        for (int c = 0; c < nrhs; c++) {
            double s = x[IDX(i, c, nrhs)];
            for (int j = i + 1; j < n; j++)
                s -= u[IDX(i, j, n)] * x[IDX(j, c, nrhs)];
            x[IDX(i, c, nrhs)] = s / uii;
        }
    }
}

/* Resolve a·X = x no lugar (a é destruída; x entra B e sai X), com o
 * limiar de singularidade relativo MK_SINGULAR_RTOL·||a||_inf. */
static int resolver_no_lugar(double *a, int n, double *x, int nrhs)
{
    const double limiar = MK_SINGULAR_RTOL * norminf_bruto(a, n, n);
    const int st = eliminar(a, n, x, nrhs, limiar, NULL);
    if (st != MK_OK)
        return st;
    substituir_regressiva(a, n, x, nrhs);
    return MK_OK;
}

/* ============================================================ 0. Utilidades */

int mk_abi_version(void) { return MK_ABI_VERSION; }

const char *mk_strerror(int code)
{
    switch (code) {
    case MK_OK:                 return "sucesso";
    case MK_ERR_NULL:           return "ponteiro obrigatório nulo";
    case MK_ERR_DIM:            return "dimensão fora do intervalo permitido";
    case MK_ERR_ARG:            return "argumento inválido";
    case MK_ERR_ALIAS:          return "saída coincide com uma entrada";
    case MK_ERR_ALLOC:          return "falha de alocação de memória";
    case MK_ERR_SINGULAR:       return "sistema singular (pivô abaixo da tolerância)";
    case MK_ERR_ZERO_ROW:       return "linha sem transições observadas com alpha = 0";
    case MK_ERR_NOT_STOCHASTIC: return "matriz não estocástica";
    case MK_ERR_NO_CONVERGENCE: return "máximo de iterações atingido sem convergência";
    case MK_ERR_NOT_PRIMITIVE:  return "nenhuma potência estritamente positiva até kmax";
    default:                    return "código de erro desconhecido";
    }
}

/* ================================================ 1. Série -> contagens */

/* Percorre os pares consecutivos de registros (t, t+1) e soma 1 em
 * C[a-1][b-1] somente quando as semanas são vizinhas no calendário
 * epidemiológico (ordinal + 1) e ambas têm nível em [1, n]. */
int mk_count_transitions(const int *level, const int *week_ord, int len,
                         int n, double *C, int *n_valid)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (C == NULL || n_valid == NULL)
        return MK_ERR_NULL;
    if (len < 0)
        return MK_ERR_ARG;
    if (len > 0 && (level == NULL || week_ord == NULL))
        return MK_ERR_NULL;
    for (int t = 0; t + 1 < len; t++)
        if (week_ord[t + 1] <= week_ord[t])
            return MK_ERR_ARG; /* fora de ordem ou semana duplicada */

    for (size_t q = 0; q < IDX(n, 0, n); q++)
        C[q] = 0.0;
    int total = 0;
    for (int t = 0; t + 1 < len; t++) {
        const long long salto = (long long)week_ord[t + 1] - (long long)week_ord[t];
        if (salto != 1)
            continue; /* lacuna: semana(s) ausente(s) entre t e t+1 */
        const int a = level[t];
        const int b = level[t + 1];
        if (a < 1 || a > n || b < 1 || b > n)
            continue; /* semana sem nível registrado */
        C[IDX(a - 1, b - 1, n)] += 1.0;
        total++;
    }
    *n_valid = total;
    return MK_OK;
}

/* ================================================ 2. Estimação e verificação */

/* Estimador por linha: p_ij = (n_ij + alpha)/(n_i + n·alpha). */
int mk_estimate_P(const double *C, int n, double alpha, double *P)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (C == NULL || P == NULL)
        return MK_ERR_NULL;
    if (P == C)
        return MK_ERR_ALIAS;
    if (!(alpha >= 0.0))
        return MK_ERR_ARG;
    for (size_t q = 0; q < IDX(n, 0, n); q++)
        if (!(C[q] >= 0.0))
            return MK_ERR_ARG;

    for (int i = 0; i < n; i++) {
        double ni = 0.0;
        for (int j = 0; j < n; j++)
            ni += C[IDX(i, j, n)];
        const double denom = ni + (double)n * alpha;
        if (!(denom > 0.0))
            return MK_ERR_ZERO_ROW;
        for (int j = 0; j < n; j++)
            P[IDX(i, j, n)] = (C[IDX(i, j, n)] + alpha) / denom;
    }
    return MK_OK;
}

/* Uma passada pelas linhas: menor entrada e maior |soma da linha - 1|.
 * As comparações são escritas na forma !(x <= tol) para que NaN reprove. */
int mk_check_stochastic(const double *P, int n, double tol,
                        double *max_row_err, double *min_entry)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL)
        return MK_ERR_NULL;
    if (!(tol >= 0.0))
        return MK_ERR_ARG;

    int ok = 1;
    double max_err = 0.0;
    double menor = P[0];
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) {
            const double v = P[IDX(i, j, n)];
            if (!(v >= 0.0))
                ok = 0;
            if (v < menor)
                menor = v;
            s += v;
        }
        const double err = fabs(s - 1.0);
        if (!(err <= tol))
            ok = 0;
        if (err > max_err || isnan(err))
            max_err = err;
    }
    if (max_row_err)
        *max_row_err = max_err;
    if (min_entry)
        *min_entry = menor;
    return ok ? MK_OK : MK_ERR_NOT_STOCHASTIC;
}

/* ================================================ 3. Produtos e normas */

int mk_matmul(const double *A, const double *B, int m, int k, int p, double *C)
{
    if (!dim_ok(m) || !dim_ok(k) || !dim_ok(p))
        return MK_ERR_DIM;
    if (A == NULL || B == NULL || C == NULL)
        return MK_ERR_NULL;
    if (C == A || C == B)
        return MK_ERR_ALIAS;
    matmul_bruto(A, B, m, k, p, C);
    return MK_OK;
}

int mk_vecmat(const double *x, const double *A, int n, double *y)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (x == NULL || A == NULL || y == NULL)
        return MK_ERR_NULL;
    if (y == x || y == A)
        return MK_ERR_ALIAS;
    vecmat_bruto(x, A, n, y);
    return MK_OK;
}

int mk_norm1(const double *A, int m, int p, double *out)
{
    if (!dim_ok(m) || !dim_ok(p))
        return MK_ERR_DIM;
    if (A == NULL || out == NULL)
        return MK_ERR_NULL;
    double maior = 0.0;
    for (int j = 0; j < p; j++) {
        double s = 0.0;
        for (int i = 0; i < m; i++)
            s += fabs(A[IDX(i, j, p)]);
        if (s > maior)
            maior = s;
    }
    *out = maior;
    return MK_OK;
}

int mk_norminf(const double *A, int m, int p, double *out)
{
    if (!dim_ok(m) || !dim_ok(p))
        return MK_ERR_DIM;
    if (A == NULL || out == NULL)
        return MK_ERR_NULL;
    *out = norminf_bruto(A, m, p);
    return MK_OK;
}

int mk_dist1(const double *x, const double *y, int n, double *out)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (x == NULL || y == NULL || out == NULL)
        return MK_ERR_NULL;
    *out = dist1_bruto(x, y, n);
    return MK_OK;
}

/* ================================================ 4. Eliminação gaussiana */

/* Copia A para um workspace (A fica intacta), copia B para X e resolve
 * [A | X] por eliminação com pivotamento parcial + substituição regressiva. */
int mk_solve(const double *A, const double *B, int n, int nrhs, double *X)
{
    if (!dim_ok(n) || !dim_ok(nrhs))
        return MK_ERR_DIM;
    if (A == NULL || B == NULL || X == NULL)
        return MK_ERR_NULL;
    if (X == A || X == B)
        return MK_ERR_ALIAS;
    double *a = novo_vetor(IDX(n, 0, n));
    if (a == NULL)
        return MK_ERR_ALLOC;
    memcpy(a, A, IDX(n, 0, n) * sizeof(double));
    memcpy(X, B, IDX(n, 0, nrhs) * sizeof(double));
    const int st = resolver_no_lugar(a, n, X, nrhs);
    free(a);
    return st;
}

/* A^{-1}: resolve A·X = I com as n colunas da identidade como lados direitos. */
int mk_inverse(const double *A, int n, double *Ainv)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (A == NULL || Ainv == NULL)
        return MK_ERR_NULL;
    if (Ainv == A)
        return MK_ERR_ALIAS;
    double *a = novo_vetor(IDX(n, 0, n));
    if (a == NULL)
        return MK_ERR_ALLOC;
    memcpy(a, A, IDX(n, 0, n) * sizeof(double));
    identidade(Ainv, n);
    const int st = resolver_no_lugar(a, n, Ainv, n);
    free(a);
    return st;
}

/* det A = (-1)^s · prod u_kk. Com limiar 0, só um pivô exatamente nulo
 * (coluna inteira nula abaixo da diagonal) interrompe: então det A = 0. */
int mk_det(const double *A, int n, double *det)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (A == NULL || det == NULL)
        return MK_ERR_NULL;
    double *a = novo_vetor(IDX(n, 0, n));
    if (a == NULL)
        return MK_ERR_ALLOC;
    memcpy(a, A, IDX(n, 0, n) * sizeof(double));
    int trocas = 0;
    const int st = eliminar(a, n, NULL, 0, 0.0, &trocas);
    if (st == MK_ERR_SINGULAR) {
        *det = 0.0;
    } else {
        double d = (trocas % 2 != 0) ? -1.0 : 1.0;
        for (int k = 0; k < n; k++)
            d *= a[IDX(k, k, n)];
        *det = d;
    }
    free(a);
    return MK_OK;
}

/* ================================================ 5. Distribuição estacionária */

/* Monta A = P^T - I, troca a última equação (redundante) por pi·1 = 1 e
 * resolve A·pi^T = e_n. */
int mk_stationary_solve(const double *P, int n, double *pi)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || pi == NULL)
        return MK_ERR_NULL;
    if (pi == P)
        return MK_ERR_ALIAS;
    double *a = novo_vetor(IDX(n, 0, n));
    if (a == NULL)
        return MK_ERR_ALLOC;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            a[IDX(i, j, n)] = P[IDX(j, i, n)] - ((i == j) ? 1.0 : 0.0);
    for (int j = 0; j < n; j++)
        a[IDX(n - 1, j, n)] = 1.0;
    for (int i = 0; i < n; i++)
        pi[i] = 0.0;
    pi[n - 1] = 1.0;
    const int st = resolver_no_lugar(a, n, pi, 1);
    free(a);
    return st;
}

/* Iteração pi(k+1) = pi(k)·P com dois buffers alternados (cur/nxt). O
 * critério é a distância l1 entre iterados consecutivos; o histórico dessas
 * distâncias permite relacionar o nº de iterações a |lambda_2| (Etapa 3). */
int mk_power_method(const double *P, int n, const double *pi0, double tol,
                    int max_iter, double *pi, int *iters, double *diff_hist)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || pi0 == NULL || pi == NULL || iters == NULL)
        return MK_ERR_NULL;
    if (pi == pi0 || pi == P ||
        (diff_hist != NULL && (diff_hist == pi || diff_hist == pi0 || diff_hist == P)))
        return MK_ERR_ALIAS;
    if (!(tol > 0.0) || max_iter < 1)
        return MK_ERR_ARG;
    double soma = 0.0;
    for (int i = 0; i < n; i++) {
        if (!(pi0[i] >= 0.0))
            return MK_ERR_ARG;
        soma += pi0[i];
    }
    if (!(fabs(soma - 1.0) <= 1e-12))
        return MK_ERR_ARG;

    double *buf = novo_vetor(2 * (size_t)n);
    if (buf == NULL)
        return MK_ERR_ALLOC;
    double *cur = buf;
    double *nxt = buf + n;
    memcpy(cur, pi0, (size_t)n * sizeof(double));

    int st = MK_ERR_NO_CONVERGENCE;
    int k;
    for (k = 1; k <= max_iter; k++) {
        vecmat_bruto(cur, P, n, nxt);
        const double d = dist1_bruto(nxt, cur, n);
        if (diff_hist != NULL)
            diff_hist[k - 1] = d;
        double *troca = cur; /* o novo iterado passa a ser o atual */
        cur = nxt;
        nxt = troca;
        if (d < tol) {
            st = MK_OK;
            break;
        }
    }
    memcpy(pi, cur, (size_t)n * sizeof(double));
    *iters = (st == MK_OK) ? k : max_iter;
    free(buf);
    return st;
}

/* Trajetória completa: cada linha de traj é a anterior vezes P. */
int mk_evolve(const double *P, int n, const double *pi0, int steps, double *traj)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || pi0 == NULL || traj == NULL)
        return MK_ERR_NULL;
    if (traj == P || traj == pi0)
        return MK_ERR_ALIAS;
    if (steps < 0)
        return MK_ERR_ARG;
    memcpy(traj, pi0, (size_t)n * sizeof(double));
    for (int t = 1; t <= steps; t++)
        vecmat_bruto(traj + IDX(t - 1, 0, n), P, n, traj + IDX(t, 0, n));
    return MK_OK;
}

/* ================================================ 6. Potências e primitividade */

/* Exponenciação binária da direita para a esquerda. X percorre
 * P, P², P⁴, ... (quadrados) e Y = Pk acumula os fatores X dos bits 1.
 * O primeiro fator é copiado (evita I·X) e o último quadrado é omitido,
 * o que dá exatamente floor(log2 k) quadrados + (popcount(k) - 1) produtos. */
int mk_matpow(const double *P, int n, int k, double *Pk, int *n_mults)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || Pk == NULL)
        return MK_ERR_NULL;
    if (Pk == P)
        return MK_ERR_ALIAS;
    if (k < 0)
        return MK_ERR_ARG;
    if (k == 0) {
        identidade(Pk, n);
        if (n_mults)
            *n_mults = 0;
        return MK_OK;
    }
    const size_t nn = IDX(n, 0, n);
    double *buf = novo_vetor(2 * nn);
    if (buf == NULL)
        return MK_ERR_ALLOC;
    double *X = buf;
    double *tmp = buf + nn;
    memcpy(X, P, nn * sizeof(double));

    int produtos = 0;
    int tem_y = 0;
    unsigned int e = (unsigned int)k;
    for (;;) {
        if (e & 1u) {
            if (!tem_y) {
                memcpy(Pk, X, nn * sizeof(double));
                tem_y = 1;
            } else {
                matmul_bruto(Pk, X, n, n, n, tmp);
                memcpy(Pk, tmp, nn * sizeof(double));
                produtos++;
            }
        }
        e >>= 1u;
        if (e == 0u)
            break;
        matmul_bruto(X, X, n, n, n, tmp);
        memcpy(X, tmp, nn * sizeof(double));
        produtos++;
    }
    free(buf);
    if (n_mults)
        *n_mults = produtos;
    return MK_OK;
}

/* Referência ingênua: Pk <- Pk·P, k-1 vezes. */
int mk_matpow_repeated(const double *P, int n, int k, double *Pk)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || Pk == NULL)
        return MK_ERR_NULL;
    if (Pk == P)
        return MK_ERR_ALIAS;
    if (k < 0)
        return MK_ERR_ARG;
    if (k == 0) {
        identidade(Pk, n);
        return MK_OK;
    }
    const size_t nn = IDX(n, 0, n);
    memcpy(Pk, P, nn * sizeof(double));
    if (k == 1)
        return MK_OK;
    double *tmp = novo_vetor(nn);
    if (tmp == NULL)
        return MK_ERR_ALLOC;
    for (int i = 2; i <= k; i++) {
        matmul_bruto(Pk, P, n, n, n, tmp);
        memcpy(Pk, tmp, nn * sizeof(double));
    }
    free(tmp);
    return MK_OK;
}

static int todos_positivos(const unsigned char *b, size_t nn)
{
    for (size_t q = 0; q < nn; q++)
        if (!b[q])
            return 0;
    return 1;
}

/* Potências booleanas do padrão de zeros: atual <- atual ⊗ padrão, em que
 * (X ⊗ Y)_ij = OR_l (X_il AND Y_lj). Para em k assim que todas as entradas
 * são 1, ou em kmax. */
int mk_primitivity_index(const double *P, int n, int kmax, int *k_out)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || k_out == NULL)
        return MK_ERR_NULL;
    *k_out = 0;
    if (kmax <= 0)
        kmax = (n - 1) * (n - 1) + 1; /* limite de Wielandt */

    const size_t nn = IDX(n, 0, n);
    unsigned char *buf = (unsigned char *)malloc(3 * nn);
    if (buf == NULL)
        return MK_ERR_ALLOC;
    unsigned char *padrao = buf;
    unsigned char *atual = buf + nn;
    unsigned char *prox = buf + 2 * nn;
    for (size_t q = 0; q < nn; q++) {
        padrao[q] = (unsigned char)(P[q] > 0.0);
        atual[q] = padrao[q];
    }

    int st = MK_ERR_NOT_PRIMITIVE;
    for (int k = 1; k <= kmax; k++) {
        if (k > 1) {
            for (int i = 0; i < n; i++) {
                unsigned char *pi_ = prox + IDX(i, 0, n);
                for (int j = 0; j < n; j++)
                    pi_[j] = 0;
                for (int l = 0; l < n; l++) {
                    if (!atual[IDX(i, l, n)])
                        continue;
                    const unsigned char *pl = padrao + IDX(l, 0, n);
                    for (int j = 0; j < n; j++)
                        pi_[j] = (unsigned char)(pi_[j] | pl[j]);
                }
            }
            unsigned char *troca = atual;
            atual = prox;
            prox = troca;
        }
        if (todos_positivos(atual, nn)) {
            *k_out = k;
            st = MK_OK;
            break;
        }
    }
    free(buf);
    return st;
}

/* ================================================ 7. Primeira passagem */

/* Para cada alvo j, os estados k != j são renumerados r = 0..n-2
 * (estado(r) = r se r < j, senão r + 1). Monta-se (I - P_{-j,-j}) m = 1,
 * resolve-se por eliminação gaussiana e completa-se a coluna j com
 * m_jj = 1 + sum_{k != j} p_jk m_kj. */
int mk_first_passage(const double *P, int n, double *M)
{
    if (n < 2 || n > MK_MAX_DIM)
        return MK_ERR_DIM;
    if (P == NULL || M == NULL)
        return MK_ERR_NULL;
    if (M == P)
        return MK_ERR_ALIAS;
    const int m = n - 1;
    double *a = novo_vetor(IDX(m, 0, m) + (size_t)m);
    if (a == NULL)
        return MK_ERR_ALLOC;
    double *x = a + IDX(m, 0, m);

    int st = MK_OK;
    for (int j = 0; j < n; j++) {
        for (int r = 0; r < m; r++) {
            const int sr = (r < j) ? r : r + 1;
            for (int c = 0; c < m; c++) {
                const int sc = (c < j) ? c : c + 1;
                a[IDX(r, c, m)] = ((r == c) ? 1.0 : 0.0) - P[IDX(sr, sc, n)];
            }
            x[r] = 1.0;
        }
        st = resolver_no_lugar(a, m, x, 1);
        if (st != MK_OK)
            break;
        double mjj = 1.0;
        for (int r = 0; r < m; r++) {
            const int sr = (r < j) ? r : r + 1;
            M[IDX(sr, j, n)] = x[r];
            mjj += P[IDX(j, sr, n)] * x[r];
        }
        M[IDX(j, j, n)] = mjj;
    }
    free(a);
    return st;
}

int mk_kac_check(const double *M, const double *pi, int n, double *max_err)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (M == NULL || pi == NULL || max_err == NULL)
        return MK_ERR_NULL;
    double maior = 0.0;
    for (int j = 0; j < n; j++) {
        if (!(pi[j] > 0.0))
            return MK_ERR_ARG;
        const double err = fabs(M[IDX(j, j, n)] - 1.0 / pi[j]);
        if (err > maior)
            maior = err;
    }
    *max_err = maior;
    return MK_OK;
}

/* ================================================ 8. Cadeia absorvente */

/* Copia as linhas dos transientes de P, separando as colunas em Q
 * (transientes) e R (absorventes), ambas em ordem crescente de índice. */
int mk_absorbing_split(const double *P, int n, const int *absorbing,
                       double *Q, double *R)
{
    if (!dim_ok(n))
        return MK_ERR_DIM;
    if (P == NULL || absorbing == NULL || Q == NULL || R == NULL)
        return MK_ERR_NULL;
    if (Q == P || R == P || Q == R)
        return MK_ERR_ALIAS;
    int nt = 0;
    int na = 0;
    for (int i = 0; i < n; i++) {
        if (absorbing[i] == 1)
            na++;
        else if (absorbing[i] == 0)
            nt++;
        else
            return MK_ERR_ARG;
    }
    if (nt < 1 || na < 1)
        return MK_ERR_ARG;

    int r = 0;
    for (int i = 0; i < n; i++) {
        if (absorbing[i])
            continue;
        int cq = 0;
        int cr = 0;
        for (int j = 0; j < n; j++) {
            if (absorbing[j])
                R[IDX(r, cr++, na)] = P[IDX(i, j, n)];
            else
                Q[IDX(r, cq++, nt)] = P[IDX(i, j, n)];
        }
        r++;
    }
    return MK_OK;
}

/* N = (I - Q)^{-1}: resolve (I - Q)·X = I por eliminação gaussiana. */
int mk_fundamental(const double *Q, int nt, double *N)
{
    if (!dim_ok(nt))
        return MK_ERR_DIM;
    if (Q == NULL || N == NULL)
        return MK_ERR_NULL;
    if (N == Q)
        return MK_ERR_ALIAS;
    double *a = novo_vetor(IDX(nt, 0, nt));
    if (a == NULL)
        return MK_ERR_ALLOC;
    for (int i = 0; i < nt; i++)
        for (int j = 0; j < nt; j++)
            a[IDX(i, j, nt)] = ((i == j) ? 1.0 : 0.0) - Q[IDX(i, j, nt)];
    identidade(N, nt);
    const int st = resolver_no_lugar(a, nt, N, nt);
    free(a);
    return st;
}

/* t_i = soma da linha i de N; Var_i = [(2N - I)t]_i - t_i². */
int mk_absorption_time(const double *N, int nt, double *t, double *var)
{
    if (!dim_ok(nt))
        return MK_ERR_DIM;
    if (N == NULL || t == NULL)
        return MK_ERR_NULL;
    if (t == N || (var != NULL && (var == N || var == t)))
        return MK_ERR_ALIAS;
    for (int i = 0; i < nt; i++) {
        double s = 0.0;
        for (int j = 0; j < nt; j++)
            s += N[IDX(i, j, nt)];
        t[i] = s;
    }
    if (var != NULL) {
        for (int i = 0; i < nt; i++) {
            double s = 0.0;
            for (int j = 0; j < nt; j++)
                s += (2.0 * N[IDX(i, j, nt)] - ((i == j) ? 1.0 : 0.0)) * t[j];
            var[i] = s - t[i] * t[i];
        }
    }
    return MK_OK;
}

int mk_absorption_prob(const double *N, const double *R, int nt, int na,
                       double *B)
{
    if (!dim_ok(nt) || !dim_ok(na))
        return MK_ERR_DIM;
    if (N == NULL || R == NULL || B == NULL)
        return MK_ERR_NULL;
    if (B == N || B == R)
        return MK_ERR_ALIAS;
    matmul_bruto(N, R, nt, nt, na, B);
    return MK_OK;
}

/* S <- I, T <- I; para k = 1..K: T <- T·Q (= Q^k), S <- S + T. */
int mk_neumann_partial(const double *Q, int nt, int K, double *S, double *qK_norm)
{
    if (!dim_ok(nt))
        return MK_ERR_DIM;
    if (Q == NULL || S == NULL)
        return MK_ERR_NULL;
    if (S == Q)
        return MK_ERR_ALIAS;
    if (K < 0)
        return MK_ERR_ARG;
    const size_t nn = IDX(nt, 0, nt);
    double *buf = novo_vetor(2 * nn);
    if (buf == NULL)
        return MK_ERR_ALLOC;
    double *T = buf;
    double *tmp = buf + nn;
    identidade(S, nt);
    identidade(T, nt);
    for (int k = 1; k <= K; k++) {
        matmul_bruto(T, Q, nt, nt, nt, tmp);
        memcpy(T, tmp, nn * sizeof(double));
        for (size_t q = 0; q < nn; q++)
            S[q] += T[q];
    }
    if (qK_norm != NULL)
        *qK_norm = norminf_bruto(T, nt, nt);
    free(buf);
    return MK_OK;
}
/* [/IA] */
