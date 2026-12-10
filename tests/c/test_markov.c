/* [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – testes nativos em C da Tabela 1 e de propriedades */
/*
 * test_markov.c — testes do núcleo C sem Python.
 *
 * Compilação e execução: `make test-c` (O2) ou `make asan` (AddressSanitizer
 * + UBSan, com detecção de vazamentos). Cada CHECK conta uma verificação;
 * falhas são impressas e o programa termina com status 1 se houver alguma.
 * Usa-se CHECK em vez de assert() para (i) não depender de NDEBUG e (ii)
 * relatar todas as falhas de uma execução, não só a primeira.
 *
 * Valores de referência: Tabela 1 do enunciado, erro absoluto < 1e-6.
 */
#include "markov.h"

#include <math.h>
#include <stdio.h>

static int g_verificacoes = 0;
static int g_falhas = 0;

#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        g_verificacoes++;                                                   \
        if (!(cond)) {                                                      \
            g_falhas++;                                                     \
            fprintf(stderr, "FALHA %s:%d: ", __FILE__, __LINE__);           \
            fprintf(stderr, __VA_ARGS__);                                   \
            fputc('\n', stderr);                                            \
        }                                                                   \
    } while (0)

#define CHECK_ST(expr, esperado)                                            \
    do {                                                                    \
        const int st_ = (expr);                                             \
        CHECK(st_ == (esperado), "%s -> %d (%s); esperado %d", #expr, st_,  \
              mk_strerror(st_), (esperado));                                \
    } while (0)

#define TOL_REF 1e-6

static const double P_REF[16] = {
    0.90, 0.08, 0.02, 0.00,
    0.20, 0.65, 0.13, 0.02,
    0.05, 0.15, 0.65, 0.15,
    0.00, 0.05, 0.20, 0.75,
};

static const double PI_REF[4] = {0.498970, 0.205954, 0.174125, 0.120951};
static const double ESPECTRO_REF[4] = {1.0, 0.869971, 0.618816, 0.461213};

static int perto(double a, double b, double tol) { return fabs(a - b) < tol; }

static void checar_vetor(const char *nome, const double *obtido,
                         const double *esperado, int n, double tol)
{
    for (int i = 0; i < n; i++)
        CHECK(perto(obtido[i], esperado[i], tol), "%s[%d] = %.9f; esperado %.9f",
              nome, i, obtido[i], esperado[i]);
}

/* ------------------------------------------------- Tabela 1: pi e espectro */
static void teste_estacionaria(double pi[4])
{
    CHECK_ST(mk_check_stochastic(P_REF, 4, 1e-12, NULL, NULL), MK_OK);

    CHECK_ST(mk_stationary_solve(P_REF, 4, pi), MK_OK);
    checar_vetor("pi (sistema)", pi, PI_REF, 4, TOL_REF);

    double resid_vec[4];
    double resid = 0.0;
    CHECK_ST(mk_vecmat(pi, P_REF, 4, resid_vec), MK_OK);
    CHECK_ST(mk_dist1(resid_vec, pi, 4, &resid), MK_OK);
    CHECK(resid < 1e-14, "||pi P - pi||_1 = %.3e", resid);

    /* Método das potências a partir de e1, e4 e uniforme: concordância
     * com o sistema linear até 1e-10 (Etapa 3). */
    const double partidas[3][4] = {
        {1, 0, 0, 0}, {0, 0, 0, 1}, {0.25, 0.25, 0.25, 0.25}};
    for (int s = 0; s < 3; s++) {
        double pp[4];
        double hist[5000];
        int it = 0;
        CHECK_ST(mk_power_method(P_REF, 4, partidas[s], 1e-12, 5000, pp, &it, hist),
                 MK_OK);
        double d = 1.0;
        CHECK_ST(mk_dist1(pp, pi, 4, &d), MK_OK);
        CHECK(d < 1e-10, "potências (partida %d) vs sistema: %.3e", s, d);
        CHECK(it > 1 && hist[it - 1] < 1e-12 && hist[it - 2] >= 1e-12,
              "critério de parada na iteração %d inconsistente", it);
    }

    /* Espectro da Tabela 1 coerente com traço e determinante de P_ref. */
    double soma = 0.0, prod = 1.0, tr = 0.0, det = 0.0;
    for (int i = 0; i < 4; i++) {
        soma += ESPECTRO_REF[i];
        prod *= ESPECTRO_REF[i];
        tr += P_REF[i * 4 + i];
    }
    CHECK_ST(mk_det(P_REF, 4, &det), MK_OK);
    CHECK(perto(soma, tr, TOL_REF), "soma do espectro %.9f vs traço %.9f", soma, tr);
    CHECK(perto(prod, det, TOL_REF), "produto do espectro %.9f vs det %.9f", prod, det);
    /* A meia-vida NÃO é testada aqui: calculada a partir do lambda_2
     * arredondado da Tabela 1 (6 casas), herda erro ~41 x 5e-7 ~ 2e-5,
     * pois d n_1/2 / d lambda = -ln(1/2) / (lambda ln^2 lambda) ~ 41.
     * Ela é testada no pytest com lambda_2 calculado por numpy.linalg.eig. */
}

/* ------------------------------------------- Tabela 1: potências e k mínimo */
static void teste_potencias(const double pi[4])
{
    double P4[16], P4r[16], P20[16], P52[16], P52r[16];
    int mults = -1;
    CHECK_ST(mk_matpow(P_REF, 4, 4, P4, &mults), MK_OK);
    const double e1P4[4] = {0.728667, 0.172331, 0.077617, 0.021385};
    checar_vetor("e1 P^4", P4, e1P4, 4, TOL_REF);
    CHECK(mults == 2, "k = 4: %d produtos; esperado 2", mults);

    CHECK_ST(mk_matpow_repeated(P_REF, 4, 4, P4r), MK_OK);
    checar_vetor("P^4 repetida", P4r, P4, 16, 1e-14);

    double traj[5 * 4];
    const double e1[4] = {1, 0, 0, 0};
    CHECK_ST(mk_evolve(P_REF, 4, e1, 4, traj), MK_OK);
    checar_vetor("trajetória t = 4", traj + 16, e1P4, 4, TOL_REF);

    CHECK_ST(mk_matpow(P_REF, 4, 20, P20, NULL), MK_OK);
    double d20 = 0.0;
    CHECK_ST(mk_dist1(P20, pi, 4, &d20), MK_OK);
    CHECK(perto(d20, 0.045556, TOL_REF), "||e1 P^20 - pi||_1 = %.9f", d20);

    CHECK_ST(mk_matpow(P_REF, 4, 52, P52, &mults), MK_OK);
    CHECK(mults == 7, "k = 52: %d produtos; esperado 7", mults);
    CHECK_ST(mk_matpow_repeated(P_REF, 4, 52, P52r), MK_OK);
    double dif = 0.0;
    CHECK_ST(mk_dist1(P52, P52r, 16, &dif), MK_OK);
    CHECK(dif < 1e-13, "P^52 quadrados vs repetida: %.3e", dif);
    CHECK_ST(mk_check_stochastic(P52, 4, 1e-12, NULL, NULL), MK_OK);

    double P0[16];
    CHECK_ST(mk_matpow(P_REF, 4, 0, P0, &mults), MK_OK);
    CHECK(P0[0] == 1.0 && P0[1] == 0.0 && P0[5] == 1.0 && mults == 0, "P^0 != I");

    int k = 0;
    CHECK_ST(mk_primitivity_index(P_REF, 4, 0, &k), MK_OK);
    CHECK(k == 2, "menor k com P^k > 0 = %d; esperado 2", k);
    CHECK(k <= (4 - 1) * (4 - 1) + 1, "k acima do limite de Wielandt");
}

/* ---------------------------------------------- Tabela 1: primeira passagem */
static void teste_primeira_passagem(const double pi[4])
{
    double M[16];
    CHECK_ST(mk_first_passage(P_REF, 4, M), MK_OK);
    CHECK(perto(M[0 * 4 + 3], 46.873065, TOL_REF), "m14 = %.9f", M[3]);
    CHECK(perto(M[3 * 4 + 0], 17.035647, TOL_REF), "m41 = %.9f", M[12]);
    const double mjj[4] = {2.004128, 4.855455, 5.743011, 8.267802};
    const double diag[4] = {M[0], M[5], M[10], M[15]};
    checar_vetor("m_jj", diag, mjj, 4, TOL_REF);

    double kac = 1.0;
    CHECK_ST(mk_kac_check(M, pi, 4, &kac), MK_OK);
    CHECK(kac < 1e-10, "Kac: max |m_jj - 1/pi_j| = %.3e", kac);
}

/* -------------------------------------------- Tabela 1: cadeia absorvente */
static void teste_absorvente(void)
{
    /* (a) nível 4 absorvente: transientes {1,2,3}. */
    const int abs4[4] = {0, 0, 0, 1};
    double Q[9], R[3], N[9], t[3], var[3];
    CHECK_ST(mk_absorbing_split(P_REF, 4, abs4, Q, R), MK_OK);
    CHECK_ST(mk_fundamental(Q, 3, N), MK_OK);
    CHECK_ST(mk_absorption_time(N, 3, t, var), MK_OK);
    const double t_ref[3] = {46.873065, 39.473684, 26.470588};
    const double var_ref[3] = {1788.363542, 1732.320352, 1427.271899};
    checar_vetor("t", t, t_ref, 3, TOL_REF);
    checar_vetor("Var", var, var_ref, 3, TOL_REF);

    /* (d) soma parcial de Neumann converge para N. */
    double S[9], qk = 0.0, dif = 0.0;
    CHECK_ST(mk_neumann_partial(Q, 3, 3000, S, &qk), MK_OK);
    CHECK_ST(mk_dist1(S, N, 9, &dif), MK_OK);
    CHECK(dif < 1e-9, "Neumann K = 3000 vs inversa: %.3e", dif);
    CHECK(qk < 1.0, "||Q^K||_inf = %.3e não é < 1", qk);

    /* (b) transientes {2,3}, absorventes {1,4}. */
    const int abs14[4] = {1, 0, 0, 1};
    double Q2[4], R2[4], N2[4], B[4];
    CHECK_ST(mk_absorbing_split(P_REF, 4, abs14, Q2, R2), MK_OK);
    CHECK_ST(mk_fundamental(Q2, 2, N2), MK_OK);
    CHECK_ST(mk_absorption_prob(N2, R2, 2, 2, B), MK_OK);
    const double B_ref[4] = {0.742718, 0.257282, 0.461165, 0.538835};
    checar_vetor("B", B, B_ref, 4, TOL_REF);
    for (int i = 0; i < 2; i++)
        CHECK(perto(B[i * 2] + B[i * 2 + 1], 1.0, 1e-12), "B·1 linha %d = %.15f", i,
              B[i * 2] + B[i * 2 + 1]);

    double t2[2];
    CHECK_ST(mk_absorption_time(N2, 2, t2, NULL), MK_OK); /* var opcional */
}

/* --------------------------------- contagem numa série pequena com lacuna */
static void teste_contagem(void)
{
    /*
     * Série construída à mão (ordinal da semana; nível, 0 = sem nível):
     *   ord: 100 101 102 103 | 105 106 107 108 109
     *   nív:   1   1   2   2 |   3   0   3   4   4
     * Pares válidos: 1->1, 1->2, 2->2, 3->4, 4->4  (5 transições).
     * Inválidos: 103->105 (lacuna), 105->106 e 106->107 (semana sem nível).
     */
    const int ord[9] = {100, 101, 102, 103, 105, 106, 107, 108, 109};
    const int niv[9] = {1, 1, 2, 2, 3, 0, 3, 4, 4};
    double C[16];
    int nv = -1;
    CHECK_ST(mk_count_transitions(niv, ord, 9, 4, C, &nv), MK_OK);
    CHECK(nv == 5, "transições válidas = %d; esperado 5", nv);
    double esperado[16] = {0};
    esperado[0 * 4 + 0] = 1;
    esperado[0 * 4 + 1] = 1;
    esperado[1 * 4 + 1] = 1;
    esperado[2 * 4 + 3] = 1;
    esperado[3 * 4 + 3] = 1;
    checar_vetor("C", C, esperado, 16, 0.5);
    double soma = 0.0;
    for (int q = 0; q < 16; q++)
        soma += C[q];
    CHECK(soma == (double)nv, "soma de C (%g) != n_valid (%d)", soma, nv);

    /* Série vazia e semana duplicada. */
    CHECK_ST(mk_count_transitions(NULL, NULL, 0, 4, C, &nv), MK_OK);
    CHECK(nv == 0, "série vazia: n_valid = %d", nv);
    const int ord_dup[3] = {10, 11, 11};
    const int niv_dup[3] = {1, 2, 2};
    CHECK_ST(mk_count_transitions(niv_dup, ord_dup, 3, 4, C, &nv), MK_ERR_ARG);
}

/* ------------------------------------------------- estimação: P̂·1 = 1 */
static void teste_estimacao(void)
{
    const double C[16] = {
        50, 7, 1, 0,
        9, 30, 6, 1,
        2, 8, 25, 5,
        0, 0, 0, 0, /* linha sem transições observadas */
    };
    double P[16];
    CHECK_ST(mk_estimate_P(C, 4, 0.0, P), MK_ERR_ZERO_ROW);

    CHECK_ST(mk_estimate_P(C, 4, 0.5, P), MK_OK);
    double err = 1.0, menor = -1.0;
    CHECK_ST(mk_check_stochastic(P, 4, 1e-12, &err, &menor), MK_OK);
    CHECK(err <= 1e-12 && menor >= 0.0, "P̂ (alpha = 0,5): erro %.3e, mínimo %g", err, menor);
    CHECK(perto(P[15], 0.25, 1e-15), "linha nula com alpha = 0,5 deveria ser uniforme");
    CHECK(perto(P[0], 50.5 / 60.0, 1e-15), "p_11 = %.15f", P[0]);

    const double C2[4] = {3, 1, 2, 2};
    double P2[4];
    CHECK_ST(mk_estimate_P(C2, 2, 0.0, P2), MK_OK);
    CHECK(P2[0] == 0.75 && P2[1] == 0.25 && P2[2] == 0.5, "MLE 2×2 incorreto");

    const double ruim[4] = {1.2, -0.2, 0.5, 0.5};
    CHECK_ST(mk_check_stochastic(ruim, 2, 1e-12, &err, &menor), MK_ERR_NOT_STOCHASTIC);
    CHECK(menor < 0.0, "mínimo de matriz com entrada negativa = %g", menor);
}

/* ------------------------------------------------- álgebra linear básica */
static void teste_algebra(void)
{
    const double A[9] = {2, 1, 1, 4, -6, 0, -2, 7, 2};
    double Ainv[9], I3[9], det = 0.0;
    CHECK_ST(mk_inverse(A, 3, Ainv), MK_OK);
    CHECK_ST(mk_matmul(A, Ainv, 3, 3, 3, I3), MK_OK);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            CHECK(perto(I3[i * 3 + j], (i == j) ? 1.0 : 0.0, 1e-14), "A·A^-1 (%d,%d) = %g", i,
                  j, I3[i * 3 + j]);
    CHECK_ST(mk_det(A, 3, &det), MK_OK);
    CHECK(perto(det, -16.0, 1e-12), "det A = %.15f; esperado -16", det);

    const double b[3] = {5, -2, 9};
    double x[3];
    CHECK_ST(mk_solve(A, b, 3, 1, x), MK_OK);
    const double x_ref[3] = {1, 1, 2};
    checar_vetor("x", x, x_ref, 3, 1e-14);

    double n1 = 0.0, ninf = 0.0;
    CHECK_ST(mk_norm1(A, 3, 3, &n1), MK_OK);
    CHECK_ST(mk_norminf(A, 3, 3, &ninf), MK_OK);
    CHECK(n1 == 14.0 && ninf == 11.0, "normas: ||A||_1 = %g, ||A||_inf = %g", n1, ninf);

    /* Retangular (2×3)·(3×1), como em B = N R. */
    const double R[3] = {1, 2, 3};
    double y[2];
    CHECK_ST(mk_matmul(A, R, 2, 3, 1, y), MK_OK);
    CHECK(y[0] == 7.0 && y[1] == -8.0, "produto retangular: (%g, %g)", y[0], y[1]);
}

/* ------------------------------------------------- caminhos de erro */
static void teste_erros(void)
{
    const double sing[4] = {1, 2, 2, 4};
    const double b[2] = {1, 1};
    double x[2], inv[4], det = 1.0, M[4], pi[2];
    CHECK_ST(mk_solve(sing, b, 2, 1, x), MK_ERR_SINGULAR);
    CHECK_ST(mk_inverse(sing, 2, inv), MK_ERR_SINGULAR);
    CHECK_ST(mk_det(sing, 2, &det), MK_OK);
    CHECK(det == 0.0, "det de matriz singular = %g", det);

    /* Cadeia redutível (identidade): pi não é única, alvos inatingíveis. */
    const double ident[4] = {1, 0, 0, 1};
    CHECK_ST(mk_stationary_solve(ident, 2, pi), MK_ERR_SINGULAR);
    CHECK_ST(mk_first_passage(ident, 2, M), MK_ERR_SINGULAR);

    /* Cadeia periódica: não primitiva, potências não convergem. */
    const double per[4] = {0, 1, 1, 0};
    const double e1[2] = {1, 0};
    int k = -1, it = 0;
    double hist[50];
    CHECK_ST(mk_primitivity_index(per, 2, 0, &k), MK_ERR_NOT_PRIMITIVE);
    CHECK(k == 0, "k_out em erro = %d", k);
    CHECK_ST(mk_power_method(per, 2, e1, 1e-12, 50, pi, &it, hist), MK_ERR_NO_CONVERGENCE);
    CHECK(it == 50 && hist[49] == 2.0, "não convergência: iters = %d", it);

    /* Argumentos inválidos, ponteiros nulos e aliasing. */
    double P4[16];
    const double nao_dist[4] = {0.5, 0.5, 0.5, 0.0};
    CHECK_ST(mk_power_method(P_REF, 4, nao_dist, 1e-12, 10, P4, &it, NULL), MK_ERR_ARG);
    CHECK_ST(mk_matpow(P_REF, 4, -1, P4, NULL), MK_ERR_ARG);
    CHECK_ST(mk_matpow(NULL, 4, 2, P4, NULL), MK_ERR_NULL);
    CHECK_ST(mk_matpow(P_REF, 0, 2, P4, NULL), MK_ERR_DIM);
    CHECK_ST(mk_matpow(P_REF, MK_MAX_DIM + 1, 2, P4, NULL), MK_ERR_DIM);
    CHECK_ST(mk_matmul(P4, P4, 4, 4, 4, P4), MK_ERR_ALIAS);
    CHECK_ST(mk_estimate_P(P_REF, 4, -0.5, P4), MK_ERR_ARG);
    CHECK_ST(mk_neumann_partial(P_REF, 4, -1, P4, NULL), MK_ERR_ARG);
    const int mascara_vazia[4] = {0, 0, 0, 0};
    double Q[16], R[4];
    CHECK_ST(mk_absorbing_split(P_REF, 4, mascara_vazia, Q, R), MK_ERR_ARG);
    CHECK_ST(mk_first_passage(P_REF, 1, M), MK_ERR_DIM);
    const double pi_zero[4] = {0.5, 0.5, 0.0, 0.0};
    double kac = 0.0;
    CHECK_ST(mk_kac_check(P_REF, pi_zero, 4, &kac), MK_ERR_ARG);

    CHECK(mk_abi_version() == MK_ABI_VERSION, "versão de ABI");
    CHECK(mk_strerror(12345) != NULL, "mk_strerror nunca devolve NULL");
}

int main(void)
{
    double pi[4];
    teste_estacionaria(pi);
    teste_potencias(pi);
    teste_primeira_passagem(pi);
    teste_absorvente();
    teste_contagem();
    teste_estimacao();
    teste_algebra();
    teste_erros();
    printf("test_markov: %d verificações, %d falhas\n", g_verificacoes, g_falhas);
    return g_falhas == 0 ? 0 : 1;
}
/* [/IA] */
