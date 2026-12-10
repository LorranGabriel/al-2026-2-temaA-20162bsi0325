/* [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – interface do núcleo numérico markov.h */
#ifndef MARKOV_H
#define MARKOV_H

/*
 * markov.h — núcleo numérico em C11 para cadeias de Markov de estados finitos
 * (Trabalho Prático de Álgebra Linear, Tema A). Dependência única: libm.
 *
 * CONVENÇÕES
 *  (C1) Matrizes double em vetor contíguo row-major: a entrada (i,j) de uma
 *       matriz m×p está em A[i*p + j]. Índices de estado são 0-based: a
 *       linha/coluna i corresponde ao nível de alerta i+1.
 *  (C2) Dimensões são int, com 1 <= n <= MK_MAX_DIM (salvo indicação).
 *  (C3) Toda função (exceto mk_abi_version e mk_strerror) retorna int:
 *       MK_OK (0) em sucesso ou um código negativo de mk_status.
 *  (C4) MEMÓRIA: todo buffer de entrada e de saída é alocado e liberado por
 *       quem chama (numpy em Python; pilha/malloc no teste em C). Nenhuma
 *       função devolve memória a ser liberada. Temporários internos são
 *       obtidos com malloc e liberados antes do retorno em TODOS os caminhos,
 *       inclusive nos de erro; falha de malloc retorna MK_ERR_ALLOC.
 *  (C5) Saídas não se sobrepõem a entradas. Ponteiros idênticos são
 *       detectados (MK_ERR_ALIAS); sobreposição parcial é violação de
 *       pré-condição (comportamento indefinido).
 *  (C6) Em erro, o conteúdo das saídas é indefinido e deve ser descartado
 *       (exceção documentada: mk_check_stochastic e mk_power_method).
 *  (C7) Pré-condição comum: entradas finitas (sem NaN/Inf).
 *  (C8) Sem estado global: todas as funções são reentrantes.
 *  (C9) Não compilar com -ffast-math: critérios de parada e
 *       reprodutibilidade dependem de aritmética IEEE 754 estrita.
 */

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define MK_API __declspec(dllexport)
#else
#  define MK_API __attribute__((visibility("default")))
#endif

#define MK_ABI_VERSION   1      /* cbind.py recusa carregar versão diferente   */
#define MK_MAX_DIM       1024   /* evita estouro de n*n em int                 */
#define MK_SINGULAR_RTOL 1e-13  /* pivô singular se |u_kk| <= RTOL * ||A||_inf */

typedef enum {
    MK_OK                 =   0,
    MK_ERR_NULL           =  -1, /* ponteiro obrigatório nulo                   */
    MK_ERR_DIM            =  -2, /* dimensão fora de [1, MK_MAX_DIM]            */
    MK_ERR_ARG            =  -3, /* argumento inválido (tol <= 0, alpha < 0,
                                    k < 0, série fora de ordem, máscara vazia,
                                    pi0 não é distribuição)                    */
    MK_ERR_ALIAS          =  -4, /* saída coincide com uma entrada              */
    MK_ERR_ALLOC          =  -5, /* malloc devolveu NULL                        */
    MK_ERR_SINGULAR       =  -6, /* pivô abaixo da tolerância: sistema singular */
    MK_ERR_ZERO_ROW       =  -7, /* linha sem transições (n_i = 0) e alpha = 0  */
    MK_ERR_NOT_STOCHASTIC =  -8, /* P com entrada < 0 ou |P1 - 1| > tol         */
    MK_ERR_NO_CONVERGENCE =  -9, /* max_iter atingido sem satisfazer o critério */
    MK_ERR_NOT_PRIMITIVE  = -10  /* nenhum k <= kmax com P^k > 0                */
} mk_status;

/* ---------------------------------------------------------------- 0. Utilidades */

/* Retorna MK_ABI_VERSION da biblioteca compilada. */
MK_API int mk_abi_version(void);

/* Mensagem em português para um código de mk_status. Retorna ponteiro para
 * literal estático: quem chama NÃO libera. Código desconhecido -> mensagem
 * genérica (nunca NULL). */
MK_API const char *mk_strerror(int code);

/* ------------------------------------------------ 1. Série -> contagens (E1/E2) */

/*
 * mk_count_transitions — matriz de contagens C = (n_ij) de uma série semanal.
 * Entradas:
 *   level[len]    nível de cada registro, códigos 1..n do InfoDengue; valor
 *                 fora de [1, n] significa "semana sem nível".
 *   week_ord[len] ordinal da semana epidemiológica (cresce 1 a cada SE, já
 *                 contando anos com SE 53); estritamente crescente.
 *   level e week_ord podem ser NULL somente se len == 0.
 * Saídas (de quem chama):
 *   C[n*n]   zerada e depois C[(a-1)*n+(b-1)] = nº de pares (t,t+1) válidos
 *            com level[t] = a e level[t+1] = b.
 *   n_valid  nº total de transições válidas.
 * Regra: (t,t+1) é válido sse week_ord[t+1] == week_ord[t] + 1 e ambos os
 *   níveis estão em [1, n]. Nenhuma transição atravessa semana ausente
 *   (salto de ordinal) nem semana sem nível.
 * Erros: MK_ERR_NULL; MK_ERR_DIM; MK_ERR_ARG se len < 0 ou week_ord não é
 *   estritamente crescente (duplicatas são removidas antes, em Python).
 * Pós: C >= 0, inteiros exatos em double, soma de C == *n_valid.
 */
MK_API int mk_count_transitions(const int *level, const int *week_ord, int len,
                                int n, double *C, int *n_valid);

/* --------------------------------------------- 2. Estimação e verificação (E2) */

/*
 * mk_estimate_P — p_ij = (n_ij + alpha) / (n_i + n*alpha), n_i = sum_j n_ij.
 *   alpha = 0: máxima verossimilhança; alpha = 0.5: suavização da Etapa 2.
 * Pré: C >= 0, alpha >= 0.
 * Erros: MK_ERR_ARG (alpha < 0 ou C com entrada negativa);
 *   MK_ERR_ZERO_ROW se algum n_i = 0 com alpha = 0 (não inventa linha).
 * Pós: P >= 0 e |sum_j p_ij - 1| da ordem de n*eps em cada linha.
 */
MK_API int mk_estimate_P(const double *C, int n, double alpha, double *P);

/*
 * mk_check_stochastic — reprova se alguma p_ij < 0 (sem tolerância) ou se
 *   |sum_j p_ij - 1| > tol em alguma linha.
 * Saídas opcionais (NULL permitido), preenchidas também quando reprova:
 *   max_row_err = max_i |sum_j p_ij - 1|;  min_entry = min_ij p_ij.
 * Retorno: MK_OK; MK_ERR_NOT_STOCHASTIC; MK_ERR_ARG se tol < 0.
 */
MK_API int mk_check_stochastic(const double *P, int n, double tol,
                               double *max_row_err, double *min_entry);

/* ------------------------------------------------------- 3. Produtos e normas */

/* mk_matmul — C(m×p) = A(m×k)·B(k×p), laço i-k-j (acesso contíguo a B e C).
 * Custo: 2mkp flops. Erros: NULL, DIM, ALIAS (C == A ou C == B). */
MK_API int mk_matmul(const double *A, const double *B, int m, int k, int p,
                     double *C);

/* mk_vecmat — y = x·A (x vetor-LINHA 1×n à esquerda, A n×n):
 * y_j = sum_i x_i a_ij, como em pi(t+1) = pi(t) P. Custo 2n². ALIAS se y == x. */
MK_API int mk_vecmat(const double *x, const double *A, int n, double *y);

/* Normas induzidas de A (m×p): norm1 = max_j sum_i |a_ij|;
 * norminf = max_i sum_j |a_ij|. */
MK_API int mk_norm1(const double *A, int m, int p, double *out);
MK_API int mk_norminf(const double *A, int m, int p, double *out);

/* mk_dist1 — ||x - y||_1 = sum_i |x_i - y_i| para vetores de tamanho n. */
MK_API int mk_dist1(const double *x, const double *y, int n, double *out);

/* --------------------------------------- 4. Eliminação gaussiana (E3, E5, E6) */

/*
 * mk_solve — resolve A X = B (A n×n; B, X n×nrhs) por eliminação gaussiana
 * com pivotamento parcial (PA = LU) e substituições progressiva/regressiva.
 * A e B não são modificados (workspace interno de n² doubles; X é usado
 * como lado direito de trabalho). Na coluna k escolhe-se a linha r >= k de
 * maior |a_rk|; se |a_rk| <= MK_SINGULAR_RTOL·||A||_inf -> MK_ERR_SINGULAR.
 * Custo: (2/3)n³ + 2n²·nrhs flops. ALIAS se X == A ou X == B.
 */
MK_API int mk_solve(const double *A, const double *B, int n, int nrhs,
                    double *X);

/* mk_inverse — A^{-1} resolvendo A X = I (mk_solve com nrhs = n).
 * Custo ≈ (8/3)n³ flops. */
MK_API int mk_inverse(const double *A, int n, double *Ainv);

/* mk_det — det A = (-1)^s · prod_k u_kk pela mesma fatoração (s = nº de
 * trocas de linha). Matriz singular NÃO é erro: pivô exatamente nulo ->
 * *det = 0 e MK_OK. */
MK_API int mk_det(const double *A, int n, double *det);

/* ---------------------------------------- 5. Distribuição estacionária (E3/E4) */

/*
 * mk_stationary_solve — pi por sistema linear (Etapa 3, método i).
 * Monta A = P^T - I. A soma das linhas de A é o vetor nulo (coluna j:
 * sum_i p_ji - 1 = 0), logo uma equação é redundante: a última linha é
 * trocada por (1,…,1) e o lado direito por e_n (normalização pi·1 = 1).
 * Resolve com mk_solve. Pré: P estocástica.
 * Erros: MK_ERR_SINGULAR se P tem mais de uma classe recorrente (pi não única).
 * Pós: sum_i pi_i = 1 até arredondamento; sem truncamento de negativos.
 */
MK_API int mk_stationary_solve(const double *P, int n, double *pi);

/*
 * mk_power_method — iteração explícita pi(k+1) = pi(k)·P a partir de pi0,
 * parando quando ||pi(k+1) - pi(k)||_1 < tol.
 * Pré: pi0 >= 0 e |sum pi0 - 1| <= 1e-12; tol > 0; max_iter >= 1.
 * Saídas: pi = último iterado; iters = nº de produtos vetor×matriz efetuados
 *   (o critério foi satisfeito no iters-ésimo); diff_hist opcional (NULL ou
 *   capacidade max_iter): diff_hist[k-1] = ||pi(k) - pi(k-1)||_1.
 * Sem renormalização a cada passo (P estocástica preserva a soma; a deriva
 *   é medida, não escondida).
 * Erros: MK_ERR_ARG; MK_ERR_NO_CONVERGENCE (pi, iters = max_iter e
 *   diff_hist ficam preenchidos para diagnóstico).
 */
MK_API int mk_power_method(const double *P, int n, const double *pi0,
                           double tol, int max_iter, double *pi, int *iters,
                           double *diff_hist);

/* mk_evolve — trajetória pi(t) = pi(t-1)·P, t = 0..steps (steps >= 0).
 * traj[(steps+1)*n]: linha t = pi(t); linha 0 = cópia de pi0. */
MK_API int mk_evolve(const double *P, int n, const double *pi0, int steps,
                     double *traj);

/* -------------------------------------------- 6. Potências e primitividade (E3/E4) */

/*
 * mk_matpow — P^k por quadrados sucessivos (percorre os bits de k: X <- X·X
 * e Y <- Y·X quando o bit vale 1). P^0 = I; k >= 0.
 * n_mults opcional: nº de produtos n×n realizados; para k >= 1 vale
 * floor(log2 k) quadrados + (popcount(k) - 1) multiplicações
 * (k = 52: 5 + 2 = 7 produtos, contra 51 na multiplicação repetida).
 */
MK_API int mk_matpow(const double *P, int n, int k, double *Pk, int *n_mults);

/* mk_matpow_repeated — P^k por k-1 produtos sucessivos (referência ingênua
 * para comparar custo e erro na Etapa 4). P^0 = I; k >= 0. */
MK_API int mk_matpow_repeated(const double *P, int n, int k, double *Pk);

/*
 * mk_primitivity_index — menor k em [1, kmax] com P^k > 0 entrada a entrada.
 * Usa o PADRÃO de zeros B = [p_ij > 0] e produto booleano:
 * (B^k)_ij = 1 sse existe caminho de comprimento k de i a j. Como as
 * entradas são não negativas não há cancelamento, e arredondamento ou
 * underflow não interferem.
 * kmax <= 0 -> usa o limite de Wielandt (n-1)^2 + 1; nesse caso
 *   MK_ERR_NOT_PRIMITIVE é um certificado de não primitividade.
 * Saída: k_out (0 em caso de erro).
 */
MK_API int mk_primitivity_index(const double *P, int n, int kmax, int *k_out);

/* --------------------------------------------------- 7. Primeira passagem (E5) */

/*
 * mk_first_passage — M = (m_ij), tempos médios de primeira passagem (n >= 2).
 * Para cada alvo j, resolve com mk_solve o sistema (n-1)×(n-1)
 *     (I - P_{-j,-j}) m_{·j} = 1,
 * que vem de m_ij = 1 + sum_{k != j} p_ik m_kj (i != j); em seguida
 *     m_jj = 1 + sum_{k != j} p_jk m_kj  (mesma condição de primeiro passo).
 * m_jj NÃO é calculado como 1/pi_j: a fórmula de Kac fica como verificação
 * independente (mk_kac_check).
 * Erros: MK_ERR_SINGULAR se algum alvo é inatingível (cadeia redutível).
 */
MK_API int mk_first_passage(const double *P, int n, double *M);

/* mk_kac_check — max_err = max_j |m_jj - 1/pi_j|.
 * Erros: MK_ERR_ARG se algum pi_j <= 0. */
MK_API int mk_kac_check(const double *M, const double *pi, int n,
                        double *max_err);

/* --------------------------------------------------- 8. Cadeia absorvente (E6) */

/*
 * mk_absorbing_split — forma canônica P = [Q R; 0 I].
 * absorbing[n]: 1 = estado tornado absorvente, 0 = transiente. Transientes e
 * absorventes em ordem crescente de índice; nt = nº de zeros, na = nº de uns;
 * exige nt >= 1 e na >= 1 (senão MK_ERR_ARG).
 * Saídas: Q[nt*nt] e R[nt*na], dimensionados por quem chama a partir da
 * máscara. As linhas originais dos estados absorventes são ignoradas.
 */
MK_API int mk_absorbing_split(const double *P, int n, const int *absorbing,
                              double *Q, double *R);

/* mk_fundamental — N = (I - Q)^{-1} via mk_inverse.
 * Erros: MK_ERR_SINGULAR se algum transiente não alcança a absorção. */
MK_API int mk_fundamental(const double *Q, int nt, double *N);

/* mk_absorption_time — t = N·1 (tempo médio até a absorção) e, se
 * var != NULL, Var = (2N - I)t - t∘t (∘ = produto entrada a entrada). */
MK_API int mk_absorption_time(const double *N, int nt, double *t, double *var);

/* mk_absorption_prob — B = N·R (nt×na); b_ik = Pr(absorção no k-ésimo
 * absorvente | início no i-ésimo transiente). Pós: B·1 = 1 até arredondamento. */
MK_API int mk_absorption_prob(const double *N, const double *R, int nt, int na,
                              double *B);

/*
 * mk_neumann_partial — S_K = sum_{k=0}^{K} Q^k (K >= 0; S_0 = I), acumulado
 * por T <- T·Q, S <- S + T (K produtos; custo ≈ 2K·nt³ flops).
 * qK_norm opcional: ||Q^K||_inf, para checar a hipótese da Proposição 4.
 */
MK_API int mk_neumann_partial(const double *Q, int nt, int K, double *S,
                              double *qK_norm);

#ifdef __cplusplus
}
#endif

#endif /* MARKOV_H */
/* [/IA] */
