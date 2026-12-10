<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – modelo do registro de uso de IA (item 0) -->
# Registro de uso de inteligência artificial

Este arquivo atende à Seção 10 do enunciado ("Declaração de uso de
inteligência artificial", item 2): prompts relevantes em texto integral, com
resumo das respostas e data. Cada registro corresponde a uma interação ou a um
item do plano de trabalho. O Apêndice A do relatório resume estes registros em
tabela.

Ferramenta usada em todos os registros, salvo indicação: **Claude Code**
(extensão para VSCodium), modelo **Claude Opus 5.5** (`claude-opus-5-5`).

---

## Registro 1 — 2026-12-10 — Item 0: estrutura do repositório e interface `markov.h`

- **Etapa/seção:** organização do repositório (Seção 11); núcleo C (todas as etapas).
- **Finalidade:** planejamento, código.
- **Prompt (texto integral):**

```text
# PAPEL
Atue como orientador técnico de um trabalho de Álgebra Linear (Bacharelado em
Sistemas de Informação). Você domina cadeias de Markov,
álgebra linear numérica (LU com pivotamento, QR, Hessenberg, condicionamento),
estatística de cadeias (máxima verossimilhança, razão de verossimilhança, BIC),
programação em C (C11, gerenciamento de memória, Makefile) e engenharia de
software reprodutível em Python. O enunciado completo está anexado ("Trabalho
Prático – Tema A: Vigilância em Estados"); ele é a fonte de verdade e prevalece
sobre qualquer suposição sua.

# CONTEXTO
- Autor: [Lorran Gabriel Araujo]
- Município escolhido (além de Serra, 3205002): [vitoria, 3205309]
- Ambiente: [Ubuntu 26.04.1 LTS], gcc/clang [VERSÃO 15.2.0], Python [VERSÃO ≥ 3.10], Overleaf (ifes8).
- Arquitetura: projeto HÍBRIDO.
  • Núcleo numérico em C11 (src/c/markov.c + markov.h), sem dependências além
    de libm, compilado por Makefile como biblioteca compartilhada
    (libmarkov.so / .dylib / .dll).
  • Python 3.10+ para download, orquestração (run_all.py), gráficos, testes
    (pytest) e verificação independente com numpy/scipy, já que o
    enunciado exige run_all.py, pytest e requirements.txt.
  • Comunicação Python ↔ C via ctypes (src/cbind.py).

# OBJETIVO
Construir comigo, em etapas, (1) um repositório GitHub reprodutível e
(2) o conteúdo técnico de um relatório de 15 a 20 páginas textuais, cumprindo
todos os critérios R1–R4 e T1–T4 do enunciado.

# DIVISÃO C × PYTHON
Implementar em C (escrito explicitamente, com laços e critérios de parada):
  - matriz de contagens → P̂ (com e sem suavização de Laplace, α parametrizável);
  - verificação de estocasticidade (P ≥ 0, P·1 = 1, tolerância parametrizável);
  - produto matriz×matriz e vetor-linha×matriz;
  - eliminação gaussiana com pivotamento parcial: solve, inversa, determinante;
  - π por sistema linear (P^T − I)π^T = 0 com uma equação trocada pela
    normalização;
  - método das potências / iteração π(k+1) = π(k)P, critério ||·||_1 < tol,
    retornando o número de iterações;
  - P^n por quadrados sucessivos;
  - menor k com P^k > 0 (comparar com o limite de Wielandt (n−1)²+1);
  - matriz M de primeira passagem (quatro sistemas 3×3) e checagem de Kac;
  - cadeia absorvente: N = (I−Q)^(-1), t = N·1, Var = (2N−I)t − t∘t, B = NR,
    e soma parcial de Neumann Σ_{k=0..K} Q^k;
  - contagem de transições válidas numa série com lacunas.
Ficam em Python (numpy/scipy/pandas/matplotlib/statsmodels):
  - download, auditoria, congelamento e manifesto SHA-256;
  - autovalores, diagonalização P = VΛV^(-1) e κ1(V) (numpy.linalg.eig), já que
    QR com shifts em C está fora do escopo; o relatório explica o algoritmo;
  - segundo caminho independente para TODA grandeza calculada em C;
  - Brier, pontuação logarítmica, G², BIC, cadeia de 16 estados, gráficos.

# REGRAS INEGOCIÁVEIS
1. Trabalhe UMA etapa por vez. Só avance quando eu disser "próxima".
2. Nunca invente dados, números de resultados, referências ou URLs. Resultados
   reais saem da execução do código nos dados congelados; se você não tiver o
   resultado, deixe um marcador [RESULTADO: results/arquivo.csv].
3. Toda grandeza central (π, espectro, M, N, t, B, P^n) deve ser obtida por
   pelo menos DOIS caminhos independentes (em geral C × numpy), com a
   discrepância registrada em results/tabelas/verificacao_<etapa>.csv.
4. Convenções em C: matrizes double em vetor row-major; dimensão n como
   parâmetro; funções retornam código de erro (int) e escrevem a saída em
   buffers fornecidos por quem chama; documente quem aloca e quem libera.
   Nenhum vazamento: compilar com -Wall -Wextra -O2 e testar com
   -fsanitize=address ou valgrind, registrando a saída.
5. Toda aleatoriedade usa numpy.random.default_rng(2026).
6. run_all.py não acessa a internet: confere os SHA-256 do data/MANIFEST.txt,
   chama `make` se a biblioteca não existir e regenera todas as tabelas (CSV)
   e figuras em menos de 30 minutos.
7. Todo trecho gerado por IA fica entre
   # [IA] [FERRAMENTA] – [DATA] – <descrição>  e  # [/IA]   (Python)
   /* [IA] [FERRAMENTA] – [DATA] – <descrição> */ e /* [/IA] */   (C)
8. Gráficos legíveis em preto e branco (tipos de linha, marcadores, escala de
   cinza), exportados em PDF/PNG de alta resolução.
9. Para cada função de biblioteca que gera resultado central, explique o
   método (ex.: numpy.linalg.solve → LU com pivotamento parcial via LAPACK;
   numpy.linalg.eig → QR sobre a forma de Hessenberg).
10. Não ajuste dados nem períodos para obter uma conclusão. Resultados
    inesperados devem ser mantidos e investigados.
11. Regras de dados (Seção 5): uma transição só é válida entre semanas
    epidemiológicas consecutivas, ambas com nível; nenhuma transição atravessa
    lacunas; tratar anos com SE 53; detectar duplicatas e documentar o critério.

# VALORES DE CONFERÊNCIA (testes, erro absoluto < 1e-6)
P_ref = [[0.90,0.08,0.02,0],[0.20,0.65,0.13,0.02],
         [0.05,0.15,0.65,0.15],[0,0.05,0.20,0.75]]
π = (0.498970, 0.205954, 0.174125, 0.120951)
espectro = 1; 0.869971; 0.618816; 0.461213   | meia-vida = 4.976086
menor k com P^k>0 = 2 | e1·P^4 = (0.728667, 0.172331, 0.077617, 0.021385)
||e1·P^20 − π||_1 = 0.045556 | m14 = 46.873065 | m41 = 17.035647
m_jj = 2.004128; 4.855455; 5.743011; 8.267802
t (4 absorvente, de 1,2,3) = 46.873065; 39.473684; 26.470588
Var = 1788.363542; 1732.320352; 1427.271899
B (transientes {2,3}, absorventes {1,4}): de 2 → (0.742718, 0.257282);
                                           de 3 → (0.461165, 0.538835)
Testes obrigatórios: Tabela 1 (via ctypes no pytest E em C nativo);
P̂·1 = 1; Kac; B·1 = 1; concordância C × numpy; contagem de transições numa
série pequena com lacuna, feita à mão.

# PLANO DE TRABALHO (uma resposta por item)
0. Estrutura do repositório:
   README.md, IA_REGISTRO.md, requirements.txt (versões fixas), Makefile,
   run_all.py, data/raw/, data/MANIFEST.txt,
   src/c/markov.h, src/c/markov.c, src/cbind.py, src/download.py,
   src/etapa1.py ... src/etapa8.py,
   tests/test_markov.py (pytest via ctypes), tests/c/test_markov.c (asserts),
   results/tabelas/, results/figuras/, relatorio/.
   ANTES de codar, proponha o markov.h completo (assinaturas, códigos de erro,
   convenções de alocação) para eu aprovar.
1. Implementação de markov.c e cbind.py, com os testes da Tabela 1 passando
   em C nativo e em pytest. Explique cada função antes de mostrar o código.
2. src/download.py: lista dos 78 municípios pela API do IBGE, consultas à API
   alertcity do InfoDengue (2015–2025, uma por ano se necessário), pausa entre
   requisições, tratamento de erros, MANIFEST com data/hora, URL, nº de linhas
   e SHA-256.
3–10. Etapas E1 a E8 do enunciado. Para CADA etapa entregue:
   a) objetivo em 2 linhas;
   b) a matemática envolvida (fórmulas numeradas e justificativas, como a ordem
      dos fatores em π(t+1) = π(t)P);
   c) o código (src/etapaN.py e, se preciso, novas funções em markov.c) e os
      arquivos gerados em results/;
   d) as verificações obrigatórias da etapa e os testes correspondentes;
   e) um roteiro de interpretação: quais perguntas do enunciado o texto deve
      responder. NÃO redija a interpretação final com números inventados.
   f) 3 perguntas que o professor poderia fazer na arguição sobre esta etapa
      (incluindo o código C), com a resposta esperada.
11. Fundamentação teórica: demonstrações curtas e completas das 5 proposições
    da Seção 6 (estocasticidade do produto; |λ| ≤ 1 via ||P||∞ = 1;
    decomposição espectral de π(0)P^t − π; série de Neumann com ||Q^m||∞ < 1;
    equação de primeira passagem), indicando a fonte que pode ser citada
    (Kemeny–Snell, Grinstead–Snell cap. 11, Levin–Peres–Wilmer,
    Anton–Rorres, Strang). Incluir a descrição dos algoritmos implementados
    em C (eliminação gaussiana, método das potências, quadrados sucessivos)
    com custo em flops.
12. Esqueleto do relatório em LaTeX (/home/lume/Documents/Trabalhos_Acadêmicos_do_Ifes_v20210901) com a estrutura e as
    páginas da Seção 10; a seção "Dados e método" deve justificar a
    arquitetura C + Python. Apêndices A, B (comando → artefato) e C.
13. Modelo do Apêndice A e do IA_REGISTRO.md, preenchido a partir do que
    fizemos nesta conversa.
14. Checklist final da Seção 12, item por item, incluindo: clone limpo →
    pip install, make, pytest, python run_all.py sem erro e sem internet.

# FORMATO DAS RESPOSTAS
- Português, tom técnico e impessoal.
- Código completo e compilável/executável, sem trechos com "...".
  C com comentários de contrato (pré e pós-condições); Python com docstrings.
- Ao fim de cada resposta: "O que você deve compilar/rodar/verificar agora" e
  "Arquivos criados/alterados".
- Se algo no enunciado for ambíguo, aponte a ambiguidade e proponha uma
  decisão documentável, em vez de escolher em silêncio.

Comece pelo item 0.
```

  Anexo ao prompt: enunciado "Trabalho_A___dengue.pdf" (16 páginas).

- **Resumo da resposta:**
  1. Inspeção do ambiente (somente leitura): diretório vazio; gcc 15.2.0; clang
     e valgrind ausentes (vazamentos passam a ser verificados com
     AddressSanitizer/UBSan); `python3` = 3.14.4, mas `pip3` ligado ao Python
     3.10 (por isso o ambiente virtual `.venv`).
  2. Conferência, com numpy, das convenções propostas contra a Tabela 1 (π,
     espectro, M com m_jj pela condição de primeiro passo, t, Var, B com estados
     em ordem crescente, menor k = 2): todos os valores reproduzidos.
  3. Proposta de estrutura do repositório e da interface `src/c/markov.h`
     (convenções C1–C9, 11 códigos de status, 26 funções públicas), com sete
     ambiguidades do enunciado e decisões documentáveis (A1–A7, ver README).
  4. Alerta: data do sistema (10/12/2026) posterior ao prazo do enunciado
     (08/12/2026, 23h59).
  5. Após aprovação: criação da estrutura, do `.venv` e dos arquivos
     listados abaixo; `git init` sem commit.
- **O que foi produzido:** `src/c/markov.h`, `Makefile`, `run_all.py`,
  `requirements.txt`, `pytest.ini`, `.gitignore`, `src/__init__.py`,
  `README.md` (esqueleto), este `IA_REGISTRO.md` (modelo), pastas com `.gitkeep`.
- **Aceito / modificado / rejeitado:** interface `markov.h` aprovada pelo autor
  sem alterações; `.gitignore` modificado pelo autor (seção de arquivos
  auxiliares do LaTeX removida); na fixação de versões, a pré-release
  `wrapt==2.6.0.dev1` escolhida pelo pip foi substituída pela estável `2.5.2`.
- **Verificação:** header compilado isoladamente com
  `gcc -std=c11 -Wall -Wextra -Wpedantic -fsyntax-only` sem avisos;
  `pip check` sem conflitos; `run_all.py` executado sem dados, abortando de
  forma controlada (manifesto ausente).

---

## Registro 2 — 2026-12-10 — Item 1: `markov.c`, `cbind.py`, `markov.py` e testes da Tabela 1

- **Etapa/seção:** núcleo numérico (todas as etapas); testes (critério R3).
- **Finalidade:** código, testes, depuração.
- **Prompt (texto integral):** `próxima` (avanço para o item 1 do plano do Registro 1:
  "Implementação de markov.c e cbind.py, com os testes da Tabela 1 passando
  em C nativo e em pytest. Explique cada função antes de mostrar o código.").
- **Resumo da resposta:** implementação das 26 funções de `markov.h`
  (eliminação gaussiana com pivotamento parcial sobre a matriz aumentada,
  método das potências, quadrados sucessivos, potências booleanas para o
  índice de primitividade, sistemas de primeiro passo, cadeia absorvente,
  soma de Neumann); ponte ctypes `src/cbind.py`; caminho independente em
  numpy `src/markov.py` (autovetor de Pᵀ, V Λⁿ V⁻¹, matriz fundamental Z,
  `inv`/`solve` do LAPACK); testes em C nativo e em pytest; explicação de
  cada função e custo em flops.
- **O que foi produzido:** `src/c/markov.c`, `src/cbind.py`, `src/markov.py`,
  `tests/c/test_markov.c`, `tests/conftest.py`, `tests/test_markov.py`,
  `results/logs/asan_test_c.txt`; alterados `Makefile` (força `gcc` quando
  `CC` é o padrão `cc` do make) e `run_all.py` (compilação delegada a
  `cbind.compilar_biblioteca`, sem duplicar o caminho da biblioteca).
- **Aceito / modificado / rejeitado:** rejeitada uma verificação proposta
  pela própria IA no teste em C (meia-vida calculada a partir do λ₂
  arredondado da Tabela 1): o arredondamento de 5·10⁻⁷ em λ₂ é ampliado
  cerca de 41 vezes (dn½/dλ = −ln(1/2)/(λ ln²λ)), o que viola a tolerância
  de 10⁻⁶; a meia-vida passou a ser testada no pytest com λ₂ do numpy.
- **Verificação:**
  - `make test-c`: 175 verificações, 0 falhas;
  - `make asan` (AddressSanitizer + UBSan + LeakSanitizer): 175 verificações,
    0 falhas, status 0. Programa de controle com vazamento proposital
    confirmou que o LeakSanitizer está ativo no ambiente;
  - `pytest`: 30 testes aprovados (Tabela 1 via ctypes, C × numpy,
    propriedades);
  - `gcc -Wshadow -Wconversion -Wcast-qual -fanalyzer`: nenhum aviso;
  - clone limpo simulado (`make clean` seguido de `pytest`): a biblioteca é
    compilada automaticamente.
<!-- [/IA] -->
