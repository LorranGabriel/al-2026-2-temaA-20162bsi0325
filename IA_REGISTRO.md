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

---

## Registro 3 — 2026-12-12 — Retomada em nova estação: diagnóstico antes do item 2

- **Etapa/seção:** continuidade do desenvolvimento; reprodutibilidade (R2, Seção 12);
  preparação do item 2 (Seção 5).
- **Finalidade:** diagnóstico, verificação, planejamento.
- **Prompt (texto integral):**

```text
# RETOMADA DE PROJETO — TRABALHO PRÁTICO DE ÁLGEBRA LINEAR

## 1. PAPEL

Atue como orientador técnico e engenheiro de software especializado em Álgebra Linear Numérica, cadeias de Markov, programação C11, Python científico e engenharia de software reprodutível.

Você está dando continuidade a um projeto já iniciado e parcialmente implementado.

**IMPORTANTE: NÃO É UM PROJETO NOVO.**

O trabalho já passou pelas etapas iniciais, incluindo implementação, compilação e testes. Sua responsabilidade é continuar exatamente de onde o desenvolvimento parou, preservando as decisões técnicas, a arquitetura e os arquivos existentes.

## 2. RECONSTRUÇÃO DO CONTEXTO

Antes de qualquer implementação:

1. Localize e leia integralmente o arquivo `IA_REGISTRO.md` existente na raiz do repositório. Caso esteja com outro nome, identifique o arquivo equivalente chamado IA Report ou IA_REGISTRO.
2. Leia o `README.md`.
3. Leia o enunciado original `Trabalho_A___dengue.pdf`, caso esteja disponível no repositório ou tenha sido anexado.
4. Leia o planejamento original e as decisões técnicas registradas.
5. Inspecione a estrutura atual do projeto.
6. Verifique o estado do Git (`git status`, branch e últimos commits).
7. Inspecione os arquivos já implementados, principalmente:
   - `src/c/markov.h`
   - `src/c/markov.c`
   - `src/cbind.py`
   - `src/markov.py`
   - `Makefile`
   - `run_all.py`
   - `tests/c/test_markov.c`
   - `tests/test_markov.py`
   - `requirements.txt`

Não presuma que o novo computador possui o mesmo ambiente da estação anterior.

Verifique as versões de GCC, Python, pip, dependências e disponibilidade do ambiente virtual `.venv`.

Faça essa inspeção inicialmente em modo somente leitura.

## 3. ESTADO CONFIRMADO DO DESENVOLVIMENTO ANTERIOR

Segundo o registro de desenvolvimento de 10/12/2026:

### Item 0 — Concluído
- Estrutura inicial do repositório.
- Interface pública `markov.h`, aprovada pelo autor.
- Makefile.
- Ambiente virtual Python.
- requirements.txt.
- README inicial.
- run_all.py.
- Organização das pastas.

### Item 1 — Concluído
Implementação de:
- `src/c/markov.c`
- `src/cbind.py`
- `src/markov.py`
- Testes nativos em C.
- Testes via pytest utilizando ctypes.

O núcleo implementa as operações previstas no planejamento, incluindo eliminação gaussiana com pivotamento parcial, método das potências, potências de matrizes, primeira passagem e cadeias absorventes.

### Resultados de validação registrados

- `make test-c`: 175 verificações aprovadas.
- `make asan`: 175 verificações aprovadas.
- AddressSanitizer, UBSan e LeakSanitizer ativos.
- `pytest`: 30 testes aprovados.
- GCC com `-Wshadow -Wconversion -Wcast-qual -fanalyzer`: nenhum aviso.
- Compilação automática da biblioteca após `make clean`.

Esses resultados são históricos. Não os apresente como resultados da nova estação sem reproduzir as verificações.

## 4. ARQUITETURA QUE DEVE SER PRESERVADA

O projeto utiliza arquitetura híbrida:

**C11:**
Núcleo numérico, implementações explícitas dos algoritmos e biblioteca compartilhada `libmarkov`.

**Python:**
Download de dados, orquestração, gráficos, estatística, testes e verificação independente com NumPy/SciPy.

**Integração:**
ctypes por meio de `src/cbind.py`.

Não migre o projeto para C++, não substitua o núcleo C por NumPy e não introduza CMake.

Preserve as convenções de memória, assinaturas, códigos de erro e contratos estabelecidos em `markov.h`.

## 5. PRÓXIMA ETAPA: ITEM 2

Após reconstruir e validar o contexto, o próximo trabalho previsto é implementar:

`src/download.py`

Objetivos:

1. Obter a lista dos 78 municípios do Espírito Santo por meio da API do IBGE.
2. Consultar a API AlertCity do InfoDengue.
3. Obter os dados referentes ao período de 2015 a 2025.
4. Realizar as consultas por ano, quando necessário.
5. Implementar pausas entre requisições.
6. Tratar erros HTTP, indisponibilidade, respostas inválidas e tentativas de repetição.
7. Auditar os dados recebidos.
8. Identificar e documentar duplicatas.
9. Congelar os dados brutos em `data/raw/`.
10. Gerar `data/MANIFEST.txt` contendo:
   - Data e hora da obtenção.
   - URL efetivamente consultada.
   - Identificação do município.
   - Ano consultado.
   - Número de linhas.
   - SHA-256 de cada arquivo.

Não invente URLs, parâmetros da API ou formatos de resposta. Consulte a documentação e verifique o comportamento real dos serviços antes de implementar.

Não modifique artificialmente os dados para obter resultados desejados.

## 6. REGRAS DE CONTINUIDADE

As regras originais continuam válidas:

- Trabalhar uma etapa por vez.
- Não avançar sem minha autorização explícita com a palavra "próxima".
- Não reimplementar funcionalidades já concluídas sem necessidade comprovada.
- Não apagar arquivos ou alterar decisões anteriores silenciosamente.
- Não substituir implementações existentes por versões simplificadas.
- Não inventar resultados experimentais.
- Preservar a rastreabilidade de todo o desenvolvimento.
- Todo código produzido por IA deve seguir as marcações de autoria estabelecidas no projeto.
- Atualizar `IA_REGISTRO.md` com os prompts relevantes, resumo das respostas, decisões e resultados efetivamente verificados.

## 7. PROCEDIMENTO OBRIGATÓRIO NESTA NOVA ESTAÇÃO

Antes de começar o Item 2:

1. Apresente a estrutura atual do repositório.
2. Informe quais arquivos foram encontrados e quais estão ausentes.
3. Identifique diferenças entre o ambiente atual e o ambiente anterior.
4. Verifique se os testes existentes continuam funcionando.
5. Identifique possíveis problemas de dependências ou caminhos absolutos.
6. Verifique se os dados ou arquivos já foram parcialmente obtidos.
7. Compare o estado encontrado com o `IA_REGISTRO.md`.

Não execute `git reset`, `git clean`, não descarte modificações e não sobrescreva arquivos existentes.

Caso existam diferenças, apresente-as antes de qualquer correção.

## 8. FORMATO DA PRIMEIRA RESPOSTA

Nesta primeira interação, NÃO implemente o download ainda.

Entregue:

1. Diagnóstico do estado atual do projeto.
2. Comparação com o último estado documentado.
3. Situação do ambiente de desenvolvimento.
4. Situação dos testes.
5. Pendências identificadas.
6. Plano objetivo para executar o Item 2.

Ao final, informe:

- Arquivos que precisam ser criados ou modificados.
- Comandos que devo executar.
- Eventuais decisões que precisam da minha aprovação.

**Aguarde minha autorização antes de implementar.**

## 9. OBJETIVO FINAL

Continuar o mesmo trabalho acadêmico, mantendo a consistência matemática, a qualidade do código, a reprodutibilidade experimental e a documentação necessária para o relatório final.

O arquivo `IA_REGISTRO.md` é a principal referência de continuidade do desenvolvimento, juntamente com os arquivos reais do repositório e o enunciado original.

Não trate este trabalho como uma nova implementação. Retome exatamente do ponto em que foi interrompido.
```

- **Resumo da resposta** (inspeção somente leitura; compilações e sondagens
  feitas fora do repositório, que não foi alterado):
  1. Repositório íntegro: `main` sincronizada com `origin/main`; 5 commits,
     todos em 10/12/2026; todos os arquivos dos Registros 1 e 2 presentes e
     conferidos com o registro; nenhum dado obtido; nenhum caminho absoluto
     no código.
  2. Ambiente da nova estação: Ubuntu 20.04.6 (glibc 2.31), gcc 9.4.0,
     clang 10.0.0, valgrind 3.15.0 e apenas Python 3.8.10, abaixo do mínimo
     de 3.10 do enunciado, sem versão mais nova disponível no apt. A
     configuração global do pip aponta um índice extra que não resolve DNS.
     Conferido no PyPI que os 29 pacotes fixados têm *wheel* para CPython
     3.14 compatível com glibc 2.31.
  3. Testes reproduzidos com gcc 9.4.0 (ver Verificação). O pytest não pôde
     ser executado; uma rodada diagnóstica com o Python 3.8 do sistema
     falhou na carga do `conftest.py` (pytest 6.2.5 não tem `pytest.Config`).
  4. Sondagem das APIs (1 requisição ao IBGE, 2 páginas de documentação e 4
     consultas ao `alertcity`): lista do IBGE com 78 municípios; consulta de
     Serra para 2015–2025 completa em um pedido (574 SE, SE 53 em 2020 e
     2025, sem lacunas nem duplicatas, ordem decrescente); consulta anual de
     2024 com níveis idênticos, diferindo só em `notif_accum_year`, que é a
     soma de `casos` no intervalo consultado; `versao_modelo` com datas até
     2026-12-09; erros (geocódigo inexistente, parâmetro ausente) devolvidos
     como HTTP 200 com CSV só de cabeçalho, sem a mensagem `[EE]` da
     documentação.
  5. Plano do item 2 e sete decisões para o autor (D1 ambiente Python; D2
     consulta por período ou por ano; D3 bytes exatos; D4 Censo 2022 no
     mesmo download; D5 log do ASan; D6 README; D7 PDF do enunciado).
- **O que foi produzido:** nenhum arquivo no repositório.
- **Aceito / modificado / rejeitado:** o autor respondeu apenas "próxima"
  (Registro 4); foram adotadas as opções recomendadas e, em D4 e D6, as
  escolhas indicadas no Registro 4.
- **Verificação:** `make test-c` (flags do Makefile, gcc 9.4.0): 175
  verificações, 0 falhas; ASan + UBSan: 175, 0 falhas, e LeakSanitizer
  confirmado ativo por programa de controle com vazamento proposital;
  valgrind: 0 erros, todos os blocos liberados; `-Wshadow -Wconversion
  -Wcast-qual` sem avisos em gcc 9.4.0 e clang 10.0.0; `-fanalyzer`
  indisponível no gcc 9.

---

## Registro 4 — 2026-12-12 — Item 2: ambiente, `download.py` e congelamento dos dados

- **Etapa/seção:** aquisição e preparação dos dados (Seção 5); reprodutibilidade (R2).
- **Finalidade:** configuração de ambiente, código, testes, aquisição de dados.
- **Prompt (texto integral):** `proxima` (autorização para o item 2 após o
  diagnóstico do Registro 3, sem escolha explícita entre as opções D1–D7).
- **Decisões adotadas** (opções recomendadas no Registro 3):
  - D1: Python 3.14.4 obtido com `uv` 0.13.14, instalado no usuário, sem
    sudo; `.venv` recriado com `uv venv --seed`; `requirements.txt` sem
    alteração;
  - D2: uma consulta por município para 2015–2025 (README, A8);
  - D3: bytes gravados como recebidos (README, A9);
  - D4: população do Censo 2022 incluída no mesmo congelamento, depois de
    conferir os metadados do agregado 4709 (Censo Demográfico, período 2022,
    variável 93 "População residente", nível N6) e uma consulta de teste
    (78 municípios, mesmos códigos da lista do IBGE);
  - D5: `results/logs/asan_test_c.txt` (gcc 15.2.0) mantido; a execução do
    ASan nesta estação foi feita com `LOG_DIR` temporário e está registrada
    aqui;
  - D6: segunda estação descrita no README;
  - D7: enunciado em PDF acrescentado ao `.gitignore`.
- **Resumo da resposta:** configuração e verificação do ambiente;
  implementação de `src/comum.py` (caminhos, calendário epidemiológico,
  leitura estrita do CSV), `src/download.py` (validação de conteúdo, novas
  tentativas, pausa, auditoria, congelamento tudo ou nada, manifesto) e
  `tests/test_download.py` (36 testes, nenhum acessa a rede: 33 independentes
  dos dados e 3 sobre os dados congelados); execução única do download;
  verificação dos dados congelados; documentação no README (seção
  "Aquisição e congelamento dos dados", decisões A8–A11, rastreabilidade,
  segunda estação).
- **O que foi produzido:** `src/comum.py`, `src/download.py`,
  `tests/test_download.py`, `data/raw/ibge/municipios_es.json`,
  `data/raw/ibge/censo2022_populacao_es.json`,
  `data/raw/infodengue/dengue_<código>_2015_2025.csv` (78 arquivos),
  `data/MANIFEST.txt`, `data/AUDITORIA_DOWNLOAD.tsv`,
  `data/DUPLICATAS_DOWNLOAD.tsv`, `data/DOWNLOAD_LOG.txt`,
  `results/logs/valgrind_test_c.txt`; alterados `README.md`, `.gitignore` e
  este arquivo.
- **Aceito / modificado / rejeitado:** a própria IA corrigiu um comentário
  seu em `download.py` segundo o qual o `requests` enviaria os colchetes da
  consulta do Censo sem codificar. Verificou-se que o `requests` 2.34.2 envia
  `N6%5BN3%5B32%5D%5D` e que o IBGE devolve resposta idêntica byte a byte à
  da forma literal; o comentário foi refeito e o manifesto registra a URL
  efetivamente enviada. O arquivo `results/logs/run_all_tempo.txt`, gerado
  pela verificação com `run_all.py` sem nenhuma etapa implementada, foi
  removido por não ter significado; será regenerado pelas etapas.
- **Verificação:**
  - ambiente: Python 3.14.4; `pip freeze` idêntico ao `requirements.txt`;
    `pip check` sem conflitos;
  - `make test-c`: 175 verificações, 0 falhas; `make valgrind`: 0 erros;
    `make asan`: 175, 0 falhas, status 0; `pytest` antes do item 2: 30
    aprovados; clone limpo simulado (`make clean` e `pytest`): biblioteca
    compilada automaticamente;
  - download (12/12/2026, 10:02:58–10:05:04 UTC): 80 respostas HTTP 200
    aceitas na primeira tentativa;
  - auditoria: 78 municípios × 574 SE (2015–2025), 0 lacunas, 0 SE
    duplicadas, 0 níveis inválidos, nome igual ao do IBGE nos 78 e
    `data_iniSE` igual ao calendário de `src/comum.py` em todas as linhas;
  - o arquivo congelado de Serra é idêntico byte a byte ao obtido na
    sondagem do Registro 3, cerca de uma hora antes;
  - `pytest`: 66 aprovados (30 anteriores e 36 de `test_download.py`, dos
    quais 3 sobre os dados congelados: hashes, calendário × `data_iniSE` e
    auditoria reproduzida a partir dos arquivos);
  - `python run_all.py`: os 80 arquivos conferem com o manifesto, com a rede
    bloqueada. Numa cópia com 1 byte alterado e um arquivo extra em
    `data/raw/`, recusa com código 3 apontando os dois problemas;
  - segunda execução de `src/download.py`: recusada antes de qualquer
    requisição (código 1), sem alterar `data/`.

---

## Registro 5 — 2026-12-12 — Item 3: Etapa 1 ("Os dados contam a história que pensamos?")

- **Etapa/seção:** Etapa 1 (Seção 8); aquisição e conferência (Seção 5); testes (R3).
- **Finalidade:** código, testes, figuras, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 3 do plano do
  Registro 1: Etapa 1, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Antes de codificar: inspeção da página `alerta/3205002/dengue` do
     InfoDengue (Canal 2). O gráfico da página cobre 2010–2026, com uma série
     por cor de alerta e eixo na data de início da semana, o que permite
     sortear no período congelado. Leitura do dicionário de dados da página
     da API (`receptivo`, `transmissao`, `nivel_inc`, `p_rt1`, `casos`,
     `versao_modelo`) e tabulação exploratória fora de `results/`.
  2. `src/comum.py` ampliado: leitura dos dados somente pelo manifesto, com
     conferência do SHA-256; critério de duplicatas (README, A7); ordinal
     semanal pelo calendário; série tipada por município; população do Censo.
  3. `src/etapa1.py`: auditoria por município; transições válidas por três
     caminhos (C `mk_count_transitions`, numpy `contar_transicoes` e
     identidade "semanas com nível − nº de trechos"); elegibilidade;
     sorteio do Canal 2 com `default_rng(2026)` e conferência às cegas;
     totais anuais de Serra para o Canal 3; fração de semanas com nível ≥ 3
     por município e ano; versões do modelo; nível × indicadores; duas
     figuras em escala de cinza; `verificacao_e1.csv`. Incluída em
     `run_all.py`.
  4. Modelos de registro manual dos Canais 2 e 3 criados em
     `data/conferencia/`.
  5. README: elegibilidade de Vitória preenchida com valores de
     `results/`, decisões A7 (critério concreto) e A12–A14, instruções de
     conferência, rastreabilidade da Etapa 1.
- **O que foi produzido:** `src/etapa1.py`, `tests/test_etapa1.py`,
  `data/conferencia/canal2_infodengue.csv`, `data/conferencia/canal3_sesa.csv`
  (modelos vazios), `results/e1_auditoria.csv`, 9 tabelas
  `results/tabelas/e1_*.csv` e `verificacao_e1.csv`, figuras
  `results/figuras/e1_serra_niveis.{pdf,png}` e
  `e1_mapa_calor_nivel_ge3.{pdf,png}`, `results/logs/run_all_tempo.txt`;
  alterados `src/comum.py`, `run_all.py` (`ETAPAS`), `README.md` e este
  arquivo.
- **Aceito / modificado / rejeitado:**
  - erro da própria IA detectado pelo teste `test_canal3`: o leitor de
    `total_boletim` removia todos os pontos, de modo que "1600.5" virava
    16005. Corrigido para aceitar só inteiro puro ou ponto de milhar bem
    formado (`21.345`);
  - descartada a extração automática dos níveis da página do InfoDengue: o
    enunciado pede conferência visual pelo autor, e o modelo de registro
    serve a ela;
  - divergências entre a documentação da API e os dados, registradas para a
    interpretação: `receptivo` e `transmissao` são descritos com valores 0–3,
    mas só assumem 0 e 1 nos dados congelados; `notif_accum_year` é descrito
    como acumulado no ano, mas é a soma no intervalo consultado (A11).
- **Verificação:**
  - `results/tabelas/verificacao_e1.csv`: 624 verificações (8 por
    município), todas aprovadas, discrepância máxima 0;
  - `pytest`: 85 aprovados (66 anteriores e 19 de `test_etapa1.py`,
    inclusive a série com lacuna construída à mão e duas execuções da etapa
    com saídas idênticas byte a byte, PDF e PNG incluídos);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: 80 arquivos conferidos e Etapa 1 em 1,8 s; 0
    verificações reprovadas; Canal 2 e Canal 3 pendentes de registro do
    autor;
  - figuras inspecionadas após a renderização (legibilidade em cinza,
    rótulos sem sobreposição).

## Registro 6 — 2026-12-12 — Item 4: Etapa 2 ("Como estimar a matriz e quanto confiar nela?")

- **Etapa/seção:** Etapa 2 (Seção 8); modelo e estimação (Seção 6); testes (R3).
- **Finalidade:** código, testes, figura, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 4 do plano do
  Registro 1: Etapa 2, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Refatoração prévia, sem mudança de resultado: o estilo gráfico, a
     vírgula decimal e a gravação reprodutível de PDF/PNG saíram de
     `src/etapa1.py` para o novo `src/graficos.py`; a montagem de uma linha de
     `verificacao_<etapa>.csv` foi para `src/comum.py`
     (`linha_verificacao`, `COLUNAS_VERIFICACAO`), e `etapa1._verificacao`
     passou a apontar para ela. A barra de cores do mapa de calor da Etapa 1
     ganhou vírgula decimal: a figura `e1_mapa_calor_nivel_ge3.{pdf,png}`
     mudou; todas as tabelas da Etapa 1 ficaram idênticas byte a byte
     (conferido por SHA-256 antes e depois).
  2. `src/etapa2.py`: C das três matrizes pelos caminhos C
     (`mk_count_transitions`) e numpy, ES como soma das 78 matrizes
     municipais (Seção 5); P̂ com α = 0 e α = 0,5 por `mk_estimate_P` e
     `markov.estimar_P`; erro-padrão de Anderson e Goodman [11]; limite
     superior unilateral exato de 95% para n_ij = 0 (A15); π por
     `mk_stationary_solve` (sistema) e por autovetor de Pᵀ (numpy) para α = 0
     e 0,5, e ‖π − π^(α)‖₁; sensibilidade a α (A17); probabilidades de
     descer/ficar/subir e salto médio por linha; subidas e descidas através
     de cada corte {1..k} | {k+1..4}; lista das transições com salto de 2 ou
     3 níveis.
  3. Verificações em `verificacao_e2.csv`: soma de C = transições válidas da
     Etapa 1 (lidas de `results/e1_auditoria.csv`; ES = soma da coluna);
     C, P̂ (α = 0 e 0,5) e π pelos dois caminhos; P̂ ≥ 0 e |P̂1 − 1| ≤ 10⁻¹²
     pelos dois caminhos e para os dois α; |subidas − descidas| ≤ nº de
     trechos em cada corte; nº de saltos de 2–3 níveis listados na série =
     soma de C fora da faixa tridiagonal.
  4. Figura `e2_P_estimadas.{pdf,png}`: três mapas 4 × 4 em cinza com p̂ e
     erro-padrão; nas células com n_ij = 0, o limite superior de 95%.
- **O que foi produzido:** criados `src/graficos.py`, `src/etapa2.py`,
  `tests/test_etapa2.py` (22 testes), `results/tabelas/e2_*.csv` (6 tabelas)
  e `verificacao_e2.csv`, `results/figuras/e2_P_estimadas.{pdf,png}`;
  alterados `src/comum.py`, `src/etapa1.py`, `run_all.py` (`ETAPAS`),
  `results/figuras/e1_mapa_calor_nivel_ge3.{pdf,png}` (vírgula na barra de
  cores), `results/logs/run_all_tempo.txt`, `README.md` (estrutura de
  pastas, rastreabilidade E2, decisões A15–A18) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - erro da própria IA detectado ao inspecionar a figura: o limite superior
    para n_ij = 0 era arredondado para o mais próximo, e "< 0,010" para
    Vitória 1 → 4 (limite 0,01014) deixava de ser um limite superior.
    Corrigido para arredondamento para cima; erros-padrão menores que 0,001
    (ES) passaram a 4 casas, em vez de "0,000";
  - erros da própria IA nas expectativas de três testes, corrigidos antes da
    entrega após recálculo à mão: subidas do caminho 2,1,1,3,4,4,2,1,4
    ([2, 2, 2], não [3, 2, 2]); salto médio da linha 3 do exemplo (0,1, não
    0,5); matriz de teste com o nível 4 absorvente, trocada por uma
    irredutível;
  - acrescentada a tabela `e2_saltos_grandes.csv` (não prevista no desenho
    inicial): a exploração mostrou quedas 4 → 1 isoladas (Serra, 2015), e o
    roteiro de interpretação só pode citar números que estejam em
    `results/`;
  - divergência entre o enunciado e os dados, registrada sem alterar dados
    (A18): o enunciado espera zeros estruturais em saltos de 2–3 níveis, mas
    nos dados esses saltos ocorrem; o único zero comum às três matrizes é
    4 → 3.
- **Verificação:**
  - `results/tabelas/verificacao_e2.csv`: 41 verificações, todas aprovadas;
    P̂ C × numpy com discrepância 0; π sistema × autovetor com
    ‖·‖₁ ≤ 1,75 × 10⁻¹⁵; soma de C = 573 (Serra), 573 (Vitória) e 44.694 (ES),
    iguais às da Etapa 1;
  - `pytest`: 107 aprovados (85 anteriores e 22 de `test_etapa2.py`,
    inclusive 200 séries aleatórias com lacunas, `default_rng(2026)`, para a
    desigualdade do fluxo líquido, e duas execuções da etapa com saídas
    idênticas byte a byte);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: 80 arquivos conferidos; Etapa 1 em 1,9 s, Etapa 2
    em 1,0 s; 0 verificações reprovadas;
  - figuras inspecionadas após a renderização (legibilidade em cinza,
    rótulos dentro das células, vírgula decimal).

## Registro 7 — 2026-12-12 — Item 5: Etapa 3 ("Para onde a cadeia vai no longo prazo?")

- **Etapa/seção:** Etapa 3 (Seção 8); distribuição estacionária e
  Perron–Frobenius (Seção 6); testes (R3).
- **Finalidade:** código, testes, figuras, apoio à interpretação.
- **Prompt (texto integral):** `prosima` (grafia do autor; tomado como a
  autorização "próxima" para o item 5 do plano do Registro 1: Etapa 3, com
  objetivo, matemática, código, verificações, roteiro de interpretação e
  perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C: `mk_stationary_solve`, `mk_power_method`,
     `mk_primitivity_index`, `mk_vecmat`, `mk_dist1` e `mk_inverse` (item 1)
     cobrem a etapa. A Tabela 1 já era reproduzida em
     `tests/test_markov.py`; a etapa repete a conferência em
     `verificacao_e3.csv`, para que o relatório a cite.
  2. `src/etapa3.py`: P̂ com α = 0 (A19) das três matrizes; π por sistema
     linear (C e `numpy.linalg.solve`), método das potências (laço em C e
     laço em Python, partidas e1, e4 e uniforme, parada em 10⁻¹²) e
     autovetor de P̂ᵀ (`numpy.linalg.eig`); resíduos; iterações previstas a
     partir de |λ2| e taxa empírica de contração; menor k com P̂^k > 0 por
     três caminhos (booleano em C, booleano em numpy, potências numéricas) e
     limite de Wielandt; π contra a frequência empírica (A22), com a
     identidade N(r − rP̂) = inícios − fins de trecho, a identidade
     r − π = (r − rP̂)Z e o limitante ||π − r||_1 <= ||r − rP̂||_1·||Z||_∞;
     ocupação por ano epidemiológico e faixa de 95% de anos simulados da
     cadeia estacionária (A20).
  3. Figuras `e3_convergencia_potencias.{pdf,png}` (diferenças sucessivas em
     escala log, três partidas, reta c|λ2|^k e tolerância) e
     `e3_ocupacao_anual.{pdf,png}` (||f_ano − π||_1 por ano e quantil 95%
     simulado).
- **O que foi produzido:** criados `src/etapa3.py`, `tests/test_etapa3.py`
  (14 testes), `results/tabelas/e3_*.csv` (7 tabelas) e `verificacao_e3.csv`,
  `results/figuras/e3_convergencia_potencias.{pdf,png}` e
  `e3_ocupacao_anual.{pdf,png}`; alterados `run_all.py` (`ETAPAS`),
  `results/logs/run_all_tempo.txt`, `README.md` (rastreabilidade E3,
  decisões A19–A22) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - achado que muda a interpretação esperada pelo enunciado: na amostra em
    que P̂ é estimada, π e a frequência dos estados de origem coincidem a
    menos de termos de fronteira dos trechos; em Serra e Vitória (trecho
    único que começa e termina no mesmo nível) coincidem até o
    arredondamento. A coincidência não indica estacionariedade; a etapa
    passou a examinar a ocupação por ano;
  - resultado registrado como observado: em Serra e Vitória nenhum dos 11
    anos fica acima do quantil 95% de anos simulados da cadeia ajustada;
    com |λ2| ≈ 0,9 a ocupação de um ano oscila muito mesmo sob
    estacionariedade, e essa comparação não basta para afirmar não
    estacionariedade;
  - erros da própria IA corrigidos antes da entrega: (a) a desigualdade de
    fronteira usava tolerância 0 e reprovava por 1,1 × 10⁻¹⁶ de
    arredondamento quando o limitante é 0 (detectado por
    `test_pi_igual_a_frequencia_quando_trecho_fecha_no_mesmo_nivel`;
    passou a usar a folga 10⁻⁹ das identidades); (b) a tolerância do resíduo
    do método das potências (10⁻¹²) não é garantida quando λ2 é complexo,
    como em Serra, e passou a 10⁻¹⁰ (A21); (c) na figura de ocupação anual a
    legenda cobria a linha do quantil e os ticks em múltiplos de 0,25 eram
    rotulados com 1 casa ("0,2" para 0,25); legenda movida para fora dos
    eixos e ticks fixados em passos de 0,2; (d) a taxa empírica do teste de
    dois estados foi exigida com erro relativo 10⁻⁹, incompatível com
    diferenças da ordem de 10⁻¹² (erro relativo ~10⁻⁴); passou a 10⁻⁵.
- **Verificação:**
  - `results/tabelas/verificacao_e3.csv`: 61 verificações, todas aprovadas;
    três métodos com discrepância máxima 1,0 × 10⁻¹¹ em ||·||_1 (método das
    potências, Vitória); iterações C = Python nas nove combinações; menor
    k = 2 nas três matrizes pelos três caminhos (Wielandt: 10); Tabela 1
    reproduzida com erro máximo 3,0 × 10⁻⁷;
  - `pytest`: 121 aprovados (107 anteriores e 14 de `test_etapa3.py`);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: 80 arquivos conferidos; Etapas 1, 2 e 3 em 1,9 s,
    1,0 s e 1,5 s; 0 verificações reprovadas; saídas das Etapas 1 e 2
    idênticas às anteriores (SHA-256);
  - figuras inspecionadas após a renderização.

## Registro 8 — 2026-12-12 — Item 6: Etapa 4 ("Por quanto tempo o presente informa o futuro?")

- **Etapa/seção:** Etapa 4 (Seção 8); espectro, Perron–Frobenius e
  Proposições 1–3 (Seção 6); testes (R3).
- **Finalidade:** código, testes, figura, apoio à interpretação.
- **Prompt (texto integral):** `prosimo` (grafia do autor; tomado como a
  autorização "próxima" para o item 6 do plano do Registro 1: Etapa 4, com
  objetivo, matemática, código, verificações, roteiro de interpretação e
  perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C: `mk_matpow`, `mk_matpow_repeated`,
     `mk_evolve`, `mk_det`, `mk_matmul`, `mk_norm1` e
     `mk_check_stochastic` (item 1) cobrem a etapa.
  2. `src/etapa4.py`: espectro por `numpy.linalg.eig` e, como segundo
     caminho, raízes do polinômio característico por Faddeev–LeVerrier
     (produtos em C) (A23); Σλ = traço e Πλ = det (det em C e em numpy);
     |λ2|, meia-vida, período de oscilação quando λ2 é complexo; P̂ = VΛV⁻¹
     e κ1(V) (A24); P̂^52 por quadrados sucessivos (C), VΛ^52V⁻¹, produto
     repetido (C) e numpy, com ||·||_1 das diferenças, nº de produtos e
     parte imaginária residual; ||e_i P̂^n − π||_1 para n <= 156 por
     iteração em C e por diagonalização; cota C_i|λ2|^n da Proposição 3
     (A25); taxa ajustada das curvas; horizontes n_0,1 e n_0,01 (A26).
  3. Figura `e4_distancia_pi.{pdf,png}`: quatro curvas por matriz,
     distinguidas por tipo de linha e marcador, com a cota e a marca de
     52 semanas.
- **O que foi produzido:** criados `src/etapa4.py`, `tests/test_etapa4.py`
  (12 testes), `results/tabelas/e4_*.csv` (5 tabelas) e `verificacao_e4.csv`,
  `results/figuras/e4_distancia_pi.{pdf,png}`; alterados `run_all.py`
  (`ETAPAS`), `results/logs/run_all_tempo.txt`, `README.md`
  (rastreabilidade E4, decisões A23–A26) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - resultado registrado como observado: λ2 de Serra é complexo
    (0,879 ± 0,023i; período de oscilação de 241 semanas), e o caso
    "autovalores complexos" que o enunciado pede para discutir aparece nos
    dados; Vitória e ES têm espectro real;
  - a reta de referência usa a cota rigorosa da Proposição 3, e não uma
    constante ajustada à curva (A25);
  - a taxa ajustada das curvas foi mantida como conferência com tolerância
    10⁻², porque em Serra o par complexo modula as curvas (desvio de
    6,4 × 10⁻³);
  - erros da própria IA corrigidos antes da entrega: o polinômio
    característico era calculado duas vezes; a discrepância da verificação
    "P̂^52 estocástica" tinha um ramo sem sentido; o teste do caso cíclico
    tinha duas linhas de preenchimento sem asserção útil e um comentário
    especulativo, substituídos pela identidade exata
    e1 P^6 − π = 2⁻⁶(e1 − π); a tolerância 10⁻¹⁵ desse teste era menor que o
    arredondamento da aritmética complexa (3,2 × 10⁻¹⁵) e passou a 10⁻¹⁴.
- **Verificação:**
  - `results/tabelas/verificacao_e4.csv`: 59 verificações, todas aprovadas;
    Σλ = traço e Πλ = det com discrepância <= 3,1 × 10⁻¹⁵; espectro eig ×
    Faddeev–LeVerrier <= 6,7 × 10⁻¹³; P̂^52 pelos quatro caminhos
    <= 2,1 × 10⁻¹³ em ||·||_1; 7 produtos matriciais para k = 52; Tabela 1
    (espectro, meia-vida, e1 P^4, ||e1 P^20 − π||_1) com erro <= 3,4 × 10⁻⁷;
  - `pytest`: 133 aprovados (121 anteriores e 12 de `test_etapa4.py`);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: Etapas 1–4 em 5,6 s; 0 verificações reprovadas;
    saídas das Etapas 1–3 idênticas às anteriores (SHA-256);
  - figura inspecionada após a renderização.

## Registro 9 — 2026-12-12 — Item 7: Etapa 5 ("Quanto tempo se fica e quanto se demora a chegar?")

- **Etapa/seção:** Etapa 5 (Seção 8); primeira passagem, fórmula de Kac e
  Proposição 5 (Seção 6); testes (R3).
- **Finalidade:** código, testes, figura, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 7 do plano do
  Registro 1: Etapa 5, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C: `mk_first_passage` (quatro sistemas 3×3),
     `mk_kac_check`, `mk_stationary_solve` e `mk_estimate_P` (item 1).
  2. `src/etapa5.py`: corridas por nível dentro dos trechos, com censura
     (A27); permanência geométrica × corridas, com a identidade que torna a
     comparação de médias tautológica sem censura e as comparações de forma
     (A28); histograma do nível 4 × geométrica e qui-quadrado (assintótico
     com `scipy.stats.chi2.sf` e Monte Carlo); M por sistemas (C) e pela
     matriz fundamental Z (numpy); Kac; constante de Kemeny × espectro
     (A30); primeira passagem empírica 1 → 4 e 4 → 1 × m14, m41 e faixa de
     500 séries simuladas (A29).
  3. Figura `e5_duracoes_nivel4.{pdf,png}`.
- **O que foi produzido:** criados `src/etapa5.py`, `tests/test_etapa5.py`
  (14 testes), `results/tabelas/e5_*.csv` (6 tabelas) e `verificacao_e5.csv`,
  `results/figuras/e5_duracoes_nivel4.{pdf,png}`; alterados `run_all.py`
  (`ETAPAS`), `results/logs/run_all_tempo.txt`, `README.md`
  (rastreabilidade E5, decisões A27–A30) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - resultados registrados como observados: no ES, a geometria das durações
    no nível 4 é rejeitada (X² = 173,9 com 27 g.l.; p-valor de Monte Carlo
    0,002, o mínimo com 500 réplicas), com 23 corridas de 1 semana contra
    60,7 esperadas e 133 de 2 semanas contra 54,2; no nível 3 do ES, 2,6% das
    corridas duram 1 semana contra 41,3% da geométrica, e o desvio-padrão
    fica abaixo da faixa simulada; a média empírica de 1 → 4 no ES (106,7)
    fica fora da faixa do modelo homogêneo; Serra e Vitória ficam dentro das
    faixas, com poucas corridas;
  - erros da própria IA corrigidos antes da entrega: (a) a função
    `estatisticas` concatenava as corridas com uma expressão ilegível,
    reescrita; (b) a simulação guardava todos os tempos de passagem das 500
    réplicas do ES (pico de 372 MB), agora resumidos por réplica (244 MB);
    (c) na figura, a troca de ponto por vírgula estragava "g.l.", os eixos de
    contagem tinham ticks fracionários com ponto e a linha da geométrica
    ligava a classe aberta "≥ 31" às demais; (d) o teste "simulação ×
    teoria" usava uma trajetória de 10⁵ semanas e falhou (52,4 contra
    m14 = 46,87): a investigação, com cinco sementes, mostrou que o
    estimador é consistente (10⁶ semanas: 46,2 a 47,3) e que a dispersão
    vinha da dependência entre partidas da mesma excursão; o teste passou a
    usar 200 trechos de 5.000 semanas com tolerância de 5%.
- **Verificação:**
  - `results/tabelas/verificacao_e5.csv`: 56 verificações, todas aprovadas;
    Kac <= 2,9 × 10⁻¹⁴; M por sistemas × Z <= 2,0 × 10⁻¹³; Kemeny × espectro
    <= 3,6 × 10⁻¹⁴; contabilidade das corridas (soma das durações = semanas
    no nível; corridas sem censura no fim = saídas em C) exata; Tabela 1
    (m14, m41, m_jj) com erro <= 4,6 × 10⁻⁷;
  - `pytest`: 147 aprovados (133 anteriores e 14 de `test_etapa5.py`);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: Etapas 1–5 em 8,4 s; 0 verificações reprovadas;
    saídas das Etapas 1–4 idênticas às anteriores (SHA-256);
  - figura inspecionada após a renderização.

## Registro 10 — 2026-12-12 — Item 8: Etapa 6 ("Quando o amarelo acende, o vermelho virá?")

- **Etapa/seção:** Etapa 6 (Seção 8); cadeias absorventes e Proposição 4
  (Seção 6); Seção 9, ponto 2 (decisão sob incerteza); testes (R3).
- **Finalidade:** código, testes, figuras, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 8 do plano do
  Registro 1: Etapa 6, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C: `mk_absorbing_split`, `mk_fundamental`,
     `mk_absorption_time`, `mk_absorption_prob`, `mk_neumann_partial` e
     `mk_matpow` (item 1).
  2. `src/etapa6.py`: (a) nível 4 absorvente, com N, t, Var e dp por C ×
     numpy × série Σ Pr(T > k) e t × m_i4 da Etapa 5 (A33), mais Pr(T > 52);
     (b) B = NR com transientes {2, 3}, com B1 = 1; (c) episódios 1 → 2 →
     {1, 4} por trecho, com censura (A31), IC de Clopper–Pearson (conferido
     pelos quantis da beta), IC de Wilson, teste binomial exato, IC por
     bootstrap de anos e proporção por ano (A32); (d) ‖N − S_K‖∞ para
     K = 0..3000, com a cota ‖Q^(K+1)‖∞‖N‖∞ e o menor m com ‖Q^m‖∞ < 1 (A34).
  3. Figuras `e6_episodios.{pdf,png}` e `e6_neumann.{pdf,png}`.
- **O que foi produzido:** criados `src/etapa6.py`, `tests/test_etapa6.py`
  (20 testes), `results/tabelas/e6_*.csv` (8 tabelas) e `verificacao_e6.csv`,
  `results/figuras/e6_episodios.{pdf,png}` e `e6_neumann.{pdf,png}`;
  alterados `run_all.py` (`ETAPAS`), `results/logs/run_all_tempo.txt`,
  `README.md` (rastreabilidade E6, decisões A31–A34) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - resultados registrados como observados: b₂₄ fica dentro do IC de
    Clopper–Pearson nas três matrizes (Serra 4 de 12 episódios, Vitória 4
    de 11, ES 208 de 783; p-valor binomial exato do ES 0,099); a proporção
    anual do ES varia de 0,06 (2017) a 0,675 (2024), e o IC por bootstrap
    de anos é bem mais largo que o binomial; em Vitória, C[1, 4] = 0 faz a
    linha 1 de Q somar exatamente 1 (‖Q‖∞ = 1), e a hipótese da
    Proposição 4 só vale com m = 2; a soma parcial atinge erro < 10⁻¹⁰ com
    1466 (Serra), 1856 (Vitória) e 1949 (ES) termos, e o erro estaciona em
    cerca de 2 × 10⁻¹³ (arredondamento);
  - acréscimos decididos durante a execução, após inspecionar os dados:
    (a) as cotas da proporção com os censurados todos em 1 ou todos em 4;
    (b) o IC por bootstrap de anos e a tabela por ano, porque os episódios
    de Serra e Vitória coincidem semana a semana (municípios vizinhos na
    mesma onda epidêmica), o que contraria a independência suposta pelo IC
    binomial no ES agregado;
  - erros da própria IA corrigidos antes da entrega: (a) a primeira versão
    do laço de Neumann deixou uma linha morta (soma vazia apagada com
    `del`) e chamava a soma termo a termo só para K <= 200; reescrita com
    todos os K da grade; (b) o critério ‖Q^m‖∞ < 1 sem tolerância poderia
    aceitar m = 1 em Vitória se a soma da linha 1 saísse 1 − 2⁻⁵³ por
    arredondamento; a conferência mostrou soma exatamente 1, e o critério
    passou a ser < 1 − 10⁻¹² (A34); (c) no título da figura de Neumann, o
    "m" sem definição foi trocado por "‖Q^m‖∞ < 1 para m = …".
- **Verificação:**
  - `results/tabelas/verificacao_e6.csv`: 69 verificações, todas aprovadas;
    t e N (C × numpy) <= 2,2 × 10⁻¹⁴; t × m_i4 da Etapa 5 <= 1,5 × 10⁻¹⁴;
    Var (C × série, relativa) <= 6,4 × 10⁻¹⁴; B1 = 1 <= 2,6 × 10⁻¹⁵;
    episódios = C[1, 2] exatamente; Clopper–Pearson (binomtest × beta)
    <= 1,6 × 10⁻¹⁵; S_K (C × numpy) <= 1,0 × 10⁻¹³; Tabela 1 (t, Var, B por
    C, numpy e série) com erro <= 4,8 × 10⁻⁷;
  - `pytest`: 167 aprovados (147 anteriores e 20 de `test_etapa6.py`);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: Etapas 1–6 em 10,3 s; 0 verificações reprovadas;
    saídas das Etapas 1–5 idênticas às anteriores (SHA-256);
  - figuras inspecionadas após a renderização.

## Registro 11 — 2026-12-12 — Item 9: Etapa 7 ("A matriz prevê bem o que não viu?")

- **Etapa/seção:** Etapa 7 (Seção 8); Seção 9, ponto 2 (decisão sob
  incerteza); testes (R3).
- **Finalidade:** código, testes, figura, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 9 do plano do
  Registro 1: Etapa 7, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C: `mk_count_transitions`, `mk_estimate_P`,
     `mk_stationary_solve`, `mk_matpow` e `mk_matmul` (item 1).
  2. `src/etapa7.py`: treino com as transições de 2015–2022 (A35), pares de
     teste t → t + h (A36), previsões da cadeia (e_x P̂^h), da persistência e
     da climatologia (π_treino), Brier multicategoria e pontuação
     logarítmica com piso 10⁻⁶ (por semana e pelas contagens defasadas
     N^(h)), pontuações por ano da semana-alvo, diferenças cadeia −
     referência com IC por bootstrap de blocos (A37), |λ₂|^h e distância
     média ‖p − π‖₁ por h.
  3. Figura `e7_previsao_2024.{pdf,png}` (A38).
- **O que foi produzido:** criados `src/etapa7.py`, `tests/test_etapa7.py`
  (13 testes), `results/tabelas/e7_*.csv` (6 tabelas) e `verificacao_e7.csv`,
  `results/figuras/e7_previsao_2024.{pdf,png}`; alterados `run_all.py`
  (`ETAPAS`), `results/logs/run_all_tempo.txt`, `README.md`
  (rastreabilidade E7, decisões A35–A38) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - resultados registrados como observados: a cadeia tem o menor Brier e a
    menor pontuação logarítmica nos três horizontes, em Serra e em Vitória;
    pelo bootstrap de blocos, a vantagem não é distinguível de zero em dois
    casos (Brier contra a persistência em Serra com h = 1; Brier contra a
    climatologia em Vitória com h = 8); por ano, a persistência tem Brier
    menor que a cadeia em Serra, 2024, h = 1 (0,154 × 0,161), e a
    climatologia supera a cadeia em Vitória, 2025, h = 8; uma semana de
    Serra (202518 → 202519, 3 → 1) cai no piso porque C_treino[3, 1] = 0, e
    responde por 0,089 da pontuação logarítmica de 0,438 com h = 1;
  - erros da própria IA corrigidos antes da entrega: (a) a contagem das
    transições de fronteira usava um filtro que só pegava o par
    202252 → 202301 por coincidência do calendário; a função de pares
    passou a ter limites para origem e chegada, e a fronteira é "origem
    <= 202252 e chegada >= 202301"; (b) uma contagem completa duplicada foi
    removida; (c) o teste de pares tinha uma asserção sem efeito
    (terminada em `or True`), removida.
- **Verificação:**
  - `results/tabelas/verificacao_e7.csv`: 61 verificações, todas aprovadas;
    cada previsão soma 1 (erro <= 4,5 × 10⁻¹⁶) e é não negativa; C_treino
    em C × numpy idênticos; maior SE de chegada no treino = 202252; P̂_treino
    e π_treino idênticos com os níveis do teste trocados; contabilidade
    treino + fronteira + teste = C completo exata; cadeia C × numpy
    <= 1,7 × 10⁻¹⁶; pontuações por semana × por N^(h) <= 1,8 × 10⁻¹⁵;
    persistência × forma fechada <= 2,7 × 10⁻¹⁵; e1 P^4 e π da Tabela 1
    com erro <= 3,1 × 10⁻⁷;
  - `pytest`: 180 aprovados (167 anteriores e 13 de `test_etapa7.py`);
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: Etapas 1–7 em 10,9 s; 0 verificações reprovadas;
    saídas das Etapas 1–6 idênticas às anteriores (SHA-256);
  - figura inspecionada após a renderização.

## Registro 12 — 2026-12-12 — Item 10: Etapa 8 ("A dinâmica é a mesma em toda parte e em todo tempo?")

- **Etapa/seção:** Etapa 8 (Seção 8); Seção 9, pontos 1 e 4 (modelo de um
  modelo; desigualdade e limites); testes (R3).
- **Finalidade:** código, testes, figuras, apoio à interpretação.
- **Prompt (texto integral):** `proxima` (avanço para o item 10 do plano do
  Registro 1: Etapa 8, com objetivo, matemática, código, verificações,
  roteiro de interpretação e perguntas de arguição).
- **Resumo da resposta:**
  1. Nenhuma função nova em C. `mk_count_transitions` serve, com n = 16, para
     contar a série codificada em pares (X_{t−1}, X_t) e, em segmentos de duas
     semanas, para contar as transições de cada estação; também
     `mk_estimate_P`, `mk_check_stochastic`, `mk_stationary_solve`,
     `mk_matpow`, `mk_matmul` e `mk_first_passage` (item 1).
  2. `src/etapa8.py`: (a) estações A/B, G² com gl = Σ_i (c_i − 1),
     conferência por `scipy.stats.chi2_contingency(lambda_="log-likelihood")`,
     matriz anual, perfil semanal do regime periódico (A39); (b) triplas,
     cadeia de 16 estados, ℓ1 e ℓ2 nas mesmas triplas, BIC com três
     convenções de k (A40), razão de verossimilhança conferida por tabelas de
     contingência, estacionária de 16 estados e marginais, em Serra e no ES
     (A41); (c) elegíveis, π₄, |λ₂|, m14, bootstrap paramétrico de π₄ e do
     posto (A42).
  3. Figuras `e8_sazonalidade.{pdf,png}` e `e8_pi4_populacao.{pdf,png}` (A43).
- **O que foi produzido:** criados `src/etapa8.py`, `tests/test_etapa8.py`
  (14 testes), `results/tabelas/e8_*.csv` (12 tabelas) e `verificacao_e8.csv`,
  as duas figuras; alterados `run_all.py` (`ETAPAS`),
  `results/logs/run_all_tempo.txt`, `README.md` (rastreabilidade E8,
  decisões A39–A43) e este arquivo.
- **Aceito / modificado / rejeitado:**
  - resultados registrados como observados: homogeneidade sazonal rejeitada
    no ES (G² = 180,1, 11 gl, quantil 0,95 = 19,68); π₄ do regime periódico
    vai de 0,045 (início da SE 1) a 0,175 (início da SE 27), e a média anual
    (0,104) fica perto de π₄ homogênea (0,118); a fração observada no nível 4
    tem máximo na SE 9 (0,253) e fica >= 0,20 das SE 7 a 21, enquanto a
    cadeia de duas estações só atinge o máximo na SE 27 (0,175); em Serra, a 1ª ordem é preferida pelo BIC nas convenções suporte
    agregado (496,0 × 648,0) e completa, e a razão de verossimilhança não
    rejeita a 1ª ordem (G² = 38,5, 30 gl, p = 0,137); só a convenção por
    células positivas prefere a 2ª ordem; no ES agregado, a 2ª ordem é
    preferida em todas as convenções (G² = 730,1, 30 gl), e quem entra no
    nível 4 vindo do 2 fica no 4 na semana seguinte em 239 de 240 casos,
    contra 0,885 de quem já estava no 4; nos 26 elegíveis, os IC de π₄ são
    largos (Serra: posto 10, IC do posto [3; 24], probabilidade 0,42 de
    estar entre os dez maiores);
  - decisão tomada depois de ver os dados e registrada com a justificativa
    de princípio: a convenção de k muda a conclusão do BIC em Serra; a
    principal (suporte agregado) foi escolhida por coincidir com a regra do
    gl de (a) e com os gl do teste de contingência, e as três convenções
    foram publicadas;
  - erros da própria IA corrigidos antes da entrega: (a) `plt.FuncFormatter`
    não existe no namespace usado, trocado por `matplotlib.ticker.FuncFormatter`;
    (b) as colunas `p_ordem1` e `pi1_j_vezes_p1_jk` de `e8_P16.csv` e
    `e8_pi16.csv` eram calculadas com expressões confusas (a segunda com o
    nome trocado), reescritas como `p_ordem1` = p̂_jk e `pi1_i_vezes_p1_ij`;
    (c) na figura de sazonalidade, o rótulo "estação A" colidia com os pontos
    do pico, e na de π₄ o rótulo "Vitória" cruzava o IC de Cariacica;
    (d) um comentário de teste descrevia as estações de forma errada.
- **Verificação:**
  - `results/tabelas/verificacao_e8.csv`: 37 verificações, todas aprovadas;
    C_A + C_B = C do ES e contagens das estações numpy × C idênticas; G²
    fórmula × scipy com diferença relativa 1,9 × 10⁻¹⁴ e gl iguais (11); A
    C × numpy <= 1,1 × 10⁻¹⁶; μ_53 = μ_1 (3,8 × 10⁻¹⁶); 16 estados: contagens
    C × numpy idênticas, linhas estocásticas (<= 1,1 × 10⁻¹⁶), entradas fora
    da estrutura exatamente zero, π16 C × numpy <= 1,9 × 10⁻¹⁵, marginais em
    X_t e X_{t−1} iguais; G² de ordem × scipy com diferença relativa
    <= 4,6 × 10⁻¹⁵ e gl iguais (30); elegíveis = Etapa 1; π, espectro e m14
    por dois caminhos <= 3,2 × 10⁻¹²; Tabela 1 (marginal de 16 estados e
    estacionária de A homogênea) com erro <= 3,1 × 10⁻⁷;
  - `pytest`: 194 aprovados (180 anteriores e 14 de `test_etapa8.py`),
    inclusive o tamanho (cadeia de 1ª ordem não rejeitada) e o poder
    (cadeia de 2ª ordem rejeitada) do teste de ordem;
  - `make test-c`: 175 verificações, 0 falhas;
  - `python run_all.py`: Etapas 1–8 em 12,3 s; 0 verificações reprovadas;
    saídas das Etapas 1–7 idênticas às anteriores (SHA-256);
  - figuras inspecionadas após a renderização.

## Registro 13 — 2026-12-12 — Item 11: Fundamentação teórica (Capítulo 2)

- **Etapa/seção:** relatório, Capítulo 2 (Fundamentação teórica; critério T1);
  testes (R3).
- **Finalidade:** redação (rascunho integral do capítulo), estudo e testes.
- **Prompt (texto integral):** `proxima` (avanço para o item 11 do plano do
  Registro 1: demonstrações das 5 proposições da Seção 6, fontes citáveis e
  descrição dos algoritmos em C com custo em flops).
- **Resumo da resposta:**
  1. `relatorio/secoes/fundamentacao.tex` (novo, fragmento LaTeX fora da
     cópia do template, que não foi alterada). Contém:
     - definições, com a derivação do estimador de máxima verossimilhança
       por multiplicadores de Lagrange;
     - Lema 1 (normas); Proposições 1–5 com demonstração; Lema 2 (a matriz
       da estacionária, com a última equação trocada pela normalização, é
       invertível); Lema 3 (alcance, ‖Q^{n'}‖∞ < 1);
     - Corolário 1 (N, t, Var, B e B1 = 1 por primeiro passo) e Corolário 2
       (Kac, na forma matricial πD = 1ᵀ);
     - métodos numéricos: eliminação com pivotamento parcial, método das
       potências e quadrados sucessivos, com tabela de flops e tabela das
       funções de biblioteca.
     Decisões A44–A48 no README.
  2. `tests/test_fundamentacao.py` (novo, 13 testes): cada afirmação
     demonstrada conferida numericamente, sempre que possível por um caminho
     diferente do usado na prova.
  3. Mudanças no README: estrutura de pastas (`relatorio/secoes/`), uma linha
     de rastreabilidade do Capítulo 2 e as decisões A44–A48.
- **Fontes:**
  - Só referências da lista do enunciado ([11]–[17]), citadas no nível do
    livro. Nenhuma referência nova, URL, capítulo, teorema ou página.
  - Onde a indicação seria necessária há 8 marcadores
    `\conferir{...}`, visíveis no PDF.
  - As afirmações sobre bibliotecas foram verificadas nas versões instaladas:
    - docstrings de `numpy.linalg.solve` (`_gesv`), `det` (`getrf`),
      `eig`/`eigvals` (`_geev`), `numpy.roots` (matriz companheira) e
      `default_rng` (PCG64);
    - código-fonte de `numpy.linalg.matrix_power` (decomposição binária),
      `scipy.stats.chi2._sf`/`_ppf` (`chdtrc`, `gammaincinv`), `beta` e
      `binomtest` (p-valor bilateral pela soma das probabilidades <= a do
      observado, com tolerância 1 + 10⁻⁷);
    - `proportion_ci(method="exact")`: Clopper–Pearson;
    - símbolos LAPACK do módulo compilado `_umath_linalg` (`dgesv`,
      `dgetrf`, `dgeev`; sem `dgetri`), daí `inv` = `dgesv` com B = I;
    - backend: scipy-openblas 0.3.34 (`numpy.show_config()`).
  - Os passos internos de `dgeev` (balanceamento, Householder, QR com
    deslocamentos, Schur real) NÃO constam da documentação do numpy e ficaram
    com `\conferir{documentação da rotina dgeev do LAPACK}`.
- **O que foi alterado pelo autor / decisões da IA submetidas ao autor:**
  - hipóteses e notação das Proposições 3 e 5 (A44, A45);
  - política de fontes (A46);
  - convenção de flops (A47);
  - extensão provavelmente acima de 4–5 páginas, a medir no item 12 (A48).
- **Erros da própria IA corrigidos antes da entrega:**
  1. O teste da Proposição 4 supunha ‖Q‖∞ < 1 para P_ref com o nível 4
     absorvente. Na verdade, ‖Q‖∞ = 1, porque p_14 = 0 e a linha do nível 1
     de Q soma 1; o menor m é 2. O teste foi corrigido, e o fato entrou no
     texto como segundo exemplo, ao lado de Vitória.
  2. Na Proposição 3, a dimensão 1 do autoespaço de λ = 1 era atribuída à
     diagonalizabilidade. Decorre de λ₁ ser simples (multiplicidade
     geométrica <= algébrica); o texto foi corrigido.
  3. No Corolário 1, faltava justificar a finitude do segundo momento;
     incluída (cauda geométrica).
  4. Na linha A47 do README, "|·|" quebraria a tabela Markdown; trocado por
     "valores absolutos".
- **Verificação:**
  - `pytest tests/test_fundamentacao.py`: 13 aprovados. Os testes conferem:
    - Proposição 3 com c_k = π(0)u_k em P_ref e numa 6×6 aleatória, para
      t ∈ {0, 1, 5, 20, 52}, com erro <= 10⁻¹⁰;
    - nº de iterações do método das potências em P_ref: 183, 189 e 180,
      contra 187,8, 194,4 e 180,8 previstas;
    - Var por Σ(2s+1)Pr(T>s), com erro relativo <= 10⁻¹⁰;
    - B por P^4096 com os absorventes fixados, com erro <= 10⁻¹²;
    - M = E + P(M − D) e πD = 1ᵀ;
    - matriz trocada singular para P redutível com duas classes fechadas
      (hipótese do Lema 2 necessária);
    - fórmulas de flops = transcrição dos laços de `markov.c` para n <= 29,
      e nº de produtos de `mk_matpow` no C = ⌊log₂k⌋ + popcount(k) − 1 para
      k <= 4096.
  - `pytest` completo: 207 aprovados (194 anteriores + 13).
  - `make test-c`: 175 verificações, 0 falhas.
  - O LaTeX NÃO foi compilado: não há TeX instalado neste ambiente
    (`pdflatex`, `lualatex` e `latexmk` ausentes). Foi feita só uma
    verificação estrutural, sem problemas: chaves, pares begin/end, `$`,
    `\[ \]`, 18 referências para 24 rótulos e 6 chaves de citação.
    A compilação fica para o item 12.
  - `run_all.py` não foi reexecutado: nenhum arquivo de `src/` mudou.

<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 14 -->
## Registro 14 — 2026-12-15 — Conferência do Canal 2 e ajustes no relatório

- **Etapa/seção:** dados (Canal 2); relatório, Seção "Conferência e congelamento",
  Tabela "Semanas conferidas no Canal 2", Discussão; `referencias.bib`; README.
- **Finalidade:** coleta da conferência e redação.
- **Prompt (texto integral):** "esses relatorios são os solicitados em [item 1 da
  lista de lacunas: conferência do Canal 2] leia e ajuste os dados necessarios",
  depois de o autor indicar a página
  `https://info.dengue.mat.br/report/ES/3205309/201616`.
- **Resumo da resposta:**
  1. Baixou, em 15/12/2026, os 20 relatórios semanais
     `report/ES/<geocode>/<SE>` das semanas sorteadas e extraiu, por script, o
     nível da linha da própria SE na tabela "Situação da Dengue" (em todas,
     igual à "Situação de alerta do município" do cabeçalho).
  2. Preencheu `data/conferencia/canal2_infodengue.csv` (`nivel_pagina`,
     `data_consulta`, `observacao` com a URL) e reexecutou `run_all.py`.
  3. Preencheu a coluna "Página" da tabela, escreveu o resultado do Canal 2 em
     `dados_metodo.tex` e uma frase em `discussao.tex`; trocou no README a
     instrução do Canal 2 (gráfico de `/alerta/` → relatório semanal); removeu
     a entrada `infodengue_serra` (página não usada) e datou o acesso de
     `infodengue_relatorios`.
- **Ressalva sobre a leitura às cegas:** a extração foi automática, mas a IA já
  tinha visto o nível congelado (tabela do relatório) antes da leitura. Como o
  enunciado pede conferência visual (ver Registro 5), o autor conferiu
  visualmente as 20 páginas em 15/12/2026, com o mesmo resultado.
- **Verificação:** `run_all.py`: "Canal 2: 0 semanas pendentes, 0 divergentes";
  20 de 20 conferem. Relatório recompilado com LuaLaTeX + BibTeX.
- **Aceito/modificado/rejeitado pelo autor:** aceito; os 20 níveis foram conferidos visualmente pelo autor..
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 15 -->
## Registro 15 — 2026-12-15 — Conferência do Canal 3 pelo total estadual

- **Etapa/seção:** dados (Canal 3); `src/etapa1.py`, `tests/test_etapa1.py`;
  relatório (Seção "Conferência e congelamento", Discussão, Apêndice B);
  `referencias.bib`; README.
- **Finalidade:** coleta da conferência, código, testes e redação.
- **Prompt (texto integral):** "agora" + o item 2 da lista de lacunas
  (conferência do Canal 3: ano, total de Serra, definição, documento/URL/página,
  data da consulta). Depois, na pergunta da IA sobre como ajustar, o autor
  escolheu "Total estadual".
- **Resumo da resposta:**
  1. Leu a página de boletins da Sesa e os boletins de fim de ano de 2022 (SE 52,
     arquivo na pasta "DENGUE 2020"), 2023 (SE 52), 2024 (SE 52) e 2025 (SE 53),
     e o de SE 25/2022 e SE 39/2023: nenhum traz o total anual por município, só o
     do estado e a incidência das 4 últimas semanas por município.
  2. Com a escolha do autor, adicionou `anual_estado` em `src/etapa1.py` (soma de
     `anual` sobre os 78 municípios), a saída `e1_canal3_es_anual.csv` e um teste;
     a contagem de arquivos do teste de reprodutibilidade passou de 15 para 16.
  3. Preencheu `data/conferencia/canal3_sesa.csv` com os 4 anos e reexecutou
     `run_all.py`; escreveu o resultado em `dados_metodo.tex` e em
     `discussao.tex`, atualizou o Apêndice B, o README e a data de acesso de
     `sesa_boletins`.
- **Verificação:** URLs dos 4 boletins respondem 200 (PDF); `pytest`: 208
  aprovados; `run_all.py`: "Canal 3: registrado"; totais transcritos conferidos
  contra o texto extraído dos PDFs (`pdftotext`); relatório recompilado.
- **Aceito/modificado/rejeitado pelo autor:** aceito (15/12/2026)..
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 16 -->
## Registro 16 — 2026-12-15 — Apêndice A e datas de acesso

- **Etapa/seção:** relatório, Apêndice A (declaração de uso de IA);
  `referencias.bib`.
- **Finalidade:** redação.
- **Prompt (texto integral):** "nao usei outras ferramentas de IA, ainda vou
  escrever no relatorio, irei assinar hoje. Os arquivos foram abertos no
  sabado: dia 12"
- **Resumo da resposta:** escreveu o parágrafo de abertura do Apêndice A (só
  Claude Code; onde estão os prompts e a marcação do código), montou a Tabela
  de usos com uma linha por registro (1 a 15) a partir deste arquivo, datou o
  termo de responsabilidade (15/12/2026) e preencheu "12 dez. 2026" como data
  de acesso das referências que estavam pendentes. A tabela de parágrafos
  ficou pendente: o autor ainda vai escrever no relatório.
- **Verificação:** relatório recompilado; colunas da tabela conferidas contra
  os campos "Aceito / modificado / rejeitado" e "Verificação" de cada registro.
- **Aceito/modificado/rejeitado pelo autor:** aceito (15/12/2026)..
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 17 (redigido a partir do histórico do git, sem o prompt original) -->
## Registro 17 — 2026-12-13 a 2026-12-15 — Esboço do relatório (itens 12 em diante do plano)

- **Ferramenta:** Claude Code, modelo Claude Opus 5.5 (`claude-opus-5-5`), o
  mesmo dos demais registros, em outra sessão, feita em outro computador (do
  trabalho do autor); confirmado pelo autor em 15/12/2026.
- **Etapa/seção:** relatório inteiro, exceto a primeira versão do Cap. 2
  (Registro 13): resumo e abstract, Introdução, Dados e método, Resultados,
  Discussão, Conclusão, Apêndices A (estrutura) e B, `main.tex`,
  `referencias.bib`; revisão do Cap. 2 para caber em 5 páginas (decisão A48
  do README).
- **Finalidade:** redação (esboço integral), tradução (abstract), formatação.
- **Prompt (texto integral):** **não disponível.** A sessão foi feita em outro
  computador e o autor não tem mais o histórico. O que se sabe vem do git: o
  commit `b7d0c5f` ("add: esboço final do relatorio", 15/12/2026) acrescentou
  ≈ 1.900 linhas em `relatorio/`, e a decisão A48 registra uma compilação em
  13/12/2026 com TeX Live 2019 (o `main.pdf` do commit foi gerado por
  pdfTeX 1.40.20).
- **Resumo da resposta:** esboço de todos os capítulos do relatório, com os
  números transcritos de `results/`, marcadores `\pendente`, `\resultado` e
  `\conferir` para o que faltava, e a bibliografia.
- **Situação do texto:** o autor declara que não escreveu nenhuma parte do
  esboço até 15/12/2026 e que ainda vai revisar e escrever o relatório. A
  tabela de parágrafos do Apêndice A deve ser atualizada na entrega com o
  estado final de cada seção.
- **Verificação:** números conferidos pelos testes e verificações das etapas
  (Registros 5 a 12) e pela compilação; a redação ainda não foi revisada pelo
  autor.
- **Aceito/modificado/rejeitado pelo autor:** aceito; o autor revisou o texto
  inteiro e o aprovou (15/12/2026). O texto continua declarado como redigido com
  IA e revisado pelo autor (Apêndice A, tabela de parágrafos).
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 18 -->
## Registro 18 — 2026-12-15 — Ano de publicação das referências sem data

- **Etapa/seção:** `referencias.bib`.
- **Finalidade:** busca de fontes (datas).
- **Prompt (texto integral):** "Bibliografia: falta o ano de publicação em 7
  referências. Posso pesquisar. pesquise, e explique o conferir no original"
- **Resumo da resposta:** as páginas do InfoDengue, da API de localidades do
  IBGE e de boletins da Sesa não têm data; usou-se o ano da versão consultada
  entre colchetes, [2026] (ABNT NBR 6023:2018, data certa não indicada no
  item), com o histórico do repositório AlertaDengue no GitHub (última
  alteração dos modelos das páginas em 17/07/2026) e o último boletim da Sesa
  (08/01/2026) como apoio. Censo 2022, tabela 4709: 2023 (divulgação dos
  resultados de população). Explicou as marcas `\conferir`.
- **Verificação:** relatório recompilado; referências conferidas no PDF.
- **Aceito/modificado/rejeitado pelo autor:** aceito (15/12/2026)..
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 19 -->
## Registro 19 — 2026-12-15 — Conferência das marcas `\conferir` (grupos A e C)

- **Etapa/seção:** relatório: Introdução, Fundamentação (Cap. 2), Resultados e
  Discussão; `referencias.bib`.
- **Finalidade:** busca de fontes, revisão.
- **Prompts (texto integral, em sequência):** "sim, vou conferir os dados e
  podemos ira justando"; "confirmo"; "confirmar"; "sim, mas antes ajuste o
  .tex, que nao esta compilando"; "siga para o grupo C" (com as escolhas do autor
  nas perguntas da IA: citar Wielandt 1950; numpy e scipy; LAPACK + Strang;
  citar Hou 1998).
- **Resumo da resposta:**
  1. Grupo A (fontes on-line): leu as notícias da SBT, FAPESP e TNH1, o preprint
     de Codeço et al. (2016), a documentação da API do InfoDengue e o comunicado
     do Governo do ES, e comparou cada frase com a fonte. Corrigiu: "maior
     epidemia da história" (a fonte diz recorde de mortes desde 2000); "oferta
     exclusiva pelo SUS" (a fonte diz intenção de aplicar gratuitamente pelo SUS);
     eficácia "contra dengue sintomática" (está na TNH1, não na FAPESP); regras e
     versões atribuídas a Codeço (o artigo descreve só a versão original, do Rio);
     subnotificação atribuída à SBT (a notícia não trata disso; passou a citar a
     definição de caso provável dos boletins da Sesa). Acrescentou páginas
     (Codeço, p. 4, 8 e 12) e a definição de `versao_modelo` ("uso interno").
     O autor confirmou e as marcas foram removidas.
  2. Corrigiu o nome do autor "CODEçO" para "CODEÇO" no `.bib`.
  3. Corrigiu o cache da extensão Realtime TeX (`main.bbl` gerado com o `.bib`
     num estado intermediário quebrado).
  4. Grupo C: incluiu `wielandt1950`, `hou1998`, `lapack1999`, `numpy_doc` e
     `scipy_doc` (metadados conferidos no Crossref e no PyPI; URLs conferidas) e
     as citações correspondentes; as marcas `\conferir` ficaram, com o que o autor
     deve verificar em cada fonte.
- **Verificação:** cada trecho citado foi extraído da fonte (HTML ou PDF) e
  posto ao lado da frase do relatório; relatório recompilado sem erros.
- **Aceito/modificado/rejeitado pelo autor:** aceito; o autor conferiu as
  fontes dos grupos A e C (15/12/2026).
<!-- [/IA] -->

<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-15 – Registro 20 -->
## Registro 20 — 2026-12-15 — Conferência das marcas `\conferir` (grupo B: livros)

- **Etapa/seção:** relatório, Cap. 2 (Fundamentação) e Cap. 5 (Discussão).
- **Finalidade:** busca de fontes, revisão.
- **Prompt (texto integral):** "faça o ultimo grupo"
- **Resumo da resposta:**
  1. Usou os PDFs abertos publicados pelos autores: Levin, Peres e Wilmer,
     *Markov chains and mixing times*, 2. ed. (página impressa = página do PDF
     − 16), e Grinstead e Snell, *Introduction to probability* (URL já no `.bib`).
  2. Substituiu "pelo teorema de Perron–Frobenius…" por resultados localizados em
     Levin et al.: Proposição 1.7 (p. 7), Corolário 1.17 e Proposição 1.19
     (p. 13), Lema 12.1 (p. 161), Teorema 4.9 (p. 52) e a nota da p. 19 sobre
     Perron–Frobenius. A simplicidade de λ₁ = 1 e |λ| < 1 para os demais passou a
     ser deduzida no texto a partir da convergência para a matriz de posto 1 (o
     livro não a enuncia nessa forma).
  3. Fórmula de M via Z: Grinstead e Snell, Teorema 11.16 (p. 459). Cadeias
     absorventes: Teoremas 11.4 a 11.6 (p. 418–420); a fórmula da variância não
     está nesse livro e passou a ser atribuída só ao Corolário do relatório.
  4. Kemeny e Snell (1960) e Anton e Rorres (2012) deixaram de ser citados: não
     há acesso aberto ao original para conferir. Na Discussão, a linha
     "Álgebra Linear ou cadeias de Markov" passou a ser Grinstead e Snell.
- **Pendência:** Strang (2023) continua citado (substituição regressiva, QR com
  deslocamentos) e precisa ser conferido no livro.
- **Verificação:** enunciados lidos nos PDFs (texto extraído com `pdftotext`) e
  números de página conferidos no cabeçalho de cada página; relatório
  recompilado sem erros.
- **Aceito/modificado/rejeitado pelo autor:** aceito; o autor abriu os PDFs e conferiu os teoremas e as páginas (15/12/2026)..
<!-- [/IA] -->
