<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – esqueleto do README (item 0) -->
# Vigilância em Estados — cadeias de Markov e alertas de dengue no Espírito Santo

Trabalho Prático – Tema A – Álgebra Linear – Bacharelado em Sistemas de
Informação – IFES Campus Serra – 2026/2.

- Repositório: <https://github.com/LorranGabriel/al-2026-2-temaA-20162bsi0325>
- Tag de entrega: `entrega-final`

## Integrantes

| Nome | Matrícula |
|---|---|
| Lorran Gabriel Araujo | `20162bsi0325` |

## Objetivo

Investigar quanto da dinâmica semanal dos níveis de alerta de dengue do
InfoDengue (1 = verde, 2 = amarelo, 3 = laranja, 4 = vermelho) pode ser
descrito por uma matriz de transição de Markov, e o que essa matriz permite (e
não permite) afirmar para orientar decisões de saúde pública no Espírito Santo.
O trabalho modela o comportamento de um **indicador**; não estima casos, não
prevê óbitos e não estabelece causas.

## Municípios analisados

| Papel | Município | Código IBGE |
|---|---|---|
| Comum (todas as equipes) | Serra | 3205002 |
| Escolhido | Vitória | 3205309 |
| Agregado estadual | soma das matrizes de contagens dos 78 municípios | — |

Justificativa da escolha de Vitória: Capital linda e maravilhosa.
Elegibilidade (≥ 5 semanas em cada nível e ≥ 400 transições válidas):
Vitória tem 294, 139, 48 e 93 semanas nos níveis 1 a 4 e 573 transições
válidas, logo é elegível (`results/tabelas/e1_escolha_municipio.csv`; a
coluna `elegivel` de `results/e1_auditoria.csv` traz o critério para os 78
municípios).

## Arquitetura

| Camada | Linguagem | Arquivos |
|---|---|---|
| Núcleo numérico (estimação, eliminação gaussiana, π, método das potências, P^n, primeira passagem, cadeia absorvente) | C11, só libm | `src/c/markov.h`, `src/c/markov.c` → `build/libmarkov.so` |
| Ponte Python ↔ C | Python (ctypes) | `src/cbind.py` |
| Segundo caminho independente | Python (numpy/scipy) | `src/markov.py` |
| Dados, etapas, gráficos, orquestração | Python | `src/download.py`, `src/etapa1.py` … `src/etapa8.py`, `run_all.py` |
| Testes | pytest + C nativo | `tests/test_markov.py`, `tests/c/test_markov.c` |

## Requisitos

- Python ≥ 3.10 (ambiente de referência: **Python 3.14.4**).
- Compilador C11 e `make` (ambiente de referência: **gcc 15.2.0**, Ubuntu 26.04.1 LTS).
  No Ubuntu/Debian: `sudo apt install build-essential`.
- Testado apenas em Linux. O `Makefile` prevê `.dylib` (macOS) e `.dll`
  (Windows/MinGW), sem teste nessas plataformas.
- Segunda estação verificada (12/12/2026): Ubuntu 20.04.6 LTS (glibc 2.31),
  gcc 9.4.0, clang 10.0.0, valgrind 3.15.0 e Python 3.14.4 obtido com `uv`
  (o sistema só tem Python 3.8). `requirements.txt` instalado sem alterações;
  `make test-c`, `make asan`, `make valgrind` e `pytest` aprovados. O
  `-fanalyzer` não existe no gcc 9 (só a partir do gcc 10).

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make
```

Observação: no ambiente de referência, `pip3` pertence a outro interpretador
(Python 3.10) que não é o `python3` (3.14). O ambiente virtual evita instalar
pacotes no interpretador errado.

Se o sistema não tiver Python ≥ 3.10 (caso da segunda estação), o `uv`
obtém o interpretador sem `sudo`:

```bash
python3 -m pip install --user uv
uv python install 3.14.4
uv venv --seed --python 3.14.4 .venv   # --seed instala o pip dentro do .venv
source .venv/bin/activate
python --version                       # deve mostrar 3.14.4
pip install -r requirements.txt && pip check
make
```

## Execução

```bash
make test-c          # Tabela 1 em C nativo
make asan            # mesmos testes com AddressSanitizer + UBSan
                     #   -> results/logs/asan_test_c.txt
pytest               # testes via ctypes (compila a biblioteca se necessário)
python run_all.py    # confere SHA-256 dos dados e regenera results/, sem internet
```

`src/download.py` é executado **uma única vez** para baixar e congelar os dados
em `data/raw/` com o manifesto `data/MANIFEST.txt`; `run_all.py` nunca acessa a
internet (a rede é bloqueada no próprio processo). O download já foi executado
(ver abaixo) e recusa uma segunda execução enquanto `data/MANIFEST.txt` existir.

Tempo aproximado de `run_all.py`: [RESULTADO: results/logs/run_all_tempo.txt].

## Aquisição e congelamento dos dados

| Fonte | Consulta | Arquivo em `data/raw/` |
|---|---|---|
| IBGE, API de localidades | `https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios` | `ibge/municipios_es.json` |
| IBGE, API de agregados: Censo 2022, tabela 4709, variável 93 (população residente) | `https://servicodados.ibge.gov.br/api/v3/agregados/4709/periodos/2022/variaveis/93?localidades=N6[N3[32]]` | `ibge/censo2022_populacao_es.json` |
| InfoDengue, API `alertcity` (uma consulta por município) | `https://info.dengue.mat.br/api/alertcity?geocode=<código>&disease=dengue&format=csv&ew_start=1&ew_end=53&ey_start=2015&ey_end=2025` | `infodengue/dengue_<código>_2015_2025.csv` |

- **Congelamento:** 12/12/2026, das 10:02:58 às 10:05:04 UTC; 80 arquivos
  (9,2 MB), todos aceitos na primeira tentativa. Data/hora, URL
  efetivamente consultada, nº de linhas, tamanho e SHA-256 de cada arquivo
  estão em `data/MANIFEST.txt`; cada tentativa de requisição está em
  `data/DOWNLOAD_LOG.txt`.
- **Validação no download:** UTF-8; colunas `data_iniSE`, `SE`, `nivel`,
  `versao_modelo`, `municipio_nome`, `casos`; ao menos uma linha; SE dentro de
  2015–2025; um único nome de município. Respostas inválidas geram nova
  tentativa (até 4, esperas de 2, 4 e 8 s; HTTP 429/5xx respeitam
  `Retry-After`); se alguma falhar em definitivo, nada é congelado.
- **Auditoria da aquisição** (`data/AUDITORIA_DOWNLOAD.tsv`,
  `data/DUPLICATAS_DOWNLOAD.tsv`): os 78 municípios têm exatamente as 574 SE
  do calendário epidemiológico de 2015–2025 (SE 53 em 2020 e 2025), sem
  lacunas, sem SE duplicadas e sem nível vazio ou fora de 1–4; o
  `data_iniSE` de todas as linhas coincide com o calendário de
  `src/comum.py`; o nome do município confere com o IBGE nos 78 casos. Cada
  município tem 151 valores distintos de `versao_modelo`, de 2023-08-20 a
  2026-12-09. Os dados brutos não foram alterados; o tratamento é da Etapa 1.

### Conferência com os Canais 2 e 3 (registro manual do autor)

Os registros ficam em `data/conferencia/` (entradas do trabalho;
`run_all.py` só os lê). Os modelos foram criados uma vez com
`python -m src.etapa1 --criar-modelos-conferencia`, que nunca sobrescreve.

- **Canal 2** (`data/conferencia/canal2_infodengue.csv`): 10 semanas por
  município sorteadas com `default_rng(2026)`. Para cada linha, abrir o
  relatório semanal `https://info.dengue.mat.br/report/ES/<geocode>/<SE>`
  e anotar o nível da linha da própria SE na tabela "Situação da Dengue"
  como `nivel_pagina` (1 verde, 2 amarelo, 3 laranja, 4 vermelho), com
  `data_consulta` e `observacao`. O modelo não mostra o nível congelado
  (conferência às cegas); a comparação sai em
  `results/tabelas/e1_canal2_conferencia.csv`.
- **Canal 3** (`data/conferencia/canal3_sesa.csv`): os boletins de fim de
  ano da Sesa trazem o total anual só para o estado (por município, apenas a
  incidência das 4 últimas semanas). Para cada ano, anotar o total do ES
  (`total_boletim`, inteiro), a definição usada (notificados, prováveis,
  confirmados), documento, URL, página ou tabela e data de consulta. A
  comparação com a soma dos 78 municípios na API
  (`results/tabelas/e1_canal3_es_anual.csv`) sai em
  `results/tabelas/e1_canal3_conferencia.csv`.

Enquanto não preenchidas, as tabelas de conferência saem com `pendente`.

## Estrutura de pastas

```
README.md, IA_REGISTRO.md, requirements.txt, pytest.ini, Makefile, run_all.py
data/raw/            dados brutos congelados (nunca editados): ibge/ e infodengue/
data/MANIFEST.txt    data/hora, URL, nº de linhas e SHA-256 de cada arquivo
data/AUDITORIA_DOWNLOAD.tsv, data/DUPLICATAS_DOWNLOAD.tsv, data/DOWNLOAD_LOG.txt
                     auditoria e log do download (gerados uma vez por src/download.py)
data/conferencia/    registros manuais da conferência com os Canais 2 e 3
src/c/               núcleo numérico em C (markov.h, markov.c)
src/                 cbind.py, markov.py, comum.py, graficos.py, download.py, etapa1.py … etapa8.py
tests/               test_*.py (pytest: markov, download, etapa1, etapa2, …, fundamentacao) e c/test_markov.c (C nativo)
build/               biblioteca e binários de teste (não versionado)
results/e1_auditoria.csv   auditoria da Etapa 1 (caminho nomeado no enunciado)
results/tabelas/     demais tabelas CSV, inclusive verificacao_<etapa>.csv
results/figuras/     figuras em PDF e PNG
results/logs/        saídas do ASan e tempo do run_all
relatorio/           fonte LaTeX (classe ifes8) e PDF
relatorio/secoes/    capítulos do relatório em LaTeX (fragmentos incluídos por \input)
```

## Rastreabilidade: relatório → arquivo → script

Preenchida a cada etapa implementada.

| Elemento do relatório | Arquivo | Gerado por |
|---|---|---|
| Dados e método: fontes, congelamento, manifesto | `data/raw/`, `data/MANIFEST.txt`, `data/DOWNLOAD_LOG.txt` | `src/download.py` (executado uma vez, 12/12/2026) |
| Dados e método: auditoria da aquisição | `data/AUDITORIA_DOWNLOAD.tsv`, `data/DUPLICATAS_DOWNLOAD.tsv` | `src/download.py` |
| E1: auditoria por município (semanas, lacunas, duplicatas, transições, níveis, versões, elegibilidade) | `results/e1_auditoria.csv` | `src/etapa1.py` |
| E1: escolha e elegibilidade do segundo município | `results/tabelas/e1_escolha_municipio.csv` | `src/etapa1.py` |
| E1: sequência de níveis de Serra (figura) | `results/figuras/e1_serra_niveis.pdf` | `src/etapa1.py` |
| E1: mapa de calor município × ano, fração de semanas com nível ≥ 3 (figura e dados) | `results/figuras/e1_mapa_calor_nivel_ge3.pdf`, `results/tabelas/e1_fracao_nivel_ge3.csv` | `src/etapa1.py` |
| E1: conferência com o Canal 2 (10 semanas sorteadas) | `results/tabelas/e1_canal2_sorteio.csv`, `results/tabelas/e1_canal2_conferencia.csv` | `src/etapa1.py` + `data/conferencia/canal2_infodengue.csv` |
| E1: conferência com o Canal 3 (boletim da Sesa) | `results/tabelas/e1_canal3_serra_anual.csv`, `results/tabelas/e1_canal3_es_anual.csv`, `results/tabelas/e1_canal3_conferencia.csv` | `src/etapa1.py` + `data/conferencia/canal3_sesa.csv` |
| E1: versões do modelo e nível × indicadores (interpretação) | `results/tabelas/e1_versoes_modelo.csv`, `results/tabelas/e1_nivel_x_indicadores.csv` | `src/etapa1.py` |
| E1: verificações obrigatórias | `results/tabelas/verificacao_e1.csv`, `results/tabelas/e1_duplicatas_descartadas.csv` | `src/etapa1.py` |
| E2: C, P̂, erros-padrão, limite superior para contagem zero e P̂ com α = 0,5 (Serra, Vitória, ES) | `results/tabelas/e2_matrizes.csv` | `src/etapa2.py` |
| E2: mapas de calor das três P̂ com erros-padrão (figura) | `results/figuras/e2_P_estimadas.pdf` | `src/etapa2.py` |
| E2: π, π^(α), ‖π − π^(α)‖₁, nº de zeros e massa atribuída pela suavização | `results/tabelas/e2_resumo.csv` | `src/etapa2.py` |
| E2: sensibilidade de π a α (0,1 a 2) | `results/tabelas/e2_sensibilidade_alpha.csv` | `src/etapa2.py` |
| E2: assimetria subir × descer (por linha e por corte) e saltos de 2 ou 3 níveis | `results/tabelas/e2_movimentos.csv`, `results/tabelas/e2_fluxos_corte.csv`, `results/tabelas/e2_saltos_grandes.csv` | `src/etapa2.py` |
| E2: verificações obrigatórias | `results/tabelas/verificacao_e2.csv` | `src/etapa2.py` |
| E3: π por três métodos (sistema linear, potências a partir de e1, e4 e uniforme, autovetor), resíduos | `results/tabelas/e3_estacionaria.csv` | `src/etapa3.py` |
| E3: iterações do método das potências e relação com \|λ₂\| (tabela, dados e figura) | `results/tabelas/e3_potencias.csv`, `results/tabelas/e3_convergencia_potencias.csv`, `results/figuras/e3_convergencia_potencias.pdf` | `src/etapa3.py` |
| E3: menor k com P̂^k > 0 e limite de Wielandt | `results/tabelas/e3_primitividade.csv` | `src/etapa3.py` |
| E3: π × frequência empírica de ocupação (total e por ano) e faixa simulada da cadeia estacionária | `results/tabelas/e3_ocupacao.csv`, `results/tabelas/e3_ocupacao_anual.csv`, `results/tabelas/e3_simulacao_anual.csv`, `results/figuras/e3_ocupacao_anual.pdf` | `src/etapa3.py` |
| E3: verificações obrigatórias (inclusive Tabela 1) | `results/tabelas/verificacao_e3.csv` | `src/etapa3.py` |
| E4: espectro pelos dois caminhos e polinômio característico | `results/tabelas/e4_espectro.csv`, `results/tabelas/e4_polinomio.csv` | `src/etapa4.py` |
| E4: \|λ₂\|, meia-vida, período de oscilação, horizontes n₀,₁ e n₀,₀₁, κ₁(V), P̂⁵² por quatro caminhos, memória após 52 semanas | `results/tabelas/e4_resumo.csv`, `results/tabelas/e4_P52.csv` | `src/etapa4.py` |
| E4: ‖e_i P̂ⁿ − π‖₁ com a cota C\|λ₂\|ⁿ (figura e dados) | `results/figuras/e4_distancia_pi.pdf`, `results/tabelas/e4_distancia_pi.csv` | `src/etapa4.py` |
| E4: verificações obrigatórias (inclusive Tabela 1) | `results/tabelas/verificacao_e4.csv` | `src/etapa4.py` |
| E5: permanência 1/(1 − p̂ᵢᵢ) × corridas observadas (média, dp, fração de 1 semana, faixa simulada) | `results/tabelas/e5_permanencia.csv` | `src/etapa5.py` |
| E5: histograma das durações no nível 4 × geométrica e teste qui-quadrado (figura e dados) | `results/figuras/e5_duracoes_nivel4.pdf`, `results/tabelas/e5_duracoes_nivel4.csv`, `results/tabelas/e5_qui_quadrado_nivel4.csv` | `src/etapa5.py` |
| E5: matriz M (sistemas 3×3 e matriz fundamental Z), Kac e constante de Kemeny | `results/tabelas/e5_M.csv`, `results/tabelas/e5_kemeny.csv` | `src/etapa5.py` |
| E5: primeira passagem empírica 1 → 4 e 4 → 1 × m₁₄, m₄₁ e faixa simulada | `results/tabelas/e5_primeira_passagem.csv` | `src/etapa5.py` |
| E5: verificações obrigatórias (inclusive Tabela 1) | `results/tabelas/verificacao_e5.csv` | `src/etapa5.py` |
| E6 (a): nível 4 absorvente — N, t, Var, dp e Pr(T > 52) por três caminhos, t × m_i4 da Etapa 5 | `results/tabelas/e6_tempo_vermelho.csv`, `results/tabelas/e6_N.csv` | `src/etapa6.py` |
| E6 (b): B = NR com transientes {2, 3} e absorventes {1, 4} | `results/tabelas/e6_B.csv` | `src/etapa6.py` |
| E6 (c): episódios 1 → 2 → {1, 4}, proporção terminada em 4, IC 95% (Clopper–Pearson, Wilson, bootstrap por anos), proporção por ano (figura e dados) | `results/figuras/e6_episodios.pdf`, `results/tabelas/e6_episodios.csv`, `results/tabelas/e6_episodios_resumo.csv`, `results/tabelas/e6_episodios_por_ano.csv` | `src/etapa6.py` |
| E6 (d): ‖N − S_K‖∞ × K e cota ‖Q^(K+1)‖∞‖N‖∞; ρ(Q) e menor m com ‖Q^m‖∞ < 1 (figura e dados) | `results/figuras/e6_neumann.pdf`, `results/tabelas/e6_neumann.csv`, `results/tabelas/e6_resumo.csv` | `src/etapa6.py` |
| E6: verificações obrigatórias (inclusive Tabela 1) | `results/tabelas/verificacao_e6.csv` | `src/etapa6.py` |
| E7: C e P̂ de treino (2015–2022) | `results/tabelas/e7_P_treino.csv` | `src/etapa7.py` |
| E7: tabela horizonte × método (Brier, logarítmica, semanas no piso, skill) para Serra e Vitória | `results/tabelas/e7_pontuacoes.csv` | `src/etapa7.py` |
| E7: pontuações por ano da semana-alvo (2023, 2024, 2025) | `results/tabelas/e7_pontuacoes_por_ano.csv` | `src/etapa7.py` |
| E7: diferenças cadeia − referência com IC 95% por bootstrap de blocos | `results/tabelas/e7_diferencas.csv` | `src/etapa7.py` |
| E7: previsões da cadeia por semana (h = 1, 4, 8) e figura de 2024 (Pr(nível 4) com h = 4 × nível observado) | `results/figuras/e7_previsao_2024.pdf`, `results/tabelas/e7_previsoes.csv` | `src/etapa7.py` |
| E7: π_treino, \|λ₂\| e meia-vida do treino, \|λ₂\|^h e distância média ‖p − π‖₁ por h | `results/tabelas/e7_resumo.csv` | `src/etapa7.py` |
| E7: verificações obrigatórias (soma 1, sem vazamento) e Tabela 1 | `results/tabelas/verificacao_e7.csv` | `src/etapa7.py` |
| E8 (a): C e P̂ das estações A (SE 1–26) e B (SE 27–53) e da agregada (ES) | `results/tabelas/e8_sazonal_matrizes.csv` | `src/etapa8.py` |
| E8 (a): G² de homogeneidade, gl, quantil 0,95, p-valor e conferência pelo scipy | `results/tabelas/e8_homogeneidade.csv` | `src/etapa8.py` |
| E8 (a): matriz anual A = P̂_A^26 P̂_B^26, estacionárias e comparação com π | `results/tabelas/e8_matriz_anual.csv`, `results/tabelas/e8_distribuicoes.csv` | `src/etapa8.py` |
| E8 (a): perfil semanal do nível 4 — observado × cadeia periódica × π₄ (figura e dados) | `results/figuras/e8_sazonalidade.pdf`, `results/tabelas/e8_perfil_sazonal.csv` | `src/etapa8.py` |
| E8 (b): ℓ, k, BIC das ordens 1 e 2 (três convenções de parâmetros) e razão de verossimilhança, Serra e ES | `results/tabelas/e8_ordem.csv`, `results/tabelas/e8_ordem_resumo.csv` | `src/etapa8.py` |
| E8 (b): cadeia de 16 estados (contagens, P de 2ª e de 1ª ordem), estacionária e marginais | `results/tabelas/e8_P16.csv`, `results/tabelas/e8_pi16.csv`, `results/tabelas/e8_marginais.csv` | `src/etapa8.py` |
| E8 (c): π₄, \|λ₂\|, m₁₄, IC de π₄ e do posto (bootstrap) dos municípios elegíveis; dez maiores π₄ | `results/tabelas/e8_municipios.csv`, `results/tabelas/e8_top10_pi4.csv` | `src/etapa8.py` |
| E8 (c): π₄ × população do Censo 2022, Serra e Vitória destacados | `results/figuras/e8_pi4_populacao.pdf` | `src/etapa8.py` |
| E8: verificações obrigatórias (16 estados, gl, G² por scipy) e Tabela 1 | `results/tabelas/verificacao_e8.csv` | `src/etapa8.py` |
| Cap. 2: Proposições 1–5, Lemas 1–3, Corolários 1–2, tabela de flops e métodos das bibliotecas | `relatorio/secoes/fundamentacao.tex` | redação (item 11 do plano); conferência numérica em `tests/test_fundamentacao.py` |

## Decisões documentadas

| # | Situação | Decisão |
|---|---|---|
| A1 | A estrutura mínima do enunciado cita `src/markov.py`; o núcleo está em C. | `src/markov.py` é a implementação de referência em numpy (segundo caminho independente); `src/cbind.py` expõe o núcleo C. |
| A2 | O enunciado pede clone limpo → `pip install`, `pytest`, `run_all.py`, sem citar `make`. | `tests/conftest.py` e `run_all.py` executam `make` quando a biblioteca não existe; gcc e make são pré-requisitos. |
| A3 | A Etapa 1 nomeia `results/e1_auditoria.csv`, fora de `results/tabelas/`. | Esse arquivo é gerado exatamente no caminho nomeado; as demais tabelas ficam em `results/tabelas/`. |
| A4 | "Suavização de Laplace" com α = 0,5 (Laplace clássico usa α = 1; α = 0,5 é a média a posteriori sob priori de Jeffreys). | Usa-se α = 0,5, como pedido, com denominador n_i + n·α (= n_i + 4α). |
| A5 | A Etapa 8(c) usa a população do Censo 2022, fonte não listada na Seção 5. | Baixada uma única vez, congelada em `data/raw/` e registrada no manifesto: API de agregados do IBGE, tabela 4709 (Censo Demográfico 2022), variável 93 (população residente), nível município no ES (`data/raw/ibge/censo2022_populacao_es.json`). |
| A6 | Ordem dos estados em B = NR. | Transientes e absorventes em ordem crescente de nível. |
| A7 | Lacunas, anos com SE 53 e duplicatas. | Cada SE recebe como ordinal sua posição no calendário epidemiológico de 2015–2025 (`src/comum.py`), de modo que 202053 → 202101 são consecutivas; só há transição entre ordinais consecutivos com ambos os níveis em 1–4. Duplicatas (mesma SE no mesmo município): linhas idênticas → mantém-se uma; linhas divergentes → mantém-se a de `versao_modelo` mais recente (o InfoDengue recalcula semanas passadas e publica a versão mais nova); divergentes empatadas na versão mais recente → erro, a investigar. Nos dados congelados não há duplicatas (`results/tabelas/e1_duplicatas_descartadas.csv` vazio). |
| A8 | O enunciado pede uma consulta por ano "se a API limitar o tamanho da resposta". | Uma consulta por município para 2015–2025. Em 12/12/2026 a consulta do período chegou completa (574 SE, o máximo possível) e com níveis idênticos aos da consulta anual de 2024; 78 requisições em cerca de 2 min dão um retrato mais coerente no tempo de dados revisados continuamente. O manifesto registra `ey_start` e `ey_end`. |
| A9 | O esboço do enunciado regrava o CSV com pandas (`read_csv` → `to_csv`). | Os bytes são gravados exatamente como recebidos, para que o SHA-256 identifique a resposta do servidor, sem efeito de re-serialização (formato de números, aspas, índice). |
| A10 | A API `alertcity` responde HTTP 200 com CSV só de cabeçalho quando o geocódigo não existe ou falta um parâmetro (a mensagem `[EE]` da documentação não aparece). | O status HTTP não basta: resposta sem linhas, sem as colunas exigidas, com SE fora do período ou com mais de um nome de município é inválida; gera nova tentativa e, esgotadas as tentativas, o download é abortado sem congelar nada. |
| A11 | `notif_accum_year` é a soma de `casos` no intervalo consultado, não no ano (Serra: 88179 em todas as linhas do arquivo de 2015–2025; a soma de `casos` de 2024 é 21345). | O campo não é usado; totais anuais (conferência com os boletins da Sesa) são calculados somando `casos` por ano. |
| A12 | Canal 2: "10 semanas sorteadas (semente 2026)" não fixa o universo nem a ordem do sorteio. | Universo: semanas com nível de 2015–2025 nos dados congelados (o gráfico da página do InfoDengue cobre 2010–2026). Um único `default_rng(2026)`, usado para Serra e depois para Vitória, sem reposição. O modelo de registro omite o nível congelado (conferência às cegas) e `src/etapa1.py` recusa um registro cujas semanas difiram das sorteadas. |
| A13 | Canal 3: ano civil × ano epidemiológico; casos notificados × prováveis. | O total da API é a soma por ano epidemiológico (SE AAAA01 a AAAA52/53) de `casos` (notificados) e de `casprov` (prováveis); o registro anota a definição usada pelo boletim. O objetivo é ordem de grandeza, sem forçar coincidência. |
| A14 | Mapa de calor: denominador e ano. | f(m, a) = semanas do ano epidemiológico a com nível ≥ 3 / semanas de a com nível registrado; célula sem semanas com nível seria marcada com ×, não pintada como 0. Municípios em ordem alfabética; Serra e Vitória em negrito. |
| A15 | Erro-padrão de p̂_ij quando n_ij = 0: a fórmula √(p̂(1 − p̂)/n_i) dá 0, como se a estimativa fosse exata. | Além do erro-padrão (que é reportado como calculado), as células com n_ij = 0 trazem o limite superior unilateral exato de 95%, 1 − 0,05^(1/n_i) (maior p para o qual observar 0 em n_i tentativas ainda tem probabilidade ≥ 5%; ≈ 3/n_i). Na figura o valor é arredondado para cima, para continuar sendo um limite. |
| A16 | O enunciado fixa a tolerância 10⁻¹² só para P̂ ≥ 0 e P̂1 = 1. | P̂ C × numpy: tolerância 10⁻¹⁵ (mesma fórmula; na prática coincidem bit a bit); π por sistema linear (C) × autovetor (numpy): 10⁻¹⁰ em ‖·‖₁. P̂ ≥ 0 e P̂1 = 1 são verificados para α = 0 e α = 0,5, pelos dois caminhos. |
| A17 | "Medir o efeito em π por ‖π − π^(α)‖₁" com α = 0,5. | α = 0,5 é o valor do resultado; α ∈ {0,1; 0,25; 1; 2} entra só como tabela de apoio (`e2_sensibilidade_alpha.csv`), para mostrar que o efeito cresce com α e diminui com N. π é calculado pelos dois caminhos em cada α. |
| A18 | O enunciado espera zeros estruturais em saltos de dois ou três níveis. | Nos dados congelados os saltos de 2–3 níveis ocorrem (lista com as SE em `e2_saltos_grandes.csv`), e o único zero comum às três matrizes é 4 → 3 (queda de um nível). O resultado é reportado como observado; nenhum dado é alterado para se ajustar à expectativa. |
| A19 | Qual P̂ usar a partir da Etapa 3. | P̂ de máxima verossimilhança (α = 0), que preserva os zeros observados; a suavização fica restrita à comparação da Etapa 2. Com α > 0 toda entrada é positiva e o menor k com P̂^k > 0 seria trivialmente 1. |
| A20 | "Comparar π com a frequência empírica de ocupação" não diz como julgar a diferença ano a ano. | Distância ‖f_ano − π‖₁ por ano epidemiológico, comparada com o quantil 95% da mesma distância em 5.000 anos de 52 semanas simulados da cadeia ajustada, com X₀ ~ π (um único `default_rng(2026)`, Serra e depois Vitória). O ES não recebe faixa: é a soma de 78 séries correlacionadas, não uma cadeia única. |
| A21 | Tolerâncias da Etapa 3 além das do enunciado (10⁻¹⁰ entre métodos; parada em 10⁻¹²; Tabela 1 com 10⁻⁶). | Resíduo ‖πP̂ − π‖₁ ≤ 10⁻¹⁰ (no método das potências o resíduo é a próxima diferença, ≈ \|λ₂\|·10⁻¹², e pode oscilar quando λ₂ é complexo); iterações C × Python com diferença de até 1 (ordens de soma distintas); identidades exatas e a desigualdade de fronteira com folga de arredondamento 10⁻⁹. |
| A22 | "Frequência empírica de ocupação" admite duas definições. | Ambas são reportadas: fração das semanas com nível em cada nível (como na Etapa 1) e fração dos estados de origem das transições válidas, r = n_i/N. A segunda é a que se liga exatamente a P̂: N(r − rP̂) = (trechos que começam em j) − (trechos que terminam em j). |
| A23 | O espectro não tem implementação em C (QR com deslocamentos fora do escopo, Registro 1), mas toda grandeza central precisa de dois caminhos. | Segundo caminho: polinômio característico por Faddeev–LeVerrier, com os produtos matriciais em C (`mk_matmul`), e raízes por `numpy.roots`; tolerância 10⁻¹⁰ no pareamento. P̂⁵² por quadrados sucessivos (C) × VΛ⁵²V⁻¹, produto repetido (C) e `numpy.linalg.matrix_power`, também com 10⁻¹⁰. |
| A24 | "‖·‖₁ da diferença" de matrizes e κ₁(V). | ‖A‖₁ é a norma induzida, máximo das somas absolutas das colunas, a mesma de κ₁(V) = ‖V‖₁‖V⁻¹‖₁. κ₁ depende da escala das colunas de V; usa-se a de `numpy.linalg.eig` (‖v_k‖₂ = 1). |
| A25 | Constante C da reta de referência C\|λ₂\|ⁿ. | C = max_i C_i, com C_i = Σ_{k≥2} \|V_ik\|·‖w_k‖₁ (w_k = linha k de V⁻¹): pela Proposição 3, ‖e_iP̂ⁿ − π‖₁ ≤ C_i\|λ₂\|ⁿ para todo n, o que é verificado para n ≤ 156. Não é ajustada aos dados. |
| A26 | "Memória epidemiológica em semanas" a partir da meia-vida. | Além de n₁/₂ = ln(1/2)/ln\|λ₂\|, reportam-se os horizontes n_ε = menor n com max_i ‖e_iP̂ⁿ − π‖₁ < ε, para ε = 0,1 e 0,01: a meia-vida mede a taxa; o horizonte inclui a constante C_i. |
| A27 | "Corridas censuradas pelo início, pelo fim ou por lacunas". | Corridas são contadas dentro de trechos de semanas consecutivas com nível; a que toca o início ou o fim de um trecho (início/fim da série, lacuna, semana sem nível) é censurada e excluída. Nos dados congelados não há lacunas nem semanas sem nível, e as censuradas são a primeira e a última corrida de cada série. |
| A28 | Comparar a permanência média com a média das corridas. | Sem corridas censuradas, a média observada é igual a 1/(1 − p̂ᵢᵢ) por identidade algébrica (EMV da geométrica), e a comparação de médias nada testa. A comparação informativa é a da forma: fração de corridas de 1 semana, desvio-padrão contra a faixa de 95% de séries simuladas e, no nível 4, qui-quadrado com classes de esperado ≥ 5 (g.l. = classes − 2; p-valor assintótico e de Monte Carlo com p₄₄ reestimado em cada réplica). Com menos de 3 classes (Serra, 8 corridas; Vitória, 7) o teste não se aplica. |
| A29 | "Tempos empíricos de primeira passagem" (definição e comparação). | Tempo de cada semana no nível de partida até a primeira semana posterior no nível de chegada, no mesmo trecho; partidas sem chegada são censuradas. Como a censura encurta a média e as partidas de uma excursão são dependentes, a média empírica é comparada com m_ij e com a faixa de 95% da mesma estatística em 500 séries simuladas de P̂ com a mesma estrutura de trechos (um `default_rng(2026)`, ordem Serra, Vitória, ES). |
| A30 | Verificação de M além das pedidas. | Constante de Kemeny: Σ_{j≠i} π_j m_ij não depende de i e vale Σ_{k≥2} 1/(1 − λ_k) (Kemeny e Snell [12]); liga M (sistemas lineares) ao espectro (Etapa 4). Também o resíduo da equação (2) em todas as entradas. |
| A31 | "Episódios que começam na entrada no nível 2 vindo do nível 1 e terminam na primeira visita a 1 ou a 4" (Etapa 6c): lacunas, fim da série e agregação. | Início: semana no nível 2 cuja semana anterior, consecutiva e com nível, está no nível 1 (transição válida 1 → 2, a mesma contada em C[1, 2]). Fim: primeira semana posterior em 1 ou 4 **no mesmo trecho**; sem desfecho no trecho (lacuna ou fim da série), o episódio é censurado e fica fora da proporção, com as cotas "todos os censurados em 1" e "todos em 4" registradas. No ES, os episódios são os dos 78 municípios reunidos. Verificação: episódios (inclusive censurados) = C[1, 2] da Etapa 2. |
| A32 | "Intervalo de confiança binomial de 95%" (qual intervalo e o que ele supõe). | Clopper–Pearson exato (`scipy.stats.binomtest(...).proportion_ci(method="exact")`, conferido pelos quantis da beta), por ter cobertura >= 95% com n pequeno (Serra e Vitória têm cerca de 12 episódios); Wilson e o teste binomial exato bilateral (H0: p = b₂₄) como complementos. O modelo binomial supõe desfechos independentes, o que vale entre episódios de uma mesma cadeia de Markov (propriedade forte de Markov), mas não entre municípios na mesma onda epidêmica. Por isso também se registra um IC por bootstrap de anos de início (2000 réplicas, `default_rng(2026)`, ordem Serra, Vitória, ES) e a proporção por ano. Observação: b₂₄ e os episódios vêm dos mesmos dados (P̂ usa também transições fora de episódios); a comparação é de consistência interna, não um teste independente. |
| A33 | Segundo e terceiro caminhos para t e Var (Etapa 6a). | C (t = N1) × numpy (`solve` com I − Q) × série Σ Pr(T > k), com Pr(T > k) = (Q^k 1)_i, sem usar N; t também × coluna 4 de M (Etapa 5, sistemas de primeira passagem). Pr(T > 52) (um ano sem vermelho) por `mk_matpow` × `numpy.linalg.matrix_power`. |
| A34 | "Conferir N comparando a inversa com a soma parcial para K crescente" (Etapa 6d): até onde ir e como julgar. | K = 0..3000 (ρ(Q) ≈ 0,98 exige milhares de termos); erro em ‖·‖∞ e cota ‖N − S_K‖∞ <= ‖Q^(K+1)‖∞‖N‖∞ (N − S_K = Q^(K+1)N). Tolerâncias: C × numpy 1e-10 em t, Var, N, B; 1e-9 nas somas parciais (até 3000 parcelas), acima do piso de arredondamento observado (~2e-13); B1 = 1 em 1e-12. Hipótese da Proposição 4 por menor m com ‖Q^m‖∞ < 1 − 1e-12 (`mk_neumann_partial`): em Vitória C[1, 4] = 0, a linha 1 de Q soma exatamente 1 e m = 2. `e6_neumann.csv` guarda todo K <= 100 e depois de 10 em 10. |
| A35 | "Estimar P̂_treino com transições de 2015 a 2022" (Etapa 7): transição de fronteira, zeros e piso. | Entram no treino as transições válidas com as **duas** semanas em 2015–2022 (SE de chegada <= 202252). A transição 202252 → 202301 (uma por município) usa o nível de uma semana de teste e fica fora do treino e do teste; a contabilidade C(2015–2025) = C_treino + C_fronteira + C_teste é verificada. P̂_treino com α = 0 (A19); os zeros de C_treino (dois em cada município) são mantidos. O piso de 10⁻⁶ do enunciado vale só na pontuação logarítmica, aplicado à probabilidade do nível observado, sem renormalizar; o Brier usa as probabilidades originais. As semanas no piso e a parte da pontuação devida a elas são registradas. Sem vazamento: P̂_treino e π_treino são idênticos quando os níveis do teste são trocados por 5 − nível. |
| A36 | "Para cada semana t de teste e horizonte h" (pares avaliados) e "climatologia (p = π_treino)". | Origem t: semana de 2023–2025 com nível; alvo: a semana t + h do calendário (ordinal + h), com nível. Cada h usa todos os pares disponíveis (156, 153 e 149 em Serra e em Vitória) e os três métodos são avaliados nos mesmos pares. O nível X_t do teste entra só como condição inicial, conhecida no momento da previsão. Climatologia: π_treino = distribuição estacionária de P̂_treino (`mk_stationary_solve` × autovetor de numpy). |
| A37 | "Em que horizontes a cadeia supera as referências" (incerteza da comparação). | Além das médias, a diferença por semana (cadeia − referência) recebe um IC de 95% por bootstrap de blocos circulares (Politis e Romano): blocos de 13 semanas, acima do maior h (8) e de duas meias-vidas do treino (4,9 e 5,9 semanas), para preservar a dependência entre semanas vizinhas; 2000 réplicas; um `default_rng(2026)`, na ordem Serra, Vitória; h; pontuação; referência. "Supera" só quando o IC exclui 0. As 24 comparações não têm correção para múltiplos testes. |
| A38 | "Gráfico de 2024 com a probabilidade prevista de nível 4 em h = 4 e o nível observado". | Eixo x = semana prevista (t + 4), de modo que cada ponto compara a previsão feita 4 semanas antes com o que ocorreu. Dois painéis (probabilidade em cima, nível observado embaixo) em vez de dois eixos y; semanas observadas no nível 4 sombreadas; climatologia π₄ tracejada. A persistência não é desenhada porque é o próprio nível observado deslocado 4 semanas. |
| A39 | Etapa 8a: "transições que começam nas SE 1–26", SE 53, graus de liberdade e "comparar com π". | A estação é definida pela SE do ano (SE mod 100) da semana de origem; as transições que começam na SE 53 (2015 e 2020) ficam em B. **gl = Σ_i (c_i − 1)**: sob H0, uma matriz com Σ_i (c_i − 1) probabilidades livres (as entradas nulas da agregada são tratadas como estruturais e não são estimadas); sob H1, duas matrizes com 2 Σ_i (c_i − 1); a diferença dá gl. No ES, C[4, 3] = 0, logo c = (4, 4, 4, 3) e gl = 11. A = P̂_A^26 P̂_B^26 tem 52 passos, como no enunciado; sua estacionária é a distribuição no início da SE 1 do regime periódico. Para comparar com π, que é uma média no tempo, também se registram a distribuição no início da SE 27 e a média das 52 distribuições semanais. |
| A40 | Etapa 8b: "comparar as log-verossimilhanças das ordens 1 e 2 pelo BIC", com "k igual ao número de parâmetros livres". | As duas ordens são avaliadas **nas mesmas triplas** de semanas consecutivas (572 em Serra): ℓ1 usa n_·jk, e não as 573 transições. Três contagens de k são registradas: **suporte agregado** (principal): k1 = Σ_j (c_j − 1) e k2 = Σ_j r_j (c_j − 1), com c_j o nº de sucessores observados de j e r_j o nº de estados anteriores com dados; **células positivas**: Σ_linhas (entradas positivas − 1); **completa**: 12 e 48. A principal aplica a regra do gl de (a) e faz k2 − k1 igual ao gl do teste de contingência X_{t−1} × X_{t+1} dado X_t (scipy). A contagem por células positivas trata zeros amostrais da cadeia de 16 estados como estruturais (em Serra, k2 = 14 contra 41) e foi registrada como sensibilidade, não como critério. Linhas sem dados (par (4, 3) em Serra e no ES) recebem a linha de 1ª ordem: ficam estocásticas, não entram em ℓ e não alteram π16, porque o par é inalcançável (π16 = 0, conferido em `e8_ordem_resumo.csv`). |
| A41 | Teste de ordem além de Serra. | O ES agregado entra como complemento (44.616 triplas) para dar poder ao teste. Ressalva: juntar municípios com dinâmicas diferentes também cria dependência aparente de ordem maior, de modo que a rejeição no ES não separa memória de heterogeneidade. As marginais de π16 são comparadas com π de 1ª ordem estimada com todas as transições (Etapas 2–3). |
| A42 | Etapa 8c: "municípios elegíveis" e "instabilidade das estimativas". | Elegível pelo critério da Seção 5 aplicado na Etapa 1 (>= 5 semanas em cada nível e >= 400 transições válidas), recalculado e conferido com `e1_auditoria.csv`: 26 municípios. π₄ (C × numpy), \|λ₂\| (eigvals × Faddeev–LeVerrier) e m14 (C × Z), com α = 0. Instabilidade: bootstrap paramétrico com 500 séries por município simuladas de P̂, com a mesma estrutura de trechos e o mesmo nível inicial (`etapa5.simular_trechos`), um `default_rng(2026)` e municípios em ordem de geocódigo. Cada réplica é reestimada; réplicas com linha sem transições (P̂ indefinida) são descartadas e contadas (até 73 de 500). Daí saem o IC de π₄, o IC do posto (posto entre as réplicas válidas) e a probabilidade de estar entre os dez maiores. Por supor que P̂ é a cadeia verdadeira (sem sazonalidade nem erro de modelo), esse bootstrap tende a subestimar a incerteza. |
| A43 | Figuras da Etapa 8. | `e8_pi4_populacao`: população em escala log, IC do bootstrap em cinza, Serra (quadrado) e Vitória (triângulo) rotulados. `e8_sazonalidade` (não pedida, apoio a (a)): fração das semanas-município no nível 4 por SE do ano, observada × cadeia periódica de duas estações × π₄ homogênea. |
| A44 | Proposição 5: o enunciado pede a equação (2) "a partir da condição sobre o primeiro passo", sem fixar hipóteses nem a definição do tempo. | T_j = min{t >= 1 : X_t = j}, o que cobre m_jj como tempo de retorno. Hipótese: P irredutível, necessária para a finitude, que é provada pelo Lema 3 (alcance) com a Proposição 4. A fórmula de Kac sai como corolário, na forma matricial πD = 1ᵀ. |
| A45 | Proposição 3: o enunciado escreve c_k λ_k^t v_kᵀ sem dizer o que são v_k e c_k. | v_kᵀ é a k-ésima linha de V⁻¹ (autovetor à esquerda) e c_k = π(0)u_k, com u_k a k-ésima coluna de V. Prova-se que o termo k = 1 é π pela biortogonalidade. Conferido em `tests/test_fundamentacao.py`, inclusive com autovalores complexos. |
| A46 | Fontes do Capítulo 2 (enunciado, Seção 10, item 5). | Só referências da lista do enunciado ([11]–[17]), citadas no nível do livro. Nenhum capítulo, teorema ou página foi indicado sem consulta: há 8 marcadores `\conferir{}`, visíveis no PDF, a resolver ou remover antes da entrega (checklist do item 14). As afirmações sobre numpy e scipy foram verificadas nas docstrings e no código-fonte das versões instaladas, e nos símbolos LAPACK do módulo compilado do numpy (`dgesv`, `dgetrf`, `dgeev`; sem `dgetri`). |
| A47 | Custo dos algoritmos em C. | Flop = +, −, × ou ÷ em ponto flutuante (comparações, valores absolutos e trocas de linhas não contam). As contagens são exatas para os laços de `markov.c`, conferidas por transcrição dos laços (n <= 29) em teste, e o nº de produtos de `mk_matpow` foi conferido no próprio C para k <= 4096. `mk_first_passage` custa ≈ (2/3)n⁴; é aceitável para n = 4 e fica registrado que o caminho por Z é O(n³). |
| A48 | Extensão do Capítulo 2 (enunciado: 4–5 páginas). | Medida em 13/12/2026, compilando com a classe `ifes8` (TeX Live 2019) e um `.bib` de teste. A 1ª versão tinha 9 páginas, com subtítulos `\paragraph` numerados como "2.1.0.0.1" e textos sobrepostos na tabela de bibliotecas. Na versão revisada: as cinco demonstrações, os lemas e os corolários foram mantidos, com redação enxuta; `\paragraph` foi trocado por rótulos em negrito; a tabela de flops ficou com 6 rotinas; a tabela de bibliotecas virou prosa (solve, inv, det, eig/eigvals, roots, matrix_power); e as funções estatísticas da scipy e o gerador saíram do Capítulo 2, para serem descritos nos resultados das Etapas 5, 6 e 8. Resultado: 5 páginas sem os 8 `\conferir` e ≈ 5,3 com eles; os `\conferir` precisam ser resolvidos para chegar a 5. |

## Uso de inteligência artificial

O uso de IA está registrado em [IA_REGISTRO.md](IA_REGISTRO.md) e no
Apêndice A do relatório. Trechos de código gerados ou substancialmente
sugeridos por IA estão entre os marcadores `[IA] … [/IA]`.
<!-- [/IA] -->
