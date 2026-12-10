<!-- [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – esqueleto do README (item 0) -->
# Vigilância em Estados — cadeias de Markov e alertas de dengue no Espírito Santo

Trabalho Prático – Tema A – Álgebra Linear – Bacharelado em Sistemas de
Informação – IFES Campus Serra – 2026/2.

- Repositório: `[<URL do repositório>](https://github.com/LorranGabriel/al-2026-2-temaA-20162bsi0325)`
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
[RESULTADO: results/e1_auditoria.csv].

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
internet (a rede é bloqueada no próprio processo).

Tempo aproximado de `run_all.py`: [RESULTADO: results/logs/run_all_tempo.txt].

## Estrutura de pastas

```
README.md, IA_REGISTRO.md, requirements.txt, pytest.ini, Makefile, run_all.py
data/raw/            dados brutos congelados (nunca editados)
data/MANIFEST.txt    data/hora, URL, nº de linhas e SHA-256 de cada arquivo
src/c/               núcleo numérico em C (markov.h, markov.c)
src/                 cbind.py, markov.py, comum.py, download.py, etapa1.py … etapa8.py
tests/               test_markov.py (pytest) e c/test_markov.c (C nativo)
build/               biblioteca e binários de teste (não versionado)
results/e1_auditoria.csv   auditoria da Etapa 1 (caminho nomeado no enunciado)
results/tabelas/     demais tabelas CSV, inclusive verificacao_<etapa>.csv
results/figuras/     figuras em PDF e PNG
results/logs/        saídas do ASan e tempo do run_all
relatorio/           fonte LaTeX (classe ifes8) e PDF
```

## Rastreabilidade: relatório → arquivo → script

Preenchida a cada etapa implementada.

| Elemento do relatório | Arquivo | Gerado por |
|---|---|---|

## Decisões documentadas

| # | Situação | Decisão |
|---|---|---|
| A1 | A estrutura mínima do enunciado cita `src/markov.py`; o núcleo está em C. | `src/markov.py` é a implementação de referência em numpy (segundo caminho independente); `src/cbind.py` expõe o núcleo C. |
| A2 | O enunciado pede clone limpo → `pip install`, `pytest`, `run_all.py`, sem citar `make`. | `tests/conftest.py` e `run_all.py` executam `make` quando a biblioteca não existe; gcc e make são pré-requisitos. |
| A3 | A Etapa 1 nomeia `results/e1_auditoria.csv`, fora de `results/tabelas/`. | Esse arquivo é gerado exatamente no caminho nomeado; as demais tabelas ficam em `results/tabelas/`. |
| A4 | "Suavização de Laplace" com α = 0,5 (Laplace clássico usa α = 1; α = 0,5 é a média a posteriori sob priori de Jeffreys). | Usa-se α = 0,5, como pedido, com denominador n_i + n·α (= n_i + 4α). |
| A5 | A Etapa 8(c) usa a população do Censo 2022, fonte não listada na Seção 5. | Baixada uma única vez, congelada em `data/raw/` e registrada no manifesto. |
| A6 | Ordem dos estados em B = NR. | Transientes e absorventes em ordem crescente de nível. |
| A7 | Lacunas e anos com SE 53. | Cada SE recebe um ordinal que cresce 1 por semana; só há transição entre ordinais consecutivos com ambos os níveis registrados. Duplicatas são removidas antes, com critério documentado na Etapa 1. |

## Uso de inteligência artificial

O uso de IA está registrado em [IA_REGISTRO.md](IA_REGISTRO.md) e no
Apêndice A do relatório. Trechos de código gerados ou substancialmente
sugeridos por IA estão entre os marcadores `[IA] … [/IA]`.
<!-- [/IA] -->
