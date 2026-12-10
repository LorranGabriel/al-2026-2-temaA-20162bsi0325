# [IA] Claude Code (claude-opus-5-5) – 2026-12-10 – Makefile do núcleo C (libmarkov)
#
# Alvos:
#   make / make lib  -> build/libmarkov.<so|dylib|dll>  (usada por src/cbind.py)
#   make test-c      -> testes da Tabela 1 em C nativo (tests/c/test_markov.c)
#   make asan        -> mesmos testes com AddressSanitizer + UBSan;
#                       saída registrada em results/logs/asan_test_c.txt
#   make valgrind    -> mesmos testes sob valgrind, se instalado;
#                       saída registrada em results/logs/valgrind_test_c.txt
#   make clean       -> remove build/
#
# Os testes compilam markov.c junto com o teste (ligação estática), para que
# o ASan instrumente o núcleo inteiro sem depender de LD_PRELOAD.
# Nunca usar -ffast-math (ver convenção C9 em src/c/markov.h).

# O make define CC = cc por padrão; troca-se por gcc apenas nesse caso,
# preservando `make CC=clang` e a variável de ambiente CC.
ifeq ($(origin CC),default)
  CC := gcc
endif
CSTD     := -std=c11
WARN     := -Wall -Wextra -Wpedantic
OPT      := -O2
LIBFLAGS := -fPIC -fvisibility=hidden
SANFLAGS := -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
            -fno-sanitize-recover=all
LDLIBS   := -lm

SRC_DIR  := src/c
TEST_DIR := tests/c
BUILD    := build
LOG_DIR  := results/logs

ifeq ($(OS),Windows_NT)
  LIBEXT := dll
  SHARED := -shared
  EXE    := .exe
else
  UNAME_S := $(shell uname -s)
  ifeq ($(UNAME_S),Darwin)
    LIBEXT := dylib
    SHARED := -dynamiclib
  else
    LIBEXT := so
    SHARED := -shared
  endif
  EXE :=
endif

LIB      := $(BUILD)/libmarkov.$(LIBEXT)
TEST_BIN := $(BUILD)/test_markov$(EXE)
ASAN_BIN := $(BUILD)/test_markov_asan$(EXE)
CORE     := $(SRC_DIR)/markov.c $(SRC_DIR)/markov.h
TEST_SRC := $(TEST_DIR)/test_markov.c

.PHONY: all lib test-c asan valgrind clean

all: lib

lib: $(LIB)

$(BUILD) $(LOG_DIR):
	mkdir -p $@

$(LIB): $(CORE) | $(BUILD)
	$(CC) $(CSTD) $(WARN) $(OPT) $(LIBFLAGS) $(SHARED) -o $@ $(SRC_DIR)/markov.c $(LDLIBS)

$(TEST_BIN): $(TEST_SRC) $(CORE) | $(BUILD)
	$(CC) $(CSTD) $(WARN) $(OPT) -I$(SRC_DIR) -o $@ $(TEST_SRC) $(SRC_DIR)/markov.c $(LDLIBS)

$(ASAN_BIN): $(TEST_SRC) $(CORE) | $(BUILD)
	$(CC) $(CSTD) $(WARN) $(SANFLAGS) -I$(SRC_DIR) -o $@ $(TEST_SRC) $(SRC_DIR)/markov.c $(LDLIBS)

test-c: $(TEST_BIN)
	./$(TEST_BIN)

asan: $(ASAN_BIN) | $(LOG_DIR)
	@log=$(LOG_DIR)/asan_test_c.txt; \
	{ echo "# make asan - $$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	  echo "# $$($(CC) --version | head -n 1)"; \
	  echo "# flags: $(CSTD) $(WARN) $(SANFLAGS)"; } > $$log; \
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
	  ./$(ASAN_BIN) >> $$log 2>&1; st=$$?; \
	echo "# status de saida: $$st" >> $$log; \
	cat $$log; exit $$st

valgrind: $(TEST_BIN) | $(LOG_DIR)
	@if command -v valgrind >/dev/null 2>&1; then \
	  log=$(LOG_DIR)/valgrind_test_c.txt; \
	  valgrind --leak-check=full --show-leak-kinds=all --error-exitcode=1 \
	    ./$(TEST_BIN) > $$log 2>&1; st=$$?; \
	  cat $$log; exit $$st; \
	else \
	  echo "valgrind nao instalado; use 'make asan'."; \
	fi

clean:
	rm -rf $(BUILD)
# [/IA]
