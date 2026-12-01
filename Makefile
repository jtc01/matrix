# Build and run the test suites.
#
#   make test         C tests: warnings on, optimized
#   make test-asan    C tests under AddressSanitizer + UndefinedBehaviorSanitizer
#   make test-py      Python tests (needs the venv: pip install -e . pytest)
#   make test-all     all of the above
#   make clean

CC      ?= cc
PYTHON  ?= .venv/bin/python
CSRC    := src/matlib/csrc
CFLAGS  ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic -I$(CSRC)
LIB_SRC := $(addprefix $(CSRC)/,mat.c scal_op.c mat_op.c multiplication.c activation.c broadcasting.c reduction.c rand_init.c)
BUILD   := build

.PHONY: test test-asan test-py test-all clean

test: $(BUILD)/test_mat
	./$(BUILD)/test_mat

test-asan: $(BUILD)/test_mat_asan
	./$(BUILD)/test_mat_asan

test-py:
	$(PYTHON) -m pytest -q tests

test-all: test test-asan test-py

$(BUILD)/test_mat: tests/test_mat.c $(LIB_SRC) $(CSRC)/mat.h | $(BUILD)
	$(CC) $(CFLAGS) $(LIB_SRC) tests/test_mat.c -lm -o $@

$(BUILD)/test_mat_asan: tests/test_mat.c $(LIB_SRC) $(CSRC)/mat.h | $(BUILD)
	$(CC) $(CFLAGS) -O1 -fsanitize=address,undefined -fno-omit-frame-pointer $(LIB_SRC) tests/test_mat.c -lm -o $@

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)
