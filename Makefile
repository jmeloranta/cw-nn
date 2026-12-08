CC = gcc
NN_FLAGS := $(if $(wildcard nn_weights.h),-DUSE_NN_WEIGHTS,)
RTL_CFLAGS := $(shell pkg-config --cflags librtlsdr 2>/dev/null) $(if $(shell pkg-config --exists librtlsdr && echo yes),-DHAVE_RTLSDR,)
RTL_LIBS := $(shell pkg-config --libs librtlsdr 2>/dev/null)
CFLAGS = -O3 -fopenmp -march=native -fno-math-errno -Wno-stringop-overflow -Wall -Wextra -std=c11 -MMD -MP $(GTK_CFLAGS) $(NN_FLAGS) $(RTL_CFLAGS)
GTK_CFLAGS = $(shell pkg-config --cflags gtk4)
GTK_LIBS = $(shell pkg-config --libs gtk4)
LDFLAGS = -fopenmp -lm -lpthread -ldl $(RTL_LIBS)

ALL_C   := $(wildcard *.c)
APP_C   := $(filter-out gen_test%.c gen_nn_data.c, $(ALL_C))
OBJS    := $(APP_C:.c=.o)
NN_OBJS := correlator.o correlator_probe.o fft.o morse_table.o tracker.o
DEPS    := $(OBJS:.o=.d)
OWN_SRC := $(filter-out miniaudio.h nn_weights.h, $(ALL_C) $(wildcard *.h))

TARGET = skimmer
TESTS = gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6

all: $(TARGET) $(TESTS)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS) $(GTK_LIBS)

gen_test%: gen_test%.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

gen_nn_data: gen_nn_data.c nn_morse.c $(NN_OBJS)
	$(CC) -O3 -fopenmp -march=native -std=c11 -Wall -Wextra -o $@ gen_nn_data.c nn_morse.c $(NN_OBJS) $(LDFLAGS)

nn_train_data.bin: | gen_nn_data
	./gen_nn_data 48000 nn_train_data.bin

nn_weights.h: train_nn_morse.py nn_train_data.bin
	python3 -u train_nn_morse.py

train:
	rm -f nn_train_data.bin nn_weights.h
	$(MAKE) nn_weights.h
	$(MAKE) $(TARGET)

nn_morse.o: nn_morse.c nn_morse.h $(wildcard nn_weights.h)
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

-include $(DEPS)

tests: $(TARGET) $(TESTS)
	./gen_test1 && ./$(TARGET) -q test_track1.wav
	./gen_test2 && ./$(TARGET) -q test_track2.wav
	./gen_test3 && ./$(TARGET) -q test_track3.wav
	./gen_test4 && ./$(TARGET) -q test_track4.wav
	./gen_test5 && ./$(TARGET) -q test_track5.wav
	./gen_test6 && ./$(TARGET) -q test_track6.wav

nn-tests: $(TARGET) $(TESTS)
	./gen_test1 && ./$(TARGET) -q --nn test_track1.wav
	./gen_test2 && ./$(TARGET) -q --nn test_track2.wav
	./gen_test3 && ./$(TARGET) -q --nn test_track3.wav
	./gen_test4 && ./$(TARGET) -q --nn test_track4.wav
	./gen_test5 && ./$(TARGET) -q --nn test_track5.wav
	./gen_test6 && ./$(TARGET) -q --nn test_track6.wav

clean:
	rm -f $(OBJS) $(DEPS) $(TARGET) $(TESTS) gen_nn_data *.wav *.bin *~ *.d

check-lines:
	@awk 'ENDFILE { if (FNR > 200) { printf "%s: %d lines (MAX 200)\n", FILENAME, FNR; err=1 } } END { exit err }' $(OWN_SRC)

.PHONY: all train tests nn-tests clean check-lines
