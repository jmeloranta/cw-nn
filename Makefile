CC = gcc
NN_FLAGS := $(if $(wildcard nn_weights.h),-DUSE_NN_WEIGHTS,)
RTL_CFLAGS := $(shell pkg-config --cflags librtlsdr 2>/dev/null) $(if $(shell pkg-config --exists librtlsdr && echo yes),-DHAVE_RTLSDR,)
RTL_LIBS := $(shell pkg-config --libs librtlsdr 2>/dev/null)
CFLAGS = -O3 -fopenmp -march=native -fno-math-errno -Wno-stringop-overflow -Wall -Wextra -std=c11 -MMD -MP $(GTK_CFLAGS) $(NN_FLAGS) $(RTL_CFLAGS)
GTK_CFLAGS = $(shell pkg-config --cflags gtk4)
GTK_LIBS = $(shell pkg-config --libs gtk4)
LDFLAGS = -fopenmp -lm -lpthread -ldl $(RTL_LIBS)

APP_C = audio.c audio_wav.c calldb.c correlator.c correlator_probe.c \
        dsp.c dsp_acq.c fft.c kiwisdr_in.c main.c mon_out.c \
        morse.c morse_callcorr.c morse_emit.c morse_table.c morse_tokens.c \
        nn_morse.c rtlsdr_in.c rtltcp_in.c speed_hyp.c speed_lock.c \
        spot_validate.c spots.c tracker.c \
        ui.c ui_channels.c ui_export.c ui_markup.c ui_spectrum.c ui_toolbar.c ui_waterfall.c \
        viterbi.c viterbi_helper.c viterbi_repair.c viterbi_score.c

APP_H = audio.h audio_internal.h calldb.h correlator_internal.h \
        dsp.h dsp_internal.h kiwisdr_in.h mon_out.h \
        morse.h morse_emit_internal.h morse_internal.h nn_morse.h \
        rtlsdr_in.h rtltcp_in.h skimmer.h speed_lock_internal.h \
        spotter.h spotter_internal.h \
        ui.h ui_channels.h ui_export.h ui_markup.h \
        ui_spectrum.h ui_spectrum_internal.h ui_toolbar.h \
        viterbi_grid.h viterbi_internal.h

OBJS    := $(APP_C:.c=.o)
NN_OBJS := correlator.o correlator_probe.o fft.o morse_table.o tracker.o
DEPS    := $(OBJS:.o=.d)
OWN_SRC := $(APP_C) $(APP_H) gen_nn_data.c train_nn_morse.c gen_test1.c gen_test2.c gen_test3.c gen_test4.c gen_test5.c gen_test6.c

TARGET = skimmer
TESTS = gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6

all: $(TARGET) $(TESTS)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS) $(GTK_LIBS)

gen_test%: gen_test%.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

gen_nn_data: gen_nn_data.c nn_morse.c $(NN_OBJS)
	$(CC) -O3 -fopenmp -march=native -std=c11 -Wall -Wextra -o $@ gen_nn_data.c nn_morse.c $(NN_OBJS) $(LDFLAGS)

train_nn_morse: train_nn_morse.c nn_morse.h
	$(CC) -O3 -fopenmp -march=native -fno-math-errno -std=c11 -Wall -Wextra -o $@ train_nn_morse.c $(LDFLAGS)

nn_train_data.bin: | gen_nn_data
	./gen_nn_data 48000 nn_train_data.bin

nn_weights.h: train_nn_morse nn_train_data.bin
	./train_nn_morse nn_train_data.bin 22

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
	rm -f $(OBJS) $(DEPS) $(TARGET) $(TESTS) gen_nn_data train_nn_morse *.wav *.bin *~ *.d

check-lines:
	@awk 'ENDFILE { if (FNR > 200) { printf "%s: %d lines (MAX 200)\n", FILENAME, FNR; err=1 } } END { exit err }' $(OWN_SRC)

.PHONY: all train tests nn-tests clean check-lines
