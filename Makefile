CC = gcc
BASE_CFLAGS = -O3 -march=native -Wall -Wextra -std=c11 -fopenmp
CFLAGS = $(BASE_CFLAGS) $(shell pkg-config --cflags gtk4)
LDFLAGS = -lm -lpthread -ldl -fopenmp $(shell pkg-config --libs gtk4)
NOISE_WAV := Winrad_20090913_202519Z_7020kHz.wav

ifeq ($(shell pkg-config --exists librtlsdr && echo 1),1)
    CFLAGS += -DHAVE_LIBRTLSDR $(shell pkg-config --cflags librtlsdr)
    LDFLAGS += $(shell pkg-config --libs librtlsdr)
endif

APP_C = main.c fft.c dsp.c dsp_acq.c tracker.c correlator.c correlator_probe.c \
        morse.c morse_table.c speed_lock.c speed_hyp.c viterbi.c viterbi_helper.c \
        viterbi_score.c viterbi_repair.c morse_emit.c morse_tokens.c morse_callcorr.c \
        spots.c spot_validate.c audio.c audio_wav.c mon_out.c calldb.c telnet_spot.c \
        rtlsdr_in.c rtltcp_in.c kiwisdr_in.c nn_morse.c nn_wpm.c nn_rerank.c \
        ui.c ui_toolbar.c ui_spectrum.c ui_waterfall.c ui_channels.c ui_markup.c ui_export.c

APP_H = skimmer.h dsp.h dsp_internal.h correlator_internal.h morse.h morse_internal.h \
        speed_lock_internal.h viterbi_internal.h viterbi_grid.h morse_emit_internal.h \
        spotter.h spotter_internal.h audio.h audio_internal.h mon_out.h calldb.h \
        telnet_spot.h rtlsdr_in.h rtltcp_in.h kiwisdr_in.h nn_morse.h nn_wpm.h \
        nn_rerank.h ui.h ui_toolbar.h ui_spectrum.h ui_spectrum_internal.h \
        ui_channels.h ui_markup.h ui_export.h

OBJS = $(APP_C:.c=.o)
DEPS = $(OBJS:.o=.d)

TESTS = gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6 gen_contest_test
WAVS = test_track1.wav test_track2.wav test_track3.wav test_track4.wav test_track5.wav test_track6.wav test_contest.wav
NN_TOOLS = gen_nn_data train_nn_morse gen_wpm_data train_nn_wpm train_nn_rerank
NN_HEADERS = nn_weights.h nn_wpm_weights.h nn_rerank_weights.h
TOOL_C = $(addsuffix .c,$(NN_TOOLS) $(TESTS))

TARGET = skimmer

.DEFAULT_GOAL := all

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) -o $@ $(OBJS) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(DEPS)

# --- Test Generators ---

gen_test%: gen_test%.c
	$(CC) -O2 -Wall -Wextra -std=c11 -o $@ $< -lm

test_track%.wav: gen_test%
	./$<

gen_contest_test: gen_contest_test.c
	$(CC) -O2 -Wall -Wextra -std=c11 -o $@ $< -lm

test_contest.wav: gen_contest_test
	./$<

# --- Neural Network Data & Training ---

gen_nn_data: gen_nn_data.c nn_morse.c morse_table.c tracker.c fft.c
	$(CC) $(BASE_CFLAGS) -o $@ $^ -lm -lpthread -ldl

train_nn_morse: train_nn_morse.c nn_morse.h
	$(CC) $(BASE_CFLAGS) -o $@ $< -lm

nn_train_data.bin: gen_nn_data $(NOISE_WAV)
	./gen_nn_data 96000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_weights.h:
	$(MAKE) train_nn_morse nn_train_data.bin
	rm -f $@ && ./train_nn_morse nn_train_data.bin 24

nn_morse.o: nn_weights.h

gen_wpm_data: gen_wpm_data.c nn_wpm.c morse_table.c
	$(CC) $(BASE_CFLAGS) -o $@ $^ -lm

train_nn_wpm: train_nn_wpm.c nn_wpm.h
	$(CC) $(BASE_CFLAGS) -o $@ $< -lm

nn_wpm_data.bin: gen_wpm_data
	./gen_wpm_data 120000 $@.tmp && mv -f $@.tmp $@

nn_wpm_weights.h:
	$(MAKE) train_nn_wpm nn_wpm_data.bin
	rm -f $@ && ./train_nn_wpm nn_wpm_data.bin 25

nn_wpm.o: nn_wpm_weights.h

train_nn_rerank: train_nn_rerank.c nn_rerank.h
	$(CC) $(BASE_CFLAGS) -o $@ $< -lm

nn_rerank_weights.h:
	$(MAKE) train_nn_rerank
	./train_nn_rerank

nn_rerank.o: nn_rerank_weights.h

train: clean-weights
	$(MAKE) $(NN_HEADERS)
	$(MAKE) $(TARGET)

clean-weights:
	rm -f nn_train_data.bin nn_wpm_data.bin $(NN_HEADERS)

# --- Testing & Maintenance ---

tests: $(TARGET) $(WAVS)
	@set -e; for i in 1 2 3 4 5 6; do \
		echo "=== test_track$$i.wav (Viterbi) ==="; \
		./$(TARGET) -q --no-nn test_track$$i.wav; \
	done

nn-tests: $(TARGET) $(WAVS)
	@set -e; for i in 1 2 3 4 5 6; do \
		echo "=== test_track$$i.wav (NN) ==="; \
		./$(TARGET) -q --nn test_track$$i.wav; \
	done

contest-test: $(TARGET) test_contest.wav
	@echo "=== test_contest.wav (Viterbi) ==="
	./$(TARGET) -q --no-nn test_contest.wav

nn-contest-test: $(TARGET) test_contest.wav
	@echo "=== test_contest.wav (NN) ==="
	./$(TARGET) -q --nn test_contest.wav

format:
	@command -v clang-format >/dev/null && clang-format -i $(APP_C) $(APP_H) $(TOOL_C) || echo "clang-format not installed"

check-lines:
	@fail=0; for f in $(APP_C) $(APP_H) $(TOOL_C); do \
		n=$$(wc -l < "$$f"); \
		if [ "$$n" -gt 200 ]; then echo "FAIL: $$f has $$n lines (> 200)"; fail=1; fi; \
	done; \
	if [ "$$fail" -eq 0 ]; then echo "OK: all source files <= 200 lines"; else exit 1; fi

clean:
	rm -f *.o *.d $(TARGET) $(TESTS) $(NN_TOOLS) $(WAVS) *.bin *.tmp *~

distclean: clean clean-weights

.PHONY: all clean distclean clean-weights tests nn-tests contest-test nn-contest-test format check-lines train
