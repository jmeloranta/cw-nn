CC = gcc
RTL_CFLAGS := $(shell pkg-config --cflags librtlsdr 2>/dev/null) $(if $(shell pkg-config --exists librtlsdr && echo yes),-DHAVE_RTLSDR,)
RTL_LIBS := $(shell pkg-config --libs librtlsdr 2>/dev/null)
GTK_CFLAGS := $(shell pkg-config --cflags gtk4)
GTK_LIBS := $(shell pkg-config --libs gtk4)

BASE_CFLAGS = -O3 -fopenmp -march=native -fno-math-errno -Wno-stringop-overflow -Wall -Wextra -std=c11 -MMD -MP
CFLAGS = $(BASE_CFLAGS) $(GTK_CFLAGS) $(RTL_CFLAGS)
LDFLAGS = -fopenmp -lm -lpthread -ldl $(RTL_LIBS)

APP_C = audio.c audio_wav.c calldb.c correlator.c correlator_probe.c \
        dsp.c dsp_acq.c fft.c kiwisdr_in.c main.c mon_out.c \
        morse.c morse_callcorr.c morse_emit.c morse_table.c morse_tokens.c \
        nn_morse.c rtlsdr_in.c rtltcp_in.c speed_hyp.c speed_lock.c \
        spot_validate.c spots.c telnet_spot.c tracker.c \
        ui.c ui_channels.c ui_export.c ui_markup.c ui_spectrum.c ui_toolbar.c ui_waterfall.c \
        viterbi.c viterbi_helper.c viterbi_repair.c viterbi_score.c

APP_H = audio.h audio_internal.h calldb.h correlator_internal.h \
        dsp.h dsp_internal.h kiwisdr_in.h mon_out.h \
        morse.h morse_emit_internal.h morse_internal.h nn_morse.h \
        rtlsdr_in.h rtltcp_in.h skimmer.h speed_lock_internal.h \
        spotter.h spotter_internal.h telnet_spot.h \
        ui.h ui_channels.h ui_export.h ui_markup.h \
        ui_spectrum.h ui_spectrum_internal.h ui_toolbar.h \
        viterbi_grid.h viterbi_internal.h

OBJS     := $(APP_C:.c=.o)
NN_OBJS  := correlator.o correlator_probe.o fft.o morse_table.o tracker.o
TESTS    := gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6
WAVS     := $(TESTS:gen_test%=test_track%.wav)
TOOL_C   := gen_nn_data.c train_nn_morse.c $(TESTS:=.c)
DEP_C    := train_nn_morse.c $(TESTS:=.c)
DEPS     := $(OBJS:.o=.d) $(DEP_C:.c=.d)
OWN_SRC  := $(APP_C) $(APP_H) $(TOOL_C)

TARGET = skimmer

all: $(TARGET) $(TESTS)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $(OBJS) $(LDFLAGS) $(GTK_LIBS)

gen_test%: gen_test%.c
	$(CC) $(BASE_CFLAGS) -o $@ $< $(LDFLAGS)

test_track%.wav: gen_test%
	./$<

gen_nn_data: gen_nn_data.c nn_morse.c $(NN_OBJS)
	@rm -f gen_nn_data.d
	$(CC) $(filter-out -MMD -MP,$(BASE_CFLAGS)) -o $@ gen_nn_data.c nn_morse.c $(NN_OBJS) $(LDFLAGS)

train_nn_morse: train_nn_morse.c nn_morse.h
	$(CC) $(BASE_CFLAGS) -o $@ train_nn_morse.c $(LDFLAGS)

nn_train_data.bin: gen_nn_data
	./gen_nn_data 96000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_weights.h:
	$(MAKE) train_nn_morse nn_train_data.bin
	rm -f $@ && ./train_nn_morse nn_train_data.bin 24

nn_morse.o: nn_weights.h

train:
	rm -f nn_train_data.bin nn_weights.h *.tmp *.d
	$(MAKE) nn_weights.h
	$(MAKE) $(TARGET)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

-include $(DEPS)

tests: $(TARGET) $(WAVS)
	@for w in $(WAVS); do echo "=== $$w ==="; ./$(TARGET) -q $$w || exit 1; done

nn-tests: $(TARGET) $(WAVS)
	@for w in $(WAVS); do echo "=== $$w (NN) ==="; ./$(TARGET) -q --nn $$w || exit 1; done

format:
	@command -v clang-format >/dev/null 2>&1 || { echo "Install clang-format (e.g., sudo apt install clang-format)"; exit 1; }
	@clang-format -i -style="{BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 120, AllowShortFunctionsOnASingleLine: Inline, AllowShortIfStatementsOnASingleLine: WithoutElse, AllowShortLoopsOnASingleLine: false, BreakBeforeBraces: Attach, MaxEmptyLinesToKeep: 1}" $(OWN_SRC)
	@for f in $(OWN_SRC); do \
		awk '{ \
			if (prev == "}" && $$0 ~ /^[a-zA-Z_]/ && $$0 !~ /^(else|while)/) print ""; \
			print; \
			prev = $$0; \
		}' "$$f" > "$$f.tmp" && mv "$$f.tmp" "$$f"; \
	done
	@$(MAKE) check-lines

clean:
	rm -f $(OBJS) $(DEPS) gen_nn_data.d $(TARGET) $(TESTS) gen_nn_data train_nn_morse $(WAVS) *.bin *.tmp *~

check-lines:
	@awk 'ENDFILE { if (FNR > 200) { printf "%s: %d lines (MAX 200)\n", FILENAME, FNR; err=1 } } END { exit err }' $(OWN_SRC)

.PHONY: all train tests nn-tests format clean check-lines
