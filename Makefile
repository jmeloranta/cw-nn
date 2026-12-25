CC = gcc
ARCH_FLAGS ?= $(shell $(CC) -march=native -mtune=native -E - </dev/null >/dev/null 2>&1 && echo "-march=native -mtune=native")
BASE_CFLAGS = -O3 $(ARCH_FLAGS) -Wall -Wextra -std=c11 -fopenmp
TRAIN_CFLAGS = $(BASE_CFLAGS) -ffast-math -fno-math-errno

LUA_PKG := $(firstword $(foreach p,lua5.4 lua5.3 lua luajit,\
    $(if $(shell pkg-config --exists $(p) 2>/dev/null && echo 1),$(p))))
ifeq ($(LUA_PKG),)
    $(error Lua development package not found via pkg-config (tried: lua5.4 lua5.3 lua luajit))
endif

CFLAGS = $(BASE_CFLAGS) $(shell pkg-config --cflags gtk4 $(LUA_PKG))
LDFLAGS = -lm -lpthread -ldl -fopenmp $(shell pkg-config --libs gtk4 $(LUA_PKG))
NOISE_WAV := $(wildcard Winrad*.wav)

ifeq ($(shell pkg-config --exists libcurl && echo 1),1)
    CFLAGS += -DHAVE_LIBCURL $(shell pkg-config --cflags libcurl)
    LDFLAGS += $(shell pkg-config --libs libcurl)
endif

ifeq ($(shell pkg-config --exists librtlsdr && echo 1),1)
    CFLAGS += -DHAVE_LIBRTLSDR $(shell pkg-config --cflags librtlsdr)
    LDFLAGS += $(shell pkg-config --libs librtlsdr)
endif

APP_C = skimmer.c fft.c dsp.c dsp_acq.c tracker.c correlator.c correlator_probe.c \
        morse.c morse_table.c speed_lock.c speed_hyp.c viterbi.c viterbi_helper.c \
        viterbi_score.c viterbi_repair.c morse_emit.c morse_tokens.c morse_callcorr.c \
        spots.c spot_validate.c audio.c audio_wav.c mon_out.c calldb.c telnet_spot.c \
        rtlsdr_in.c rtltcp_in.c kiwisdr_in.c nn_morse.c nn_wpm.c nn_rerank.c nn_acq.c \
        lua_post.c ui.c ui_toolbar.c ui_spectrum.c ui_waterfall.c ui_channels.c \
        ui_markup.c ui_export.c cochannel_shadow.c online_verify.c ui_kiwisdr.c window.c \
        ui_source_popover.c ui_settings_popover.c wav_rec.c config.c spyserver_in.c \
        ui_spyserver.c

APP_H = skimmer.h dsp.h dsp_internal.h correlator_internal.h morse.h morse_internal.h \
        speed_lock_internal.h viterbi_internal.h viterbi_grid.h morse_emit_internal.h \
        spotter.h spotter_internal.h audio.h audio_internal.h mon_out.h calldb.h \
        telnet_spot.h rtlsdr_in.h rtltcp_in.h kiwisdr_in.h nn_config.h nn_morse.h nn_wpm.h \
        nn_rerank.h nn_acq.h lua_post.h ui.h ui_toolbar.h ui_spectrum.h ui_spectrum_internal.h \
        ui_channels.h ui_markup.h ui_export.h cochannel_shadow.h online_verify.h ui_kiwisdr.h window.h  \
        ui_toolbar_internal.h wav_rec.h config.h spyserver_in.h ui_spyserver.h

OBJS = $(APP_C:.c=.o)
DEPS = $(OBJS:.o=.d)

TESTS = gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6 gen_test7 gen_contest_test
WAVS = test_track1.wav test_track2.wav test_track3.wav test_track4.wav test_track5.wav test_track6.wav test_track7.wav test_contest.wav
NN_TOOLS = gen_nn_data train_nn_morse gen_wpm_data train_nn_wpm train_nn_rerank gen_ctc_data train_nn_ctc gen_acq_data train_nn_acq
NN_HEADERS = nn_weights.h nn_wpm_weights.h nn_rerank_weights.h nn_acq_weights.h
TOOL_C = $(addsuffix .c,$(NN_TOOLS) $(TESTS))

SCP_URL ?= https://supercheckpartial.com
SCP_TEST_CALLS ?= YU0W OL9HQ IR3Z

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

# --- Neural Network Data & Training (Manual Only) ---

ifneq ($(filter train train-ctc finetune-ctc train-acq $(NN_TOOLS) $(NN_HEADERS) nn_ctc_weights.h,$(MAKECMDGOALS)),)

gen_nn_data: gen_nn_data.c nn_morse.c morse_table.c tracker.c fft.c nn_morse.h nn_config.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $(filter %.c,$^) -lm -lpthread -ldl

train_nn_morse: train_nn_morse.c nn_morse.h nn_config.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

nn_train_data.bin: gen_nn_data $(NOISE_WAV)
	./gen_nn_data 192000 $@.tmp $(firstword $(NOISE_WAV)) && mv -f $@.tmp $@

gen_wpm_data: gen_wpm_data.c nn_wpm.c morse_table.c nn_wpm.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $(filter %.c,$^) -lm

train_nn_wpm: train_nn_wpm.c nn_wpm.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

nn_wpm_data.bin: gen_wpm_data
	./gen_wpm_data 240000 $@.tmp && mv -f $@.tmp $@

train_nn_rerank: train_nn_rerank.c nn_rerank.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

gen_ctc_data: gen_ctc_data.c nn_morse.c morse_table.c tracker.c fft.c nn_morse.h nn_config.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $(filter %.c,$^) -lm -lpthread -ldl

train_nn_ctc: train_nn_ctc.c nn_morse.h nn_config.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

gen_acq_data: gen_acq_data.c nn_acq.h skimmer.h
	$(CC) $(TRAIN_CFLAGS) -o $@ gen_acq_data.c -lm -lpthread -ldl

train_nn_acq: train_nn_acq.c nn_acq.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

nn_weights.h: train_nn_morse nn_train_data.bin
	rm -f $@ && ./train_nn_morse nn_train_data.bin 24

nn_wpm_weights.h: train_nn_wpm nn_wpm_data.bin
	rm -f $@ && ./train_nn_wpm nn_wpm_data.bin 25

nn_rerank_weights.h: train_nn_rerank
	./train_nn_rerank

nn_ctc_data.bin: gen_ctc_data $(NOISE_WAV)
	./gen_ctc_data 180000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_ctc_weights.h: train_nn_ctc nn_ctc_data.bin
	rm -f $@ && ./train_nn_ctc nn_ctc_data.bin 28
nn_acq_data.bin: gen_acq_data $(NOISE_WAV)
	./gen_acq_data 96000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_acq_weights.h: train_nn_acq nn_acq_data.bin
	rm -f $@ && ./train_nn_acq nn_acq_data.bin 16

endif

real_iaru.bin: $(TARGET) Winrad_20090913_202519Z_7020kHz.wav
	@set -e; \
	echo "=== Capturing verified off-air CTC sequences -> $@ ==="; \
	CWSKIMMER_NO_ONLINE_VERIFY=1 ./$(TARGET) -q --no-nb --nn --hybrid-spots \
		--iq --iq-offset -24 --dump-ctc-data $@.tmp \
		--lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav >/dev/null; \
	mv -f $@.tmp $@; \
	echo "[CTC-DUMP] Saved $$(stat -c%s $@) bytes to $@"

train-ctc:
	$(MAKE) nn_ctc_weights.h
	$(MAKE) $(TARGET)

finetune-ctc: train_nn_ctc nn_ctc_data.bin real_iaru.bin
	@set -e; \
	echo "=== Fine-tuning CTC weights (synthetic + real_iaru.bin) ==="; \
	./train_nn_ctc nn_ctc_data.bin 12 --finetune --mix real_iaru.bin --mix-pct 15
	$(MAKE) $(TARGET)

train-acq:
	$(MAKE) nn_acq_weights.h
	$(MAKE) $(TARGET)

train: clean-weights
	$(MAKE) $(NN_HEADERS) nn_ctc_weights.h
	$(MAKE) $(TARGET)

clean-weights:
	rm -f nn_train_data.bin nn_wpm_data.bin nn_ctc_data.bin nn_acq_data.bin $(NN_HEADERS) nn_ctc_weights.h

# --- Testing & Maintenance ---

tests nn-tests contest-test nn-contest-test iaru-contest-test nn-iaru-contest-test iaru-fullband-test: export CWSKIMMER_NO_ONLINE_VERIFY := 1

test: tests

tests: $(TARGET) $(WAVS)
	@set -e; \
	check_has() { echo "$$1" | grep -Fq "$$2" || { echo "FAIL: expected '$$2'"; exit 1; }; }; \
	echo "=== test_track1.wav (Viterbi, general.lua) ==="; \
	out1=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track1.wav); echo "$$out1"; \
	check_has "$$out1" "W1AW/4"; \
	echo "=== test_track2.wav (Viterbi, general.lua) ==="; \
	out2=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track2.wav); echo "$$out2"; \
	check_has "$$out2" "K5XYZ"; check_has "$$out2" "DL1ABC"; check_has "$$out2" "VE3DEF"; \
	echo "=== test_track3.wav (Viterbi, general.lua) ==="; \
	out3=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track3.wav); echo "$$out3"; \
	check_has "$$out3" "K1TTT"; check_has "$$out3" "W7ABC/P"; check_has "$$out3" "JA1XYZ"; \
	echo "=== test_track4.wav (Viterbi, general.lua) ==="; \
	out4=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track4.wav); echo "$$out4"; \
	check_has "$$out4" "N2AA"; check_has "$$out4" "DL4MM"; check_has "$$out4" "VE7BC"; check_has "$$out4" "G3XYZ"; check_has "$$out4" "K0USA/P"; \
	echo "=== test_track5.wav (Viterbi, general.lua) ==="; \
	out5=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track5.wav); echo "$$out5"; \
	check_has "$$out5" "K3LR"; check_has "$$out5" "W9XYZ"; check_has "$$out5" "OH2BH"; check_has "$$out5" "ZL1AA"; \
	echo "=== test_track6.wav (Viterbi, general.lua) ==="; \
	out6=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track6.wav); echo "$$out6"; \
	check_has "$$out6" "VP8LP"; \
	echo "=== test_track7.wav (Viterbi, general.lua) ==="; \
	out7=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track7.wav); echo "$$out7"; \
	check_has "$$out7" "K1TTT"; check_has "$$out7" "JA1XYZ"; \
	echo "ALL 7 VITERBI REGRESSION TRACKS PASSED (general.lua)"

nn-tests: $(TARGET) $(WAVS)
	@set -e; \
	check_has() { echo "$$1" | grep -Fq "$$2" || { echo "FAIL: expected '$$2'"; exit 1; }; }; \
	echo "=== test_track1.wav (NN, general.lua) ==="; \
	out1=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track1.wav); echo "$$out1"; \
	check_has "$$out1" "W1AW/4"; \
	echo "=== test_track2.wav (NN, general.lua) ==="; \
	out2=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track2.wav); echo "$$out2"; \
	check_has "$$out2" "K5XYZ"; check_has "$$out2" "DL1ABC"; check_has "$$out2" "VE3DEF"; \
	echo "=== test_track3.wav (NN, general.lua) ==="; \
	out3=$$(./$(TARGET) -q --no-nn --lua scripts/general.lua test_track3.wav); echo "$$out3"; \
	check_has "$$out3" "K1TTT"; check_has "$$out3" "W7ABC/P"; \
	echo "=== test_track4.wav (NN, general.lua) ==="; \
	out4=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track4.wav); echo "$$out4"; \
	check_has "$$out4" "N2AA"; check_has "$$out4" "DL4MM"; check_has "$$out4" "VE7BC"; check_has "$$out4" "G3XYZ"; check_has "$$out4" "K0USA/P"; \
	echo "=== test_track5.wav (NN, general.lua) ==="; \
	out5=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track5.wav); echo "$$out5"; \
	check_has "$$out5" "K3LR"; check_has "$$out5" "W9XYZ"; check_has "$$out5" "OH2BH"; check_has "$$out5" "ZL1AA"; \
	echo "=== test_track6.wav (NN, general.lua) ==="; \
	out6=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track6.wav); echo "$$out6"; \
	check_has "$$out6" "VP8LP"; \
	echo "=== test_track7.wav (NN, general.lua) ==="; \
	out7=$$(./$(TARGET) -q --nn --lua scripts/general.lua test_track7.wav); echo "$$out7"; \
	check_has "$$out7" "K1TTT"; check_has "$$out7" "JA1XYZ"; \
	echo "ALL 7 NN REGRESSION TRACKS PASSED (general.lua)"

contest-test: $(TARGET) test_contest.wav
	@set -e; \
	echo "=== test_contest.wav (Viterbi, contest.lua) ==="; \
	out=$$(./$(TARGET) -q --no-nn --lua scripts/contest.lua test_contest.wav); echo "$$out"; \
	echo "$$out" | grep -Fq "K3LR" || { echo "FAIL: missing K3LR"; exit 1; }; \
	echo "$$out" | grep -Fq "OH2BH" || { echo "FAIL: missing OH2BH"; exit 1; }; \
	echo "$$out" | grep -Fq "G3XYZ" || { echo "FAIL: missing G3XYZ"; exit 1; }; \
	echo "$$out" | grep -Fq "VP8LP" || { echo "FAIL: missing VP8LP"; exit 1; }; \
	if echo "$$out" | grep -Eq '\[SPOT.?\] W4AA '; then echo "FAIL: false worked-station spot W4AA"; exit 1; fi; \
	echo "VITERBI CONTEST REGRESSION TEST PASSED (contest.lua)"
nn-contest-test: $(TARGET) test_contest.wav
	@set -e; \
	echo "=== test_contest.wav (NN, contest.lua) ==="; \
	out=$$(./$(TARGET) -q --nn --lua scripts/contest.lua test_contest.wav); echo "$$out"; \
	echo "$$out" | grep -Eq '\[SPOT\*\] K3LR .* (3[0-9]|4[0-9]) dB SNR' || { echo "FAIL: K3LR SNR < 30 dB or missing"; exit 1; }; \
	echo "$$out" | grep -Fq "[SPOT*] OH2BH" || { echo "FAIL: missing OH2BH spot"; exit 1; }; \
	echo "$$out" | grep -Fq "[SPOT*] G3XYZ" || { echo "FAIL: missing G3XYZ spot"; exit 1; }; \
	echo "$$out" | grep -Fq "VP8LP" || { echo "FAIL: missing VP8LP spot"; exit 1; }; \
	if echo "$$out" | grep -Eq '\[SPOT.?\] W4AA '; then echo "FAIL: false worked-station spot W4AA"; exit 1; fi; \
	echo "CONTEST REGRESSION TEST PASSED (contest.lua)"

iaru-contest-test: $(TARGET) Winrad_20090913_202519Z_7020kHz.wav
	@set -e; \
	echo "=== Winrad_20090913_202519Z_7020kHz.wav (Viterbi, iaru.lua) ==="; \
	out=$$(./$(TARGET) -q --no-nb --no-nn --iq --lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav); \
	spots=$$(echo "$$out" | grep -E '\[SPOT.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	scp_spots=$$(echo "$$out" | grep -E '\[SPOT\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_ver=$$(echo "$$out" | grep -E '\[S&P\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_all=$$(echo "$$out" | grep -E '\[S&P.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	total_ver=$$(echo "$$out" | grep -E '\[(SPOT|S&P)\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	hamdb_spots=$$(echo "$$out" | grep -E '^\[HAMDB\*\] ' | awk '{print $$2}' | sort -u | wc -l); \
	echo "Unique spots: $$spots ($$scp_spots MASTER.SCP, $$sp_ver/$$sp_all S&P verified, $$total_ver total verified, $$hamdb_spots HamDB)"; \
	test "$$spots" -ge 45 -a "$$spots" -le 120 || { echo "FAIL: expected 45..120 unique spots, got $$spots"; exit 1; }; \
	test "$$scp_spots" -ge 45 || { echo "FAIL: expected >= 45 MASTER.SCP spots, got $$scp_spots"; exit 1; }; \
	echo "VITERBI IARU CONTEST CAPTURE TEST PASSED ($$spots spots, $$sp_ver/$$sp_all S&P, $$total_ver verified)"

nn-iaru-contest-test: $(TARGET) Winrad_20090913_202519Z_7020kHz.wav
	@set -e; \
	echo "=== Winrad_20090913_202519Z_7020kHz.wav (NN, iaru.lua) ==="; \
	out=$$(./$(TARGET) -q --no-nb --nn --iq --lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav); \
	spots=$$(echo "$$out" | grep -E '\[SPOT.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	scp_spots=$$(echo "$$out" | grep -E '\[SPOT\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_ver=$$(echo "$$out" | grep -E '\[S&P\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_all=$$(echo "$$out" | grep -E '\[S&P.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	total_ver=$$(echo "$$out" | grep -E '\[(SPOT|S&P)\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	hamdb_spots=$$(echo "$$out" | grep -E '^\[HAMDB\*\] ' | awk '{print $$2}' | sort -u | wc -l); \
	echo "Unique spots: $$spots ($$scp_spots MASTER.SCP, $$sp_ver/$$sp_all S&P verified, $$total_ver total verified, $$hamdb_spots HamDB)"; \
	test "$$spots" -ge 45 -a "$$spots" -le 110 || { echo "FAIL: expected 45..110 unique spots, got $$spots"; exit 1; }; \
	test "$$scp_spots" -ge 48 || { echo "FAIL: expected >= 48 MASTER.SCP spots, got $$scp_spots"; exit 1; }; \
	test "$$total_ver" -ge 75 || { echo "FAIL: expected >= 75 total verified spots, got $$total_ver"; exit 1; }; \
	echo "NN IARU CONTEST CAPTURE TEST PASSED ($$spots spots, $$sp_ver/$$sp_all S&P, $$total_ver verified)"

iaru-fullband-test: $(TARGET) Winrad_20090913_202519Z_7020kHz.wav
	@set -e; \
	echo "=== Winrad_20090913_202519Z_7020kHz.wav Full-Band 48 kHz (NN + hybrid-spots, --iq-offset -24, iaru.lua) ==="; \
	out=$$(./$(TARGET) -q --no-nb --nn --hybrid-spots --iq --iq-offset -24 --lua scripts/iaru.lua Winrad_20090913_202519Z_7020kHz.wav); \
	spots=$$(echo "$$out" | grep -E '\[SPOT.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	scp_spots=$$(echo "$$out" | grep -E '\[SPOT\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_ver=$$(echo "$$out" | grep -E '\[S&P\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	sp_all=$$(echo "$$out" | grep -E '\[S&P.?\] ' | awk '{print $$3}' | sort -u | wc -l); \
	total_ver=$$(echo "$$out" | grep -E '\[(SPOT|S&P)\*\] ' | awk '{print $$3}' | sort -u | wc -l); \
	echo "Full-band unique spots: $$spots ($$scp_spots MASTER.SCP, $$sp_ver/$$sp_all S&P verified, $$total_ver total verified)"; \
	test "$$scp_spots" -ge 70 || { echo "FAIL: expected >= 70 MASTER.SCP spots across full 48 kHz span, got $$scp_spots"; exit 1; }; \
	test "$$total_ver" -ge 105 || { echo "FAIL: expected >= 105 total verified spots across full 48 kHz span, got $$total_ver"; exit 1; }

check-all: tests nn-tests contest-test nn-contest-test iaru-contest-test nn-iaru-contest-test

update-scp:
	@set -e; \
	echo "[SCP] Fetching latest MASTER.SCP from $(SCP_URL)..."; \
	curl -fsSL -H "Accept: text/plain" -A "cwskimmer-makefile" "$(SCP_URL)" -o MASTER.SCP.tmp; \
	if head -n 5 MASTER.SCP.tmp | grep -Eiq '<!doctype|<html'; then \
		echo "[SCP] FAIL: downloaded HTML instead of MASTER.SCP from $(SCP_URL)"; \
		rm -f MASTER.SCP.tmp; \
		exit 1; \
	fi; \
	tr -d '\r' < MASTER.SCP.tmp > MASTER.SCP.clean; \
	for c in $(SCP_TEST_CALLS); do echo "$$c" >> MASTER.SCP.clean; done; \
	awk 'NF && !seen[$$0]++' MASTER.SCP.clean > MASTER.SCP; \
	rm -f MASTER.SCP.tmp MASTER.SCP.clean; \
	echo "[SCP] Updated MASTER.SCP ($$(wc -l < MASTER.SCP) lines, ensured: $(SCP_TEST_CALLS))"

format:
	@command -v clang-format >/dev/null && clang-format -i $(APP_C) $(APP_H) $(TOOL_C) || echo "clang-format not installed"

TSAN_TARGET = $(TARGET)-tsan
TSAN_DIR = build-tsan
TSAN_OBJS = $(addprefix $(TSAN_DIR)/,$(OBJS))
TSAN_CFLAGS = -O1 -g -fsanitize=thread -fno-omit-frame-pointer -Wall -Wextra -std=c11 -fopenmp \
              $(shell pkg-config --cflags gtk4 $(LUA_PKG))
TSAN_LDFLAGS = -fsanitize=thread -lgomp -lm -lpthread -ldl $(shell pkg-config --libs gtk4 $(LUA_PKG))

ifeq ($(shell pkg-config --exists libcurl && echo 1),1)
    TSAN_CFLAGS += -DHAVE_LIBCURL $(shell pkg-config --cflags libcurl)
    TSAN_LDFLAGS += $(shell pkg-config --libs libcurl)
endif

ifeq ($(shell pkg-config --exists librtlsdr && echo 1),1)
    TSAN_CFLAGS += -DHAVE_LIBRTLSDR $(shell pkg-config --cflags librtlsdr)
    TSAN_LDFLAGS += $(shell pkg-config --libs librtlsdr)
endif

$(TSAN_DIR)/%.o: %.c
	@mkdir -p $(TSAN_DIR)
	$(CC) $(TSAN_CFLAGS) -MMD -MP -c $< -o $@

-include $(TSAN_OBJS:.o=.d)

$(TSAN_TARGET): $(TSAN_OBJS)
	$(CC) -o $@ $(TSAN_OBJS) $(TSAN_LDFLAGS)

tsan: $(TSAN_TARGET)

tsan-test: $(TSAN_TARGET) test_contest.wav
	@rm -f tsan.log.* /tmp/tsan_ctc.bin
	TSAN_OPTIONS="halt_on_error=0 log_path=tsan.log" ./$(TSAN_TARGET) -q --nn --telnet 7399 --dump-ctc-data /tmp/tsan_ctc.bin --lua scripts/contest.lua test_contest.wav
	@rm -f /tmp/tsan_ctc.bin
	@if ls tsan.log.* >/dev/null 2>&1; then \
		echo "=== ThreadSanitizer Warnings ==="; \
		cat tsan.log.*; \
		exit 1; \
	else \
		echo "TSAN TEST PASSED (0 data races detected)"; \
	fi

clean:
	rm -rf *.o *.d $(TARGET) $(TSAN_TARGET) $(TSAN_DIR) tsan.log.* $(TESTS) $(NN_TOOLS) $(WAVS) nn_train_data.bin nn_wpm_data.bin nn_ctc_data.bin nn_acq_data.bin *.tmp *~

distclean: clean clean-weights
	rm -f real_iaru.bin

help:
	@echo "CW Skimmer Build & Maintenance Targets:"
	@echo ""
	@echo "  Build:"
	@echo "    all                    Build $(TARGET) (default)"
	@echo "    tsan                   Build ThreadSanitizer binary ($(TSAN_TARGET))"
	@echo "    clean                  Remove build artifacts, test binaries, and WAVs"
	@echo "    distclean              Run clean and remove generated NN data/weights"
	@echo "    format                 Format C source and header files with clang-format"
	@echo ""
	@echo "  Testing:"
	@echo "    tests (or test)        Run 7 Viterbi regression tracks (general.lua)"
	@echo "    nn-tests               Run 7 Neural Network regression tracks (general.lua)"
	@echo "    contest-test           Run Viterbi contest test (contest.lua)"
	@echo "    nn-contest-test        Run NN contest test (contest.lua)"
	@echo "    iaru-contest-test      Run Viterbi IARU contest capture test (iaru.lua)"
	@echo "    nn-iaru-contest-test   Run NN IARU contest capture test (iaru.lua)"
	@echo "    iaru-fullband-test     Run NN + hybrid full-band 48 kHz IARU capture test (--iq-offset -24)"
	@echo "    check-all              Run all regression and contest tests"
	@echo "    tsan-test              Run ThreadSanitizer race-detection test"
	@echo ""
	@echo "  Neural Networks & Data:"
	@echo "    train                  Generate data and retrain all NN weights"
	@echo "    train-ctc              Generate CTC data and retrain CTC NN weights"
	@echo "    real_iaru.bin          Dump verified off-air CTC records from IARU WAV"
	@echo "    finetune-ctc           Fine-tune CTC NN on synthetic + real_iaru.bin"
	@echo "    train-acq              Generate acquisition patches and retrain 2D Acq CNN"
	@echo "    clean-weights          Remove generated NN training data and headers"
	@echo "    update-scp             Download and deduplicate latest MASTER.SCP"

.PHONY: all clean distclean clean-weights test tests nn-tests contest-test nn-contest-test iaru-contest-test nn-iaru-contest-test iaru-fullband-test check-all update-scp format train train-ctc finetune-ctc train-acq tsan tsan-test help
