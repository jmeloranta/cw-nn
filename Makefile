CC = gcc
ARCH_FLAGS ?= $(shell $(CC) -march=native -mtune=native -E - </dev/null >/dev/null 2>&1 && echo "-march=native -mtune=native")
BASE_CFLAGS = -O3 $(ARCH_FLAGS) -Wall -Wextra -std=c11 -fopenmp
TRAIN_CFLAGS = $(BASE_CFLAGS) -ffast-math -fno-finite-math-only -fno-math-errno

LUA_PKG := $(firstword $(foreach p,lua5.4 lua5.3 lua luajit,\
    $(if $(shell pkg-config --exists $(p) 2>/dev/null && echo 1),$(p))))
ifeq ($(LUA_PKG),)
    $(error Lua development package not found via pkg-config (tried: lua5.4 lua5.3 lua luajit))
endif

CFLAGS = $(BASE_CFLAGS) $(shell pkg-config --cflags gtk4 $(LUA_PKG))
LDFLAGS = -lm -lpthread -ldl -fopenmp $(shell pkg-config --libs gtk4 $(LUA_PKG))
TEST_DIR = tests
NOISE_WAV := $(wildcard $(TEST_DIR)/Winrad*.wav)

ifeq ($(shell pkg-config --exists libcurl && echo 1),1)
    CFLAGS += -DHAVE_LIBCURL $(shell pkg-config --cflags libcurl)
    LDFLAGS += $(shell pkg-config --libs libcurl)
endif

ifeq ($(shell pkg-config --exists librtlsdr && echo 1),1)
    CFLAGS += -DHAVE_LIBRTLSDR $(shell pkg-config --cflags librtlsdr)
    LDFLAGS += $(shell pkg-config --libs librtlsdr)
endif

ifeq ($(shell pkg-config --exists openssl && echo 1),1)
    CFLAGS += -DHAVE_OPENSSL $(shell pkg-config --cflags openssl)
    LDFLAGS += $(shell pkg-config --libs openssl)
endif

ifeq ($(USE_GGML),1)
    CFLAGS += -DUSE_GGML
    LDFLAGS += -lggml -lggml-base
endif

APP_C = skimmer.c fft.c dsp.c dsp_acq.c tracker.c correlator.c correlator_probe.c \
        morse.c morse_table.c speed_lock.c speed_hyp.c viterbi.c viterbi_helper.c \
        viterbi_score.c viterbi_repair.c morse_emit.c morse_tokens.c morse_callcorr.c \
        spots.c spot_validate.c audio.c audio_wav.c mon_out.c calldb.c telnet_spot.c \
        rtlsdr_in.c rtltcp_in.c kiwisdr_in.c nn_morse.c nn_ggml.c nn_wpm.c nn_rerank.c \
        nn_acq.c lua_post.c ui.c ui_toolbar.c ui_spectrum.c ui_waterfall.c ui_channels.c \
        ui_markup.c ui_export.c cochannel_shadow.c online_verify.c ui_kiwisdr.c window.c \
        ui_source_popover.c ui_settings_popover.c wav_rec.c ann_extract.c config.c spyserver_in.c \
        ui_spyserver.c

APP_H = skimmer.h dsp.h dsp_internal.h correlator_internal.h morse.h morse_internal.h \
        speed_lock_internal.h viterbi_internal.h viterbi_grid.h morse_emit_internal.h \
        spotter.h spotter_internal.h audio.h audio_internal.h mon_out.h calldb.h \
        telnet_spot.h rtlsdr_in.h rtltcp_in.h kiwisdr_in.h nn_config.h nn_ctc_v10.h \
        nn_ggml.h nn_morse.h nn_wpm.h nn_rerank.h nn_acq.h lua_post.h ui.h ui_toolbar.h \
        ui_spectrum.h ui_spectrum_internal.h ui_channels.h ui_markup.h ui_export.h \
        cochannel_shadow.h online_verify.h ui_kiwisdr.h window.h ui_toolbar_internal.h \
        wav_rec.h ann_extract.h config.h spyserver_in.h ui_spyserver.h

OBJS = $(APP_C:.c=.o)
DEPS = $(OBJS:.o=.d)

TESTS = $(addprefix $(TEST_DIR)/,gen_test1 gen_test2 gen_test3 gen_test4 gen_test5 gen_test6 gen_test7 gen_test8 gen_contest_test gen_dx_test)
WAVS = $(addprefix $(TEST_DIR)/,test_track1.wav test_track2.wav test_track3.wav test_track4.wav test_track5.wav test_track6.wav test_track7.wav test_track8.wav test_contest.wav test_dx.wav)
NN_TOOLS = gen_nn_data train_nn_morse gen_wpm_data train_nn_wpm train_nn_rerank gen_ctc_data train_nn_ctc gen_acq_data train_nn_acq
NN_HEADERS = nn_weights.h nn_wpm_weights.h nn_rerank_weights.h nn_acq_weights.h
TOOL_C = $(addsuffix .c,$(NN_TOOLS)) $(addsuffix .c,$(TESTS))


TARGET = skimmer

.DEFAULT_GOAL := all

all: $(TARGET)

export-ctc: train_nn_ctc
	mkdir -p weights
	if [ -f nn_ctc_weights.ctc ]; then cp -f nn_ctc_weights.ctc weights/contest.ctc; else ./train_nn_ctc --export-ctc weights/contest.ctc; fi

$(TARGET): $(OBJS)
	$(CC) -o $@ $(OBJS) $(LDFLAGS)

GGML_STAMP := .build_ggml
$(shell printf "%s" "$(USE_GGML)" > $(GGML_STAMP).tmp && cmp -s $(GGML_STAMP).tmp $(GGML_STAMP) || mv -f $(GGML_STAMP).tmp $(GGML_STAMP); rm -f $(GGML_STAMP).tmp)

%.o: %.c $(GGML_STAMP)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

-include $(DEPS)

# --- Test Generators (in tests/) ---

$(TEST_DIR)/gen_test%: $(TEST_DIR)/gen_test%.c
	$(CC) -O2 -Wall -Wextra -std=c11 -o $@ $< -lm

$(TEST_DIR)/test_track%.wav: $(TEST_DIR)/gen_test%
	cd $(TEST_DIR) && ./$(notdir $<)

$(TEST_DIR)/gen_contest_test: $(TEST_DIR)/gen_contest_test.c
	$(CC) -O2 -Wall -Wextra -std=c11 -o $@ $< -lm

$(TEST_DIR)/test_contest.wav: $(TEST_DIR)/gen_contest_test
	cd $(TEST_DIR) && ./$(notdir $<)

$(TEST_DIR)/gen_dx_test: $(TEST_DIR)/gen_dx_test.c
	$(CC) -O2 -Wall -Wextra -std=c11 -o $@ $< -lm

$(TEST_DIR)/test_dx.wav: $(TEST_DIR)/gen_dx_test
	cd $(TEST_DIR) && ./$(notdir $<)

# --- CTC Dataset, Training & Off-Air Fine-Tuning (Manual Only) ---

gen_ctc_data: gen_ctc_data.c correlator.c correlator_probe.c nn_morse.c nn_ggml.c morse_table.c tracker.c fft.c nn_morse.h nn_ggml.h nn_config.h nn_ctc_v10.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $(filter %.c,$^) -lm -lpthread -ldl

TRAIN_GGML_C := $(if $(filter 1,$(USE_GGML)),nn_ggml.c,)
TRAIN_GGML_LIBS := $(if $(filter 1,$(USE_GGML)),-lggml -lggml-base,)

train_nn_ctc: train_nn_ctc.c $(TRAIN_GGML_C) nn_morse.h nn_ggml.h nn_config.h nn_ctc_v10.h $(GGML_STAMP)
	$(CC) $(TRAIN_CFLAGS) $(if $(filter 1,$(USE_GGML)),-DUSE_GGML,) -o $@ $(filter %.c,$^) $(TRAIN_GGML_LIBS) -lm

ifneq ($(filter train train-ctc finetune-ctc nn_ctc_data.bin nn_ctc_weights.h,$(MAKECMDGOALS)),)
nn_ctc_data.bin: | gen_ctc_data $(NOISE_WAV)
	./gen_ctc_data 180000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_ctc_weights.h: | train_nn_ctc nn_ctc_data.bin
	./train_nn_ctc nn_ctc_data.bin 28
endif

real_iaru.bin: $(TARGET) $(TEST_DIR)/MASTER.SCP $(TEST_DIR)/Winrad_20090913_202519Z_7020kHz.wav
	@set -e; \
	echo "=== Capturing verified off-air CTC sequences -> $@ ==="; \
	CWSKIMMER_NO_ONLINE_VERIFY=1 ./$(TARGET) -q -d $(TEST_DIR)/MASTER.SCP --no-nb --nn --hybrid-spots \
		--iq --iq-offset -24 --dump-ctc-data $@.tmp \
		--lua scripts/iaru.lua $(TEST_DIR)/Winrad_20090913_202519Z_7020kHz.wav >/dev/null; \
	mv -f $@.tmp $@; \
	echo "[CTC-DUMP] Saved $$(stat -c%s $@) bytes to $@"

train-ctc: train_nn_ctc | nn_ctc_data.bin
	./train_nn_ctc nn_ctc_data.bin 28
	mkdir -p weights
	if [ -f nn_ctc_weights.ctc ]; then cp -f nn_ctc_weights.ctc weights/general.ctc; else ./train_nn_ctc --export-ctc weights/general.ctc; fi
	$(MAKE) $(TARGET)

finetune-ctc: train_nn_ctc real_iaru.bin | nn_ctc_data.bin
	@set -e; \
	mkdir -p weights; \
	echo "=== Fine-tuning CTC weights (nn_ctc_data.bin + real_iaru.bin) -> weights/general.ctc ==="; \
	cp -f nn_ctc_weights.h nn_ctc_weights_pre_ft.h && ./train_nn_ctc nn_ctc_data.bin 12 --finetune --in-ctc nn_ctc_weights.ctc --mix real_iaru.bin --mix-pct 15 --out-ctc weights/general.ctc
	$(MAKE) $(TARGET)

finetune-ctc-hard: finetune-ctc-contest

finetune-ctc-contest: gen_ctc_data train_nn_ctc $(NOISE_WAV)
	@set -e; \
	mkdir -p weights; \
	echo "=== Generating fresh hard-curriculum CTC set & fine-tuning -> weights/contest.ctc ==="; \
	./gen_ctc_data --hard --seed 0xB5B51234 96000 nn_ctc_hard.bin.tmp $(NOISE_WAV) && mv -f nn_ctc_hard.bin.tmp nn_ctc_hard.bin; \
	cp -f nn_ctc_weights.h nn_ctc_weights_pre_ft.h && ./train_nn_ctc nn_ctc_hard.bin 10 --finetune --hard-focus --in-ctc weights/general.ctc --out-ctc weights/contest.ctc
	$(MAKE) $(TARGET)

finetune-ctc-dx: gen_ctc_data train_nn_ctc $(NOISE_WAV)
	@set -e; \
	mkdir -p weights; \
	echo "=== Generating Weak-DX CTC set & fine-tuning -> weights/dx.ctc ==="; \
	./gen_ctc_data --dx --seed 0xC6C61234 96000 nn_ctc_dx.bin.tmp $(NOISE_WAV) && mv -f nn_ctc_dx.bin.tmp nn_ctc_dx.bin; \
	./train_nn_ctc nn_ctc_dx.bin 8 --finetune --in-ctc weights/general.ctc --out-ctc weights/dx.ctc
# --- Other Neural Network Data & Training (Manual Only) ---

ifneq ($(filter train train-acq train-acq-dx $(filter-out gen_ctc_data train_nn_ctc,$(NN_TOOLS)) $(NN_HEADERS),$(MAKECMDGOALS)),)

gen_nn_data: gen_nn_data.c nn_morse.c nn_ggml.c morse_table.c tracker.c fft.c nn_morse.h nn_ggml.h nn_config.h nn_ctc_v10.h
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

gen_acq_data: gen_acq_data.c fft.c nn_acq.h skimmer.h dsp.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $(filter %.c,$^) -lm -lpthread -ldl

train_nn_acq: train_nn_acq.c nn_acq.h
	$(CC) $(TRAIN_CFLAGS) -o $@ $< -lm

nn_weights.h: train_nn_morse nn_train_data.bin
	rm -f $@ && ./train_nn_morse nn_train_data.bin 24

nn_wpm_weights.h: train_nn_wpm nn_wpm_data.bin
	rm -f $@ && ./train_nn_wpm nn_wpm_data.bin 25

nn_rerank_weights.h: train_nn_rerank
	./train_nn_rerank

nn_acq_data.bin: gen_acq_data $(NOISE_WAV)
	./gen_acq_data 96000 $@.tmp $(NOISE_WAV) && mv -f $@.tmp $@

nn_acq_weights.h: train_nn_acq nn_acq_data.bin
	rm -f $@ && ./train_nn_acq nn_acq_data.bin 16

endif

train-acq:
	$(MAKE) nn_acq_weights.h
	$(MAKE) $(TARGET)

train-acq-dx: gen_acq_data train_nn_acq $(NOISE_WAV)
	@set -e; \
	mkdir -p weights; \
	echo "=== Generating Weak-DX AcqNet patches & training -> weights/dx.acq ==="; \
	./gen_acq_data --dx 96000 nn_acq_dx.bin.tmp $(NOISE_WAV) && mv -f nn_acq_dx.bin.tmp nn_acq_dx.bin; \
	./train_nn_acq nn_acq_dx.bin 16 --dx --out-acq weights/dx.acq

train: clean-weights
	$(MAKE) $(NN_HEADERS) nn_ctc_weights.h
	$(MAKE) $(TARGET)

clean-weights:
	rm -f nn_train_data.bin nn_wpm_data.bin nn_ctc_data.bin nn_acq_data.bin $(NN_HEADERS) nn_ctc_weights.h

# --- Testing & Maintenance (via tests/run_tests.sh) ---

test: tests

tests nn-tests contest-test nn-contest-test check-all: $(TARGET) $(WAVS)
	@TEST_DIR=$(TEST_DIR) bash $(TEST_DIR)/run_tests.sh $@

dx-test viterbi-dx-test nn-dx-test: $(TARGET) $(TEST_DIR)/test_dx.wav
	@TEST_DIR=$(TEST_DIR) bash $(TEST_DIR)/run_tests.sh $@

iaru-contest-test nn-iaru-contest-test iaru-fullband-test nn-iaru-fullband-test: $(TARGET) $(TEST_DIR)/Winrad_20090913_202519Z_7020kHz.wav
	@TEST_DIR=$(TEST_DIR) bash $(TEST_DIR)/run_tests.sh $@

update-scp:
	@python3 -c 'import urllib.request; from pathlib import Path; urls = ["https://www.supercheckpartial.com" + "/MASTER.SCP", "https://supercheckpartial.com" + "/MASTER.SCP"]; fetch = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "cw-nn-makefile/1.0", "Accept": "text/plain"}), timeout=30).read().decode("utf-8", "ignore"); raw = next((r for u in urls for r in [fetch(u)] if r and not r.lstrip().startswith("<")), ""); assert raw, "Failed to download MASTER.SCP"; seen = set(); lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith(("#", "!")) and not (ln.strip() in seen or seen.add(ln.strip()))]; Path("MASTER.SCP").write_text(chr(10).join(lines) + chr(10)); print(f"[SCP] Updated MASTER.SCP ({len(lines)} lines)")'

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

tsan-test: $(TSAN_TARGET) $(TEST_DIR)/test_contest.wav
	@TEST_DIR=$(TEST_DIR) bash $(TEST_DIR)/run_tests.sh tsan-test

clean:
	rm -rf *.o *.d $(TARGET) $(TSAN_TARGET) $(TSAN_DIR) tsan.log.* $(TESTS) $(NN_TOOLS) $(WAVS) *.tmp *~

extract-ann: $(TARGET)
	@test -n "$(WAV)" || (echo "Usage: make extract-ann WAV=path/to/capture.wav" && exit 1)
	./$(TARGET) --extract-ann "$(WAV)"

distclean: clean clean-weights
	rm -f real_iaru.bin real_manual.bin

zip:
	rm -f cw-nn.zip
	zip -q cw-nn.zip *.c *.h scripts/*.lua tests/*.c tests/*.sh tests/MASTER.SCP MASTER.SCP README.md Makefile $(wildcard weights/*)
	@echo "Created cw-nn.zip ($$(du -h cw-nn.zip | cut -f1))"

help:
	@echo "CW Skimmer Build & Maintenance Targets:"
	@echo "  Build:   all (USE_GGML=1 for Vulkan/GPU) | tsan | clean | distclean | format | zip"
	@echo "  Testing: tests | nn-tests | contest-test | nn-contest-test | iaru-contest-test | nn-iaru-contest-test | iaru-fullband-test | nn-iaru-fullband-test | check-all | tsan-test"
	@echo "  NN/Data: train | train-ctc | real_iaru.bin | finetune-ctc | train-acq | clean-weights | update-scp"

.PHONY: all clean distclean clean-weights test tests nn-tests contest-test nn-contest-test dx-test viterbi-dx-test nn-dx-test iaru-contest-test nn-iaru-contest-test iaru-fullband-test nn-iaru-fullband-test check-all update-scp format zip train train-ctc finetune-ctc finetune-ctc-contest finetune-ctc-hard finetune-ctc-dx train-acq tsan tsan-test help
