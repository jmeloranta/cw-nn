#!/usr/bin/env bash
set -euo pipefail

export CWSKIMMER_NO_ONLINE_VERIFY=1
export DISPLAY="${DISPLAY:-}"
TEST_DIR="${TEST_DIR:-tests}"
TEST_DB="${TEST_DB:-$TEST_DIR/MASTER.SCP}"
SKIMMER="${SKIMMER:-./skimmer}"
TSAN_BIN="${TSAN_BIN:-./skimmer-tsan}"
IARU_WAV="$TEST_DIR/Winrad_20090913_202519Z_7020kHz.wav"
CONTEST_WAV="$TEST_DIR/test_contest.wav"
DX_WAV="$TEST_DIR/test_dx.wav"
SUITE="${1:-check-all}"
PASS=0
FAIL=0

pass() { printf "\033[32m[PASS]\033[0m %s (%ds)\n" "$1" "$2"; PASS=$((PASS + 1)); }
fail() { printf "\033[31m[FAIL]\033[0m %s: %s\n" "$1" "$2"; FAIL=$((FAIL + 1)); }

check_tokens() {
  local out="$1" missing=()
  shift
  for tok in "$@"; do
    grep -Fq "$tok" <<<"$out" || missing+=("$tok")
  done
  (( ${#missing[@]} == 0 )) || { echo "missing: ${missing[*]}"; return 1; }
}

run_tracks() {
  local mode="$1" flag="$2" t0=$SECONDS out msg
  local -a tracks=(
    "test_track1.wav:W1AW/4"
    "test_track2.wav:K5XYZ DL1ABC VE3DEF"
    "test_track3.wav:$([[ $mode == nn ]] && echo 'K1TTT W7ABC/P' || echo 'K1TTT W7ABC/P JA1XYZ')"
    "test_track4.wav:N2AA DL4MM VE7BC G3XYZ K0USA/P"
    "test_track5.wav:K3LR W9XYZ OH2BH ZL1AA"
    "test_track6.wav:VP8LP"
    "test_track7.wav:K1TTT JA1XYZ"
    "test_track8.wav:K7QRS VE3FNS VK6QRS/P"
  )
  for entry in "${tracks[@]}"; do
    local wav="${entry%%:*}" calls="${entry#*:}"
    out=$("$SKIMMER" -q -d "$TEST_DB" $flag --lua scripts/general.lua "$TEST_DIR/$wav" 2>&1)
    if ! msg=$(check_tokens "$out" $calls); then
      fail "$mode-tracks ($wav)" "$msg"; return 0
    fi
  done
  pass "ALL 8 ${mode^^} REGRESSION TRACKS (general.lua)" "$((SECONDS - t0))"
}

run_contest() {
  local mode="$1" flag="$2" t0=$SECONDS out msg
  out=$("$SKIMMER" -q -d "$TEST_DB" $flag --lua scripts/contest.lua "$CONTEST_WAV" 2>&1)
  echo "$out"
  if grep -Eq '\[SPOT.?\] W4AA ' <<<"$out"; then
    fail "$mode-contest" "false worked-station spot W4AA"; return 0
  fi
  if [[ "$mode" == "nn" ]]; then
    if ! grep -Eq '\[SPOT\*\] K3LR .* (3[0-9]|4[0-9]) dB SNR' <<<"$out"; then
      fail "nn-contest" "K3LR SNR < 30 dB or missing"; return 0
    fi
    msg=$(check_tokens "$out" "[SPOT*] OH2BH" "[SPOT*] G3X" "VP8LP") || {
      fail "nn-contest" "$msg"; return 0
    }
  else
    msg=$(check_tokens "$out" "K3LR" "OH2BH" "G3X" "VP8LP") || {
      fail "viterbi-contest" "$msg"; return 0
    }
  fi
  pass "${mode^^} CONTEST REGRESSION TEST (contest.lua)" "$((SECONDS - t0))"
}

run_iaru() {
  local name="$1" flags="$2" min_spots="$3" max_spots="$4" min_scp="$5" min_ver="$6"
  local t0=$SECONDS out spots scp_spots sp_ver sp_all total_ver hamdb
  out=$("$SKIMMER" -q -d "$TEST_DB" $flags --lua scripts/iaru.lua "$IARU_WAV" 2>&1) || true
  spots=$(grep -E '\[SPOT.?\] ' <<<"$out" | awk '{print $3}' | sort -u | wc -l || true)
  scp_spots=$(grep -E '\[SPOT\*\] ' <<<"$out" | awk '{print $3}' | sort -u | wc -l || true)
  sp_ver=$(grep -E '\[S&P\*\] ' <<<"$out" | awk '{print $3}' | sort -u | wc -l || true)
  sp_all=$(grep -E '\[S&P.?\] ' <<<"$out" | awk '{print $3}' | sort -u | wc -l || true)
  total_ver=$(grep -E '\[(SPOT|S&P)\*\] ' <<<"$out" | awk '{print $3}' | sort -u | wc -l || true)
  hamdb=$(grep -E '^\[HAMDB\*\] ' <<<"$out" | awk '{print $2}' | sort -u | wc -l || true)
  printf "  %s: %d unique (%d MASTER.SCP, %d/%d S&P, %d verified, %d HamDB)\n" \
         "$name" "$spots" "$scp_spots" "$sp_ver" "$sp_all" "$total_ver" "$hamdb"
  if (( spots < min_spots || spots > max_spots )); then
    fail "$name" "spots=$spots outside ${min_spots}..${max_spots}"; return 0
  fi
  if (( scp_spots < min_scp || total_ver < min_ver )); then
    fail "$name" "scp=$scp_spots (min $min_scp), verified=$total_ver (min $min_ver)"; return 0
  fi
  pass "$name ($scp_spots SCP, $total_ver verified)" "$((SECONDS - t0))"
}

run_tsan() {
  local t0=$SECONDS
  rm -f tsan.log.* /tmp/tsan_ctc.bin
  TSAN_OPTIONS="halt_on_error=0 log_path=tsan.log" \
    "$TSAN_BIN" -q -d "$TEST_DB" --nn --telnet 7399 --dump-ctc-data /tmp/tsan_ctc.bin \
    --lua scripts/contest.lua "$CONTEST_WAV" >/dev/null
  rm -f /tmp/tsan_ctc.bin
  if ls tsan.log.* >/dev/null 2>&1; then
    cat tsan.log.*; fail "tsan-test" "ThreadSanitizer data races detected"; return 0
  fi
  pass "TSAN TEST (0 data races detected)" "$((SECONDS - t0))"
}

count_dx_spots() {
  local flag="$1" out hits=0
  out=$("$SKIMMER" -q -d "$TEST_DB" $flag --mode dx "$DX_WAV" 2>&1)
  echo "$out" >&2
  for call in VP8LP 3Y0J ZL7DX VK9XY; do
    if grep -Eq "\[SPOT.?\] $call " <<<"$out"; then
      hits=$((hits + 1))
    fi
  done
  echo "$hits"
}

run_dx() {
  local t0=$SECONDS vit_hits nn_hits
  vit_hits=$(count_dx_spots "--no-nn")
  nn_hits=$(count_dx_spots "--nn")
  if (( nn_hits < 2 || nn_hits <= vit_hits )); then
    fail "dx-test" "NN spotted $nn_hits/4 vs Viterbi $vit_hits/4 weak DX calls (need NN >= 2 and NN > Viterbi)"; return 0
  fi
  pass "WEAK-DX TEST (NN $nn_hits/4 vs Viterbi $vit_hits/4 QSB/flutter DX stations)" "$((SECONDS - t0))"
}

case "$SUITE" in
  tests)                run_tracks viterbi "--no-nn" ;;
  nn-tests)             run_tracks nn "--nn" ;;
  contest-test)         run_contest viterbi "--no-nn" ;;
  nn-contest-test)      run_contest nn "--nn" ;;
  dx-test|nn-dx-test)   run_dx ;;
  iaru-contest-test)    run_iaru "VITERBI IARU" "--no-nb --no-nn --iq" 22 90 24 40 ;;
  nn-iaru-contest-test) run_iaru "NN IARU" "--no-nb --nn --iq" 18 80 17 34 ;;
  iaru-fullband-test)   run_iaru "VITERBI FULLBAND 48kHz IARU" "--no-nb --no-nn --iq --iq-offset -24" 28 999 26 48 ;;
  nn-iaru-fullband-test) run_iaru "NN FULLBAND 48kHz IARU" "--no-nb --nn --iq --iq-offset -24" 25 999 24 42 ;;
  tsan-test)            run_tsan ;;
  check-all)
    run_tracks viterbi "--no-nn"; run_tracks nn "--nn"
    run_contest viterbi "--no-nn"; run_contest nn "--nn"
    run_iaru "VITERBI IARU" "--no-nb --no-nn --iq" 22 90 24 40
    run_iaru "NN IARU" "--no-nb --nn --iq" 18 80 17 34 ;;
  all)
    "$0" check-all
    run_dx
    run_iaru "VITERBI FULLBAND 48kHz IARU" "--no-nb --no-nn --iq --iq-offset -24" 28 999 26 48
    run_iaru "NN FULLBAND 48kHz IARU" "--no-nb --nn --iq --iq-offset -24" 25 999 24 42 ;;
  *) echo "Unknown suite: $SUITE"; exit 2 ;;
esac

printf "\nSummary: %d passed, %d failed\n" "$PASS" "$FAIL"
(( FAIL == 0 ))
