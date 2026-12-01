#!/bin/bash
# phase_run.sh NAME TAG...: the three processes of each calibration pair, on the device. Run where the three
# builds and the cases (instrument/phase_cases.py) are.
#
#   dump:  one validation-only process of the unmodified kernel; its output is the reference the decoder compares with.
#   prof:  one timed process of the phase-clock kernel. ET_VK_POST_VALIDATE copies out the output of the last timed
#          invocation, so the phase record is taken in the clock state of a timed run. Its ordinary validation fails by
#          design (the counters overwrite output texels), so the exit code is 1; the decoder does the real check.
#   plain: one timed process of the unmodified kernel, validated before timing (5 runs). Its GPU time against the
#          cycles of the phase record gives the conversion from cycles to time.
#
# Builds (each a build of etvk_ops_bench from a patched copy of the source tree, never from the worktree):
#   DUMP_BIN   prof_apply.py TREE dump
#   PROF_BIN   postval.patch, then prof_apply.py TREE profnr
#   PLAIN_BIN  the unmodified tree
# WORK is the measurement directory (PERF_MODEL_WORK of the Python tools). RUN is an optional prefix that takes the
# device lock, so that no other process uses the GPU during a measurement.
#
# Writes WORK/phases/NAME/raw/<tag>/{dump,prof,plain}/ only.
set -u
: "${WORK:?}" "${DUMP_BIN:?}" "${PROF_BIN:?}" "${PLAIN_BIN:?}"
RUN=${RUN:-}
NAME=$1; shift
C=$WORK/phases/$NAME/cases
for tag in "$@"; do
  R=$WORK/phases/$NAME/raw/$tag/dump; rm -rf "$R"; mkdir -p "$R"
  (cd "$DUMP_BIN" && $RUN env LD_LIBRARY_PATH=. ET_VK_DUMP_OUTPUT_DIR="$R" ./etvk_ops_bench --config="$C/$tag-arm.json" --validation_only --output_format=json > "$R/result.json" 2> "$R/err"; echo $? > "$R/rc")
  R=$WORK/phases/$NAME/raw/$tag/prof; rm -rf "$R"; mkdir -p "$R"
  (cd "$PROF_BIN" && $RUN env LD_LIBRARY_PATH=. ET_VK_POST_VALIDATE=1 ET_VK_DUMP_OUTPUT_DIR="$R" ./etvk_ops_bench --config="$C/$tag-timed.json" --output_format=json_full > "$R/result.json" 2> "$R/err"; echo $? > "$R/rc")
  R=$WORK/phases/$NAME/raw/$tag/plain; rm -rf "$R"; mkdir -p "$R"
  (cd "$PLAIN_BIN" && $RUN env LD_LIBRARY_PATH=. ./etvk_ops_bench --config="$C/$tag-plain.json" --output_format=json_full --time_validated_only > "$R/result.json" 2> "$R/err"; echo $? > "$R/rc")
done
echo PHASE_DONE
