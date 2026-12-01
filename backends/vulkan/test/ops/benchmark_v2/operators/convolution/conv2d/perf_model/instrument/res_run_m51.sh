#!/bin/sh
# res_run_m51.sh NAME ROUNDS TAG...: the kit's res_run.sh for a device whose shell is mksh (no bash, no C-style for loop).
# Same processes, same order (ROUNDS interleaved processes per case), same output layout:
# WORK/residency/NAME/<tag>/r<round>/{result.json,err,rc,out_*_output.f32}. RES_BIN: prof_apply_m51.py TREE res build.
# Cases: WORK/residency/NAME/cases/<tag>-arm.json. Decode on the host with res_decode.py NAME (PERF_MODEL_TICK_NS set).
# The ordinary validation of every process fails by design (the clock records overwrite output texels).
set -u
: "${WORK:?}" "${RES_BIN:?}"
RUN=${RUN:-}
NAME=$1; N=$2; shift 2
r=0
while [ "$r" -lt "$N" ]; do
  for tag in "$@"; do
    R=$WORK/residency/$NAME/$tag/r$r; rm -rf "$R"; mkdir -p "$R"
    (cd "$RES_BIN" && $RUN env LD_LIBRARY_PATH=. ET_VK_PROF_WARM=200 ET_VK_DUMP_OUTPUT_DIR="$R" ./etvk_ops_bench --config="$WORK/residency/$NAME/cases/$tag-arm.json" --validation_only --output_format=json > "$R/result.json" 2> "$R/err"; echo $? > "$R/rc")
  done
  r=$((r + 1))
done
echo RES_DONE
