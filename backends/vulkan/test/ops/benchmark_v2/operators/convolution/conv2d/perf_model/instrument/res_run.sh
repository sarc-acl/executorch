#!/bin/bash
# res_run.sh NAME ROUNDS TAG...: ROUNDS interleaved processes per case with the residency probe build (RES_BIN:
# prof_apply.py TREE res). Each runs the layer 200 times first (ET_VK_PROF_WARM), then once more and dumps that output,
# which holds every work group's start and end on the device clock. Cases: WORK/residency/NAME/cases/<tag>-arm.json
# (the <tag>-arm.json of instrument/phase_cases.py). Decode with res_decode.py NAME.
# The ordinary validation of every process fails by design (the clock records overwrite output texels).
set -u
: "${WORK:?}" "${RES_BIN:?}"
RUN=${RUN:-}
NAME=$1; N=$2; shift 2
for ((r = 0; r < N; r++)); do for tag in "$@"; do
  R=$WORK/residency/$NAME/$tag/r$r; rm -rf "$R"; mkdir -p "$R"
  (cd "$RES_BIN" && $RUN env LD_LIBRARY_PATH=. ET_VK_PROF_WARM=200 ET_VK_DUMP_OUTPUT_DIR="$R" ./etvk_ops_bench --config="$WORK/residency/$NAME/cases/$tag-arm.json" --validation_only --output_format=json > "$R/result.json" 2> "$R/err"; echo $? > "$R/rc")
done; done
echo RES_DONE
