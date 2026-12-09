#!/usr/bin/env bash
# Open a Bonsai tree in Bonsai-scout (third_party/Bonsai_scout). Reads trees from the C++ and
# the Python Bonsai. Every option can be overridden from the environment, e.g.
#   RESULTS_FOLDER=data/48h-1/adata_48h_hvg_raw_sanity_bonsai scripts/run_bonsai_web.sh
set -euo pipefail

# a Bonsai output folder, or a results folder holding one (final_* is picked over intermediate_*)
RESULTS_FOLDER="${RESULTS_FOLDER:-../micropattern/notebooks/heemskerk_data/Bonsai_48h-1}"
# folder or file of .csv/.tsv annotations: first column a cell or node id, one column per colouring
ANNOTATIONS="${ANNOTATIONS:-}"
# headerless cell id -> cellstate id table (cell_id_to_cs_id.csv) for a tree of cellstates
CELLSTATE_MAP="${CELLSTATE_MAP:-}"
PORT="${PORT:-1234}"
# 0.0.0.0 to reach the viewer from another machine
HOST="${HOST:-127.0.0.1}"

cd "$(dirname "$0")/.."
arguments=(serve "$RESULTS_FOLDER" --port "$PORT" --host "$HOST")
[ -n "$ANNOTATIONS" ] && arguments+=(--annotations "$ANNOTATIONS")
[ -n "$CELLSTATE_MAP" ] && arguments+=(--cellstate-map "$CELLSTATE_MAP")
exec uv run bonsai-scout "${arguments[@]}"
