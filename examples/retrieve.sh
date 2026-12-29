#!/bin/sh
# Use a precomputed CHIRLA cache. The seed is from the rough-box protocol.
set -eu
umask 077
export MTMC_CACHE="${MTMC_CACHE:-$PWD/.local/cache}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
method="${1:-listwise}"
output="${2:-$MTMC_CACHE/025-$method.json}"
uv run --frozen mtmc search --recording 025 --layout seven --camera 6 --frame 2393 \
    --box 553 186 633 622 --method "$method" --policy "${3:-balanced}" --out "$output"
