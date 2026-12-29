#!/bin/sh
set -eu
umask 077
export MTMC_CACHE="${MTMC_CACHE:-$PWD/.local/cache}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out="${1:-$MTMC_CACHE/handoff.json}"
uv run --frozen mtmc search --recording 025 --layout four --camera 4 --frame 2371 \
    --box 579 172 828 711 --method all --paths --out "$out"
