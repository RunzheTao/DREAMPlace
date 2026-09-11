#!/usr/bin/env bash
# Glue only. Metrics come from density_window_eval (C++).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
EVAL="${DENSITY_WINDOW_EVAL:-$ROOT/dreamplace/ops/density_window/density_window_eval}"
SIMPLE="$ROOT/unittest/ops/place_io_unittest/simple/simple.aux"
STOCK_AUX="${STOCK_A1_AUX:-/home/runzhetao/projects/DREAMPlace/benchmarks/ispd2005/adaptec1/adaptec1.aux}"
STOCK_PL="${STOCK_A1_PL:-/home/runzhetao/projects/DREAMPlace/runs/dacdmp_ispd2005_adaptec1_full/placer_runs/adaptec1_s1000_dreamplace_N1_ep0_1777172978802/results/adaptec1/adaptec1.gp.pl}"
STOCK_SIMPLE_PL="${STOCK_SIMPLE_PL:-/tmp/dw_simple_stock_out/simple/simple.gp.pl}"

echo "official scoring off; PlaceObjALM untouched"
"$EVAL" --aux "$STOCK_AUX" --pl "$STOCK_PL" --bins 512 --rho-t 1.0 \
  --ignore-degree 100 --label stock-a1-gp
if [[ -f "$STOCK_SIMPLE_PL" ]]; then
  "$EVAL" --aux "$SIMPLE" --pl "$STOCK_SIMPLE_PL" --bins 8 --rho-t 1.0 \
    --ignore-degree 100 --label stock-simple-gp
fi
"$EVAL" --aux "$SIMPLE" --bins 8 --rho-t 1.0 --ignore-degree 100 \
  --label simple-dw --solve --multi 1 --pile
