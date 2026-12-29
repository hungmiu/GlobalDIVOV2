#!/usr/bin/env bash
# Chạy tất cả preset trên một scene ReplicaMultiagent, rồi in bảng so sánh.
# Cách dùng: bash run_all.sh /path/to/ReplicaMultiagent/Apart-0 [results]
set -euo pipefail
SCENE="$1"; OUT="${2:-results}"
for P in B0 B1 B2 B3 B123 M4; do
  python3 bench.py --scene "$SCENE" --out "$OUT" --preset "$P" --threads "$(nproc)"
done
python3 summarize.py "$OUT/$(basename "$SCENE")"
