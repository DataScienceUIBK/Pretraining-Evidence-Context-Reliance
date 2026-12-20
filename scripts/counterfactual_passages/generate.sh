#!/bin/bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_dir="$script_dir/../../data"

python "$script_dir/generate.py" \
  --input "$data_dir/dataset.json" \
  --output "$data_dir/contradictions.json" \
  --wikidata-cache "$data_dir/wikidata_truth_cache.json" \
  --max-candidates 200 \
  --no-web-verify \
  --resume "$@"
