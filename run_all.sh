#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 tests/verify_matrix.py
python3 tests/verify_tensor.py
python3 scripts/illustration_matrix.py
python3 scripts/illustration_tensor.py
