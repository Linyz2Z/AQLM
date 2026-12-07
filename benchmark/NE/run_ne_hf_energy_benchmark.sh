#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/AQLM-AWQ/bin/python}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5}"

benchmark="${script_dir}/hf_generate_energy_benchmark.py"
# Explicit lengths select a single workload, as in the original CLI.
for arg in "$@"; do
    case "$arg" in
        --input-length|--input-length=*|--new-tokens|--new-tokens=*|--help|-h)
            exec "$python_bin" -u "$benchmark" "$@" ;;
    esac
done

for length in 128 256 512 1024 2048; do
    "$python_bin" -u "$benchmark" --input-length "$length" --new-tokens "$length" "$@"
done
