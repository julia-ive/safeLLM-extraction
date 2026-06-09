#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Usage: ./run_all.sh [--models MODEL1,MODEL2] [--methods METHOD1,METHOD2]
# Examples:
#   ./run_all.sh                                             # both models, all methods
#   ./run_all.sh --models gpt-oss:120b                       # one model, all methods
#   ./run_all.sh --methods line_numbers                      # both models, line_numbers only
#   ./run_all.sh --models gpt-oss:120b --methods line_numbers,copy_and_filter

export SOURCE_MODE=llm_topic_full
export PIPELINE_TEST_MODE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --models)  export MAIN_MODELS="$2"; shift 2 ;;
        --methods) export METHODS="$2";     shift 2 ;;
        *)         echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "Models:  ${MAIN_MODELS:-all (gpt-oss + qwen)}"
echo "Methods: ${METHODS:-all}"
echo ""

echo "=== Running baselines across 3 embedding models ==="
RUN_BASELINES=1 RUN_ALL_METHODS=0 python guideline_methods.py

echo ""
echo "=== Running LLM methods ==="
RUN_BASELINES=0 RUN_ALL_METHODS=1 python guideline_methods.py
