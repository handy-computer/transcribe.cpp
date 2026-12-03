#!/usr/bin/env bash
# Stock NeMo 3.1 FLEURS reference sweep for nemotron-labs-unified-asr-0.6b:
# per language, offline, explicit target_lang=<lang> and target_lang=auto.
# Outputs reports/wer/<model>-REF-nemo31-stock-<lang|auto>.fleurs-<lang>.jsonl
# (+ .score.json). Serial; MPS by default.
#
#   scripts/wer/sweep_reference_nemo31_fleurs.sh [MANIFEST_DIR] [LANGS...]
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH
MDIR=${1:-samples/wer}; shift || true
LANGS=${*:-"bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk"}
M=nvidia/nemotron-labs-unified-asr-0.6b
R=023ce907267a09a308a5cb69239447cb3d0c1597
DEVICE=${DEVICE:-mps}
for L in $LANGS; do
  for T in "$L" auto; do
    O=reports/wer/nemotron-labs-unified-asr-0.6b-REF-nemo31-stock-$T.fleurs-$L.jsonl
    if [ ! -s "$O.done" ]; then
      uv run --project scripts/envs/parakeet-nemo31 scripts/wer/run_reference_parakeet_nemo_stock.py \
        --model $M --revision $R --manifest "$MDIR/fleurs-$L.manifest.jsonl" \
        --device "$DEVICE" --batch-size 16 --target-lang "$T" --score-language "$L" --out "$O" \
        2>&1 | grep -E "^done|Error|error" || true
      date > "$O.done"
    fi
    uv run scripts/wer/score.py "$O" --language "$L" 2>&1 | grep -E "WER|CER" | head -1
  done
done
