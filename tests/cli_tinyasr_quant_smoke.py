# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Skip without resolving the GGUF dependency when no model directory is set."""

import os
import subprocess
import sys
from pathlib import Path

directory = os.environ.get("TRANSCRIBE_TINYASR_QUANT_DIR")
if not directory:
    print("SKIP: TRANSCRIBE_TINYASR_QUANT_DIR not set")
    sys.exit(77)

uv, cli = sys.argv[1:]
check = Path(__file__).resolve().parents[1] / "scripts/check-tinyasr-quants.py"
sys.exit(subprocess.call([uv, "run", "--quiet", str(check), "--cli", cli, "--model-dir", directory]))
