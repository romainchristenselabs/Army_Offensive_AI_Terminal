import argparse
import os
import sys
from TTS.api import TTS

from torch.serialization import add_safe_globals

import random
import numpy as np
import torch

# --- fix random
os.environ["PYTHONHASHSEED"] = "1234"
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)

def main():
    ap = argparse.ArgumentParser(description="XTTS‑v2 local (CPU only)")
    ap.add_argument("--ref_wav", required=True, help="Path to reference speaker WAV")
    ap.add_argument("--text", required=True, help="Text to synthesize")
    ap.add_argument("--lang", default="en", help="Language code (e.g., en, fr, de)")
    ap.add_argument("--out", default="cloned_audio_outputs/output.wav", help="Output WAV path")
    ap.add_argument("--model_dir", default="XTTS-v2", help="Folder containing config.json and model.pth")
    args = ap.parse_args()

    if not os.path.isfile(args.ref_wav):
        print(f"[error] Reference audio not found: {args.ref_wav}", file=sys.stderr)
        sys.exit(1)

    model_dir = os.path.abspath(args.model_dir)
    model_pth = os.path.join(model_dir, "model.pth")
    config_json = os.path.join(model_dir, "config.json")

    for p in (model_dir, model_pth, config_json):
        if (p == model_dir and not os.path.isdir(p)) or (p != model_dir and not os.path.isfile(p)):
            print(f"[error] Missing: {p}", file=sys.stderr)
            sys.exit(2)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    print("[info] Loading XTTS‑v2 (CPU)…")
    tts = TTS(model_path=model_dir, config_path=config_json, gpu=False)

    print("[info] Synthesizing…")
    tts.tts_to_file(
        text=args.text,
        file_path=args.out,
        speaker_wav=args.ref_wav,
        language=args.lang,
        gpt_cond_len = 60,   # Audio duration (s) for model conditionning
        temperature = 0.1,  # 0.1 to 2.0
        top_k = 0,        # 0 to 100
    )
    print(f"[done] Wrote: {args.out}")

if __name__ == "__main__":
    main()
