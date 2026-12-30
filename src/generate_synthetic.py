from __future__ import annotations

import argparse
import json
from pathlib import Path

from .inference import load_model, translate


def main():
    p = argparse.ArgumentParser(description="Back-translate monolingual Hindi into synthetic English/Hindi pairs.")
    p.add_argument("--model-dir", required=True); p.add_argument("--model", choices=["scratch", "pretrained"], required=True)
    p.add_argument("--model-name"); p.add_argument("--hindi-file", required=True, help="One Hindi sentence per line from IITB monolingual data")
    p.add_argument("--output", required=True); p.add_argument("--max-examples", type=int)
    p.add_argument("--max-length", type=int, default=128); args = p.parse_args()
    hindi = [s.strip() for s in Path(args.hindi_file).read_text(encoding="utf-8").splitlines() if s.strip()]
    if args.max_examples: hindi = hindi[:args.max_examples]
    model, tok, device = load_model(args.model_dir, args.model, args.model_name)
    generated = translate(hindi, model, tok, device, args.model, args.max_length, direction="hi-en")
    seen, kept = set(), 0; output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for hi, en in zip(hindi, generated):
            en = " ".join(en.split()); key = (en, hi)
            if not en or len(en) < 2 or key in seen or len(en) > max(500, len(hi) * 8): continue
            seen.add(key); f.write(json.dumps({"en": en, "hi": hi}, ensure_ascii=False) + "\n"); kept += 1
    print(f"Wrote {kept} candidate synthetic pairs to {output}")


if __name__ == "__main__": main()
