from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Stream a Hindi text member from IITB monolingual.zip.")
    p.add_argument("--archive", default="data/monolingual.zip")
    p.add_argument("--member", help="Exact member name; defaults to the first .hi/.hin/.txt member")
    p.add_argument("--output", default="data/iitb_hindi_monolingual.txt")
    p.add_argument("--max-lines", type=int, default=100000)
    args = p.parse_args()
    with zipfile.ZipFile(args.archive) as zf:
        candidates = [n for n in zf.namelist() if n.lower().endswith((".hi", ".hin", ".txt"))]
        member = args.member or (candidates[0] if candidates else None)
        if not member or member not in zf.namelist():
            raise SystemExit("No matching text member found. Inspect `unzip -l data/monolingual.zip` and pass --member.")
        dest = Path(args.output); dest.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with zf.open(member) as source, dest.open("w", encoding="utf-8") as output:
            for raw in source:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    output.write(line.replace("\t", " ") + "\n"); count += 1
                    if count >= args.max_lines: break
    print(f"Extracted {count} Hindi lines from {member} to {dest}")


if __name__ == "__main__": main()
