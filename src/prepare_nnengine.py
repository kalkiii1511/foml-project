"""Stream a local subset of NNEngine's synthetic training pairs."""
import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=1_000_000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    url = 'https://huggingface.co/datasets/NNEngine/English-Hindi_Translation/resolve/main/train.jsonl'
    rows = load_dataset('json', data_files={'train': url}, split='train', streaming=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    count = 0
    with output.open('w', encoding='utf-8') as handle:
        for row in rows:
            en, hi = str(row.get('en', '')).strip(), str(row.get('hi', '')).strip()
            if not en or not hi or '\n' in en or '\n' in hi or (en, hi) in seen:
                continue
            seen.add((en, hi))
            handle.write(json.dumps({'en': en, 'hi': hi}, ensure_ascii=False) + '\n')
            count += 1
            if count == args.count:
                break
    print(json.dumps({'written': count, 'numeric_marker_pattern': '_[0-9]+', 'source': url}, indent=2))


if __name__ == '__main__':
    main()
