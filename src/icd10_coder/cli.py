from __future__ import annotations

import argparse
from pathlib import Path

from icd10_coder import codes, synth

RAW_DIR = Path("data/raw")
SUBSET_PATH = Path("configs/code_subset.txt")
LEXICON_PATH = Path("configs/lexicon.yaml")
SYNTH_DIR = Path("data/synthetic")


def cmd_download_codes(args: argparse.Namespace) -> None:
    path = codes.download_code_table(RAW_DIR, args.year)
    table = codes.parse_order_file(path)
    billable = sum(c.billable for c in table.values())
    print(f"{path}: {len(table)} entries, {billable} billable codes")


def cmd_subset(args: argparse.Namespace) -> None:
    table = codes.parse_order_file(codes.order_file_path(RAW_DIR, args.year))
    subset = codes.load_subset(SUBSET_PATH, table)
    for c in subset:
        print(f"{c.code:9} {c.long}")
    print(f"{len(subset)} codes")


def cmd_generate(args: argparse.Namespace) -> None:
    lex = synth.load_lexicon(LEXICON_PATH)
    splits = synth.generate(lex, seed=args.seed)
    synth.write_splits(splits, SYNTH_DIR)
    for name, notes in splits.items():
        n_codes = sum(len(n.codes) for n in notes)
        print(f"{name}: {len(notes)} notes, {n_codes} gold codes")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="icd10-coder")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download-codes", help="download the CMS ICD-10-CM code table")
    p.add_argument("--year", type=int, default=codes.DEFAULT_YEAR)
    p.set_defaults(func=cmd_download_codes)

    p = sub.add_parser("subset", help="check and print the project code subset")
    p.add_argument("--year", type=int, default=codes.DEFAULT_YEAR)
    p.set_defaults(func=cmd_subset)

    p = sub.add_parser("generate", help="generate the synthetic train/val/test notes")
    p.add_argument("--seed", type=int, default=13)
    p.set_defaults(func=cmd_generate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
