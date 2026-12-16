from __future__ import annotations

import argparse
from pathlib import Path

from icd10_coder import codes, synth

RAW_DIR = Path("data/raw")
SUBSET_PATH = Path("configs/code_subset.txt")
LEXICON_PATH = Path("configs/lexicon.yaml")
SYNTH_DIR = Path("data/synthetic")
RESULTS_DIR = Path("results")
SFT_DIR = Path("data/sft")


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


def cmd_retrieval(args: argparse.Namespace) -> None:
    from icd10_coder import evaluate, retrieval

    table = codes.parse_order_file(codes.order_file_path(RAW_DIR))
    subset = codes.load_subset(SUBSET_PATH, table)
    allowed = [c.code for c in subset]
    if args.scorer == "tfidf":
        scorer = retrieval.TfidfScorer()
        config = {"scorer": "tfidf word 1-2gram + char_wb 3-5gram"}
    else:
        scorer = retrieval.EmbeddingScorer(args.model)
        config = {"scorer": "embedding", "model": args.model}
    config["rules"] = not args.no_rules
    coder = retrieval.RetrievalCoder(scorer, subset, use_rules=not args.no_rules)
    val = synth.read_split(SYNTH_DIR / "val.jsonl")
    test = synth.read_split(SYNTH_DIR / "test.jsonl")
    result = evaluate.run_retrieval(coder, val, test, allowed)
    name = f"retrieval-{args.scorer}" + ("-norules" if args.no_rules else "")
    evaluate.save(RESULTS_DIR, name, config, result)
    o = result["overall"]
    print(
        f"{name}: threshold {result['val_threshold']}  micro F1 {o['micro_f1']:.3f}  "
        f"macro F1 {o['macro_f1']:.3f}  exact {o['exact_match']:.3f}  "
        f"unseen micro F1 {result['unseen_phrasing']['micro_f1']:.3f}  "
        f"median {result['latency']['median_s'] * 1000:.1f} ms"
    )


def cmd_sft_data(args: argparse.Namespace) -> None:
    from icd10_coder import sft

    names = ("train", "val", "test")
    splits = {name: synth.read_split(SYNTH_DIR / f"{name}.jsonl") for name in names}
    counts = sft.write_sft(splits, SFT_DIR)
    print(f"{SFT_DIR}: {counts}")


def cmd_train(args: argparse.Namespace) -> None:
    from icd10_coder import train

    summary = train.run(Path(args.config), RESULTS_DIR, iters=args.iters, tag=args.tag)
    print(
        f"{summary['run']}: exit {summary['exit_code']}, {summary['wall_clock_s']} s, "
        f"peak mem {summary['peak_mem_gb']} GB, val loss {summary['final_val_loss']}"
    )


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

    p = sub.add_parser("retrieval", help="run the retrieval baseline on val (tune) and test")
    p.add_argument("--scorer", choices=["tfidf", "embed"], default="tfidf")
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--no-rules", action="store_true", help="skip negation/family/uncertain rules")
    p.set_defaults(func=cmd_retrieval)

    p = sub.add_parser("sft-data", help="write chat-format fine-tuning data to data/sft")
    p.set_defaults(func=cmd_sft_data)

    p = sub.add_parser("train", help="run mlx-lm LoRA training from a YAML config")
    p.add_argument("config")
    p.add_argument("--iters", type=int, help="override iters (for a short check run)")
    p.add_argument("--tag", default="", help="suffix for the run name and adapter folder")
    p.set_defaults(func=cmd_train)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
