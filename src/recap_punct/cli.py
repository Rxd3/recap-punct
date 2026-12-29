"""The `recap-punct` command."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_data(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(f"--{name}", type=Path, required=True, help="labelled JSONL file")
    parser.add_argument(f"--{name}-ids", type=Path, help="use only the sample IDs in this file")
    parser.add_argument(
        f"--{name}-masks", type=Path, help="positions without a reliable casing label"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recap-punct", description="Restore punctuation and casing in English transcripts."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    restore = commands.add_parser("restore", help="restore text from an argument, a file or stdin")
    restore.add_argument("text", nargs="?", help="the text; without it, --file or stdin is read")
    restore.add_argument("--file", type=Path, help="read the text from this UTF-8 file")
    restore.add_argument("--model", type=Path, help="model folder (default: the published model)")

    prepare = commands.add_parser("prepare", help="build training data from YouTube-Commons files")
    prepare.add_argument("files", type=Path, nargs="+", help="YouTube-Commons Parquet files")
    prepare.add_argument("--out", type=Path, required=True, help="new data folder")
    prepare.add_argument("--exclude-videos", type=Path, help="video IDs to leave out, one per line")

    prepare.add_argument(
        "--captions", type=int, default=0, metavar="WORDS", help="also collect raw captions"
    )

    meetings = commands.add_parser("prepare-meetings", help="build data from AMI and ICSI")
    meetings.add_argument("--ami", type=Path, help="unpacked manual AMI annotations")
    meetings.add_argument("--ami-heard", type=Path, help="unpacked automatic AMI annotations")
    meetings.add_argument("--icsi", type=Path, help="unpacked original ICSI transcripts")
    meetings.add_argument("--out", type=Path, required=True, help="new data folder")

    asr = commands.add_parser("asr-test", help="build test data from real recogniser output")
    asr.add_argument("--reference", type=Path, required=True, help="folder of .nlp transcripts")
    asr.add_argument("--heard", action="append", default=[], metavar="NAME=FOLDER")
    asr.add_argument("--source", required=True, help="name of the data, used in the sample IDs")
    asr.add_argument("--out", type=Path, required=True, help="data folder")

    teach = commands.add_parser("teach", help="label raw captions with a trained checkpoint")
    teach.add_argument("checkpoint", type=Path)
    teach.add_argument("--captions", type=Path, required=True, help="captions.npz from 'prepare'")
    teach.add_argument("--out", type=Path, required=True, help="new .npz file")

    train = commands.add_parser("train", help="fine-tune a small encoder (needs the 'train' extra)")
    _add_data(train, "train")
    _add_data(train, "validation")
    train.add_argument("--out", type=Path, required=True, help="new checkpoint folder")
    train.add_argument("--pretrained", default="google/electra-small-discriminator")
    train.add_argument("--revision", default="main", help="revision of the pretrained model")
    train.add_argument("--epochs", type=int, default=4)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=2e-4)
    train.add_argument("--max-length", type=int, default=256, help="subwords per model input")
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--taught", type=Path, help="more text, labelled with 'teach'")
    train.add_argument("--teacher", type=Path, help="checkpoint to mix into the training labels")
    train.add_argument(
        "--gold-repeats", type=int, default=1, help="with --taught, passes over --train"
    )
    train.add_argument(
        "--errors", type=Path, metavar="CMUDICT", help="imitate recogniser errors with this file"
    )

    export = commands.add_parser("export", help="turn a checkpoint into an ONNX model folder")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--out", type=Path, required=True, help="new model folder")
    export.add_argument("--name", required=True, help="model name shown in reports")
    export.add_argument("--data-license", required=True, help="licence of the training data")
    export.add_argument("--no-quantize", action="store_true", help="keep 32-bit weights")

    benchmark = commands.add_parser("benchmark", help="score tools on the same labelled data")
    _add_data(benchmark, "data")
    benchmark.add_argument(
        "--system",
        action="append",
        required=True,
        metavar="KIND=FOLDER",
        help="recap=<folder> or edge=<folder>; repeat it to compare against the first one",
    )
    benchmark.add_argument("--resamples", type=int, default=1000)
    benchmark.add_argument("--json", type=Path, help="also write the full report here")
    return parser


def _restore(args: argparse.Namespace) -> None:
    from .restorer import restore

    if args.text is not None and args.file is not None:
        raise ValueError("give either a text or --file, not both")
    if args.text is not None:
        print(restore(args.text, args.model))
        return
    if args.file is not None:
        text = args.file.read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    sys.stdout.write(restore(text, args.model))


def _prepare(args: argparse.Namespace) -> None:
    from .data import read_ids
    from .prepare import prepare, read_youtube_commons

    excluded = frozenset(read_ids(args.exclude_videos)) if args.exclude_videos else frozenset()
    rows = (item for path in args.files for item in read_youtube_commons(path))
    counts = prepare(
        rows, args.out, source="youtube-commons", excluded=excluded, captions=args.captions
    )
    print(json.dumps(counts, indent=2))


def _prepare_meetings(args: argparse.Namespace) -> None:
    from .meetings import build_meetings

    counts = build_meetings(args.out, ami=args.ami, ami_heard=args.ami_heard, icsi=args.icsi)
    print(json.dumps(counts, indent=2))


def _asr_test(args: argparse.Namespace) -> None:
    from .asr import build_test

    pairs = [spec.partition("=") for spec in args.heard]
    heard = {name: Path(folder) for name, _, folder in pairs}
    print(json.dumps(build_test(args.reference, heard, args.out, source=args.source), indent=2))


def _teach(args: argparse.Namespace) -> None:
    from .corpus import Corpus, with_teacher
    from .train import teach

    if args.out.exists():
        raise FileExistsError(f"{args.out}: already exists")
    captions = Corpus.load(args.captions)
    scores = teach(args.checkpoint, captions, log=lambda line: print(line, flush=True))
    with_teacher(captions, scores).save(args.out)
    print(f"{args.out}: {len(captions):,} words")


def _train(args: argparse.Namespace) -> None:
    from .corpus import Corpus
    from .data import read_examples
    from .train import TrainConfig, train

    config = TrainConfig(
        pretrained=args.pretrained,
        revision=args.revision,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        seed=args.seed,
        errors=args.errors is not None,
        gold_repeats=args.gold_repeats,
    )
    training = read_examples(args.train, args.train_ids, args.train_masks)
    validation = read_examples(args.validation, args.validation_ids, args.validation_masks)
    train(
        training,
        validation,
        args.out,
        config,
        taught=Corpus.load(args.taught) if args.taught else None,
        pronunciations=args.errors,
        teacher=args.teacher,
        log=lambda line: print(line, flush=True),
    )


def _export(args: argparse.Namespace) -> None:
    from .export import export

    folder = export(
        args.checkpoint,
        args.out,
        name=args.name,
        data_license=args.data_license,
        quantize=not args.no_quantize,
    )
    print(f"{folder}: {(folder / 'model.onnx').stat().st_size / 1e6:.1f} MB")


def _benchmark(args: argparse.Namespace) -> None:
    from .benchmark import open_system, run, to_markdown
    from .data import read_examples

    examples = read_examples(args.data, args.data_ids, args.data_masks)
    report = run(examples, [open_system(spec) for spec in args.system], resamples=args.resamples)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(to_markdown(report))


_COMMANDS = {
    "restore": _restore,
    "prepare": _prepare,
    "prepare-meetings": _prepare_meetings,
    "asr-test": _asr_test,
    "teach": _teach,
    "train": _train,
    "export": _export,
    "benchmark": _benchmark,
}
_EXTRA_OF = {
    "torch": "train",
    "transformers": "train",
    "onnx": "train",
    "pyarrow": "train",
    "sherpa_onnx": "bench",
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout):  # Windows consoles do not default to UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        _COMMANDS[args.command](args)
    except ModuleNotFoundError as exc:
        extra = _EXTRA_OF.get((exc.name or "").partition(".")[0])
        if extra is None:
            raise
        print(f"error: this needs: pip install 'recap-punct[{extra}]'", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
