"""Stream FineWeb-Edu sample-10BT into two disjoint, GPT-2 tokenized domains."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "HuggingFaceFW/fineweb-edu"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
COLUMNS = ["text", "int_score", "id"]


def batches(local):
    import pyarrow.parquet as pq

    if local:
        for path in sorted(local):
            print("Reading", path, flush=True)
            yield from pq.ParquetFile(path).iter_batches(512, columns=COLUMNS)
        return

    from huggingface_hub import HfFileSystem, hf_hub_download

    fs = HfFileSystem()
    for index in range(4):
        name = f"sample/10BT/{index:03d}_00000.parquet"
        print("Streaming", name, flush=True)
        consumed = 0
        try:
            with fs.open(f"datasets/{REPO}@{REV}/{name}", "rb", block_size=8 << 20) as f:
                for batch in pq.ParquetFile(f).iter_batches(512, columns=COLUMNS):
                    consumed += batch.num_rows
                    yield batch
        except (OSError, ValueError, RuntimeError) as exc:
            # Some proxies disable HTTP byte ranges. Only cache the current shard.
            print(f"Range read failed ({type(exc).__name__}), caching {name}", flush=True)
            path = hf_hub_download(REPO, name, repo_type="dataset", revision=REV)
            for batch in pq.ParquetFile(path).iter_batches(512, columns=COLUMNS):
                skip = min(consumed, batch.num_rows)
                consumed -= skip
                if skip < batch.num_rows:
                    yield batch.slice(skip)


def tokenize(source, enc, train, val):
    # End a document at every split, including the 1/4 validation pilot boundary.
    limit = val // 4, val, val + train
    domains = [array("H"), array("H")]
    seen_text, seen_id = set(), set()
    progress = 0
    for batch in source:
        if not set(COLUMNS).issubset(batch.schema.names):
            raise ValueError(f"FineWeb-Edu requires columns {COLUMNS}")
        pending = []
        for row in batch.to_pylist():
            score, text = row["int_score"], (row["text"] or "").strip()
            if score is None or score < 3 or not text:
                continue
            domain = int(score >= 4)
            if len(domains[domain]) >= limit[-1]:
                continue
            key = hashlib.blake2b(text.encode(), digest_size=16).digest()
            uid = row["id"]
            if key in seen_text or (uid and uid in seen_id):
                continue
            seen_text.add(key)
            if uid:
                seen_id.add(uid)
            pending.append((domain, text))
        if not pending:
            continue
        encoded = enc.encode_ordinary_batch([text for _, text in pending])
        for (domain, _), tokens in zip(pending, encoded):
            target = domains[domain]
            if len(target) >= limit[-1]:
                continue
            end = next(x for x in limit if len(target) < x)
            target.extend(tokens[:end - len(target) - 1])
            target.append(enc.eot_token)
        counts = list(map(len, domains))
        if sum(counts) >= progress or min(counts) >= limit[-1]:
            print(f"Tokens A={counts[0]:,} B={counts[1]:,} / {limit[-1]:,} each", flush=True)
            progress = sum(counts) + 1_000_000
        if min(counts) >= limit[-1]:
            return domains
    raise ValueError("Insufficient documents. Provide more FineWeb-Edu shards with --parquet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--parquet", nargs="+", type=Path, help="local FineWeb-Edu shards")
    parser.add_argument("--train-tokens", type=int, default=8_000_000)
    parser.add_argument("--val-tokens", type=int, default=262_144)
    args = parser.parse_args()
    root, train, val = args.out, args.train_tokens, args.val_tokens
    if train < 2 or val < 8 or val % 4 or array("H").itemsize != 2:
        parser.error("need train >= 2, val >= 8 divisible by 4 and a uint16 unsigned short")
    sizes = {"train.bin": train, "val.bin": val, "train_b.bin": train, "val_b.bin": val}
    source = ([str(p.resolve()) for p in sorted(args.parquet)] if args.parquet
              else f"{REPO}@{REV}/sample/10BT")
    config = dict(source=source, tokenizer="gpt2", domains=["int_score=3", "int_score>=4"],
                  tokens=sizes, dtype="uint16-le")
    marker = root / "fineweb.json"
    if marker.is_file() and json.loads(marker.read_text()) == config and all(
        (root / k).is_file() and (root / k).stat().st_size == 2 * n for k, n in sizes.items()
    ):
        print("Reusing FineWeb-Edu in", root)
        return
    if root.exists() and any(root.iterdir()):
        parser.error(f"{root} already contains other or incomplete data. Use an empty --out.")
    import tiktoken

    domains = tokenize(batches(args.parquet), tiktoken.get_encoding("gpt2"), train, val)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        for suffix, data in zip(("", "_b"), domains):
            if sys.byteorder != "little":
                data.byteswap()
            for name, part in (("val", data[:val]), ("train", data[val:])):
                with (stage / f"{name}{suffix}.bin").open("wb") as f:
                    part.tofile(f)
        (stage / marker.name).write_text(json.dumps(config, indent=2) + "\n")
        stage.replace(root)
    print("Ready", root)


if __name__ == "__main__":
    main()
