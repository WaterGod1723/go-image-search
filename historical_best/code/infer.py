#!/usr/bin/env python3
"""Command-line retrieval with the historical best icon model.

Example:
    python3 code/infer.py \
      --gallery /path/to/clean_icons \
      --query /path/to/query.png \
      --topk 5
"""

import argparse
import json
from pathlib import Path

from pipeline import Pipeline, iter_image_files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gallery", required=True, help="directory of clean gallery icons")
    p.add_argument("--query", required=True, help="query image, or directory of query images")
    p.add_argument("--weights", default=None, help="weights directory (default: sibling ../weights)")
    p.add_argument("--topk", type=int, default=5, help="final results per query")
    p.add_argument("--candidates", type=int, default=100,
                   help="stage-1 candidates passed to the reranker (100 reproduces the reported benchmark)")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    p.add_argument("--no-recursive", action="store_true", help="only read gallery files directly in --gallery")
    p.add_argument("--json-out", default="", help="optional JSON output path")
    args = p.parse_args()

    pipeline = Pipeline(args.weights, args.device)
    index = pipeline.build_index(args.gallery, recursive=not args.no_recursive)
    print(f"gallery={len(index['names'])} device={pipeline.device} "
          f"skipped={len(index.get('skipped', []))}", flush=True)

    qpath = Path(args.query)
    queries = iter_image_files(qpath, recursive=True) if qpath.is_dir() else [qpath]
    if not queries:
        raise SystemExit(f"no query images found: {qpath}")

    all_results = []
    for path in queries:
        rows = pipeline.search_image(path, index, topk=args.topk, candidate_topk=args.candidates)
        record = {"query": str(path), "results": rows}
        all_results.append(record)
        print(f"\n{path}")
        for row in rows:
            print(f"{row['rank']:>2}. {row['name']}  "
                  f"rerank={row['rerank_score']:.4f}  "
                  f"global={row['global_score']:.4f} (rank {row['global_rank']})")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2))
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
