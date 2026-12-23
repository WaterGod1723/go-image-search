"""Evaluate a saved student checkpoint against the teacher on a split."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_student import get_canon, load_teacher, evaluate, embed_all
from query_student import load_student

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="distill/work")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="distill/work/student_distill.pt")
    args = ap.parse_args()
    root = Path("/Users/pyj/code/go/go-image-search")
    work = Path(args.work)
    if not work.is_absolute():
        work = root / work
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_student(str(root / args.ckpt if not os.path.isabs(args.ckpt) else args.ckpt), dev)
    canon = get_canon(work / args.split)
    res = evaluate(model, args.split, canon, dev, work_dir=work)
    rows = [json.loads(l) for l in open(work / args.split / "teacher.jsonl")]
    n = len(rows)
    t1 = sum(1 for r in rows if r.get("target_rank") == 1)
    t5 = sum(1 for r in rows if r.get("target_rank", -1) > 0 and r["target_rank"] <= 5)
    summary = {
        "split": args.split, "queries": res["n"],
        "teacher_top1": t1 / n, "teacher_top5": t5 / n,
        "student_top1": res["top1"], "student_top5": res["top5"],
        "student_teacher_top1_agreement": res["teacher_top1_agree"],
    }
    # per-type breakdown if manifest has type field
    manifest = json.load(open(work / args.split / "queries" / "manifest.json"))
    if manifest and "type" in manifest[0]:
        from student_model import StudentEncoder
        import torch.nn.functional as F
        gemb = embed_all(model, canon["gallery_x"].float(), dev)
        qemb = embed_all(model, canon["query_x"].float(), dev)
        gidx = {g: i for i, g in enumerate(canon["gallery_ids"])}
        rows_by = {os.path.basename(r["file"]): r for r in rows}
        per = {}
        for i, m in enumerate(manifest):
            t = m.get("type", "unknown")
            per.setdefault(t, {"n": 0, "s1": 0, "s5": 0, "t1": 0, "t5": 0})
            per[t]["n"] += 1
            sim = qemb[i] @ gemb.t()
            order = torch.argsort(sim, descending=True)
            ti = gidx.get(canon["targets"][i], -1)
            per[t]["s1"] += int(order[0].item() == ti)
            per[t]["s5"] += int(ti in order[:5].tolist())
            r = rows_by.get(m["image"])
            if r:
                per[t]["t1"] += int(r.get("target_rank") == 1)
                per[t]["t5"] += int(0 < r.get("target_rank", -1) <= 5)
        summary["per_type"] = {
            t: {"n": v["n"], "teacher_top1": v["t1"] / v["n"], "teacher_top5": v["t5"] / v["n"],
                "student_top1": v["s1"] / v["n"], "student_top5": v["s5"] / v["n"]}
            for t, v in sorted(per.items())}
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
