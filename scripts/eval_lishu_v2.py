"""Evaluate the deployed OCR pipeline on the full v2 manifest."""

from collections import Counter
import argparse
import csv
import hashlib
import json
from pathlib import Path

from inference.engine import InferenceEngine, DETECTOR_MODEL, CLASSIFIER_MODEL, PROJECT_ROOT
from scripts.finetune_lishu_classifier import annotations, LABELS

ROOT = Path("Sources/lishu_full_dataset_v2")


def predict(out):
    engine = InferenceEngine()
    with (ROOT / "image_text.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    refs = {r["pdf_page"]: r for r in annotations()}
    labels = {
        int(k): v
        for k, v in (
            line.split() for line in (LABELS / "rubbings.txt").read_text().splitlines()
        )
    }
    vocab = set(engine.classifier.idx_to_char.values())
    meta = {
        str(p.relative_to(PROJECT_ROOT) if p.is_absolute() else p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            DETECTOR_MODEL,
            CLASSIFIER_MODEL,
            ROOT / "image_text.csv",
            LABELS / "rubbings.txt",
        )
    }
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    (out / "vocab.txt").write_text("".join(sorted(vocab)))
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for index, row in enumerate(rows, 1):
            page = int(row["pdf_page"])
            data = (ROOT / row["image_path"]).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            ref = refs.get(page)
            if ref and (
                digest != ref["sha256"]
                or ref["original_image_path"] != row["image_path"]
            ):
                raise ValueError(f"Annotation mismatch on page {page}")
            split = ref["split"] if ref else "other"
            used = split == "train" and bool(set(labels.get(page, "")) & vocab)
            result = engine.predict(data)
            record = dict(
                **row, sha256=digest, split=split, classifier_train=used, **result
            )
            print(json.dumps(record, ensure_ascii=False), file=f, flush=True)
            if index % 50 == 0 or index == len(rows):
                print(index, len(rows), flush=True)


def distance(ref, pred, wildcard=False):
    prev = list(range(len(pred) + 1))
    for i, c in enumerate(ref, 1):
        cur = [i]
        for j, p in enumerate(pred, 1):
            cost = 0 if p == c or (wildcard and c == "□") else 1
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(group, rows):
    scored = [r for r in rows if r["reference"]]
    clean = [r for r in scored if "□" not in r["reference"]]

    def total(k, items=scored):
        return sum(r[k] for r in items)

    def ratio(a, b):
        return round(a / b, 6) if b else None

    n = total("chars")
    return dict(
        group=group,
        pages=len(rows),
        scored=len(scored),
        chars=n,
        unknown=total("unknown"),
        oov=total("oov"),
        detections=total("num_boxes"),
        no_boxes=sum(r["num_boxes"] == 0 for r in scored),
        errors=total("errors"),
        cer=ratio(total("errors"), n),
        reorder_floor=ratio(total("min_errors_after_reorder"), n),
        wildcard_cer=ratio(total("wildcard_errors"), n),
        clean_pages=len(clean),
        clean_cer=ratio(total("errors", clean), total("chars", clean)),
        exact_pages=sum(r["errors"] == 0 for r in clean),
        gt_boxes=total("gt_boxes"),
        matched=total("matched"),
        labelled=total("labelled"),
        scored_boxes=total("scored_boxes"),
        correct1=total("correct1"),
        correct5=total("correct5"),
        top1=ratio(total("correct1"), total("scored_boxes")),
        top5=ratio(total("correct5"), total("scored_boxes")),
    )


def score(out):
    from scripts.eval_lishu_boxes import matched_labels

    meta = json.loads((out / "inputs.json").read_text())
    for path, sha in meta.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Evaluation inputs changed: {path}")
    refs = {r["pdf_page"]: r for r in annotations()}
    labels = {
        int(k): v
        for k, v in (
            line.split() for line in (LABELS / "rubbings.txt").read_text().splitlines()
        )
    }
    vocab = set((out / "vocab.txt").read_text())
    train_works = {r["work_id"] for r in refs.values() if r["split"] == "train"}
    pages = []
    with (out / "predictions.jsonl").open() as f, (ROOT / "image_text.csv").open(
        encoding="utf-8-sig", newline=""
    ) as manifest:
        for line, src in zip(f, csv.DictReader(manifest), strict=True):
            row = json.loads(line)
            if any(src[k] != row[k] for k in src):
                raise ValueError("Manifest order or content mismatch")
            p = int(row["pdf_page"])
            pred = "".join(row["recognized_text"].split())
            ref = row["text"].translate(str.maketrans("", "", "（）… \n"))
            boxes = row["boxes"]
            if len(pred) != len(boxes) or len(boxes) != row["num_boxes"]:
                raise ValueError(f"Prediction length mismatch on page {p}")
            gt = refs[p]["boxes"] if p in refs else []
            truth = labels.get(p, "?" * len(gt))
            if len(gt) != len(truth):
                raise ValueError(p)
            matches = matched_labels(boxes, gt, truth) if gt else {}
            pairs = [(boxes[i], c) for i, c in matches.items() if c in vocab]
            split = row["split"]
            errors = distance(ref, pred) if ref else None
            # Even a perfect permutation cannot recover missing or misclassified characters.
            common = sum((Counter(pred) & Counter(ref)).values())
            floor = max(len(ref), len(pred)) - common

            pages.append(
                dict(
                    pdf_page=p,
                    work=row["work_name"],
                    image_path=row["image_path"],
                    split=split,
                    detector_train=split == "train",
                    classifier_train=row["classifier_train"],
                    held_out=split not in ("train", "validation"),
                    training_work=row["work_id"] in train_works,
                    chars=len(ref),
                    unknown=ref.count("□"),
                    oov=sum(c not in vocab and c != "□" for c in ref),
                    num_boxes=len(boxes),
                    errors=errors,
                    min_errors_after_reorder=floor if ref else None,
                    wildcard_errors=distance(ref, pred, True) if ref else None,
                    cer=round(errors / len(ref), 6) if ref else None,
                    gt_boxes=len(gt),
                    matched=len(matches),
                    labelled=sum(c in vocab for c in truth),
                    scored_boxes=len(pairs),
                    correct1=sum(b["top1_char"] == c for b, c in pairs),
                    correct5=sum(
                        any(v["char"] == c for v in b["topk"]) for b, c in pairs
                    ),
                    reference=ref,
                    predicted=pred,
                )
            )
    if len({r["pdf_page"] for r in pages}) != len(pages) or not refs.keys() <= {
        r["pdf_page"] for r in pages
    }:
        raise ValueError("Missing or duplicate pages")
    held = [r for r in pages if r["held_out"]]
    train = [r for r in pages if r["detector_train"]]
    if {r["sha256"] for r in refs.values()} & {
        hashlib.sha256((ROOT / r["image_path"]).read_bytes()).hexdigest()
        for r in pages
        if r["split"] == "other"
    }:
        raise ValueError("Duplicate annotated image outside defined splits")
    groups = dict(
        all=pages,
        train=train,
        both_train=[r for r in train if r["classifier_train"]],
        detector_only=[r for r in train if not r["classifier_train"]],
        validation=[r for r in pages if r["split"] == "validation"],
        held_out=held,
        held_same_work=[r for r in held if r["training_work"]],
        held_other_work=[r for r in held if not r["training_work"]],
        original_test=[r for r in held if r["split"] != "other"],
    )
    for split in ("within_work_test", "cross_work_test", "other"):
        groups[split] = [r for r in held if r["split"] == split]
    summary = [summarize(k, v) for k, v in groups.items()]
    works = [
        summarize(w, [r for r in held if r["work"] == w])
        for w in dict.fromkeys(r["work"] for r in held)
    ]
    write_csv(out / "pages.csv", pages)
    write_csv(out / "summary.csv", summary)
    for name in ("train", "validation", "held_out"):
        write_csv(out / f"{name}.csv", groups[name])
    write_csv(out / "held_by_work.csv", works)
    for r in summary:
        print(r["group"], r["pages"], r["scored"], r["cer"], r["top1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if not args.rescore:
        args.output.mkdir(parents=True, exist_ok=False)
        predict(args.output)
    score(args.output)


if __name__ == "__main__":
    main()
