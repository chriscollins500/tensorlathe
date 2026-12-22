"""Compare format-compatible grid fits on real local sources, with prior workflow evidence beside them."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eng"))
import study_process

sys.path.pop(0)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def local_source(raw):
    path = Path(raw)
    if not path.is_absolute() or str(path).startswith(("\\\\", "//")) or not path.is_file():
        return None
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return None
    return path


def sources_and_evidence(matrix_path, more):
    matrix = read(matrix_path)
    root = matrix_path.parent.resolve()
    sources = {}
    history = []
    for model in matrix["models"]:
        history.append({"model_class": model["name"], "cases": model["cases"]})
        for case in model["cases"]:
            receipt_path = (root / case["export"]).resolve()
            if not receipt_path.is_relative_to(root):
                raise ValueError("A coverage receipt leaves the evidence directory.")
            receipt = read(receipt_path)
            source = local_source(receipt["source"])
            if source:
                label = sources.setdefault(source, set())
                label.add(model["name"])
    for label, raw in more:
        source = local_source(raw)
        if source is None:
            raise ValueError(f"Supplemental source {label} is not an ordinary local checkpoint.")
        sources.setdefault(source, set()).add(label)
    return sources, history


def review(cli, source, labels, probes, context, path):
    info = source.stat()
    stamp = {"source": str(source), "bytes": info.st_size, "modified_ns": info.st_mtime_ns,
             "cli_sha256": context, "probes_per_recipe": probes}
    if path.is_file():
        saved = read(path)
        if saved.get("stamp") == stamp and "recipes" in saved:
            return saved
    try:
        job = study_process.run([str(cli), "review-tuning", str(source), "--probes", str(probes)], text=True,
                             encoding="utf-8", errors="replace", capture_output=True, timeout=360, check=False)
        if job.returncode:
            result = {"failure": job.stderr.strip()[-2000:]}
        else:
            result = json.loads(job.stdout)
    except study_process.TimeoutExpired:
        result = {"failure": "The source exceeded the six-minute numerical review budget."}
    row = {"stamp": stamp, "model_classes": sorted(labels), **result}
    write(path, row)
    return row


def totals(rows):
    recipes = {}
    for model in rows:
        for check in model.get("recipes", []):
            name = check["format"]
            entry = recipes.setdefault(name, {"outcomes": {}, "probes": 0, "improved": 0, "tied": 0, "regressed": 0})
            status = check["outcome"]
            entry["outcomes"][status] = entry["outcomes"].get(status, 0) + 1
            for probe in check["probes"]:
                entry["probes"] += 1
                old, new = probe["tunedRelativeRmse"], probe["adaptiveRelativeRmse"]
                result = "improved" if new < old - 1e-8 else "regressed" if new > old + 1e-8 else "tied"
                entry[result] += 1
    return recipes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", action="append", nargs=2, default=[], metavar=("LABEL", "CHECKPOINT"))
    parser.add_argument("--probes", type=int, default=2, choices=range(1, 9))
    args = parser.parse_args()
    cli = args.cli.resolve(strict=True)
    with cli.open("rb") as stream:
        context = hashlib.file_digest(stream, "sha256").hexdigest()
    sources, history = sources_and_evidence(args.matrix, args.source)
    args.out.mkdir(exist_ok=True)
    results = []
    for source, labels in sorted(sources.items(), key=lambda row: (row[0].drive.casefold() == "d:", str(row[0]).casefold())):
        name = re.sub(r"[^a-zA-Z0-9_-]", "-", source.stem)[:72]
        suffix = hashlib.sha256(os.fsencode(source)).hexdigest()[:10]
        print(f"Reviewing {', '.join(sorted(labels))}: {source.name}", flush=True)
        results.append(review(cli, source, labels, args.probes, context, args.out / (name + "-" + suffix + ".json")))
    audited = {family for row in results if "recipes" in row for family in row["model_classes"]}
    summary = {"schema": "mfc-recipe-tuning-review/v1", "scope": "held-back weight reconstruction rows",
               "cli_sha256": context, "sources_found": len(sources),
               "sources_completed": sum("recipes" in row for row in results),
               "registry_classes_with_numerical_review": len({row["model_class"] for row in history} & audited),
               "registry_classes_without_numerical_review": [row["model_class"] for row in history if row["model_class"] not in audited],
               "recipe_totals": totals(results), "prior_workflow_evidence": history, "sources": results}
    write(args.out / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("sources_found", "sources_completed", "registry_classes_with_numerical_review")}))


if __name__ == "__main__":
    main()
