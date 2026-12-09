"""Join a pinned ComfyUI registry to digest-matched conversion and generation evidence."""

import argparse
import json
from pathlib import Path
import re


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-fA-F0-9]{64}", value) is None:
        raise ValueError("A coverage claim needs a recorded SHA-256.")
    return value.lower()


def source_digest(export):
    [source] = [value for value in export["sources"] if value["file"] == export["source"]]
    return digest(source["sha256"])


def evidence_path(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Evidence references must stay in the bundle's directory.")
    return path


def check_case(root, case):
    export = read(evidence_path(root, case["export"]))
    if export.get("formatVerified") is not True:
        raise ValueError(f"The export did not verify: {case['export']}.")
    source = source_digest(export)
    artifact = digest(export["artifactSha256"])
    result = {"variant": case["variant"], "target": export["target"], "source_sha256": source,
              "artifact_sha256": artifact, "output_bytes": export["outputBytes"], "export": case["export"],
              "result": "export_verified"}
    if "loader" in case:
        loaded = read(evidence_path(root, case["loader"]))
        artifact_rows = loaded.get("artifacts", [loaded])
        if not any(digest(row.get("artifact_sha256", row.get("sha256"))) == artifact for row in artifact_rows):
            raise ValueError(f"The loader checked a different artifact: {case['loader']}.")
        result.update(result="loader_verified", loader=case["loader"])
    if "workflow" in case:
        run = read(evidence_path(root, case["workflow"]))
        run = run.get("runtimeEvidence") or run
        compared = run if "stage" not in case else run["stages"][case["stage"]]
        if digest(compared["source_sha256"]) != source or digest(compared["artifact_sha256"]) != artifact:
            raise ValueError(f"The workflow did not compare the recorded source and export: {case['workflow']}.")
        if not isinstance(run.get("qualified"), bool) or {row["split"] for row in run["cases"]} != {"calibration", "holdout"}:
            raise ValueError(f"Missing matched calibration and holdout rows: {case['workflow']}.")
        result.update(result="fidelity_passed" if run["qualified"] else "fidelity_exceeded",
                      workflow=case["workflow"], runtime=run["runtime"], runtime_version=run["comfyui"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("registry", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    registry = read(args.registry)
    rows = {entry["name"]: {**entry, "cases": []} for entry in registry["models"]}
    if len(rows) != len(registry["models"]):
        raise ValueError("Duplicate class in the registry.")
    root = args.cases.resolve(strict=True).parent
    for case in read(args.cases):
        rows[case["model_class"]]["cases"].append(check_case(root, case))
    models = list(rows.values())
    result = {"schema": "model-format-converter/comfy-coverage/v1", "comfyui": registry["comfyVersion"],
              "registry_classes": len(models), "with_export_evidence": sum(bool(row["cases"]) for row in models),
              "with_passing_workflow": sum(any(case["result"] == "fidelity_passed" for case in row["cases"]) for row in models),
              "models": models}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "models"}))


if __name__ == "__main__":
    main()
