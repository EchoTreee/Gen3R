#!/usr/bin/env python3
import json
from pathlib import Path
import sys


EXP = Path(__file__).resolve().parent
METRICS = EXP / "metrics"
REPORT = EXP / "ds_report.md"

REQUIRED_VALIDATIONS = [
    METRICS / "stage1_checkpoint1687_validation.json",
    METRICS / "stage1_checkpoint500_validation.json",
]
SELECTION = METRICS / "stage1_checkpoint_selection.json"


def load_json(path, failures):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        failures.append(f"{path} is not readable JSON: {exc}")
        return None


def require(condition, message, failures):
    if not condition:
        failures.append(message)


def main():
    failures = []

    for path in REQUIRED_VALIDATIONS:
        require(path.exists(), f"missing validation metrics: {path}", failures)
        if not path.exists():
            continue
        data = load_json(path, failures)
        if data is None:
            continue
        require(data.get("checkpoint_loaded") is True, f"checkpoint not marked loaded: {path}", failures)
        require(data.get("exit_code") == 0, f"validation exit_code is not 0 in {path}: {data.get('exit_code')}", failures)
        require(data.get("validation_status") == "PASSED", f"validation_status is not PASSED in {path}: {data.get('validation_status')}", failures)
        require(data.get("validation_artifact_count", 0) > 0, f"no validation artifacts recorded in {path}", failures)
        require(bool(data.get("validation_losses")), f"validation_losses missing in {path}", failures)

    require(SELECTION.exists(), f"missing checkpoint selection metrics: {SELECTION}", failures)
    if SELECTION.exists():
        selection = load_json(SELECTION, failures)
        candidates = selection.get("candidates", []) if selection is not None else []
        require(candidates, "checkpoint selection has no candidates", failures)
        has_clean_best = False
        for candidate in candidates:
            decision = str(candidate.get("decision", "")).lower()
            exit_code = candidate.get("validation_exit_code")
            status = candidate.get("validation_status")
            if "best" in decision:
                require(exit_code == 0, f"best candidate has nonzero validation_exit_code: {candidate}", failures)
                require(status == "PASSED", f"best candidate is not PASSED: {candidate}", failures)
                if exit_code == 0 and status == "PASSED":
                    has_clean_best = True
        require(has_clean_best, "no clean PASSED best checkpoint selected", failures)

    require(REPORT.exists(), f"missing ds_report: {REPORT}", failures)
    if REPORT.exists():
        report = REPORT.read_text(encoding="utf-8")
        required_terms = [
            "checkpoint-500",
            "checkpoint-1687",
            "Stage 2",
            "validation",
        ]
        for term in required_terms:
            require(term in report, f"ds_report missing current term: {term}", failures)
        stale_phrases = [
            "Stage 2 not yet attempted",
            "checkpoint-1687 ready for Stage 2",
        ]
        for phrase in stale_phrases:
            require(phrase not in report, f"ds_report still contains stale phrase: {phrase}", failures)

    if failures:
        print("Stage 1 validation gate FAILED:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Stage 1 validation gate PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
