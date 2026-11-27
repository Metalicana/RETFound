"""Prepare/check an offline V6 contract cohort. No API execution command exists."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "OphthalmicAgent"), str(ROOT / "OphthalmicAgent/scripts")]
import run_glaucoma_v2_replay as replay
from ReplayV6 import evidence_contract as contract

base = replay.base
VERSION = "glaucoma_evidence_contract_v6_offline_20261007"
DEFAULT_OUT = ROOT / "equi-agent/outputs/experiments/glaucoma_v6_contract_offline_20261007"
DEFAULT_PAPER = ROOT / "equi-agent/outputs/audits/fairvision_glaucoma_case_recovery"


def code_hashes():
    paths = [Path(__file__), Path(contract.__file__), Path(contract.v4.__file__)]
    return {**replay.code_hashes(), **{str(p.relative_to(ROOT)): base.sha(p) for p in paths}}


def unique_rows(rows, key):
    result = {r[key]: r for r in rows}
    base.require(len(result) == len(rows), f"Duplicate {key}")
    return result


def build(bundle_path, paper_root):
    sources = [bundle_path, paper_root / "agent_predictions_recovered.csv",
               paper_root / "retfound_predictions_recovered.csv"]
    hashes = {str(p.resolve()): base.sha(p) for p in sources}
    old = replay.load_bundle(bundle_path)
    agents = unique_rows(base.read_csv(sources[1]), "Filename")
    anchors = unique_rows(base.read_csv(sources[2]), "Filename")
    base.require(agents.keys() == anchors.keys() and len(agents) == 250, "Expected aligned locked 250")
    saved = {c["case_id"]: c for c in old["cases"]}
    old_eval = unique_rows(old["evaluation"], "case_id")
    cases, evaluation = [], []
    for case_id in sorted(agents):
        a, r = agents[case_id], anchors[case_id]
        truth, prediction, anchor = int(a["Ground_Truth"]), int(a["Pred_GL"]), int(r["Prediction"])
        base.require(truth == int(r["Ground_Truth"]) and all(v in (0, 1) for v in (truth, prediction, anchor)),
                     "Invalid or conflicting reference/prediction")
        base.require(float(r["Decision_Threshold"]) == .5, "Do not change baseline threshold")
        if prediction == anchor:
            continue
        probability = contract.number(float(r["Probability_Positive"]), 0, 1, "baseline probability")
        base.require(anchor == int(probability >= .5), "Baseline probability/label mismatch")
        source = saved.get(case_id)
        group = "historical_incorrect_override" if prediction != truth else "historical_correction_control"
        previous = old_eval.get(case_id)
        base.require(previous and (truth, prediction, anchor) == tuple(previous[k] for k in
                     ("truth", "historical_prediction", "retfound_prediction")), "V2/historical mismatch")
        evaluation.append(dict(case_id=case_id, reference=truth, historical_prediction=prediction,
                               retfound_prediction=anchor, group=group, eligible=source is not None,
                               v6_prediction=None))
        if source is None:
            continue
        e = source["evidence"]
        rf = contract.anchor(e)
        base.require(rf["prediction"] == anchor and abs(rf["probability_percent"] - probability*100) <= .00501,
                     "Cached RF score/label differs from paired baseline")
        # Keep labels, prior votes, patient narrative and raw CDR out of inference material.
        evidence = {k: e[k] for k in ("oct_specialist_report", "slo_specialist_report",
                    "retfound_glaucoma_probability_percent", "demographic_reliability_trust_score")}
        contract.final_input(evidence, neutral_fixture(evidence))
        cases.append(dict(case_id=case_id, evidence=evidence, review_input=contract.review_input(evidence),
                          evidence_sha256=contract.digest(evidence), source_evidence_sha256=source["evidence_sha256"]))
    base.require(Counter(r["group"] for r in evaluation) ==
                 {"historical_incorrect_override": 18, "historical_correction_control": 23},
                 "Historical disagreement cohort changed")
    base.require(hashes == {str(p.resolve()): base.sha(p) for p in sources}, "Source changed during preparation")
    value = dict(version=VERSION, source_bundle_fingerprint=old["fingerprint"], source_sha256=hashes,
                 runtime_code_sha256=code_hashes(), cases=cases, evaluation=evaluation,
                 systems=dict(review=contract.REVIEW_SYSTEM, final=contract.FINAL_SYSTEM),
                 schemas={s: contract.schema(s) for s in ("review", "final")},
                 scope="Offline error-selected contract development; no new diagnoses or accuracy estimates",
                 api_execution_enabled=False, api_budget=0)
    return {**value, "fingerprint": contract.digest(value)}


def neutral_fixture(evidence):
    """Mechanical fixture only; never store this as a real model or clinician review."""
    data = contract.review_input(evidence)
    return dict(source_review={s: dict(finding_ids=[], limitation_ids=data["protected_limitation_ids"][s],
                    interpretation="Synthetic empty-selection fixture; no clinical interpretation.") for s in contract.SOURCES},
                finding_states={s: [] for s in contract.SOURCES})


def prepare(bundle_path, paper_root, out):
    out = out.resolve()
    for source in (bundle_path.parent.resolve(), paper_root.resolve()):
        base.require(not out.is_relative_to(source) and not source.is_relative_to(out), "Use a separate output directory")
    base.require(not out.exists(), "Output exists; use preflight, never overwrite a frozen experiment")
    bundle = build(bundle_path, paper_root)
    out.mkdir(parents=True)
    base.write_json(out / "bundle.json", bundle)
    base.audit.write_csv(out / "evaluation_NOT_FOR_MODEL.csv", bundle["evaluation"])
    packets = out / "review_inputs"
    packets.mkdir()
    for case in bundle["cases"]:
        base.write_json(packets / (Path(case["case_id"]).stem + ".json"), case["review_input"])
    return bundle


def preflight(bundle_path, paper_root, out):
    bundle = json.loads((out / "bundle.json").read_text())
    base.require(bundle == build(bundle_path, paper_root), "Frozen V6 bundle, runtime or source changed")
    rows = base.read_csv(out / "evaluation_NOT_FOR_MODEL.csv")
    expected = [{k: "" if v is None else str(v) for k, v in r.items()} for r in bundle["evaluation"]]
    base.require(rows == expected, "Evaluation export changed")
    files = {Path(c["case_id"]).stem + ".json": c["review_input"] for c in bundle["cases"]}
    base.require({p.name for p in (out / "review_inputs").iterdir()} == set(files), "Unexpected review packet files")
    for name, data in files.items():
        base.require(json.loads((out / "review_inputs" / name).read_text()) == data, "Review input changed")
    return bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("prepare", "preflight"), required=True)
    p.add_argument("--source-bundle", type=Path, default=replay.DEFAULT_BUNDLE)
    p.add_argument("--paper-root", type=Path, default=DEFAULT_PAPER)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    fn = prepare if args.stage == "prepare" else preflight
    b = fn(args.source_bundle, args.paper_root, args.out_dir)
    print(json.dumps(dict(version=VERSION, selected=len(b["evaluation"]), available=len(b["cases"]),
                         groups=dict(Counter(r["group"] for r in b["evaluation"])), api_budget=0,
                         new_predictions=0, fingerprint=b["fingerprint"]), indent=2))
    print("Offline contract only. No API client, inference, retries, or accuracy claim. V1-V5 unchanged.")


if __name__ == "__main__":
    main()
