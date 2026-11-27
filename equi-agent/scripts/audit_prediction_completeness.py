"""Audit saved response completeness and matched metrics without inference.

The earlier audit's source column is an inventory, not a source of new metrics.
Original predictions, unknown failure causes and missing responses stay intact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from audit_manuscript_result_gaps import binary, metrics

ROOT = Path(__file__).resolve().parents[2]
PRIOR = Path("equi-agent/outputs/audits/manuscript_20_questions_20261005")
RECOVERY = Path("equi-agent/outputs/audits/fairvision_glaucoma_case_recovery")
OUTPUT = Path("equi-agent/outputs/audits/prediction_completeness_20261126")
PRED = {"glaucoma": "Pred_GL", "amd": "Pred_AMD", "dr": "Pred_DR"}
METRIC_FIELDS = ("n", "positive", "negative", "tp", "tn", "fp", "fn",
                 "f1_positive", "f1_macro", "f1_weighted", "sensitivity",
                 "specificity", "balanced_accuracy", "accuracy")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        # Preserve anonymous columns rather than silently losing duplicate keys.
        header = [name or f"_unnamed_{i}" for i, name in enumerate(next(reader))]
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate named columns: {path}")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Ragged CSV row in {path}: {reader.line_num}")
            rows.append(dict(zip(header, row)))
        return rows


def case_id(row):
    value = next((row.get(k) for k in ("Filename", "filename", "image_id", "case_id", "Patient_ID")
                  if row.get(k)), "")
    return Path(value.replace("\\", "/")).stem


def index(rows):
    result = {}
    for row in rows:
        key = case_id(row)
        if not key or key in result:
            raise ValueError(f"Missing or duplicate case ID: {key!r}")
        result[key] = row
    return result


def align(expected, rows, prediction_field, source, allow_missing_truth=()):
    lookup = index(rows)
    result = {}
    for key, truth in sorted(expected.items()):
        if truth not in (0, 1):
            raise ValueError(f"Invalid reference: {key}")
        row = lookup.get(key)
        raw_truth = next((row[k] for k in ("Ground_Truth", "y_true") if k in row), "") if row else ""
        source_truth = binary(raw_truth)
        if row is not None:
            if prediction_field not in row:
                raise ValueError(f"Missing prediction column: {source}: {prediction_field}")
            if source_truth is not None and source_truth != truth:
                raise ValueError(f"Conflicting reference: {source}: {key}")
            if source_truth is None and key not in allow_missing_truth:
                raise ValueError(f"Unexplained missing source reference: {source}: {key}")
        raw_prediction = row.get(prediction_field, "") if row else ""
        prediction = binary(raw_prediction)
        status = "absent_row" if row is None else "valid" if prediction is not None else "invalid_prediction"
        error = " | ".join(f"{k}: {row[k]}" for k in ("Error", "error", "error_message")
                           if row and row.get(k))
        result[key] = dict(
            case_id=key, truth=truth, raw_source_truth=raw_truth,
            source_truth_missing=int(row is not None and source_truth is None),
            raw_prediction=raw_prediction, prediction=prediction, status=status,
            correct=int(prediction == truth) if prediction is not None else None,
            error=error, cause="not_applicable" if status == "valid" else "NOT ESTABLISHED",
            source=source,
        )
    return result


def score(rows):
    valid = [r for r in rows if r["prediction"] is not None]
    if not valid:
        return {k: 0 if k == "n" else None for k in METRIC_FIELDS}
    result = metrics(valid)
    result["accuracy"] = (result["tp"] + result["tn"]) / result["n"]
    return result


def paired_metrics(agent, baseline):
    keys = sorted(k for k in agent if agent[k]["prediction"] is not None
                  and baseline[k]["prediction"] is not None)
    a, b = score([agent[k] for k in keys]), score([baseline[k] for k in keys])
    return dict(matched_n=len(keys),
                **{f"agent_{k}": v for k, v in a.items()},
                **{f"baseline_{k}": v for k, v in b.items()})


def rounded_f1_check():
    below, above, matches = Fraction(0), Fraction(1), 0
    low, high = Fraction(8855, 10000), Fraction(8865, 10000)
    for tp in range(126):
        for tn in range(126):
            errors = 250 - tp - tn
            macro = (Fraction(2 * tp, 2 * tp + errors) + Fraction(2 * tn, 2 * tn + errors)) / 2
            matches += low <= macro < high
            if macro < low:
                below = max(below, macro)
            if macro >= high:
                above = min(above, macro)
    return dict(
        contract="250 cases, exactly 125/125, unweighted observations, binary predictions, macro or support-weighted F1",
        enumerated_confusion_matrices=126 * 126,
        matrices_rounding_to_0_886_at_three_decimals=matches,
        nearest_below=float(below), nearest_above=float(above),
        balanced_positive_f1_counterexample=dict(tp=113, tn=108, fp=17, fn=12, f1_positive=226 / 255),
        unbalanced_macro_f1_counterexample=dict(tp=9, tn=236, fp=5, fn=0,
                                               f1_macro=float((Fraction(18, 23) + Fraction(472, 477)) / 2)),
        interpretation="The blanket impossibility claim is false. Even the restricted result does not identify a cause; saved rows establish the actual denominator.",
    )


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing a headerless export: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new/empty output directory; existing audit evidence will not be overwritten")
    sources = {}

    def record(path):
        path = root / path
        name = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def read(path):
        return read_csv(record(path))

    expected, reference_sources = {}, {}
    manifest = read(RECOVERY / "manifest_recovered.csv")
    for task in PRED:
        selected = index([r for r in manifest if r["Task_Folder"].lower() == task])
        expected[task] = {k: binary(r["Ground_Truth"]) for k, r in selected.items()}
        reference_sources[task] = str(RECOVERY / "manifest_recovered.csv")
        if len(selected) != 250:
            raise ValueError(f"Unexpected locked cohort size: {task}: {len(selected)}")

    specs = []
    prior = read(PRIOR / "fairvision_metrics.csv")
    for row in prior:
        task, method, source = row["task"], row["method"], row["source"]
        if method == "RetinAgent" and task == "glaucoma":
            source = "OphthalmicAgent/results/fairvision/fairvision_glaucoma_agentic.csv"
        field = PRED[task] if method in ("RetinAgent", "GPT-5.1", "GPT-5.6-luna", "Claude Haiku 4.5") else (
            ("Prediction" if task == "glaucoma" else PRED[task]) if method in ("RETFound", "MIRAGE") else "y_pred")
        specs.append((task, method, source, field))
    for task in ("drishti", "refuge"):
        folder = Path("OphthalmicAgent/results") / task
        prefix = "drishti" if task == "drishti" else "refuge_test"
        source = folder / f"{prefix}_retfound_cfp_predictions.csv"
        expected[task] = {k: binary(r["Ground_Truth"]) for k, r in index(read(source)).items()}
        reference_sources[task] = str(source)
        if len(expected[task]) != (51 if task == "drishti" else 400):
            raise ValueError(f"Unexpected external cohort size: {task}")
        agent = folder / f"{task}_test_agentic_cfp_predictions.csv"
        specs.extend([(task, "RetinAgent", str(agent), "Pred_GL"),
                      (task, "RETFound", str(source), "Pred_GL")])
        for slug, method in (("gpt51", "GPT-5.1"), ("gpt56", "GPT-5.6-luna"), ("claude", "Claude Haiku 4.5")):
            specs.append((task, method, str(folder / f"{prefix}_{slug}_baseline_predictions.csv"), "Pred_GL"))

    aligned, method_summary = defaultdict(dict), []
    for task, method, source, field in specs:
        raw = read(Path(source))
        rows = align(expected[task], raw, field, source,
                     allow_missing_truth=("data_07199",) if task == "glaucoma" else ())
        if method in aligned[task]:
            raise ValueError(f"Duplicate method: {task}/{method}")
        aligned[task][method] = rows
        counts = Counter(r["status"] for r in rows.values())
        scored = score(list(rows.values()))
        raw_pairs = [r for r in rows.values() if not r["source_truth_missing"]]
        source_only = score(raw_pairs)
        method_summary.append(dict(
            task=task, method=method, expected_n=len(expected[task]), source_rows=len(raw),
            source_rows_outside_cohort=len(set(index(raw)) - set(expected[task])),
            present_rows=len(expected[task]) - counts["absent_row"],
            invalid_predictions=counts["invalid_prediction"], absent_rows=counts["absent_row"],
            missing_source_truth=sum(r["source_truth_missing"] for r in rows.values()),
            source_only_valid_pairs=source_only["n"], source_only_f1_macro=source_only["f1_macro"],
            valid_response_coverage=counts["valid"] / len(expected[task]),
            correct_recorded_predictions_per_expected_case=(scored["tp"] + scored["tn"]) / len(expected[task]) if scored["n"] else 0,
            **scored, source=source, reference_source=reference_sources[task],
        ))

    trace_index = defaultdict(lambda: defaultdict(Counter))
    for task, paths in {
        "glaucoma": ["OphthalmicAgent/outputs/counterfactual/glaucoma_counterfactual_traces.jsonl"],
        "drishti": ["OphthalmicAgent/outputs/drishti_cfp/counterfactual_traces.jsonl",
                    "OphthalmicAgent/outputs/drishti_cfp/test_counterfactual_traces.jsonl"],
        "refuge": ["OphthalmicAgent/outputs/refuge_cfp/counterfactual_traces.jsonl"],
    }.items():
        for path in paths:
            with record(Path(path)).open() as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        trace_index[task][case_id(row)][path] += 1

    per_case, failures, baseline_coverage, matched, intersections = [], [], [], [], []
    for task, methods in aligned.items():
        agent = methods["RetinAgent"]
        baselines = {k: v for k, v in methods.items() if k != "RetinAgent"}
        common = sorted(k for k in agent if all(rows[k]["prediction"] is not None for rows in methods.values()))
        for method, rows in methods.items():
            intersections.append(dict(task=task, method=method, expected_n=len(agent),
                                      scope="all-method valid-response intersection; response-selected if incomplete",
                                      **score([rows[k] for k in common])))
        for key, row in agent.items():
            traces = trace_index[task].get(key, {})
            export = dict(task=task, **row, reference_source=reference_sources[task],
                          baseline_methods=len(baselines),
                          baselines_with_valid_prediction=sum(b[key]["prediction"] is not None for b in baselines.values()),
                          upstream_trace_rows=sum(traces.values()),
                          upstream_trace_sources="; ".join(sorted(traces)),
                          trace_attribution="No canonical final-run binding established" if traces else "No trace in inspected canonical-task paths",
                          reference_note="Summary-recovered reference; original NPZ not independently verified" if task == "glaucoma" and key == "data_07199" else "")
            per_case.append(export)
            if row["status"] != "valid":
                failures.append(export)
                for method, baseline in baselines.items():
                    baseline_coverage.append(dict(task=task, case_id=key, truth=row["truth"],
                                                  agent_status=row["status"], method=method,
                                                  baseline_prediction=baseline[key]["prediction"],
                                                  baseline_status=baseline[key]["status"],
                                                  baseline_correct=baseline[key]["correct"],
                                                  source=baseline[key]["source"]))
        for method, baseline in baselines.items():
            failed_keys = [k for k, r in agent.items() if r["prediction"] is None]
            matched.append(dict(task=task, baseline=method, expected_n=len(agent),
                                scope="paired valid-response intersection; not full cohort when incomplete",
                                agent_unavailable=len(failed_keys),
                                baseline_valid_on_agent_unavailable=sum(baseline[k]["prediction"] is not None for k in failed_keys),
                                baseline_correct_on_agent_unavailable=sum(baseline[k]["correct"] == 1 for k in failed_keys),
                                **paired_metrics(agent, baseline)))

    # Regression check against previous saved summaries, never copy those metrics.
    for old in prior:
        current = next(r for r in method_summary if (r["task"], r["method"]) == (old["task"], old["method"]))
        for field in ("n", "tp", "tn", "fp", "fn", "f1_macro", "f1_weighted"):
            if abs(float(current[field]) - float(old[field])) > 1e-12:
                raise ValueError(f"Prior-summary discrepancy: {old['task']}/{old['method']}/{field}")

    for path in (Path(__file__).relative_to(ROOT), Path("equi-agent/scripts/audit_manuscript_result_gaps.py"),
                 RECOVERY / "recovery_report.md", Path("OphthalmicAgent/calculate_csv_metrics.py"),
                 *(Path(f"OphthalmicAgent/evaluate_fairvision_{t}_agentic.py") for t in PRED),
                 Path("OphthalmicAgent/evaluate_drishti_agentic_cfp.py"),
                 Path("OphthalmicAgent/evaluate_refuge_agentic_cfp.py")):
        record(path)

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("agent_per_case.csv", per_case), ("agent_unavailable_cases.csv", failures),
                       ("baseline_coverage_on_agent_unavailable.csv", baseline_coverage),
                       ("method_completeness.csv", method_summary), ("matched_pair_metrics.csv", matched),
                       ("all_method_intersection_metrics.csv", intersections)):
        write_csv(out / name, rows)
    check = rounded_f1_check()
    (out / "f1_reachability.json").write_text(json.dumps(check, indent=2) + "\n")
    report = build_report(method_summary, matched, failures, check)
    (out / "report.txt").write_text(report, encoding="utf-8")
    provenance = dict(scope="Saved artifacts only; no inference, API calls, image exclusions or imputed predictions",
                      source_sha256=sources,
                      output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file()})
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(report)


def build_report(summary, matched, failures, check):
    lines = ["SAVED-PREDICTION COMPLETENESS AUDIT - 2026-11-26", "",
             "Verdict: the completeness concern is supported; the proposed failure causes",
             "and retrospective Methods sentence are NOT established by saved evidence.", "",
             "Task       Expected Present Valid Invalid Absent  Macro-F1 Weighted-F1 Correct/expected"]
    for r in summary:
        if r["method"] == "RetinAgent":
            lines.append(f"{r['task']:10s} {r['expected_n']:8d} {r['present_rows']:7d} {r['n']:5d} "
                         f"{r['invalid_predictions']:7d} {r['absent_rows']:6d} {r['f1_macro']:9.6f} "
                         f"{r['f1_weighted']:11.6f} {r['correct_recorded_predictions_per_expected_case']:16.6f}")
    lines += ["", "F1 above is conditional on valid saved responses. Correct/expected is recorded",
              "successful predictions divided by the expected cohort, not an imputed binary",
              "F1 or proof that absent cases were attempted. No unavailable output is replaced.", "",
              "1. CASE COMPLETENESS AND BASELINE COVERAGE",
              "Glaucoma has 250 binary agent outputs, but its raw CSV has one unknown reference",
              "(data_07199). The table uses the prior dataset-summary recovery, not a prediction",
              "as a label. Its original NPZ is not independently verified. Raw valid pairs: 249.",
              "DR has 250 valid agent outputs and references. Neither has AMD's output gap.",
              "AMD: 40 invalid outputs (11 positive, 29 negative references).",
              "Drishti: drishtiGS_051, drishtiGS_063, drishtiGS_072, drishtiGS_100;",
              "two positive and two negative references. REFUGE2: 23 invalid outputs (all",
              "negative references) plus 170 absent rows, T0231-T0400 (21 positive/149 negative)."]
    for task in ("amd", "drishti", "refuge"):
        pairs = [r for r in matched if r["task"] == task]
        all_covered = all(r["baseline_valid_on_agent_unavailable"] == r["agent_unavailable"] for r in pairs)
        lines.append(f"{task}: {len(pairs)} saved baseline methods; every unavailable agent case has a baseline prediction in every method: {all_covered}.")
    lines += ["Glaucoma MIRAGE separately lacks data_07199 (249 predictions). Its paired",
              "comparison uses 249; other glaucoma paired comparisons use 250 recovered-label",
              "cases. AMD, DR, Drishti and REFUGE2 paired intersections use 210, 250, 47 and",
              "207 respectively. Shared rows remove unequal denominators, not response-selection",
              "bias. Per-pair and all-method intersections are exported separately.", "",
              "2. FAILURE CAUSES: UNKNOWN, NOT CORRUPT BY DEFAULT",
              "Canonical FairVision CSVs contain no Error or raw-response column. Their current",
              "evaluators write -1 for both parse failures and caught exceptions, logging exception",
              "details to stdout. Thus -1 cannot distinguish image, API, timeout or parser errors.",
              "Drishti's four invalid rows and REFUGE2's 23 have blank saved intermediate fields",
              "and no saved Error value. This is consistent with an exception branch in current",
              "source, but neither identifies its cause nor proves historical execution settings.",
              "Current Drishti code saves Error/response fields absent from the historical CSV.",
              "REFUGE2's contiguous absent suffix establishes an incomplete saved artifact, not",
              "170 diagnosed API failures. Interruption, export truncation and other causes remain",
              "unresolved. No source image corruption was established by this audit.",
              "Other saved counterfactual caches include all four invalid Drishti cases and all",
              "193 unavailable REFUGE2 cases, including the absent suffix. These are upstream",
              "stage records without canonical final-run binding, NOT recovered final predictions.",
              "The separate Drishti test counterfactual cache does not include the four invalid IDs.",
              "Later *_new.csv runs and V2-V6 replays are not substitutes for missing canonical outputs.", "",
              "3. THE .886 ARITHMETIC CLAIM NEEDS QUALIFICATION",
              f"Enumerated {check['enumerated_confusion_matrices']} confusion matrices with 125/125 references:",
              f"{check['matrices_rounding_to_0_886_at_three_decimals']} macro/weighted F1 scores round to .886 at three decimals.",
              f"Nearest values straddling that rounding interval: {check['nearest_below']:.9f}, {check['nearest_above']:.9f}.",
              "But 250 alone is insufficient. TP=113,TN=108,FP=17,FN=12 gives positive-class",
              "F1=.886275 on a balanced 250. TP=9,TN=236,FP=5,FN=0 gives macro-F1=.886063",
              "on an unbalanced 250. The actual AMD weighted F1=.885797698 on 210 comes from",
              "saved rows; arithmetic alone cannot prove dropout, its cause, or model identity.", "",
              "4. AUDIT OF THE PROPOSED FIXES",
              "Corrupt image: require independent, documented integrity/QC evidence and a common",
              "eligibility rule. Do not exclude patients merely because RetinAgent failed. Baseline",
              "outputs establish coverage but do not prove every input/modality was readable.",
              "API/timeout: a bounded, consistently applied retry policy is reasonable prospectively.",
              "Log failures, attempts, prompt/model versions and new outputs. Operational failures",
              "still belong in system performance. No retry-once historical policy is certified here.",
              "Unparseable: retain an explicit invalid-output state. Do not relabel it as an actual",
              "escalation. A future fail-to-review rule is possible but is a newly defined workflow.",
              "Scoring unavailable responses as unsuccessful for correct/expected is explicit here.",
              "Do not fabricate opposite-label predictions and call their F1 observed performance.",
              "Binary confusion/F1 under a hypothetical worst-case assignment is a sensitivity",
              "analysis only. The paper must declare its missing/indeterminate-output estimand.", "",
              "5. EVIDENCE-SUPPORTED METHODS WORDING FOR THIS REANALYSIS",
              "'Saved RetinAgent outputs were available as valid binary predictions for 250/250",
              "glaucoma, 210/250 AMD, 250/250 DR, 47/51 Drishti-GS1 and 207/400 REFUGE2 cases.",
              "Forty AMD, four Drishti-GS1 and 23 REFUGE2 rows contained invalid predictions;",
              "170 REFUGE2 rows were absent. We report output coverage, valid-response metrics,",
              "and diagnostic paired comparisons restricted to the same valid-response cases,",
              "without imputing unavailable predictions. One glaucoma reference was recovered",
              "from the dataset summary; the original NPZ was not independently verified.'",
              "Do NOT write 'corrupt images were excluded' or 'retried once and otherwise scored",
              "incorrect' as past Methods without receipts showing those procedures occurred.",
              "Put expected, saved, valid, invalid and absent n in captions/supplementary tables.", "",
              "6. OUTPUTS AND VERIFICATION",
              f"agent_per_case.csv preserves all 1,201 expected agent cases; agent_unavailable_cases.csv has {len(failures)} cases.",
              "Both include task, ID, true label, prediction (blank when unavailable), raw prediction,",
              "status, saved error, unestablished cause, baseline coverage and trace presence.",
              "method_completeness.csv: 47 method/task rows recomputed from source CSVs.",
              "matched_pair_metrics.csv: 42 comparisons with both arms on identical IDs.",
              "all_method_intersection_metrics.csv: consistent all-method subsets, still response-selected.",
              "All 37 earlier FairVision summaries reproduce within 1e-12. Source/output SHA256",
              "hashes are in provenance.json. No original prediction, label, prompt or manuscript",
              "was changed. No API calls, inference, training or retries were launched.", "",
              "Reporting reference: STARD 2015 explanation, items 15-16 (indeterminate/missing results):",
              "https://pmc.ncbi.nlm.nih.gov/articles/PMC5128957/",
              "F1 definitions: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html",
              "These references support reporting/metric definitions, not attribution of local runs.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    run(ROOT, args.output.resolve())


if __name__ == "__main__":
    main()
