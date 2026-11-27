"""Offline contract tests. Synthetic decisions are not experiment predictions."""
import copy
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "OphthalmicAgent"), str(ROOT / "OphthalmicAgent/scripts")]
from ReplayV6 import evidence_contract as c
import prepare_glaucoma_v6_contract as prep


def evidence(probability=45):
    return dict(retfound_glaucoma_probability_percent=probability, demographic_reliability_trust_score=.78,
                oct_specialist_report="A feature is visible.\nFurther anatomy cannot be assessed.",
                slo_specialist_report="A feature is visible.\nPossible change; detail is limited.",
                patient_narrative="PRIVATE DEMOGRAPHICS", vertical_cup_to_disc_ratio=.987654321)


def review(e):
    data = c.review_input(e)
    return dict(source_review={s: dict(finding_ids=[data["sources"][s][0]["id"]],
                 limitation_ids=data["protected_limitation_ids"][s], interpretation="Synthetic qualified finding.")
                 for s in c.SOURCES},
                finding_states={s: [dict(source_id=data["sources"][s][0]["id"], state="observed",
                 visibility="adequate_for_finding", direction="supports_glaucoma")] for s in c.SOURCES})


def decision(data, diagnosis=1):
    return dict(review_sha256=data["review_sha256"], retfound_prediction=data["retfound"]["prediction"],
                diagnosis=diagnosis, evidence_uses=[dict(source_id=f["source_id"], state=f["state"],
                 use=f["direction"] if f["direction"] != "neutral" else "context_only")
                 for s in c.SOURCES for f in data["qualification_review"]["finding_states"][s]],
                reasoning="Synthetic contract fixture; not a clinical interpretation.",
                escalation_required=True, escalation_reason="Unverified inherited report provenance.")


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.network = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        self.network.start()
        self.addCleanup(self.network.stop)

    def test_anchor_threshold_and_score_validation(self):
        for p, label in ((0, 0), (33.14, 0), (49.999, 0), (50, 1), (67.4, 1), (100, 1)):
            self.assertEqual(c.anchor(evidence(p))["prediction"], label)
        for bad in (True, "50", None, -1, 101, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c.anchor(evidence(bad))

    def test_no_label_vote_cdr_narrative_or_demographic_input(self):
        e = evidence()
        r = review(e)
        before = (c.review_input(e), c.final_input(e, r))
        e.update(truth="SECRET", historical_prediction="SECRET", trace="SECRET", v2_prediction="SECRET",
                 patient_narrative="SECRET", vertical_cup_to_disc_ratio="SECRET", race="SECRET")
        after = (c.review_input(e), c.final_input(e, r))
        self.assertEqual(before, after)
        self.assertNotIn("SECRET", json.dumps(after))
        self.assertNotIn("PRIVATE DEMOGRAPHICS", json.dumps(after))
        self.assertNotIn("0.987654321", json.dumps(after))
        self.assertNotIn("retfound", json.dumps(after[0]).lower())
        self.assertEqual(after[1]["classifier_input_quality"], "not_assessed")

    def test_missing_reliability_not_imputed_and_invalid_values_rejected(self):
        e = evidence()
        e.pop("demographic_reliability_trust_score")
        self.assertIsNone(c.final_input(e, review(e))["reliability"]["score"])
        for bad in (True, -1, 1.01, float("nan"), "high"):
            e["demographic_reliability_trust_score"] = bad
            with self.assertRaises(ValueError):
                c.final_input(e, review(e))

    def test_supported_overrides_remain_allowed_in_both_directions(self):
        for probability, diagnosis, direction in ((20, 1, "supports_glaucoma"), (80, 0, "supports_no_glaucoma")):
            e = evidence(probability)
            r = review(e)
            for s in c.SOURCES:
                r["finding_states"][s][0]["direction"] = direction
            data = c.final_input(e, r)
            got = c.parse_final(json.dumps(decision(data, diagnosis)), data)
            self.assertEqual(got["diagnosis"], diagnosis)
            self.assertTrue(got["overrides_retfound"])

    def test_tentative_and_unassessable_cannot_be_directional(self):
        e = evidence()
        for state in ("tentatively_observed", "not_assessable"):
            r = review(e)
            f = r["finding_states"]["oct"][0]
            f.update(state=state, visibility="not_assessable" if state == "not_assessable" else "limited")
            with self.assertRaisesRegex(ValueError, "cannot be decisive"):
                c.parse_review(json.dumps(r), c.review_input(e))
            f["direction"] = "neutral"
            self.assertEqual(c.parse_review(json.dumps(r), c.review_input(e)), r)

    def test_absence_requires_adequate_visibility(self):
        e = evidence()
        r = review(e)
        f = r["finding_states"]["oct"][0]
        f.update(state="not_observed_with_adequate_visibility", direction="supports_no_glaucoma", visibility="limited")
        with self.assertRaisesRegex(ValueError, "Absence requires"):
            c.parse_review(json.dumps(r), c.review_input(e))

    def test_limited_visibility_cannot_be_decisive(self):
        e = evidence()
        r = review(e)
        r["finding_states"]["oct"][0]["visibility"] = "limited"
        with self.assertRaisesRegex(ValueError, "adequate visibility"):
            c.parse_review(json.dumps(r), c.review_input(e))

    def test_assessability_cannot_disagree(self):
        e = evidence()
        r = review(e)
        r["finding_states"]["oct"][0].update(state="not_assessable", visibility="adequate_for_finding", direction="neutral")
        with self.assertRaisesRegex(ValueError, "Inconsistent assessability"):
            c.parse_review(json.dumps(r), c.review_input(e))

    def test_review_keeps_protected_qualifications_and_source_ids(self):
        e = evidence()
        for mutation in (lambda r: r["source_review"]["oct"].update(limitation_ids=[]),
                         lambda r: r["finding_states"]["oct"][0].update(source_id="slo:000"),
                         lambda r: r["finding_states"]["oct"].append(r["finding_states"]["oct"][0]),
                         lambda r: r["finding_states"].update(oct=[])):
            r = review(e)
            mutation(r)
            with self.assertRaises(ValueError):
                c.parse_review(json.dumps(r), c.review_input(e))

    def test_final_cannot_promote_states_or_neutral_evidence(self):
        e = evidence()
        r = review(e)
        for s in c.SOURCES:
            r["finding_states"][s][0].update(state="not_assessable", visibility="not_assessable", direction="neutral")
        data = c.final_input(e, r)
        v = decision(data, 0)
        c.parse_final(json.dumps(v), data)
        v["evidence_uses"][0]["state"] = "observed"
        with self.assertRaisesRegex(ValueError, "promoted"):
            c.parse_final(json.dumps(v), data)
        v = decision(data, 0)
        v["evidence_uses"][0]["use"] = "supports_no_glaucoma"
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            c.parse_final(json.dumps(v), data)

    def test_unsupported_override_is_invalid_not_an_imputed_label(self):
        e = evidence()
        data = c.final_input(e, prep.neutral_fixture(e))
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "Unsupported override"):
                c.parse_final(json.dumps(decision(data, 1)), data)
        self.assertFalse(c.parse_final(json.dumps(decision(data, 0)), data)["overrides_retfound"])

    def test_final_binds_review_anchor_and_all_citations(self):
        e = evidence()
        data = c.final_input(e, review(e))
        for mutation in (lambda v: v.update(review_sha256="changed"),
                         lambda v: v.update(retfound_prediction=1),
                         lambda v: v.update(evidence_uses=[]),
                         lambda v: v["evidence_uses"].append(v["evidence_uses"][0]),
                         lambda v: v.update(escalation_required=False),
                         lambda v: v.update(diagnosis=True),
                         lambda v: v.update(diagnosis=-1),
                         lambda v: v.update(cdr_use="verified")):
            v = decision(data)
            mutation(v)
            with self.assertRaises(ValueError):
                c.parse_final(json.dumps(v), data)
        altered = copy.deepcopy(data)
        altered["retfound"]["decision_threshold"] = .3
        with self.assertRaisesRegex(ValueError, "Anchor changed"):
            c.parse_final(json.dumps(decision(data)), altered)

    def test_receipt_rejects_truncation_refusal_and_tools(self):
        e = evidence()
        env = dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(review(e))))])
        self.assertEqual(c.parse_receipt("review", env, c.review_input(e)), review(e))
        for mutate in (lambda v: v["choices"][0].update(finish_reason="length"),
                       lambda v: v["choices"][0]["message"].update(refusal="refused"),
                       lambda v: v["choices"][0]["message"].update(tool_calls=[{}]),
                       lambda v: v.update(choices=[])):
            v = copy.deepcopy(env)
            mutate(v)
            with self.assertRaises(ValueError):
                c.parse_receipt("review", v, c.review_input(e))

    def test_duplicate_json_keys_and_schema_extras_rejected(self):
        e = evidence()
        raw = json.dumps(review(e))
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            c.parse_review(raw[:-1] + ', "source_review": {}}', c.review_input(e))
        for stage in ("review", "final"):
            schema = c.schema(stage)["json_schema"]["schema"]
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))


@unittest.skipUnless(prep.replay.DEFAULT_BUNDLE.is_file() and prep.DEFAULT_PAPER.is_dir(),
                     "Saved local research artifacts unavailable")
class SavedCohortTests(unittest.TestCase):
    def test_all_41_packets_label_isolation_and_no_forced_agreement(self):
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")):
            b = prep.build(prep.replay.DEFAULT_BUNDLE, prep.DEFAULT_PAPER)
        self.assertEqual(len(b["cases"]), 41)
        self.assertEqual(sum(r["group"] == "historical_correction_control" for r in b["evaluation"]), 23)
        self.assertEqual(sum(r["group"] == "historical_incorrect_override" for r in b["evaluation"]), 18)
        self.assertFalse(b["api_execution_enabled"])
        self.assertEqual(b["api_budget"], 0)
        self.assertTrue(all(r["v6_prediction"] is None for r in b["evaluation"]))
        for case in b["cases"]:
            e = case["evidence"]
            data = c.final_input(e, prep.neutral_fixture(e))
            self.assertNotIn(case["case_id"], json.dumps(data))
            changed = {**e, "truth": "SECRET", "historical_prediction": "SECRET", "trace": "SECRET",
                       "patient_narrative": "SECRET", "vertical_cup_to_disc_ratio": "SECRET"}
            self.assertEqual(c.final_input(changed, prep.neutral_fixture(e)), data)
            with self.assertRaisesRegex(ValueError, "Unsupported override"):
                c.parse_final(json.dumps(decision(data, 1-data["retfound"]["prediction"])), data)

    def test_freeze_preflight_no_overwrite_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")):
            out = Path(tmp) / "v6"
            b = prep.prepare(prep.replay.DEFAULT_BUNDLE, prep.DEFAULT_PAPER, out)
            self.assertEqual(prep.preflight(prep.replay.DEFAULT_BUNDLE, prep.DEFAULT_PAPER, out), b)
            with self.assertRaisesRegex(ValueError, "Output exists"):
                prep.prepare(prep.replay.DEFAULT_BUNDLE, prep.DEFAULT_PAPER, out)
            file = next((out / "review_inputs").glob("*.json"))
            file.write_text('{}')
            with self.assertRaisesRegex(ValueError, "Review input changed"):
                prep.preflight(prep.replay.DEFAULT_BUNDLE, prep.DEFAULT_PAPER, out)


if __name__ == "__main__":
    unittest.main()
