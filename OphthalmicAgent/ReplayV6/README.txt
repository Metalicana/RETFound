V6: OFFLINE EVIDENCE-CONTRACT PROTOTYPE
====================================

This is preparation and mechanical testing only. There is deliberately no run
stage, API client, automatic retry, inference, or training. API budget is zero.
Nothing in V1-V5 is modified or resumed. This is not a demonstrated accuracy fix.

Commands from the repository root (standard-library Python):

  python -m unittest discover -s OphthalmicAgent/tests -p 'test_glaucoma_v6_contract.py' -v
  python OphthalmicAgent/scripts/prepare_glaucoma_v6_contract.py --stage prepare
  python OphthalmicAgent/scripts/prepare_glaucoma_v6_contract.py --stage preflight

The default output is:
  equi-agent/outputs/experiments/glaucoma_v6_contract_offline_20261007/

Preparation requires the existing frozen ReplayV2/bundle.json and recovered
historical 250-case prediction CSVs under:
  equi-agent/outputs/audits/fairvision_glaucoma_case_recovery/
Use --source-bundle, --paper-root, or --out-dir for other local paths.
An existing output is never overwritten; use preflight to check it.

Selection and interpretation
----------------------------
Select ALL 41 historical agent/RETFound disagreements: 18 incorrect overrides
and 23 historical corrections. This is known-outcome-selected development data,
not a new test set. All 41 currently have cached reports. Missing evidence would
be retained as ineligible, never assigned a negative label.

Reference labels and historical outcomes exist only in the evaluation section
and evaluation_NOT_FOR_MODEL.csv. Model-facing review_inputs/*.json contain
neither outcome group nor patient identifier, model score, old diagnosis,
counterfactual vote, CDR tool value, or patient narrative. Final inputs add only
the qualified review, RETFound score/unchanged 0.5 decision, and reliability.
Never submit the entire bundle as an inference request.

The cohort is matched to both historical CSVs. Cached rounded RF percentages
must agree with the paired baseline within rounding, and threshold labels must
match exactly. Original inputs and runtime hashes are frozen. Preflight rebuilds
the packet from sources and checks the frozen bundle and exported packets.

Implemented protections
-----------------------
- Explicit anchor prediction and threshold; disagreement is computed, not
  determined by free-text claims about a score being mildly supportive.
- Source-linked finding states and feature-specific visibility. Tentative or
  unassessable findings cannot supply decisive evidence in either direction;
  absence requires adequate visibility of the particular feature.
- V4's full source lines and protected limitation IDs are retained. Final use
  must match each reviewed state and direction, with the review hash unchanged.
- An override requires at least one eligible, directionally matching cited
  finding. Both directions are allowed. An unsupported override is an INVALID
  response, not an automatic anchor/negative prediction and not a paid retry.
- Unverified CDR tool values are withheld rather than accompanied by a warning.
  Raw values remain in the original V2 audit artifacts, not new diagnostic data.
- Patient demographic narrative and previous diagnostic/ablation outputs are
  withheld. Reliability is passed as context, not certified calibration.
- Report quality is scoped to its described views. The classifier's other
  sampled inputs are not declared good or bad by that report.
- New response receipts must be complete, non-refused, plain-text responses;
  truncated or malformed responses are rejected without prediction imputation.

Limits and deliberate choices
-----------------------------
This is a new conservative evidence-use policy, not a claim that uncertain
findings have zero clinical information. It restricts their role in overriding
the anchor for this candidate protocol. It has not been tested for accuracy.
Requiring a single eligible finding is a necessary mechanical condition, NOT
sufficient proof that an override is medically or statistically justified.
No new disease threshold is fitted to these cases.

The qualification review itself can be wrong: schema checks cannot establish
anatomical truth, source entailment, accurate visibility, or faithful free-text
reasoning. In particular, a model may misclassify an uncertain source statement
as observed. Protected lexical limitation IDs help retain text; they are not a
semantic truth detector. New classifier predictions, images, corrected framing,
or verified masks are not synthesized from these historical reports.

Historical specialist completion receipts remain unknown. Input packets say
unverified, rather than claiming those reports were complete. This conservative
cached-report prototype requires clinician review for every final output; that
is a protocol flag, not demonstrated clinical safety or an assessed review rate.
The recipe does not turn known-incomplete reports into completed observations.

Tests use synthetic reviews and decisions only; these are never written as
actual predictions. The real-case checks cover packet construction, isolation,
alignment, and no silent fallback for all 41 cases. They do NOT demonstrate that
the 18 errors are repaired or the 23 corrections preserved by a language model.
evaluation_NOT_FOR_MODEL.csv leaves every v6_prediction empty.

Before a paid experiment: independently review this policy and source evidence,
freeze a bounded execution protocol with a current attempt ledger, and obtain
separate approval. Keep these cases exploratory. A full-cohort improvement claim
requires separate evaluation; no F1 or significance is computed by this tool.
