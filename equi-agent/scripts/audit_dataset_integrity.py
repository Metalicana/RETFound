"""Portable, read-only integrity audit of the frozen manuscript evaluation cases.

No project pipeline imports, models, APIs, image rewriting or pickle loading.
Dependencies for run: numpy and Pillow. Prepare/preflight use the standard library.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

TASKS = {"glaucoma": "Glaucoma", "amd": "AMD", "dr": "DR"}
DEFAULT_WORK = Path("equi-agent/outputs/audits/dataset_integrity_20261126")
DEFAULT_CASES = Path("equi-agent/outputs/audits/prediction_completeness_20261126/agent_per_case.csv")
LABEL_MAPS = {
    "glaucoma": {"no": 0, "yes": 1},
    "amd": {"normal": 0, "no amd": 0, "no.amd.diagnosis": 0, "not.in.icd.table": 0,
            "early amd": 1, "early.dry": 1, "intermediate amd": 1, "intermediate.dry": 1,
            "late amd": 1, "advanced.atrophic.dry.with.subfoveal.involvement": 1,
            "advanced.atrophic.dry.without.subfoveal.involvement": 1,
            "wet.amd.active.choroidal.neovascularization": 1,
            "wet.amd.inactive.choroidal.neovascularization": 1, "wet.amd.inactive.scar": 1},
    "dr": {"no dr": 0, "no.dr.diagnosis": 0, "not.in.icd.table": 0,
           "non-vision threatening dr": 0, "mild.npdr": 0, "moderate.npdr": 0,
           "vision threatening dr": 1, "severe.npdr": 1, "pdr": 1},
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def binary(value):
    try:
        v = float(value)
        return int(v) if v in (0, 1) else None
    except (TypeError, ValueError):
        return None


def label(value, task):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    b = binary(value)
    return b if b is not None else LABEL_MAPS.get(task, {}).get(str(value).strip().lower())


def unique(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        if not value or value in result:
            raise ValueError(f"Missing/duplicate identifier: {value}")
        result[value] = row
    return result


def prepare(repo, source, out):
    if out.exists():
        raise ValueError(f"Bundle already exists; refusing to replace: {out}")
    hashes = {}

    def read(relative):
        path = repo / relative
        hashes[str(relative)] = sha256(path)
        return read_csv(path)

    cases = read(source)
    unique(cases, lambda r: (r["task"], r["case_id"]))
    metadata = {}
    for task, folder in TASKS.items():
        path = Path(f"OphthalmicAgent/data/{folder}/data_summary_{task}.csv")
        metadata[task] = (path, unique(read(path), lambda r: Path(r["filename"]).stem))
    path = Path("OphthalmicAgent/data_drishti/manifest.csv")
    metadata["drishti"] = (path, unique(read(path), lambda r: r["case_id"]))
    path = Path("OphthalmicAgent/data_refuge/data.csv")
    metadata["refuge"] = (path, unique(read(path), lambda r: Path(r["filename"]).stem))
    export = []
    for row in cases:
        task, key = row["task"], row["case_id"]
        path, lookup = metadata[task]
        meta = lookup.get(key, {})
        value = meta.get(task, "") if task in TASKS else meta.get("label", meta.get("Ground_Truth", ""))
        split = meta.get("use", meta.get("split", ""))
        if task == "refuge":
            split = "test" if "/test/" in meta.get("filename", "").lower() else "not_test"
        image_path = f"data/{TASKS[task]}/Test/{key}.npz" if task in TASKS else meta.get("cfp_path", meta.get("filename", ""))
        export.append(dict(task=task, case_id=key, expected_truth=row["truth"],
                           agent_status=row["status"], agent_prediction=row["prediction"],
                           agent_correct=row["correct"], source_prediction=row["source"],
                           reference_note=row.get("reference_note", ""),
                           metadata_source=str(path), metadata_present=int(bool(meta)),
                           metadata_label=value, metadata_split=split, manifest_image_path=image_path))
    counts = Counter(r["task"] for r in export)
    if counts != Counter(glaucoma=250, amd=250, dr=250, drishti=51, refuge=400):
        raise ValueError(f"Unexpected cohort sizes: {counts}")
    out.mkdir(parents=True)
    write_csv(out / "cases.csv", export)
    shutil.copyfile(__file__, out / "audit_dataset_integrity.py")
    receipt = dict(scope="1,201 frozen expected evaluation cases, all valid/invalid/absent prediction statuses",
                   source_sha256=hashes, counts=dict(counts),
                   files={name: sha256(out / name) for name in ("cases.csv", "audit_dataset_integrity.py")},
                   label_mapping_source="equi-agent/scripts/build_manifests.py:normalize_binary_label; numeric labels limited to 0/1")
    (out / "bundle.json").write_text(json.dumps(receipt, indent=2) + "\n")
    archive = out.parent / f"{out.parent.name}.tar.gz"
    with tarfile.open(archive, "x:gz") as handle:
        for path in sorted(out.iterdir()):
            handle.add(path, arcname=f"bundle/{path.name}", recursive=False)
    print(f"Prepared {len(export)} cases: {archive}")


def verify_bundle(bundle):
    receipt = json.loads((bundle / "bundle.json").read_text())
    for name, digest in receipt["files"].items():
        if name not in {"cases.csv", "audit_dataset_integrity.py"} or sha256(bundle / name) != digest:
            raise ValueError(f"Bundle fingerprint mismatch: {name}")
    if sha256(Path(__file__)) != receipt["files"]["audit_dataset_integrity.py"]:
        raise ValueError("Runner differs from frozen bundle")
    rows = read_csv(bundle / "cases.csv")
    unique(rows, lambda r: (r["task"], r["case_id"]))
    for row in rows:
        if binary(row["expected_truth"]) is None or Path(row["case_id"]).name != row["case_id"]:
            raise ValueError(f"Invalid frozen case: {row}")
    if dict(Counter(r["task"] for r in rows)) != receipt["counts"]:
        raise ValueError("Frozen cohort counts changed")
    return rows, receipt


def resolve_path(row, roots):
    task, key = row["task"], row["case_id"]
    if task in TASKS:
        return roots["fairvision"] / TASKS[task] / "Test" / f"{key}.npz"
    parts = Path(row["manifest_image_path"].replace("\\", "/")).parts
    prefix = f"data_{task}"
    if prefix not in parts:
        raise ValueError(f"External manifest path lacks {prefix}: {row['manifest_image_path']}")
    relative = Path(*parts[parts.index(prefix) + 1:])
    if relative.is_absolute() or ".." in relative.parts or relative.stem != key:
        raise ValueError(f"Unsafe or mismatched case path: {relative}")
    if task == "refuge" and roots.get("refuge_images") is not None:
        return roots["refuge_images"] / relative.name
    return roots[task] / relative


def issue(result, severity, code, detail=""):
    result["issues"].append(dict(severity=severity, code=code, detail=detail))


def array_info(array):
    import numpy as np
    stats = dict(shape=list(array.shape), dtype=str(array.dtype), size=int(array.size))
    if array.dtype.kind not in "buif" or not array.size:
        return stats
    finite = np.isfinite(array)
    stats["nonfinite"] = int(array.size - np.count_nonzero(finite))
    if finite.any():
        values = array if finite.all() else array[finite]
        stats.update(minimum=float(values.min()), maximum=float(values.max()))
    return stats


def check_array(array, name, result):
    info = array_info(array)
    result["arrays"][name] = info
    if array.dtype.kind not in "buif" or not array.size:
        issue(result, "error", f"{name}_non_numeric_or_empty")
        return False
    shape_ok = array.ndim == 3 if name == "oct_bscans" else (
        array.ndim == 2 or array.ndim == 3 and array.shape[-1] in (1, 3, 4))
    if not shape_ok or any(x <= 1 for x in array.shape[:2]):
        issue(result, "error", f"{name}_unexpected_shape", str(array.shape))
    if info["nonfinite"]:
        issue(result, "error", f"{name}_nonfinite", str(info["nonfinite"]))
    if info.get("minimum") == info.get("maximum"):
        issue(result, "warning", f"{name}_constant_pixels", "QC flag, not automatic exclusion")
    return shape_ok and not info["nonfinite"]


def inspect_npz(path, row, result, max_bytes):
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if sum(m.file_size for m in members) > max_bytes:
            issue(result, "blocked", "uncompressed_size_limit", str(max_bytes))
            return
        if len({m.filename for m in members}) != len(members):
            issue(result, "error", "duplicate_archive_entries")
            return
        bad = archive.testzip()
        if bad:
            issue(result, "error", "archive_crc_failure", bad)
            return
    result["archive_crc"] = "passed"
    with np.load(path, allow_pickle=False) as arrays:
        result["npz_keys"] = arrays.files
        fingerprints = []
        for name in ("oct_bscans", "slo_fundus"):
            if name not in arrays.files:
                issue(result, "error", "missing_required_array", name)
                continue
            try:
                arr = arrays[name]
                check_array(arr, name, result)
                digest = hashlib.sha256()
                digest.update(json.dumps([name, arr.shape, str(arr.dtype)]).encode())
                digest.update(np.ascontiguousarray(arr).tobytes())
                fingerprints.append(digest.hexdigest())
                if name == "oct_bscans" and arr.ndim == 3 and arr.shape[0] > 0:
                    result["central_slice_index"] = int(arr.shape[0] // 2)
                    result["context_indices"] = np.linspace(0, arr.shape[0] - 1, 8, dtype=int).tolist()
            except (ValueError, TypeError, OSError, EOFError) as exc:
                issue(result, "error", "required_array_unreadable", f"{name}: {type(exc).__name__}: {exc}")
        if len(fingerprints) == 2:
            result["pixel_sha256"] = hashlib.sha256("|".join(fingerprints).encode()).hexdigest()
        names = {"glaucoma": ("glaucoma",), "amd": ("amd", "amd_condition"), "dr": ("dr", "dr_subtype")}[row["task"]]
        recognized = []
        for name in names:
            if name not in arrays.files:
                continue
            try:
                value = arrays[name]
                raw = value.item() if value.size == 1 else None
                mapped = label(raw, row["task"])
                result["npz_labels"][name] = dict(raw=str(raw), mapped=mapped)
                if mapped is None:
                    issue(result, "warning", "unrecognized_npz_label", name)
                else:
                    recognized.append(mapped)
                    if mapped != int(row["expected_truth"]):
                        issue(result, "error", "npz_reference_disagreement", f"{name}={raw}")
            except (ValueError, TypeError, OSError, EOFError) as exc:
                issue(result, "warning", "npz_label_unreadable_without_pickle", f"{name}: {exc}")
        result["npz_reference_verified"] = bool(recognized) and all(x == int(row["expected_truth"]) for x in recognized)
        if not recognized:
            issue(result, "warning", "npz_reference_not_verified", "No recognized safely readable label")


def inspect_image(path, result):
    import numpy as np
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        result["image_mode"] = image.mode
        pixels = np.asarray(image.convert("RGB"))
        info = array_info(pixels)
        result["arrays"]["cfp"] = info
        if min(pixels.shape[:2]) <= 1:
            issue(result, "error", "cfp_unexpected_shape", str(pixels.shape))
        if info.get("minimum") == info.get("maximum"):
            issue(result, "warning", "cfp_constant_pixels", "QC flag, not automatic exclusion")
        digest = hashlib.sha256(json.dumps(pixels.shape).encode())
        digest.update(pixels.tobytes())
        result["pixel_sha256"] = digest.hexdigest()
        result["image_decode"] = "passed"


def inspect_case(row, path, repo, max_bytes):
    result = dict(row, path=str(path), issues=[], arrays={}, npz_labels={})
    if row["metadata_present"] != "1":
        issue(result, "error", "metadata_row_missing")
    else:
        mapped = label(row["metadata_label"], row["task"])
        if mapped is None:
            issue(result, "warning", "metadata_label_unrecognized", row["metadata_label"])
        elif mapped != int(row["expected_truth"]):
            issue(result, "error", "metadata_reference_disagreement", row["metadata_label"])
        if row["metadata_split"].strip().lower() != "test":
            issue(result, "error", "not_test_in_metadata", row["metadata_split"])
    try:
        if path.is_symlink() and not path.exists():
            issue(result, "missing", "broken_symlink")
        elif not path.is_file():
            issue(result, "missing", "file_not_found_at_selected_root")
        else:
            before = path.stat()
            result["file_bytes"] = before.st_size
            result["file_sha256"] = sha256(path)
            if before.st_size == 0:
                issue(result, "error", "zero_byte_file")
            elif row["task"] in TASKS:
                inspect_npz(path, row, result, max_bytes)
            else:
                inspect_image(path, result)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                issue(result, "blocked", "file_changed_during_audit")
            legacy = repo / "OphthalmicAgent" / row["manifest_image_path"]
            if not legacy.is_file():
                issue(result, "warning", "legacy_manifest_path_unavailable", str(legacy))
    except PermissionError as exc:
        issue(result, "blocked", "permission_denied", str(exc))
    except MemoryError:
        issue(result, "blocked", "memory_limit")
    except Exception as exc:
        issue(result, "error", "decode_or_archive_error", f"{type(exc).__name__}: {exc}")
    return result


def add_duplicates(results):
    groups = defaultdict(list)
    for r in results:
        if r.get("pixel_sha256"):
            groups[(r["task"], r["pixel_sha256"])].append(r)
    duplicates = []
    for (task, digest), members in groups.items():
        if len(members) < 2:
            continue
        conflict = len({r["expected_truth"] for r in members}) > 1
        for row in members:
            issue(row, "error" if conflict else "warning", "duplicate_pixels_conflicting_labels" if conflict else "duplicate_pixels",
                  ",".join(r["case_id"] for r in members))
        duplicates.append(dict(task=task, pixel_sha256=digest, case_ids=",".join(r["case_id"] for r in members), conflicting_labels=conflict))
    return duplicates


def status(row):
    severities = {i["severity"] for i in row["issues"]}
    return next((s for s in ("missing", "blocked", "error", "warning") if s in severities), "passed")


def run(rows, roots, repo, out, receipt, bundle, max_bytes):
    import numpy as np
    import PIL
    if out.exists():
        raise ValueError(f"Use a new output directory, not: {out}")
    out.mkdir(parents=True)
    current_sources = {}
    for name, digest in receipt["source_sha256"].items():
        path = repo / name
        current_sources[name] = "not_present" if not path.is_file() else "same" if sha256(path) == digest else "CHANGED"
    metadata_changes = [k for k, v in current_sources.items() if v == "CHANGED" and k.startswith("OphthalmicAgent/data")]
    if metadata_changes:
        raise ValueError(f"Dataset metadata differs from frozen inputs; reconcile before running: {metadata_changes}")
    results = []
    with (out / "checks.jsonl").open("x", encoding="utf-8") as handle:
        for i, row in enumerate(rows, 1):
            result = inspect_case(row, resolve_path(row, roots), repo, max_bytes)
            results.append(result)
            handle.write(json.dumps(result, allow_nan=False) + "\n")
            handle.flush()
            if i % 25 == 0 or i == len(rows):
                print(f"Checked {i}/{len(rows)} cases", flush=True)
    duplicates = add_duplicates(results)
    flat = []
    for r in results:
        flat.append(dict(task=r["task"], case_id=r["case_id"], expected_truth=r["expected_truth"],
                         agent_status=r["agent_status"], agent_correct=r["agent_correct"],
                         integrity_status=status(r), path=r["path"],
                         file_bytes=r.get("file_bytes", ""), file_sha256=r.get("file_sha256", ""),
                         pixel_sha256=r.get("pixel_sha256", ""),
                         npz_reference_verified=r.get("npz_reference_verified", "not_applicable"),
                         issues=json.dumps(r["issues"]), arrays=json.dumps(r["arrays"])))
    write_csv(out / "case_integrity.csv", flat)
    write_csv(out / "issues.csv", [r for r in flat if r["integrity_status"] != "passed"], list(flat[0]))
    write_csv(out / "duplicate_pixels.csv", duplicates, ["task", "pixel_sha256", "case_ids", "conflicting_labels"])
    grouped = defaultdict(Counter)
    for r in flat:
        grouped[(r["task"], r["agent_status"])][r["integrity_status"]] += 1
    summary = [dict(task=t, agent_status=a, selected_n=sum(counts.values()),
                    **{s: counts[s] for s in ("passed", "warning", "error", "missing", "blocked")})
               for (t, a), counts in sorted(grouped.items())]
    write_csv(out / "summary.csv", summary)
    info = dict(completed=True, utc=datetime.now(timezone.utc).isoformat(), selected_n=len(rows),
                frozen_expected_n=sum(receipt["counts"].values()), roots={k: str(v) for k, v in roots.items()},
                source_verification=current_sources, runner_sha256=sha256(Path(__file__)),
                bundle_sha256=sha256(bundle / "bundle.json"), numpy=np.__version__, pillow=PIL.__version__,
                python=sys.version, platform=platform.platform(), summary=summary,
                limits="Test cohort only; no clinical grading, patient-level leakage test or historical causal attribution. No inference/API calls.")
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    lines = ["OFFLINE DATASET INTEGRITY AUDIT", f"Selected {len(rows)} of {info['frozen_expected_n']} expected cases.",
             "Missing paths are not corrupt files. Warnings are not automatic exclusions.",
             "Successful decoding does not establish clinical image quality or prove the historical file was identical.",
             "A failed integrity check does not by itself explain a historical API/parser failure.",
             "checks.jsonl contains immediate per-file checks; case_integrity.csv also includes the duplicate-pixel pass.",
             "No source file, prediction, label, prompt or model was changed.", ""]
    lines.extend(json.dumps(r, sort_keys=True) for r in summary)
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "preflight", "run"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--source-cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_WORK / "bundle")
    parser.add_argument("--output", type=Path, default=DEFAULT_WORK / "cluster_run")
    parser.add_argument("--fairvision-root", type=Path, default=Path("Datasets/FairVision"))
    parser.add_argument("--drishti-root", type=Path, default=Path("OphthalmicAgent/data_drishti"))
    parser.add_argument("--refuge-root", type=Path, default=Path("OphthalmicAgent/data_refuge"))
    parser.add_argument("--refuge-images-dir", type=Path,
                        help="Explicit directory containing T0001.jpg etc.; overrides the legacy REFUGE root layout")
    parser.add_argument("--tasks", nargs="+", choices=tuple(TASKS) + ("drishti", "refuge"))
    parser.add_argument("--max-uncompressed-mb", type=int, default=512)
    args = parser.parse_args()
    repo = args.repo_root.expanduser().resolve()
    bundle = (repo / args.bundle.expanduser()).resolve()
    if args.stage == "prepare":
        prepare(repo, args.source_cases, bundle)
        return
    rows, receipt = verify_bundle(bundle)
    rows = [r for r in rows if not args.tasks or r["task"] in args.tasks]
    roots = {k: (repo / getattr(args, f"{k}_root").expanduser()).resolve() for k in ("fairvision", "drishti", "refuge")}
    if args.refuge_images_dir is not None:
        roots["refuge_images"] = (repo / args.refuge_images_dir.expanduser()).resolve()
    if args.max_uncompressed_mb <= 0:
        parser.error("--max-uncompressed-mb must be positive")
    if args.stage == "preflight":
        print("Read-only path check; no decoding, inference or API calls.")
        for task in dict.fromkeys(r["task"] for r in rows):
            selected = [r for r in rows if r["task"] == task]
            absent = [resolve_path(r, roots) for r in selected if not resolve_path(r, roots).is_file()]
            print(f"{task}: {len(selected)-len(absent)}/{len(selected)} files present")
            for path in absent[:3]:
                print(f"  Missing at selected root: {path}")
        print("Run imports only numpy/Pillow; no project model or API modules.")
    else:
        run(rows, roots, repo, (repo / args.output.expanduser()).resolve(), receipt, bundle, args.max_uncompressed_mb * 1024**2)


if __name__ == "__main__":
    main()
