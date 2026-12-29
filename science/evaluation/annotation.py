"""按同一预测细胞集合评价原始标签、标准身份和有方向的层级关系。"""

from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
import warnings
import numpy as np
import pandas as pd
from science.annotation.reference import _name, read_ontology

MODES = ("original", "standardized", "hierarchical")
SIDES = ("prediction", "reference")
STATUS = dict(missing="Missing label", abstained="Abstained")
MISSING = dict(prediction="Missing prediction label", reference="Missing reference label")


def normalized_label(value):
    if pd.isna(value) or isinstance(value, str) and not value.strip():
        return None
    # Observation readers permit numeric categories. Keep their type distinct
    # from literal text while preserving exact string labels, including UNK.
    return value.item() if isinstance(value, np.generic) else value


def status_rows(frame, side, role, args):
    label = frame[args[side + "_label"]].astype(object).map(normalized_label).astype(object)
    label = label.where(label.notna(), None)
    missing = label.isna()
    declared = args.get(side + "_abstentions", ())
    declared = (declared,) if isinstance(declared, str) else declared
    abstained = label.isin(declared)
    if role == "label_transfer":
        for key in ("prediction_status", "status"):
            if key in frame:
                abstained |= frame[key].eq("unassigned").fillna(False)
                break
    if role == "annotation" and "annotation_status" in frame:
        inherited = frame.get("annotation_relation", pd.Series(index=frame.index, dtype=object)).isin(
            ("inherited", "parent_child_conflict")
        )
        abstained |= (
            frame["annotation_status"].isin(("unassigned", "unresolved", "ambiguous", "insufficient_evidence"))
            & ~inherited
        )
    status = args.get(side + "_status_column")
    if status:
        levels = args.get(side + "_abstention_statuses", ())
        levels = (levels,) if isinstance(levels, str) else levels
        if not levels:
            raise ValueError(f"Declare which {side} statuses indicate abstention.")
        abstained |= frame[status].isin(levels)
    result = np.select(
        [abstained.fillna(False).to_numpy(dtype=bool), missing], ["abstained", "missing"], default="labeled"
    )
    return label.tolist(), result.tolist()


def _reference(path, hierarchical):
    if path is None:
        return {}, None
    names = defaultdict(set)
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ontology = read_ontology(db) if hierarchical else None
        terms = ontology.terms.items() if ontology else db.execute("SELECT cl_id,cl_name FROM cl_terms")
        for term, name in terms:
            for label in (term, name):
                names[_name(label)].add((term, term))
        cells = {}
        for key, name, term, relation in db.execute(
            "SELECT cell_type_id,cell_type_name,cl_id,cl_relation FROM cell_types"
        ):
            identity = cells[key] = (term, term) if term and relation == "equivalent" else (key, None)
            for label in (key, name):
                names[_name(label)].add(identity)
        for alias, key in db.execute("SELECT DISTINCT original_cell_name,cell_type_id FROM marker_evidence"):
            if alias and key in cells:
                names[_name(alias)].add(cells[key])
    return {key: next(iter(values)) for key, values in names.items() if len(values) == 1}, ontology


def identity_rows(data, roles, labels, statuses, mapping, matches):

    def resolve(frame, side, mode_role):
        columns = {
            name: frame[name].astype(object).where(frame[name].notna(), None).tolist()
            for name in ("agcell_id", "cell_ontology_id", "cell_ontology_mapping")
            if name in frame
        }
        for i, (label, status) in enumerate(zip(labels[side], statuses[side])):
            if status != "labeled":
                yield (None, None, status)
                continue
            if label in mapping.get(side, {}):
                target = mapping[side][label]
                hit = matches.get(_name(target))
                yield (*hit, "researcher") if hit else (target, None, "researcher")
                continue
            if mode_role == "annotation":
                agcell = columns.get("agcell_id", ())
                term = columns.get("cell_ontology_id", ())
                relation = columns.get("cell_ontology_mapping", ())
                agcell, term, relation = (v[i] if v else None for v in (agcell, term, relation))
                if term and relation == "equivalent":
                    yield (term, term, "annotation")
                    continue
                if agcell:
                    yield (agcell, None, "annotation")
                    continue
            hit = matches.get(_name(label)) if isinstance(label, str) else None
            yield (*hit, "marker_reference") if hit else (None, None, "unresolved")

    identities = {side: list(resolve(data[side], side, roles[side])) for side in SIDES}
    local_targets = {row[0] for rows in identities.values() for row in rows if row[2] == "researcher"}
    for side, rows in identities.items():
        identities[side] = [
            (
                (label, None, "researcher_target")
                if record[2] == "unresolved" and label in local_targets
                else record
            )
            for label, record in zip(labels[side], rows)
        ]
    return identities


def relationship(prediction, reference, ontology):
    pred, p_cl, p_source = prediction
    ref, r_cl, r_source = reference
    if p_source in STATUS:
        return ("prediction_" + p_source, ())
    if r_source in STATUS:
        return ("reference_" + r_source, ())
    if pred is not None and pred == ref:
        return ("equivalent", ())
    if ontology is not None and p_cl in ontology.terms and r_cl in ontology.terms:
        if path := ontology.path(r_cl, p_cl):
            return ("broader_compatible", path)
        if path := ontology.path(p_cl, r_cl):
            return ("finer_unverified", path)
    # The published CL is_a graph has no disjointness assertion. Distinct
    # non-nested concepts remain unresolved rather than being inferred disjoint.
    return ("unresolved", ())


def comparison_keys(labels, statuses, identities=None):

    keys, display = {}, {}
    for side in SIDES:
        values = labels[side]
        records = identities[side] if identities else [(None, None, None)] * len(values)
        keys[side] = []
        for label, status, (identity, _, _) in zip(values, statuses[side], records):
            if status != "labeled":
                token = (status, side)
                title = MISSING[side] if status == "missing" else f"Abstained {side}"
            elif identity is not None:
                token, title = ("identity", identity), identity
            else:
                token, title = ("label", (type(label).__name__, str(label))), str(label)
            keys[side].append(token)
            display[token] = title
    duplicates = Counter(display.values())
    for token, name in display.items():
        if duplicates[name] > 1:
            display[token] = f"{name} ({token[0]} {token[1]})"
    return keys, display


def reference_fractions(counts):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)


def _statistics(keys, display, output, prefix=""):
    from epizoo.metrics.classification import compute_classification_metrics
    from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

    order = sorted(display, key=lambda key: (display[key], key))
    names = [display[key] for key in order]
    positions = {key: i for i, key in enumerate(order)}
    truth, prediction = ([positions[key] for key in keys[side]] for side in ("reference", "prediction"))
    indices = list(range(len(order)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=".*single label.*")
        warnings.filterwarnings("ignore", category=UserWarning, message="y_pred contains classes not in y_true")
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered.*")
        scores = compute_classification_metrics(truth, prediction)
        scores.update(
            micro_f1=f1_score(truth, prediction, average="micro", zero_division=0),
            weighted_f1=f1_score(truth, prediction, average="weighted", zero_division=0),
            balanced_accuracy=balanced_accuracy_score(truth, prediction),
        )
        counts = confusion_matrix(truth, prediction, labels=indices)
        report = classification_report(truth, prediction, labels=indices, output_dict=True, zero_division=0)
        normalized = reference_fractions(counts)
    metrics = {key: float(value) if np.isfinite(value) else None for key, value in scores.items()}
    metrics.update(
        accuracy=metrics["acc"],
        cohen_kappa=metrics["kappa"],
        label_set=names,
        reference_label_set=[names[i] for i in sorted(set(truth))],
        prediction_label_set=[names[i] for i in sorted(set(prediction))],
        n_cells=len(truth),
        n_correct=int(counts.trace()),
        undefined=dict(per_class="zero", confusion_zero_reference_row="zero", undefined_kappa=None),
    )
    rows = pd.DataFrame(
        [
            dict(
                label=title,
                support=int(report[str(i)]["support"]),
                **{k: report[str(i)][k] for k in ("precision", "recall", "f1-score")},
            )
            for i, title in enumerate(names)
        ]
    )
    per_class = rows.rename(columns={"f1-score": "f1"})
    output[prefix + "per_class"] = per_class
    for key, values in [("confusion", counts), ("reference_fractions", normalized)]:
        output[prefix + key] = pd.DataFrame(values, index=pd.Index(names, name="reference"), columns=names)
    return metrics


def _observations(value, label, key):
    if isinstance(value, pd.Series):
        return value.to_frame(label)
    frame = getattr(value, "obs", value)
    return frame.set_index(key) if key else frame


def evaluate_cell_predictions(
    prediction,
    prediction_label,
    reference_label,
    *,
    reference=None,
    prediction_cell_id_column=None,
    reference_cell_id_column=None,
    classification_mode="original",
    marker_reference=None,
    label_mappings=None,
    incompatible_pairs=None,
    prediction_abstentions=(),
    reference_abstentions=(),
    prediction_status_column=None,
    reference_status_column=None,
    prediction_abstention_statuses=(),
    reference_abstention_statuses=(),
    usable_reference_only=False,
):
    args = locals()
    pred = _observations(prediction, prediction_label, prediction_cell_id_column)
    ref = pred if reference is None else _observations(reference, reference_label, reference_cell_id_column)
    if not pred.index.is_unique or not ref.index.is_unique or pred.index.hasnans or ref.index.hasnans:
        raise ValueError("Cell IDs must identify one row per cell.")
    n_reference = len(ref)
    requested = len(pred)
    if usable_reference_only:
        common = pred.index.intersection(ref.index, sort=False)
        available = ref.loc[common, reference_label].map(normalized_label).notna()
        pred = pred.loc[common[available]]
    if pred.empty:
        raise ValueError("No prediction cells to evaluate.")
    data = {"prediction": pred, "reference": ref if ref.index.equals(pred.index) else ref.loc[pred.index]}
    roles = {
        side: {
            "cell_type_final": "annotation",
            "cell_type_observed": "annotation",
            "predicted_cell_type": "label_transfer",
        }.get(args[side + "_label"], "label")
        for side in SIDES
    }
    output = {}
    mode = classification_mode
    mapping = label_mappings or {}
    if mode not in MODES or mode == "original" and mapping:
        raise ValueError(
            "Select standardized or hierarchical evaluation to apply evaluation-only label mappings."
        )
    incompatible = incompatible_pairs or {}
    if incompatible and mode != "hierarchical":
        raise ValueError("Explicit incompatibility evidence applies to hierarchical evaluation.")
    labels, statuses = {}, {}
    comparison = pd.DataFrame(dict(cell_id=data["prediction"].index))
    for side in SIDES:
        labels[side], statuses[side] = status_rows(data[side], side, roles[side], args)
        comparison[side + "_label"] = labels[side]
        comparison[side + "_status"] = statuses[side]
    keys, titles = comparison_keys(labels, statuses)
    original = _statistics(keys, titles, output)
    n = len(comparison)
    coverage = {side: dict(Counter(statuses[side])) for side in SIDES}
    scores = dict(
        original,
        reference_cells=n_reference,
        requested_prediction_cells=requested,
        aligned_cells=n,
        evaluation_coverage=n / requested,
        reference_population_coverage=n / n_reference,
        paired_labeled_cells=sum(a == b == "labeled" for a, b in zip(*statuses.values())),
        annotation_coverage=coverage["prediction"].get("labeled", 0) / n,
        status_counts=coverage,
        classification_mode=mode,
        evaluation_fields={
            side: dict(
                label=args[side + "_label"],
                source_role=roles[side],
                cell_id_column=args.get(side + "_cell_id_column"),
            )
            for side in SIDES
        },
        denominators=dict(
            population="all selected prediction cells",
            metrics=n,
            macro="observed union of both comparison label sets",
            weighted="reference support",
            balanced="mean recall over reference classes",
            missing="role-specific outcomes with zero exact credit, including when both sides are missing",
        ),
    )
    if usable_reference_only:
        scores["denominators"]["population"] = "selected query cells with usable reference labels"
    if mode != "original":
        matches, ontology = _reference(marker_reference, mode == "hierarchical")
        scores["original"] = original
        identities = identity_rows(data, roles, labels, statuses, mapping, matches)
        keys_std, names = comparison_keys(labels, statuses, identities)
        scores["standardized"] = _statistics(keys_std, names, output, "standardized_")
        scores["standardized"]["mapping_coverage"] = {
            side: sum(row[0] is not None for row in rows) / n for side, rows in identities.items()
        }
        for side, rows in identities.items():
            comparison[side + "_identity"] = [row[0] for row in rows]
            comparison[side + "_cl"] = [row[1] for row in rows]
            comparison[side + "_mapping_source"] = [row[2] for row in rows]
        records = pd.concat(
            [
                comparison[[side + suffix for suffix in ("_label", "_identity", "_cl", "_mapping_source")]]
                .set_axis(["label", "identity", "cell_ontology_id", "source"], axis=1)
                .assign(side=side)
                for side in SIDES
            ]
        )
        output["mappings"] = records.drop_duplicates().reset_index(drop=True)
        if mode == "hierarchical":
            scores["hierarchical"] = _hierarchy(comparison, identities, ontology, incompatible)
    return dict(metrics=scores, aligned=comparison, **output)


def _hierarchy(comparison, identities, ontology, incompatible):
    declarations = {
        (p, r) for p, refs in incompatible.items() for r in ([refs] if isinstance(refs, str) else refs)
    }

    @lru_cache(maxsize=None)
    def classify(p, r, declared):
        kind, path = relationship(p, r, ontology)
        source = None
        if declared and p[2] not in STATUS and r[2] not in STATUS:
            if kind != "unresolved":
                raise ValueError(
                    "Declared incompatibility conflicts with an established identity or hierarchy."
                )
            kind, source = "incompatible", "researcher"
        elif path:
            source = "cell_ontology_is_a"
        elif kind == "equivalent":
            source = (
                "researcher"
                if any(item[2].startswith("researcher") for item in (p, r))
                else "verified_identity"
            )
        return kind, source, " > ".join(path)

    records = [
        classify(p, r, (left, right) in declarations)
        for p, r, left, right in zip(
            identities["prediction"],
            identities["reference"],
            comparison.prediction_label,
            comparison.reference_label,
        )
    ]
    comparison["hierarchical_relationship"], comparison["relationship_source"], comparison["is_a_path"] = zip(
        *records
    )
    counts = Counter(comparison.hierarchical_relationship)
    n = len(comparison)
    return dict(
        counts=dict(counts),
        denominator=n,
        proportions={key: value / n for key, value in counts.items()},
        exact_agreement=counts["equivalent"] / n,
        exact_or_broader_compatible=(counts["equivalent"] + counts["broader_compatible"]) / n,
        incompatibility_evidence=incompatible,
        non_nested_policy="Non-nested pairs without explicit incompatibility evidence remain unresolved.",
    )
