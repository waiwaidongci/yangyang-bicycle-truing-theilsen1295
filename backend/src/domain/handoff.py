"""Make reservation lists for the shop's two kinds of truing stand.

`plan` keeps the single-batch handoff unchanged. `merge` combines several
already-approved batches into one final list. The merge never follows the
order in which batches were submitted: capacity is filled by promised pickup
time, and the batch that owns the most urgent pickup is reported as the one
the system protects first.
"""

from collections import Counter
import re


SOURCE_FIELDS = ("release_id", "dataset_id", "dataset_name", "dataset_sha256")
GEOMETRY_FIELDS = ("lateral_mm", "radial_mm", "tension_cv_pct", "deep_rim")
MERGE_POLICY = (
    "One final list. Slots are filled by due_hours, then reservation_minutes, "
    "then batch priority, then wheel id. Batch priority is the earliest pending "
    "pickup, tie-broken by batch name and identifiers, never by submission order. "
    "A wheel id shared by two batches occupies at most one slot."
)


def plan(records, capacity: int) -> dict:
    routine = sorted(
        (row for row in records if not row["review"]),
        key=lambda row: (row["due_hours"], row["reservation_minutes"], row["id"]),
    )
    items = routine[:capacity]
    counts = Counter(row["bench_kind"] for row in items)
    return {
        "capacity_unit": "wheel_reservations",
        "items": items,
        "bench_type_counts": dict(sorted(counts.items())),
        "reserved_minutes": sum(row["reservation_minutes"] for row in items),
        "deferred_due_to_capacity": len(routine) - len(items),
        "measurement_recheck_ids": sorted(row["id"] for row in records if row["review"]),
    }


def _source_key(source):
    return str(source["release_id"])


def _natural(text):
    # "第2批" sorts before "第10批" instead of after it. Each part is tagged
    # so digit and word runs never get compared against each other.
    return tuple(
        ("n", int(part)) if part.isdecimal() else ("s", part.lower())
        for part in re.split(r"(\d+)", str(text))
    )


def _priority_key(source):
    # A batch with no pending wheel cannot claim a protected slot.
    earliest = source["earliest_due"]
    return (
        0 if earliest is not None else 1,
        earliest if earliest is not None else 0.0,
        _natural(source["dataset_name"]),
        _natural(source["dataset_id"]),
        str(source["release_id"]),
    )


def _geometry(source, wheel_id, row):
    measured = source["observations"].get(wheel_id)
    if measured:
        return tuple(measured.get(field) for field in GEOMETRY_FIELDS)
    return tuple(row.get(field) for field in GEOMETRY_FIELDS if field in row)


def _deduplicate(sources):
    occurrences = {}
    for source in sources:
        for row in source["records"]:
            occurrences.setdefault(row["id"], []).append((source, row))

    recheck = {row["id"] for source in sources for row in source["records"] if row["review"]}
    duplicates = sorted(wheel_id for wheel_id, entries in occurrences.items() if len(entries) > 1)
    conflicting = set()
    candidates = []
    for wheel_id, entries in occurrences.items():
        if wheel_id in recheck:
            continue
        if len(entries) > 1:
            geometry = {_geometry(source, wheel_id, row) for source, row in entries}
            if len(geometry) > 1:
                # Two batches report different geometry for the same wheel.
                # Neither copy can be trusted; hand it to a measurement recheck.
                recheck.add(wheel_id)
                conflicting.add(wheel_id)
                continue
        # A wheel promised earliest wins; a longer reservation is the safer copy.
        source, row = min(entries, key=lambda pair: (
            pair[1]["due_hours"],
            -pair[1]["reservation_minutes"],
            -pair[1]["predicted_bench_minutes"],
            pair[0]["priority"],
            _source_key(pair[0]),
        ))
        candidates.append((source, row))
    return candidates, recheck, duplicates, sorted(conflicting)


def merge(sources, capacity: int) -> dict:
    """Return one final reservation list plus the per-batch legacy lists.

    `sources` is an iterable of mappings with release_id, dataset_id,
    dataset_name, dataset_sha256 and records. The output is independent of
    the order in which the sources are supplied.
    """
    prepared = []
    for source in sources:
        records = [dict(row) for row in source["records"]]
        routine = sorted(
            (row for row in records if not row["review"]),
            key=lambda row: (row["due_hours"], row["reservation_minutes"], row["id"]),
        )
        prepared.append({
            **{field: source[field] for field in SOURCE_FIELDS},
            "records": records,
            # Raw intake rows let the conflict check compare real geometry
            # even when the release artifact does not repeat it.
            "observations": source.get("observations") or {},
            "earliest_due": routine[0]["due_hours"] if routine else None,
            # The list this batch would have received before the merge.
            "previous_plan": plan(records, capacity),
        })
    prepared.sort(key=_priority_key)
    for rank, source in enumerate(prepared, 1):
        source["priority"] = rank

    candidates, recheck, duplicates, conflicting = _deduplicate(prepared)
    candidates.sort(key=lambda pair: (
        pair[1]["due_hours"],
        pair[1]["reservation_minutes"],
        pair[0]["priority"],
        pair[1]["id"],
    ))
    selected = candidates[:capacity]
    shortfall = len(candidates) > len(selected)

    protected = None
    if capacity and shortfall:
        protected = _source_key(min(
            (source for source, _ in candidates),
            key=lambda source: (source["priority"], _source_key(source)),
        ))

    requested = Counter(_source_key(source) for source, _ in candidates)
    allocated = Counter(_source_key(source) for source, _ in selected)

    def annotated(source, row):
        return {
            **row,
            "batch": _source_key(source),
            "batch_name": source["dataset_name"],
            "dataset_id": str(source["dataset_id"]),
            "batch_priority": source["priority"],
        }

    items = [annotated(source, row) for source, row in selected]
    batches = []
    for source in prepared:
        key = _source_key(source)
        batches.append({
            "release_id": key,
            "dataset_id": str(source["dataset_id"]),
            "dataset_name": source["dataset_name"],
            "dataset_sha256": source["dataset_sha256"],
            "priority": source["priority"],
            "protected": key == protected,
            "requested": requested[key],
            "allocated": allocated[key],
            "deferred": requested[key] - allocated[key],
            "previous_plan": source["previous_plan"],
            "allocated_items": [annotated(source, row) for src, row in selected if _source_key(src) == key],
        })

    return {
        "capacity_unit": "wheel_reservations",
        "capacity": capacity,
        "policy": MERGE_POLICY,
        "release_ids": sorted(_source_key(source) for source in prepared),
        "items": items,
        "bench_type_counts": dict(sorted(Counter(row["bench_kind"] for row in items).items())),
        "reserved_minutes": sum(row["reservation_minutes"] for row in items),
        "deferred_due_to_capacity": len(candidates) - len(items),
        "capacity_shortfall": shortfall,
        "protected_batch": protected,
        "batches": batches,
        "duplicate_wheel_ids": duplicates,
        "conflicting_duplicate_wheel_ids": conflicting,
        "measurement_recheck_ids": sorted(recheck),
    }
