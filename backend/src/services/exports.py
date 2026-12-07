import csv
import io

from src.database import pool
from src.domain import handoff
from src.domain.contract import RESOURCE
from src.enums import Verdict
from src.errors import Problem
from src.models import datasets, reviews, runs


def publication(run_id):
    with pool.connection() as conn:
        run = runs.retrieve(conn, run_id)
        if run is None:
            raise Problem(404, "run_missing", "Run was not found.")
        review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "Publication requires reviewer approval.")
    return {
        "release_id": run_id,
        "resource": RESOURCE,
        "dataset_id": run["dataset_id"],
        "dataset_sha256": run["report"]["dataset_sha256"],
        "handoff": run["report"]["handoff"],
        "artifact": run["report"]["artifact"],
        "review": review,
    }


def render_csv(release):
    artifact = release["artifact"]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=artifact["columns"])
    writer.writeheader()
    for row in artifact["records"]:
        # Untrusted sample IDs and categories must not become spreadsheet formulas.
        safe = {
            key: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
            for key, value in row.items()
        }
        writer.writerow(safe)
    return buffer.getvalue()


def allocation(run_id, capacity):
    released = publication(run_id)
    plan = handoff.plan(released["artifact"]["records"], capacity)
    return {
        **plan,
        "capacity": capacity,
        "release_id": released["release_id"],
        "dataset_sha256": released["dataset_sha256"],
        "action": released["handoff"]["action"],
    }


def release_sources(run_ids):
    sources = []
    with pool.connection() as conn:
        for run_id in run_ids:
            released = publication(run_id)
            dataset = datasets.retrieve(conn, released["dataset_id"])
            if dataset is None:
                raise Problem(404, "dataset_missing", "Observation batch was not found.")
            sources.append({
                "release_id": released["release_id"],
                "dataset_id": released["dataset_id"],
                "dataset_name": dataset["name"],
                "dataset_sha256": released["dataset_sha256"],
                "records": released["artifact"]["records"],
                "observations": {row["id"]: row for row in dataset["rows"]},
            })
    return sources


def merge_allocation(run_ids, capacity):
    identifiers = [str(run_id) for run_id in run_ids]
    if len(set(identifiers)) != len(identifiers):
        raise Problem(409, "duplicate_release", "List each approved batch once.")
    merged = handoff.merge(release_sources(run_ids), capacity)
    return {
        **merged,
        "action": "reserve_wheel_truing_benches",
    }
