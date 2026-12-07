import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.domain import handoff
from src.enums import Role
from src.security import current_user
from src.services import exports


BATCH_A = "11111111-1111-1111-1111-111111111111"
BATCH_B = "22222222-2222-2222-2222-222222222222"


def wheel(wheel_id, due, minutes=10, deep=0, review=False, lateral=1.0, radial=1.0, tension=10.0):
    return {
        "id": wheel_id,
        "lateral_mm": lateral,
        "radial_mm": radial,
        "tension_cv_pct": tension,
        "deep_rim": deep,
        "due_hours": due,
        "predicted_bench_minutes": minutes,
        "reservation_minutes": minutes,
        "bench_kind": "deep-rim-stand" if deep else "standard-stand",
        "review": review,
    }


def source(release_id, name, records):
    return {
        "release_id": release_id,
        "dataset_id": f"dataset-{release_id}",
        "dataset_name": name,
        "dataset_sha256": f"sha-{release_id}",
        "records": records,
    }


EARLY = source("early", "早批", [
    wheel("A-1", 1.0, 10), wheel("A-2", 4.0, 20), wheel("A-3", 7.0, 15),
])
LATE = source("late", "晚批", [
    wheel("B-1", 2.0, 10), wheel("B-2", 3.0, 15), wheel("B-3", 5.0, 20),
])


def test_capacity_shortfall_keeps_the_most_urgent_wheels_across_batches():
    merged = handoff.merge([EARLY, LATE], 3)
    assert merged["capacity_shortfall"] is True
    # A-1 (1h), B-1 (2h), B-2 (3h) beat A-2 (4h) no matter which batch arrived first.
    assert [item["id"] for item in merged["items"]] == ["A-1", "B-1", "B-2"]
    assert merged["deferred_due_to_capacity"] == 3


def test_merge_ignores_submission_order():
    forward = handoff.merge([EARLY, LATE], 3)
    backward = handoff.merge([LATE, EARLY], 3)
    assert forward == backward


def test_late_batch_with_tonight_due_wheel_is_not_starved():
    early = source("early", "早批", [wheel(f"E-{n}", 5.0) for n in range(10)])
    late = source("late", "晚批", [wheel("B-1", 1.0)])
    merged = handoff.merge([early, late], 3)
    assert merged["items"][0]["id"] == "B-1"
    assert merged["protected_batch"] == "late"


def test_shared_wheel_uses_one_slot_and_reports_batch():
    early = source("early", "早批", [wheel("X-9", 2.0)])
    late = source("late", "晚批", [wheel("X-9", 8.0), wheel("Y-1", 9.0)])
    merged = handoff.merge([early, late], 2)
    ids = [item["id"] for item in merged["items"]]
    assert ids == ["X-9", "Y-1"]
    assert ids.count("X-9") == 1
    assert merged["duplicate_wheel_ids"] == ["X-9"]
    assert merged["items"][0]["batch"] == "early"


def test_conflicting_duplicate_is_sent_to_recheck():
    early = source("early", "早批", [wheel("X-9", 2.0, lateral=1.0)])
    late = source("late", "晚批", [wheel("X-9", 2.0, lateral=9.0)])
    merged = handoff.merge([early, late], 2)
    assert merged["conflicting_duplicate_wheel_ids"] == ["X-9"]
    assert "X-9" in merged["measurement_recheck_ids"]
    assert merged["items"] == []


def test_conflicting_duplicate_uses_stored_geometry_not_artifact_fields():
    early = source("early", "早批", [wheel("X-9", 2.0)])
    early["observations"] = {"X-9": {"lateral_mm": 1.0, "radial_mm": 1.0, "tension_cv_pct": 10.0, "deep_rim": 0}}
    late = source("late", "晚批", [wheel("X-9", 2.0)])
    late["observations"] = {"X-9": {"lateral_mm": 9.0, "radial_mm": 1.0, "tension_cv_pct": 10.0, "deep_rim": 0}}
    merged = handoff.merge([early, late], 2)
    assert "X-9" in merged["conflicting_duplicate_wheel_ids"]


def test_every_final_item_names_its_batch_and_prediction():
    merged = handoff.merge([EARLY, LATE], 6)
    for item in merged["items"]:
        assert item["batch"] in {"early", "late"}
        assert item["batch_name"] in {"早批", "晚批"}
        assert item["dataset_id"] in {"dataset-early", "dataset-late"}
        assert isinstance(item["predicted_bench_minutes"], (int, float))
        assert isinstance(item["reservation_minutes"], int)


def test_previous_single_batch_plan_is_preserved():
    merged = handoff.merge([EARLY, LATE], 2)
    assert len(merged["batches"]) == 2
    for batch in merged["batches"]:
        previous = batch["previous_plan"]
        assert len(previous["items"]) == 2
        assert previous["items"][0]["id"] in {"A-1", "B-1"}
        assert "batch" not in previous["items"][0]


def test_batches_report_their_own_allocations():
    merged = handoff.merge([EARLY, LATE], 3)
    early_batch = next(batch for batch in merged["batches"] if batch["release_id"] == "early")
    late_batch = next(batch for batch in merged["batches"] if batch["release_id"] == "late")
    assert early_batch["requested"] == 3
    assert early_batch["allocated"] == 1
    assert early_batch["deferred"] == 2
    assert [item["id"] for item in late_batch["allocated_items"]] == ["B-1", "B-2"]


def test_zero_capacity_keeps_shortlists_but_no_items():
    merged = handoff.merge([EARLY, LATE], 0)
    assert merged["items"] == []
    assert merged["reserved_minutes"] == 0
    assert merged["protected_batch"] is None
    assert merged["capacity_shortfall"] is True
    assert all(batch["previous_plan"]["items"] == [] for batch in merged["batches"])
    assert all(batch["previous_plan"]["measurement_recheck_ids"] == [] for batch in merged["batches"])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(exports, "release_sources", lambda run_ids: [EARLY, LATE])
    app.dependency_overrides[current_user] = lambda: {"id": "reader", "username": "reader", "role": Role.READER}
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_returns_one_final_list(client):
    response = client.get(
        "/api/releases/wheel-bench-reservations",
        params={"run_ids": [BATCH_A, BATCH_B], "capacity": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["protected_batch"] == "early"
    assert [item["id"] for item in body["items"]] == ["A-1", "B-1", "B-2"]
    assert body["batches"][0]["previous_plan"]["capacity_unit"] == "wheel_reservations"


def test_api_requires_at_least_two_batches(client):
    response = client.get(
        "/api/releases/wheel-bench-reservations",
        params={"run_ids": [BATCH_A], "capacity": 3},
    )
    assert response.status_code == 422


def test_api_rejects_repeated_batch(client):
    response = client.get(
        "/api/releases/wheel-bench-reservations",
        params=[("run_ids", BATCH_A), ("run_ids", BATCH_A), ("capacity", "3")],
    )
    assert response.status_code == 409


def test_api_rejects_out_of_range_capacity(client):
    response = client.get(
        "/api/releases/wheel-bench-reservations",
        params={"run_ids": [BATCH_A, BATCH_B], "capacity": 501},
    )
    assert response.status_code == 422


def test_api_requires_authentication():
    client = TestClient(app)
    response = client.get(
        "/api/releases/wheel-bench-reservations",
        params={"run_ids": [BATCH_A, BATCH_B], "capacity": 3},
    )
    assert response.status_code == 401


class Repo:
    """In-memory stand-in for the two tables release_sources reads."""

    def __init__(self, publications, observations):
        self.publications = publications
        self.observations = observations

    def connection(self):
        class Connection:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *exc):
                return False

        return Connection()


def test_merge_allocation_reads_stored_batches(monkeypatch):
    publications = {
        str(index): {
            "release_id": str(index),
            "dataset_id": f"ds-{index}",
            "dataset_sha256": f"sha-{index}",
            "artifact": {"columns": [], "records": item["records"]},
            "handoff": {"action": "reserve_wheel_truing_benches"},
        }
        for index, item in ((1, EARLY), (2, LATE))
    }
    observations = {
        "ds-1": {"name": "early", "rows": [wheel("A-1", 1.0), wheel("A-2", 4.0), wheel("A-3", 7.0)]},
        "ds-2": {"name": "late", "rows": [wheel("B-1", 2.0), wheel("B-2", 3.0), wheel("B-3", 5.0)]},
    }
    repo = Repo(publications, observations)

    monkeypatch.setattr(exports, "pool", repo)
    monkeypatch.setattr(exports, "publication", lambda run_id: publications[str(run_id)])
    monkeypatch.setattr(exports.datasets, "retrieve", lambda conn, dataset_id: observations[str(dataset_id)])

    merged = exports.merge_allocation(["1", "2"], 3)
    assert merged["protected_batch"] == "1"
    assert [item["id"] for item in merged["items"]] == ["A-1", "B-1", "B-2"]
    assert merged["batches"][0]["dataset_name"] == "early"
    assert merged["action"] == "reserve_wheel_truing_benches"

    with pytest.raises(exports.Problem) as error:
        exports.merge_allocation(["1", "1"], 3)
    assert error.value.status == 409
