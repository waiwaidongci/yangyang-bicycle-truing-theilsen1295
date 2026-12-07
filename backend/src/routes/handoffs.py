from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.security import current_user
from src.services import exports


router = APIRouter(prefix="/releases", tags=["Review and handoff"])


@router.get("/wheel-bench-reservations")
def merged_plan(
    run_ids: Annotated[list[UUID], Query(min_length=2, max_length=20, description="Approved run IDs, one per batch")],
    capacity: Annotated[int, Query(ge=0, le=500, description="Reservable wheel slots tonight")],
    _user=Depends(current_user),
):
    return exports.merge_allocation(run_ids, capacity)
