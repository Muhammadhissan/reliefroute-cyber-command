from __future__ import annotations

import random
from typing import Callable, List, Sequence, TypeVar

from core.data_loader import ReliefRequest

T = TypeVar("T")


def compute_urgency(req: ReliefRequest, w_hours: int = 5) -> int:
    """Integer urgency score starting from severity * people + 5 * hours_waiting."""
    return int(req.severity * req.people + w_hours * req.hours_waiting)


def default_request_key(req: ReliefRequest, w_hours: int = 5) -> tuple[int, int, int]:
    """Sort highest urgency first; fixed tie-breakers: higher severity, smaller request_id."""
    return (-compute_urgency(req, w_hours), -req.severity, req.request_id)


def merge_sort(items: Sequence[T], key: Callable[[T], tuple] | None = None) -> List[T]:
    """Divide-and-conquer merge sort. Recurrence: T(n) = 2T(n/2) + O(n) => O(n log n)."""
    arr = list(items)
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid], key=key)
    right = merge_sort(arr[mid:], key=key)

    merged: List[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        lk = key(left[i]) if key else left[i]
        rk = key(right[j]) if key else right[j]
        if lk <= rk:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def quick_sort(
    items: Sequence[T],
    key: Callable[[T], tuple] | None = None,
    pivot_mode: str = "random",
    rng: random.Random | None = None,
) -> List[T]:
    """Quick sort with 'first' or 'random' pivot. Worst case: O(n^2) on skewed partitions."""
    arr = list(items)
    if len(arr) <= 1:
        return arr

    rng = rng or random.Random(42)
    if pivot_mode == "first":
        pivot = arr[0]
    elif pivot_mode == "random":
        pivot = arr[rng.randrange(len(arr))]
    else:
        raise ValueError(f"Unsupported pivot_mode: {pivot_mode}")

    pivot_key = key(pivot) if key else pivot

    less: List[T] = []
    equal: List[T] = []
    greater: List[T] = []
    for item in arr:
        item_key = key(item) if key else item
        if item_key < pivot_key:
            less.append(item)
        elif item_key > pivot_key:
            greater.append(item)
        else:
            equal.append(item)

    return (
        quick_sort(less, key=key, pivot_mode=pivot_mode, rng=rng)
        + equal
        + quick_sort(greater, key=key, pivot_mode=pivot_mode, rng=rng)
    )