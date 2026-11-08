"""Metadata filters.

A filter is either a mapping of attribute name to an accepted value (or a
list/set/tuple/range of accepted values), or any callable taking the item's
attribute dict and returning a bool. Mappings are answered from an inverted
attribute index; callables are evaluated item by item.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

Filter = Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None

_MULTI = (list, set, frozenset, tuple, range)


def accepted_values(value) -> tuple:
    if isinstance(value, _MULTI):
        return tuple(value)
    return (value,)


def matches(filter: Filter, attrs: Mapping[str, Any] | None) -> bool:
    if filter is None:
        return True
    attrs = attrs or {}
    if callable(filter):
        return bool(filter(attrs))
    for key, value in filter.items():
        if key not in attrs or attrs[key] not in accepted_values(value):
            return False
    return True


class AttrStore:
    """Attributes for items addressed by dense internal ordinals.

    Keeps an inverted index ``attr -> value -> set(ordinals)`` so that mapping
    filters become a set intersection instead of a scan.
    """

    def __init__(self) -> None:
        self._attrs: list[dict] = []
        self._inverted: dict[str, dict[Any, set[int]]] = {}

    def __len__(self) -> int:
        return len(self._attrs)

    def append(self, attrs: Mapping[str, Any] | None) -> int:
        ordinal = len(self._attrs)
        attrs = dict(attrs or {})
        self._attrs.append(attrs)
        for key, value in attrs.items():
            try:
                self._inverted.setdefault(key, {}).setdefault(value, set()).add(ordinal)
            except TypeError:  # unhashable value: only callable filters can see it
                pass
        return ordinal

    def get(self, ordinal: int) -> dict:
        return self._attrs[ordinal]

    def mask(self, filter: Filter, n: int | None = None) -> np.ndarray | None:
        """Boolean mask over ordinals ``[0, n)`` of items matching ``filter``.

        Returns ``None`` when there is no filter, meaning "everything matches".
        """
        if filter is None:
            return None
        n = len(self._attrs) if n is None else n
        out = np.zeros(n, dtype=bool)
        if callable(filter):
            for i in range(n):
                out[i] = bool(filter(self._attrs[i]))
            return out
        selected: set[int] | None = None
        for key, value in filter.items():
            postings = self._inverted.get(key, {})
            hits: set[int] = set()
            for v in accepted_values(value):
                hits |= postings.get(v, set())
            selected = hits if selected is None else selected & hits
            if not selected:
                return out
        if selected:
            idx = np.fromiter((i for i in selected if i < n), dtype=np.int64)
            out[idx] = True
        return out
