"""Model registry and licence modes.

Each project is "commercial" or "experimental". Commercial projects may run models
in the open and conditional tiers; experimental projects may run every tier.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

TIERS = ("open", "conditional", "non_commercial", "unclear")
MODES = ("commercial", "experimental")
ALLOWED_TIERS = {
    "commercial": {"open", "conditional"},
    "experimental": set(TIERS),
}


class LicenceError(Exception):
    """Raised when a project's mode does not allow a model."""


@dataclass(frozen=True)
class RegistryEntry:
    id: str
    name: str
    kind: str
    tasks: tuple[str, ...]
    licence: str
    tier: str
    conditions: tuple[str, ...] = ()
    training_data: str = ""
    hardware: str = ""
    source: str = ""
    checksum: str | None = None
    adapter: str | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "tasks": list(self.tasks),
            "licence": self.licence,
            "tier": self.tier,
            "conditions": list(self.conditions),
            "training_data": self.training_data,
            "hardware": self.hardware,
            "source": self.source,
            "checksum": self.checksum,
            "adapter": self.adapter,
            "notes": self.notes,
            **self.extra,
        }


class Registry:
    def __init__(self, entries: list[RegistryEntry], checked_on: str = "", note: str = ""):
        for e in entries:
            if e.tier not in TIERS:
                raise ValueError(f"{e.id}: unknown licence tier {e.tier!r}")
        self._entries = {e.id: e for e in entries}
        self.checked_on = checked_on
        self.note = note

    @classmethod
    def load(cls, data: dict[str, Any] | None = None) -> "Registry":
        if data is None:
            data = json.loads(resources.files("faw").joinpath("registry.json").read_text(encoding="utf-8"))
        known = set(RegistryEntry.__dataclass_fields__) - {"extra"}
        entries = []
        for m in data["models"]:
            extra = {k: v for k, v in m.items() if k not in known}
            entries.append(
                RegistryEntry(
                    **{k: (tuple(v) if k in ("tasks", "conditions") else v) for k, v in m.items() if k in known},
                    extra=extra,
                )
            )
        return cls(entries, data.get("checked_on", ""), data.get("note", ""))

    def get(self, model_id: str) -> RegistryEntry:
        try:
            return self._entries[model_id]
        except KeyError:
            raise KeyError(f"Model {model_id!r} is not in the registry") from None

    def all(self) -> list[RegistryEntry]:
        return list(self._entries.values())

    @staticmethod
    def allowed(entry: RegistryEntry, mode: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"Unknown project mode {mode!r}")
        return entry.tier in ALLOWED_TIERS[mode]

    def check(self, model_id: str, mode: str, task: str | None = None) -> RegistryEntry:
        """Return the entry if the project mode allows it (and it can do the task), else raise."""
        entry = self.get(model_id)
        if task is not None and task not in entry.tasks:
            raise LicenceError(f"{entry.name} cannot do the task {task!r}")
        if not self.allowed(entry, mode):
            raise LicenceError(
                f"{entry.name} is in the {entry.tier.replace('_', '-')} licence tier, "
                f"which {mode} projects cannot use"
            )
        return entry

    def audit(self, model_ids: list[str], mode: str) -> list[str]:
        """Return the model ids that the given mode does not allow (for the licence audit)."""
        return sorted({m for m in model_ids if m in self._entries and not self.allowed(self._entries[m], mode)})
