"""Automatic column roles (every guess can be overridden by the user)."""

from __future__ import annotations

from dataclasses import dataclass

from neuroforge.data.profile import DatasetProfile

ROLES = ("numeric", "categorical", "boolean", "date", "id", "constant", "text", "target", "excluded")


@dataclass
class ColumnRole:
    name: str
    role: str
    reason: str


def detect_roles(
    profile: DatasetProfile, overrides: dict[str, str] | None = None, max_onehot: int = 50
) -> dict[str, ColumnRole]:
    overrides = overrides or {}
    out: dict[str, ColumnRole] = {}
    n = profile.n_rows
    for c in profile.columns:
        if c.name in overrides:
            out[c.name] = ColumnRole(c.name, overrides[c.name], "set by you")
            continue
        if c.name == profile.target:
            out[c.name] = ColumnRole(c.name, "target", "this is what the model predicts")
            continue
        if c.n_unique <= 1:
            out[c.name] = ColumnRole(c.name, "constant", "has a single value, so it carries no information")
        elif c.kind == "datetime":
            out[c.name] = ColumnRole(
                c.name, "date", "date column: used for time-based splitting, not as a feature"
            )
        elif c.kind == "text":
            out[c.name] = ColumnRole(c.name, "text", "free text: not used by tabular models in this version")
        elif (
            c.kind in ("categorical", "numeric")
            and n > 20
            and c.n_unique >= 0.98 * (n - round(n * c.missing_pct / 100))
            and (c.kind == "categorical" or _looks_like_id(c.name, c.stats))
        ):
            out[c.name] = ColumnRole(
                c.name, "id", f"looks like an ID (unique in almost every row), so excluding '{c.name}'"
            )
        elif c.kind == "numeric":
            out[c.name] = ColumnRole(c.name, "numeric", "numeric feature")
        elif c.kind == "boolean":
            out[c.name] = ColumnRole(c.name, "boolean", "yes/no feature")
        elif c.n_unique > max_onehot:
            out[c.name] = ColumnRole(
                c.name, "categorical", f"{c.n_unique} categories: rare values are grouped together"
            )
        else:
            out[c.name] = ColumnRole(c.name, "categorical", "category feature (one-hot encoded)")
    return out


def _looks_like_id(name: str, stats: dict[str, float]) -> bool:
    lowered = name.lower()
    return lowered == "id" or lowered.endswith("_id") or lowered.startswith("id_") or lowered.endswith("id")


def feature_columns(roles: dict[str, ColumnRole]) -> list[str]:
    return [c for c, r in roles.items() if r.role in ("numeric", "categorical", "boolean")]
