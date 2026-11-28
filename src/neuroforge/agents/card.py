"""Dataset Analyst agent: looks at a table and writes a :class:`DatasetCard`.

The card says what the problem *is* (modality and task), which columns matter, and what is notable about the
data (size, imbalance, missing values, time order, language hints). Every later agent works from the card:
the researchers turn it into search queries and the planner into candidate models.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

from neuroforge.data.profile import detect_task, profile_dataset

_SRC_HINTS = (
    "source",
    "src",
    "transliteration",
    "translit",
    "akkadian",
    "sumerian",
    "glyphic",
    "original",
    "input",
    "foreign",
    "latin",
    "greek",
    "cuneiform",
)
_TGT_HINTS = ("target", "tgt", "translation", "english", "en", "reference", "output")
_LANGS = (
    "akkadian",
    "sumerian",
    "hittite",
    "egyptian",
    "coptic",
    "latin",
    "greek",
    "sanskrit",
    "aramaic",
    "hebrew",
    "english",
    "french",
    "german",
    "spanish",
    "arabic",
    "turkish",
    "chinese",
    "glyphic",
)


@dataclass
class ColumnInfo:
    name: str
    kind: str  # numeric | categorical | boolean | datetime | text | id | constant
    n_unique: int
    missing_pct: float
    avg_len: float | None = None
    example: str = ""


@dataclass
class DatasetCard:
    name: str
    n_rows: int
    columns: list[ColumnInfo]
    modality: str  # tabular | text | translation
    task: str  # binary | multiclass | regression | text_classification | translation
    target: str | None = None
    source: str | None = None  # translation: the column to translate from
    text_column: str | None = None  # text classification: the text column
    time_column: str | None = None
    n_classes: int | None = None
    minority_share: float | None = None
    languages: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DatasetCard:
        d = dict(d)
        d["columns"] = [ColumnInfo(**c) for c in d["columns"]]
        return cls(**d)

    def summary(self) -> str:
        what = {
            "translation": f"translate '{self.source}' into '{self.target}'",
            "text_classification": f"classify the text in '{self.text_column}' into {self.n_classes} classes of '{self.target}'",
            "regression": f"predict the number '{self.target}' from {self.n_features} columns",
        }.get(
            self.task,
            f"predict '{self.target}' ({self.task}, {self.n_classes} classes) from {self.n_features} columns",
        )
        langs = f" Languages mentioned: {', '.join(self.languages)}." if self.languages else ""
        return f"{self.name}: {self.n_rows:,} rows; task: {what}.{langs}"

    @property
    def n_features(self) -> int:
        skip = {self.target, self.source, self.text_column, self.time_column}
        return sum(1 for c in self.columns if c.name not in skip and c.kind not in ("id", "constant"))


def _words(name: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]


def _hint(name: str, hints: tuple[str, ...]) -> bool:
    ws = _words(name)
    return any(h in ws or (len(h) > 3 and h in name.lower()) for h in hints)


def analyze_dataset(
    df: pl.DataFrame,
    name: str = "dataset",
    target: str | None = None,
    task: str | None = None,
    source: str | None = None,
) -> DatasetCard:
    """Build the card. ``target``/``task``/``source`` override what the analyst would infer."""
    prof = profile_dataset(df)
    cols: list[ColumnInfo] = []
    n = df.height
    for c in prof.columns:
        s = df[c.name]
        kind = c.kind
        avg_len = None
        if s.dtype == pl.String:
            nn = s.drop_nulls()
            avg_len = float(nn.str.len_chars().cast(pl.Float64).mean() or 0.0) if nn.len() else 0.0  # type: ignore[arg-type]
            # sentence-like strings: many distinct values with spaces
            if kind == "categorical" and avg_len >= 12 and c.n_unique > 0.3 * max(nn.len(), 1):
                kind = "text"
        if c.n_unique <= 1:
            kind = "constant"
        elif (
            kind in ("categorical", "numeric")
            and n > 20
            and c.n_unique >= 0.98 * n
            and (kind == "categorical" or c.name.lower() in ("id", "index") or c.name.lower().endswith("_id"))
        ):
            kind = "id"
        ex = s.drop_nulls().head(1).to_list()
        cols.append(
            ColumnInfo(c.name, kind, c.n_unique, c.missing_pct, avg_len, str(ex[0])[:80] if ex else "")
        )

    texts = [c for c in cols if c.kind == "text"]
    obs: list[str] = []
    tags: list[str] = []
    langs = sorted(
        {lang for c in cols for lang in _LANGS if lang in c.name.lower()}
        | ({lang for lang in _LANGS if lang in name.lower()})
    )
    card_task = task
    src = source
    tgt = target
    text_col = None

    if (
        card_task is None
        and len(texts) >= 2
        and (tgt is None or next((c for c in cols if c.name == tgt), None) in texts)
    ):
        # translation if two text columns look like parallel sentences
        cand_src = src or next((c.name for c in texts if _hint(c.name, _SRC_HINTS) and c.name != tgt), None)
        cand_tgt = tgt or next(
            (c.name for c in texts if _hint(c.name, _TGT_HINTS) and c.name != cand_src), None
        )
        if cand_src is None or cand_tgt is None:
            cand_src, cand_tgt = (
                (cand_src or texts[0].name),
                (cand_tgt or next(c.name for c in texts if c.name != (cand_src or texts[0].name))),
            )
        card_task, src, tgt = "translation", cand_src, cand_tgt
    if card_task == "translation":
        if src is None or tgt is None:
            raise ValueError("translation needs both a source and a target column")
        modality = "translation"
        tags += ["translation"]
        if any(
            lang in ("akkadian", "sumerian", "hittite", "egyptian", "coptic", "glyphic") for lang in langs
        ) or any("-" in (c.example or "") for c in cols if c.name == src):
            tags += ["transliteration", "low_resource"]
            obs.append(
                f"'{src}' looks like transliterated text (hyphenated syllables): character/byte-level models suit it."
            )
        if langs and any(lang in ("akkadian", "sumerian", "hittite", "egyptian", "coptic") for lang in langs):
            tags += ["ancient_language", "akkadian" if "akkadian" in langs else langs[0]]
        if n < 50_000:
            tags.append("low_resource")
            obs.append(
                f"Only {n:,} sentence pairs: low-resource MT, where ensembles and consensus decoding pay off."
            )
        n_classes = None
        minority = None
    else:
        if tgt is None:
            tgt = next(
                (c.name for c in reversed(cols) if c.kind in ("categorical", "boolean", "numeric")),
                cols[-1].name,
            )
        tcol = next(c for c in cols if c.name == tgt)
        detected = detect_task(df[tgt])
        if card_task is None and texts and tcol.kind != "text" and detected != "regression":
            text_col = max(texts, key=lambda c: c.avg_len or 0).name
            card_task = "text_classification"
        card_task = card_task or detected
        if card_task == "text_classification":
            modality = "text"
            text_col = text_col or (max(texts, key=lambda c: c.avg_len or 0).name if texts else None)
            if text_col is None:
                raise ValueError("text classification needs a text column")
            tags += ["text_classification"]
        else:
            modality = "tabular"
            tags += [card_task if card_task == "regression" else "classification"]
        n_classes = None
        minority = None
        if card_task != "regression":
            vc = df[tgt].drop_nulls().value_counts()
            n_classes = vc.height
            counts = vc["count"].to_list()
            minority = float(min(counts) / max(sum(counts), 1))
            if minority < 0.15:
                tags.append("imbalanced")
                obs.append(
                    f"Imbalanced: the rarest class is {minority:.1%} of rows; use class weights and macro metrics."
                )
        if n < 2000:
            obs.append(
                f"Small dataset ({n:,} rows): favour simple, regularised models and ensembles; neural nets may overfit."
            )
        missing = [c.name for c in cols if c.missing_pct > 5]
        if missing:
            obs.append(f"Missing values in {len(missing)} column(s) ({', '.join(missing[:4])}).")
        if any(c.kind == "id" for c in cols):
            obs.append("ID-like columns are excluded from features.")
    time_col = next((c.name for c in cols if c.kind == "datetime"), None)
    if time_col:
        tags.append("time_series")
        obs.append(f"'{time_col}' is a date: validate on later dates than training (time-ordered split).")

    kw = {w for c in cols for w in _words(c.name) if len(w) > 2 and not w.isdigit()}
    kw |= {w for w in _words(name) if len(w) > 2 and w not in ("csv", "tsv", "data", "dataset")}
    return DatasetCard(
        name=name,
        n_rows=n,
        columns=cols,
        modality=modality,
        task=card_task,
        target=tgt,
        source=src,
        text_column=text_col,
        time_column=time_col,
        n_classes=n_classes,
        minority_share=minority,
        languages=langs,
        keywords=sorted(kw)[:12],
        observations=obs,
        tags=sorted(set(tags)),
    )
