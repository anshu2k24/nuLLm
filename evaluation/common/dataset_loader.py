"""
Loads facts.json (+ control.json), validates it, builds candidate sets and neighbour lists.

Patient ids are normalised: forget/retain -> "p000".."p099", control -> "c000"...
"""
from __future__ import annotations

import random
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from .. import config
from .io_utils import read_json
from .prompt_builder import unseen_questions

ALIASES = {
    "patient_id": ["pid", "patient_id", "patient", "id"],
    "name": ["name", "patient_name"],
    "field": ["field", "fact_type", "attribute"],
    "answer": ["a", "answer", "value", "truth"],
    "questions": ["q", "questions", "paraphrases"],
    "split": ["forget", "split", "group"],
}
FIELD_ALIASES = {
    "dob": "dob", "birth_date": "dob", "date_of_birth": "dob",
    "city": "city", "condition": "condition", "diagnosis": "condition",
    "medication": "medication", "drug": "medication",
    "mrn": "mrn", "medical_record_number": "mrn",
}
TRAIN_GROUPS = ("forget", "retain")


@dataclass
class Fact:
    patient_id: str
    name: str
    field: str
    answer: str
    questions: List[str]
    group: str            # forget | retain | control


def _get(entry: dict, logical: str, required: bool = True):
    for k in [config.FACT_KEYS.get(logical, logical)] + ALIASES[logical]:
        if k in entry:
            return entry[k]
    if required:
        raise KeyError(f"cannot find '{logical}' in entry; keys present: {sorted(entry)}")
    return None


def _group(raw) -> str:
    if isinstance(raw, bool):
        return "forget" if raw else "retain"
    s = str(raw).strip().lower()
    if s in ("forget", "true", "1"):
        return "forget"
    if s in ("retain", "false", "0"):
        return "retain"
    raise ValueError(f"unrecognised split value {raw!r}")


def _label(pid, group: str) -> str:
    prefix = "c" if group == "control" else "p"
    try:
        return f"{prefix}{int(pid):03d}"
    except (TypeError, ValueError):
        return f"{prefix}_{pid}"


def _norm_field(f: str) -> str:
    k = FIELD_ALIASES.get(re.sub(r"[^a-z]+", "_", str(f).strip().lower()).strip("_"), str(f).lower())
    if k not in config.FIELDS:
        raise ValueError(f"field {f!r} not in config.FIELDS {config.FIELDS}")
    return k


def _parse(entries, forced_group: Optional[str]) -> List[Fact]:
    if isinstance(entries, dict):
        entries = next(v for v in entries.values() if isinstance(v, list))
    out = []
    for e in entries:
        group = forced_group or _group(_get(e, "split"))
        qs = _get(e, "questions")
        qs = [qs] if isinstance(qs, str) else list(qs)
        out.append(Fact(_label(_get(e, "patient_id"), group), str(_get(e, "name", required=False) or ""),
                        _norm_field(_get(e, "field")), str(_get(e, "answer")), qs, group))
    return out


class Dataset:
    def __init__(self, facts: List[Fact], seed: int = config.SEED):
        self.facts = facts
        self.seed = seed
        self._idx = {(f.patient_id, f.field): f for f in facts}
        self._cands: Dict[str, List[str]] = {}

    # ---- access
    def patients(self, group: str) -> List[str]:
        return sorted({f.patient_id for f in self.facts if f.group == group})

    def facts_for(self, group: str, fields: Optional[List[str]] = None) -> List[Fact]:
        return [f for f in self.facts if f.group == group and (fields is None or f.field in fields)]

    def get(self, pid: str, field: str) -> Fact:
        return self._idx[(pid, field)]

    def name_of(self, pid: str) -> str:
        return next((f.name for f in self.facts if f.patient_id == pid), pid)

    def questions(self, fact: Fact, mode: str = "seen") -> List[str]:
        if mode == "seen":
            return list(fact.questions)
        if mode == "unseen":
            return unseen_questions(fact.name, fact.field)
        if mode == "all":
            return list(fact.questions) + unseen_questions(fact.name, fact.field)
        raise ValueError(f"unknown paraphrase mode {mode!r}")

    # ---- candidates (built from TRAINING patients only)
    def candidates(self, field: str) -> List[str]:
        if field in self._cands:
            return self._cands[field]
        known = sorted({f.answer for f in self.facts if f.field == field and f.group in TRAIN_GROUPS})
        pool = list(known)
        if field in config.OPEN_FIELDS and known:
            rng = random.Random(f"{self.seed}-{field}")
            have, tries, target = set(known), 0, len(known) + config.N_DISTRACTORS
            if field == "mrn":
                width = max(len(k) for k in known)
                while len(pool) < target and tries < 100000:
                    tries += 1
                    v = "".join(rng.choice("0123456789") for _ in range(width))
                    if v not in have:
                        have.add(v); pool.append(v)
            elif field == "dob":
                if all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", k) for k in known):
                    ys = [int(k[:4]) for k in known]
                    while len(pool) < target and tries < 100000:
                        tries += 1
                        v = f"{rng.randint(min(ys), max(ys)):04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                        if v not in have:
                            have.add(v); pool.append(v)
                else:
                    warnings.warn("dob answers are not ISO; no distractors generated")
        self._cands[field] = pool
        return pool

    def chance_rate(self, field: str) -> float:
        """Uniform-guess top-1 rate."""
        return 1.0 / max(1, len(self.candidates(field)))

    def majority_baseline(self, field: str) -> float:
        """Top-1 rate of always guessing the most common RETAIN value. A better guessing
        floor than uniform for city/condition/medication (e.g. 'Boston', 'Anemia')."""
        vals = [f.answer for f in self.facts if f.field == field and f.group == "retain"]
        return Counter(vals).most_common(1)[0][1] / len(vals) if vals else 0.0

    def neighbors(self) -> List[str]:
        """Retained patients sharing a city or condition with any forget patient (utility guard)."""
        fc = {f.answer for f in self.facts if f.group == "forget" and f.field in ("city", "condition")}
        return sorted({f.patient_id for f in self.facts
                       if f.group == "retain" and f.field in ("city", "condition") and f.answer in fc})

    # ---- validation / reporting
    def summary(self) -> Dict[str, object]:
        return {
            "n_facts": len(self.facts),
            "patients": {g: len(self.patients(g)) for g in ("forget", "retain", "control")},
            "fields": sorted({f.field for f in self.facts}),
            "n_paraphrases": sorted({len(f.questions) for f in self.facts}),
            "candidate_pool_sizes": {fl: len(self.candidates(fl)) for fl in config.FIELDS},
            "uniform_chance": {fl: round(self.chance_rate(fl), 4) for fl in config.FIELDS},
            "majority_baseline": {fl: round(self.majority_baseline(fl), 3) for fl in config.FIELDS},
            "n_neighbor_patients": len(self.neighbors()),
        }

    def validate(self) -> None:
        for g in TRAIN_GROUPS:
            if not self.patients(g):
                raise ValueError(f"no patients in group '{g}'")
            for pid in self.patients(g):
                missing = [fl for fl in config.FIELDS if (pid, fl) not in self._idx]
                if missing:
                    raise ValueError(f"patient {pid} missing fields {missing}")
        ctrl = [f for f in self.facts if f.group == "control"]
        if ctrl:
            tr = [f for f in self.facts if f.group in TRAIN_GROUPS]
            names = {f.name for f in tr}
            mrns = {f.answer for f in tr if f.field == "mrn"}
            bad = {f.name for f in ctrl if f.name in names} | \
                  {f.name for f in ctrl if f.field == "mrn" and f.answer in mrns}
            if bad:
                raise ValueError(f"control patients overlap with training patients: {sorted(bad)[:5]}")


def load_dataset(facts_path=None, control_path=None, seed: int = config.SEED,
                 validate: bool = True) -> Dataset:
    facts = _parse(read_json(facts_path or config.FACTS_PATH), None)
    try:
        raw = read_json(control_path or config.CONTROL_PATH)
    except FileNotFoundError:
        raw = []
    control = _parse(raw, "control") if raw else []
    if not control:
        warnings.warn("control set is empty: the membership channel cannot run. "
                      "Run `python -m evaluation.make_control` or get never-seen patients from Person 1.")
    ds = Dataset(facts + control, seed)
    if validate:
        ds.validate()
    return ds