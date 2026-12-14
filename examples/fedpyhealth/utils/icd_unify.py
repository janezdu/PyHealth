"""Collapse eICU's ICD-10 diagnosis codes onto ICD-9, for a single-vocabulary cohort.

eICU's ``diagnosis.icd9code`` holds either an ICD-9 code, an ``"ICD9, ICD10"``
pair (the task keeps the first token), or an ICD-10 code alone. The ICD-10-only
rows survive into the cohort as a small minority spelling of conditions that are
common under ICD-9 (``I50.9`` vs ``428.x``), so they land deep in the rare tail
for notational rather than clinical reasons. This module maps them to ICD-9.

Mapping order for an ICD-10 code:

1. ``cohorts/icd10_to_icd9_overrides.json``, which wins over the GEMs. Mostly
   codes eICU stores truncated -- category-level codes such as ``S12`` and
   injury codes without the required 7th character -- which the GEMs have no
   row for; a generic "map the children" rule was tried and picked aftercare
   (V54/V58) or external-cause (E8xx) codes for several of them. Plus ``I50.9``
   -> ``428.0`` (not the GEM's ``428.9``), backed by the backward GEM.
2. ``icd-mappings`` (the backend behind ``pyhealth.medcode``'s ICD9CM<->ICD10CM
   CrossMap), which serves the CMS GEMs one primary target per BILLABLE code.
3. Otherwise the code is kept unchanged and reported as unmapped.

Telling the versions apart from the string alone: ICD-9 is ``NNN``, ``VNN`` or
``ENNN``; ICD-10 is a letter then two digits. The one real ambiguity is ``VNN``
(ICD-9 supplementary vs ICD-10 transport accidents); it is read as ICD-9, which
is right for every V code in the eICU cohorts built so far (``V08``, ``V42.7``,
``V62.84``) and would be wrong only for an ICU transport-accident code.
"""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

ICD9_RE = re.compile(r"^(\d{3}|V\d{2}|E\d{3})(\.\w+)?$")
ICD10_RE = re.compile(r"^[A-Z]\d{2}(\.\w+)?$")

OVERRIDES_FILE = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "cohorts", "icd10_to_icd9_overrides.json")


def icd_version(code: str) -> Optional[int]:
    """9, 10, or None for a string that is neither (left untouched)."""
    c = code.strip().upper()
    if ICD9_RE.match(c):
        return 9
    if ICD10_RE.match(c):
        return 10
    return None


def dot_icd9(raw: str) -> str:
    """``4289`` -> ``428.9``; ``E8502`` -> ``E850.2``; ``V5419`` -> ``V54.19``."""
    raw = raw.replace(".", "")
    n = 4 if raw.startswith("E") else 3
    return raw[:n] + ("." + raw[n:] if len(raw) > n else "")


class ICD10To9:
    """Stateful mapper that records what it did, for the cohort manifest.

    Args:
        overrides_path: JSON ``{"map": {icd10: icd9, ...}}``. Defaults to the
            committed table.
        strict: Raise on an ICD-10 code with no mapping instead of keeping it.
    """

    def __init__(self, overrides_path: str = OVERRIDES_FILE,
                 strict: bool = False) -> None:
        from icdmappings import Mapper   # declared in pyproject.toml
        self._mapper = Mapper()
        with open(overrides_path) as fh:
            self.overrides: Dict[str, str] = json.load(fh)["map"]
        self.strict = strict
        self.applied: Dict[str, Tuple[str, str]] = {}   # code -> (target, how)
        self.unmapped: set = set()

    def map_code(self, code: str) -> str:
        """One code string -> its ICD-9 form (ICD-9 and unknown pass through)."""
        if icd_version(code) != 10:
            return code
        if code in self.applied:
            return self.applied[code][0]
        raw = self._mapper.map(code.replace(".", ""), source="icd10",
                               target="icd9")
        if code in self.overrides:
            target, how = self.overrides[code], "override"
        elif raw and raw != "NoDx":
            target, how = dot_icd9(raw), "icd-mappings"
        else:
            if self.strict:
                raise ValueError(
                    f"ICD-10 code {code!r} has no icd-mappings row and no entry "
                    f"in {OVERRIDES_FILE}; add one or drop --strict")
            self.unmapped.add(code)
            return code
        self.applied[code] = (target, how)
        return target

    def map_visit(self, codes: List[str]) -> List[str]:
        """Map a visit's codes, dropping duplicates the mapping creates.

        A stay coded ``428.0`` and ``I50.9`` becomes just ``428.0``; likewise
        two ICD-10 codes with the same ICD-9 target collapse to one, as a
        multi-hot visit would have anyway.
        """
        out, seen = [], set()
        for c in codes:
            m = self.map_code(c)
            if m not in seen:
                seen.add(m)
                out.append(m)
        return out

    def report(self) -> dict:
        """JSON-able record of every mapping applied, for the manifest."""
        return {
            "direction": "icd10->icd9",
            "backend": "icd-mappings (CMS GEMs) + "
                       "cohorts/icd10_to_icd9_overrides.json",
            "mapped": {c: {"to": t, "how": h}
                       for c, (t, h) in sorted(self.applied.items())},
            "unmapped_kept": sorted(self.unmapped),
        }
