"""Variant-type and amino-acid substitution features, parsed from the ClinVar variant name.

``Name`` looks like ``NM_000552.5(VWF):c.4837T>C (p.Ser1613Pro)``. From the protein part we get:

* ``variant_type``: missense / synonymous / nonsense / start_lost / splice_site / other_noncoding.
  Everything without a ``(p.XxxNNNYyy)`` part is noncoding (intronic, UTR, mitochondrial, ...);
  ``c.NNN+1`` / ``c.NNN-2`` style names are the canonical splice sites.
* ``blosum62`` and ``grantham``: how conservative the amino-acid swap is. Only defined for
  missense variants (NaN otherwise; ``variant_type`` already says what the variant is).

BLOSUM62 is higher for common, harmless swaps; Grantham is a distance (higher = more radical:
composition, polarity and volume), so the two point in opposite directions.

No download is needed.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


VARIANT_TYPES = ["missense", "synonymous", "nonsense", "start_lost", "splice_site", "other_noncoding"]

_PROTEIN = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|=|\*)\)")
_SPLICE_SITE = re.compile(r"c\.\*?-?\d+[+-][12][A-Z]>")

THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
    "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
    "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}

_AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
BLOSUM62 = pd.DataFrame(
    [[int(v) for v in line.split()] for line in _BLOSUM62_ROWS.strip().splitlines()],
    index=list(_AA_ORDER),
    columns=list(_AA_ORDER),
)

# Grantham (1974): composition c, polarity p, volume v per amino acid.
_GRANTHAM_PROPS = {
    "A": (0.00, 8.1, 31.0), "R": (0.65, 10.5, 124.0), "N": (1.33, 11.6, 56.0), "D": (1.38, 13.0, 54.0),
    "C": (2.75, 5.5, 55.0), "Q": (0.89, 10.5, 85.0), "E": (0.92, 12.3, 83.0), "G": (0.74, 9.0, 3.0),
    "H": (0.58, 10.4, 96.0), "I": (0.00, 5.2, 111.0), "L": (0.00, 4.9, 111.0), "K": (0.33, 11.3, 119.0),
    "M": (0.00, 5.7, 105.0), "F": (0.00, 5.2, 132.0), "P": (0.39, 8.0, 32.5), "S": (1.42, 9.2, 32.0),
    "T": (0.71, 8.6, 61.0), "W": (0.13, 5.4, 170.0), "Y": (0.20, 6.2, 136.0), "V": (0.00, 5.9, 84.0),
}


def grantham_distance(a: str, b: str) -> float:
    """Grantham distance between two one-letter amino acids (0 = identical, up to 215)."""
    (c1, p1, v1), (c2, p2, v2) = _GRANTHAM_PROPS[a], _GRANTHAM_PROPS[b]
    return 50.723 * float(np.sqrt(1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2))


GRANTHAM = pd.DataFrame(
    [[grantham_distance(a, b) for b in _AA_ORDER] for a in _AA_ORDER],
    index=list(_AA_ORDER),
    columns=list(_AA_ORDER),
)


def parse_variant_name(name) -> dict:
    """Variant type and (for missense) the reference / alternate amino acid of one ClinVar name."""
    out = {"variant_type": "other_noncoding", "ref_aa": None, "alt_aa": None}
    if name is None or (isinstance(name, float) and np.isnan(name)) or name is pd.NA:
        return out
    name = str(name)
    m = _PROTEIN.search(name)
    if m is None:
        if _SPLICE_SITE.search(name):
            out["variant_type"] = "splice_site"
        return out
    ref, pos, alt = m.group(1), int(m.group(2)), m.group(3)
    if alt == "=":
        out["variant_type"] = "synonymous"
    elif alt == "*":
        out["variant_type"] = "nonsense"
    elif ref == "Met" and pos == 1:
        out["variant_type"] = "start_lost"
    elif ref in THREE_TO_ONE and alt in THREE_TO_ONE:
        out.update(variant_type="missense", ref_aa=THREE_TO_ONE[ref], alt_aa=THREE_TO_ONE[alt])
    else:
        out["variant_type"] = "other_noncoding"  # e.g. stop-loss / extension
    return out


def _normalise_ter(name):
    return name.replace("Ter)", "*)") if isinstance(name, str) else name


def add_variant_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``variant_type``, ``blosum62`` and ``grantham`` (the last two for missense only)."""
    frame = frame.copy()
    parsed = pd.DataFrame([parse_variant_name(_normalise_ter(n)) for n in frame["Name"].astype(object)],
                          index=frame.index)
    frame["variant_type"] = parsed["variant_type"]
    ref, alt = parsed["ref_aa"], parsed["alt_aa"]
    ok = ref.notna() & alt.notna()
    blosum = np.full(len(frame), np.nan)
    grantham = np.full(len(frame), np.nan)
    blosum[ok.to_numpy()] = [BLOSUM62.at[r, a] for r, a in zip(ref[ok], alt[ok])]
    grantham[ok.to_numpy()] = [GRANTHAM.at[r, a] for r, a in zip(ref[ok], alt[ok])]
    frame["blosum62"] = blosum
    frame["grantham"] = grantham
    return frame


def variant_type_from_names(names: pd.Series) -> pd.Series:
    """Just the ``variant_type`` column (for reports on frames saved before this feature existed)."""
    return pd.Series([parse_variant_name(_normalise_ter(n))["variant_type"] for n in names.astype(object)],
                     index=names.index, name="variant_type")
