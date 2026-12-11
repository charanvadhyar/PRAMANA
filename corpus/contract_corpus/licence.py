"""Licence detection and policy for smart-contract source files.

Every file gets:
  spdx_ids      all SPDX identifiers found (a flattened file can hold several)
  licence_src   'spdx' | 'header_text' | 'none'
  licence_class permissive | weak_copyleft | strong_copyleft | network_copyleft |
                source_available | proprietary | unknown | none
  licence_ok    whether the policy admits the file into the training set

A file is admitted only if EVERY licence it carries is admitted. One BUSL or
UNLICENSED section inside a flattened file rejects the whole file (splitting
flattened files first, see flatten.py, keeps the clean parts).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+\-() ]+?)\s*(?:\*/|$)", re.M)

PERMISSIVE = {
    "MIT", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "ISC", "UNLICENSE", "CC0-1.0",
    "0BSD", "WTFPL", "ZLIB", "BSL-1.0", "MIT-0", "ARTISTIC-2.0", "CC-BY-4.0",
}
WEAK_COPYLEFT = {
    "LGPL-2.1", "LGPL-2.1-ONLY", "LGPL-2.1-OR-LATER", "LGPL-3.0", "LGPL-3.0-ONLY",
    "LGPL-3.0-OR-LATER", "MPL-2.0", "EPL-2.0",
}
STRONG_COPYLEFT = {
    "GPL-2.0", "GPL-2.0-ONLY", "GPL-2.0-OR-LATER", "GPL-3.0", "GPL-3.0-ONLY",
    "GPL-3.0-OR-LATER", "GPL-2.0+", "GPL-3.0+",
}
NETWORK_COPYLEFT = {"AGPL-3.0", "AGPL-3.0-ONLY", "AGPL-3.0-OR-LATER"}
SOURCE_AVAILABLE = {"BUSL-1.1", "BUSL", "BSL-1.1", "SSPL-1.0", "ELASTIC-2.0"}
PROPRIETARY = {"UNLICENSED", "NONE", "NOASSERTION", "PROPRIETARY", "UNLICENCED"}
NON_COMMERCIAL_PREFIX = ("CC-BY-NC",)

# Default policy: permissive + copyleft code is admitted (licence notice kept in
# provenance); AGPL, BUSL, non-commercial, proprietary and unlicensed files are not.
DEFAULT_ALLOWED = {"permissive", "weak_copyleft", "strong_copyleft"}

HEADER_TEXT = [
    (re.compile(r"GNU AFFERO GENERAL PUBLIC LICENSE|Affero General Public License", re.I), "AGPL-3.0"),
    (re.compile(r"GNU LESSER GENERAL PUBLIC LICENSE|Lesser General Public License", re.I), "LGPL-3.0"),
    (re.compile(r"GNU GENERAL PUBLIC LICENSE|GNU General Public License", re.I), "GPL-3.0"),
    (re.compile(r"Permission is hereby granted, free of charge", re.I), "MIT"),
    (re.compile(r"Licensed under the Apache License, Version 2\.0", re.I), "APACHE-2.0"),
    (re.compile(r"Business Source License", re.I), "BUSL-1.1"),
    (re.compile(r"This is free and unencumbered software released into the public domain", re.I), "UNLICENSE"),
]


def _norm(tok: str) -> str:
    return tok.strip().strip("()").upper()


def _split_expr(expr: str) -> list[str]:
    """'MIT OR Apache-2.0' -> ['MIT', 'APACHE-2.0'] (AND/OR/WITH all split)."""
    parts = re.split(r"\s+(?:OR|AND|WITH)\s+", expr.strip(), flags=re.I)
    return [n for n in (_norm(p) for p in parts) if n]


def classify_id(lid: str) -> str:
    lid = _norm(lid)
    if lid in PERMISSIVE:
        return "permissive"
    if lid in WEAK_COPYLEFT:
        return "weak_copyleft"
    if lid in STRONG_COPYLEFT:
        return "strong_copyleft"
    if lid in NETWORK_COPYLEFT:
        return "network_copyleft"
    if lid in SOURCE_AVAILABLE:
        return "source_available"
    if lid in PROPRIETARY or lid.startswith(NON_COMMERCIAL_PREFIX) or lid.startswith("SEE LICENSE"):
        return "proprietary"
    return "unknown"


# Most permissive class wins inside an "A OR B" expression; the most restrictive
# class across separate expressions decides the file.
_RANK = ["permissive", "weak_copyleft", "strong_copyleft", "network_copyleft",
         "source_available", "proprietary", "unknown", "none"]


@dataclass
class LicenceInfo:
    spdx_ids: list[str]
    licence_src: str
    licence_class: str
    licence_ok: bool


def detect(content: str, allowed: set[str] = DEFAULT_ALLOWED) -> LicenceInfo:
    exprs = [m.group(1) for m in SPDX_RE.finditer(content)]
    src = "spdx"
    if not exprs:
        head = content[:4000]
        for rx, lid in HEADER_TEXT:
            if rx.search(head):
                exprs = [lid]
                src = "header_text"
                break
    if not exprs:
        return LicenceInfo([], "none", "none", False)

    ids: list[str] = []
    expr_classes: list[str] = []
    for e in exprs:
        parts = _split_expr(e)
        ids.extend(parts)
        if not parts:  # e.g. "SPDX-License-Identifier: ()" or only operators
            cls = "unknown"
        elif re.search(r"\sOR\s", e, re.I):
            cls = min((classify_id(p) for p in parts), key=_RANK.index)
        else:
            cls = max((classify_id(p) for p in parts), key=_RANK.index)
        expr_classes.append(cls)
    file_class = max(expr_classes, key=_RANK.index)
    uniq = sorted(set(ids))
    return LicenceInfo(uniq, src, file_class, file_class in allowed)
