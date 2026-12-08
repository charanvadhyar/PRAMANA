"""Per-file metadata: Solidity version, OpenZeppelin version, NatSpec coverage, size."""
from __future__ import annotations

import re

from .flatten import OZ_HEADER, OZ_HEADER_OLD

PRAGMA = re.compile(r"pragma\s+solidity\s+([^;]+);")
VER = re.compile(r"(\d+)\.(\d+)\.(\d+)")
FUNC = re.compile(r"^[ \t]*function\s+\w+", re.M)
NATSPEC_BEFORE_FUNC = re.compile(
    r"(?:///[^\n]*\n(?:[ \t]*///[^\n]*\n)*|/\*\*(?:(?!\*/).)*\*/\s*\n)[ \t]*function\s+\w+", re.S)
NATSPEC_TAG = re.compile(r"@(?:notice|dev|param|return)\b")
CONTRACT_DECL = re.compile(r"^\s*(?:abstract\s+)?(contract|interface|library)\s+\w+", re.M)


def solidity_version(code: str) -> tuple[str | None, str | None]:
    """(pragma expression, minimum 'major.minor' it admits) — e.g. ('^0.8.20', '0.8')."""
    m = PRAGMA.search(code)
    if not m:
        return None, None
    expr = m.group(1).strip()
    vs = VER.findall(expr)
    if not vs:
        return expr, None
    lo = min(vs, key=lambda v: tuple(map(int, v)))
    return expr, f"{int(lo[0])}.{int(lo[1])}"


def oz_version(code: str) -> str | None:
    m = OZ_HEADER.search(code) or OZ_HEADER_OLD.search(code)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def oz_import_major(code: str) -> str | None:
    """OZ major implied by import paths: v5 removed e.g. 'security/' and 'Counters'."""
    if "@openzeppelin/" not in code:
        return None
    if re.search(r"@openzeppelin/contracts(?:-upgradeable)?/(?:security/|utils/Counters\.sol|token/ERC20/extensions/draft-)", code):
        return "<=4"
    if re.search(r"@openzeppelin/contracts/utils/ReentrancyGuard\.sol|@openzeppelin/contracts/utils/Pausable\.sol", code):
        return "5"
    return "unknown"


def natspec_stats(code: str) -> tuple[int, int]:
    """(functions, functions with a NatSpec comment directly above)."""
    n_func = len(FUNC.findall(code))
    n_doc = sum(1 for m in NATSPEC_BEFORE_FUNC.finditer(code) if NATSPEC_TAG.search(m.group(0)) or m.group(0).lstrip().startswith("///"))
    return n_func, min(n_doc, n_func)


def kinds(code: str) -> list[str]:
    return sorted({m.group(1) for m in CONTRACT_DECL.finditer(code)})
