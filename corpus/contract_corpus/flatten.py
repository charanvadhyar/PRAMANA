"""Split flattened Solidity files back into their component files.

Etherscan-style flattened sources concatenate many files behind markers like
`// File: @openzeppelin/contracts/token/ERC20/IERC20.sol`. Splitting them lets
deduplication drop the thousands of identical library copies while keeping the
project's own code, and lets the licence filter judge each part on its own.
"""
from __future__ import annotations

import re

FILE_MARKER = re.compile(r"^\s*//\s*File:?\s+(\S+\.(?:sol|vy))\s*$", re.M)
# Older flatteners: "// Dependency file: ..." / "// Root file: ..."
ALT_MARKER = re.compile(r"^\s*//\s*(?:Dependency|Root) file:\s+(\S+\.(?:sol|vy))\s*$", re.M)

SPDX_LINE = re.compile(r"^\s*//\s*SPDX-License-Identifier:.*$", re.M)


def split_flattened(content: str) -> list[tuple[str | None, str]]:
    """Return [(declared_path_or_None, part_content), ...].

    A file without markers is returned whole with path None. Text before the
    first marker (usually the SPDX line and a pragma) is prepended to the first
    part so no licence line is lost; if that preamble carries the only SPDX line,
    it is copied onto every part that lacks one.
    """
    marks = list(FILE_MARKER.finditer(content)) or list(ALT_MARKER.finditer(content))
    if len(marks) < 2:
        return [(None, content)]

    preamble = content[: marks[0].start()]
    pre_spdx = SPDX_LINE.search(preamble)
    parts: list[tuple[str | None, str]] = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(content)
        body = content[m.end():end].strip("\n")
        if i == 0 and preamble.strip():
            body = preamble.rstrip() + "\n\n" + body
        elif pre_spdx and not SPDX_LINE.search(body):
            body = pre_spdx.group(0).strip() + "\n" + body
        if body.strip():
            parts.append((m.group(1), body))
    return parts


OZ_HEADER = re.compile(r"OpenZeppelin Contracts(?:[^\n]*?)\(last updated v(\d+)\.(\d+)\.(\d+)\)")
OZ_HEADER_OLD = re.compile(r"OpenZeppelin Contracts v(\d+)\.(\d+)\.(\d+)")


def library_of(path: str | None, content: str) -> str | None:
    """Name the vendored library a file belongs to, or None for project code."""
    p = (path or "").lower()
    if "@openzeppelin/" in p or OZ_HEADER.search(content[:600]) or OZ_HEADER_OLD.search(content[:600]):
        return "openzeppelin"
    for lib in ("@uniswap/", "@chainlink/", "solmate/", "solady/", "forge-std/", "@layerzerolabs/",
                "@gnosis.pm/", "@aave/", "erc721a/", "hardhat/console.sol"):
        if lib in p:
            return lib.strip("@/").split("/")[0]
    return None
