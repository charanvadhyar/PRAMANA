"""Language detection, normalisation and lexing used by dedup and decontamination."""
from __future__ import annotations

import hashlib
import re

LINE_COMMENT = re.compile(r"//[^\n]*")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
WS = re.compile(r"\s+")
TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|0x[0-9a-fA-F]+|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||=>|[{}()\[\];,.<>+\-*/%=!&|^~?:]")

SOL_KEYWORDS = set("""
pragma solidity import contract interface library abstract function modifier event error struct enum
mapping address bool string bytes byte uint int public private internal external pure view payable
constant immutable override virtual returns return if else for while do break continue new delete
emit revert require assert try catch memory storage calldata using is constructor fallback receive
unchecked assembly let this super msg tx block type indexed anonymous true false wei gwei ether
seconds minutes hours days weeks
""".split())
_UINT = re.compile(r"^(?:u?int|bytes)\d*$")


def language(content: str) -> str:
    if re.search(r"^\s*pragma\s+solidity", content, re.M) or re.search(r"\bcontract\s+\w+\s*(?:is\b|\{)", content):
        return "solidity"
    if re.search(r"^\s*#\s*(?:@version|pragma version)", content, re.M) or re.search(r"^@external", content, re.M):
        return "vyper"
    if re.search(r"\b(?:interface|library)\s+\w+\s*\{", content):
        return "solidity"
    return "other"


def strip_comments(code: str) -> str:
    code = BLOCK_COMMENT.sub(" ", code)
    return LINE_COMMENT.sub(" ", code)


def exact_hash(code: str) -> str:
    """Hash that ignores comments and whitespace (so re-formatted copies collide)."""
    norm = WS.sub(" ", strip_comments(code)).strip()
    return hashlib.sha256(norm.encode()).hexdigest()


def lex(code: str, rename_identifiers: bool = True) -> list[str]:
    """Token stream with comments removed, string literals collapsed and, optionally,
    user identifiers renamed to ID so renamed clones still match."""
    code = STRING.sub('"S"', strip_comments(code))
    toks = TOKEN.findall(code)
    if not rename_identifiers:
        return toks
    out = []
    for t in toks:
        if t[0].isalpha() or t[0] in "_$":
            out.append(t if (t in SOL_KEYWORDS or _UINT.match(t)) else "ID")
        else:
            out.append(t)
    return out


def structural_hash(code: str) -> str:
    """Hash of the identifier-renamed token stream (an AST-shape proxy)."""
    return hashlib.sha256(" ".join(lex(code)).encode()).hexdigest()
