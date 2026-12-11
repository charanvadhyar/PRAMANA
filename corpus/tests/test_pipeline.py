from contract_corpus import licence, meta, normalize
from contract_corpus.dedup import near_duplicate_clusters
from contract_corpus.decontam import BenchmarkIndex
from contract_corpus.flatten import library_of, split_flattened

TOKEN = """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @notice A simple vault
contract Vault {
    mapping(address => uint256) public balances;

    /// @notice Deposit ether
    function deposit() external payable { balances[msg.sender] += msg.value; }

    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "low");
        balances[msg.sender] -= amount;
        (bool ok,) = msg.sender.call{value: amount}("");
        require(ok);
    }
}
"""


def test_licence_classes():
    assert licence.detect(TOKEN).licence_ok
    assert licence.detect("// SPDX-License-Identifier: BUSL-1.1\ncontract A{}").licence_class == "source_available"
    assert not licence.detect("// SPDX-License-Identifier: UNLICENSED\ncontract A{}").licence_ok
    assert not licence.detect("contract A{}").licence_ok
    assert licence.detect("// SPDX-License-Identifier: GPL-3.0-or-later\ncontract A{}").licence_ok
    assert not licence.detect("// SPDX-License-Identifier: AGPL-3.0\ncontract A{}").licence_ok
    assert licence.detect("// SPDX-License-Identifier: MIT OR BUSL-1.1\ncontract A{}").licence_ok
    # a flattened file with one BUSL part is rejected as a whole
    assert not licence.detect("// SPDX-License-Identifier: MIT\n// SPDX-License-Identifier: BUSL-1.1\n").licence_ok
    # an empty or operator-only expression must not crash; it counts as unknown
    assert licence.detect("// SPDX-License-Identifier: ()\ncontract A{}").licence_class == "unknown"
    assert licence.detect("/* Permission is hereby granted, free of charge, to any person */ contract A{}").licence_src == "header_text"


def test_flatten_split_and_library():
    flat = ("// SPDX-License-Identifier: MIT\n\n// File: @openzeppelin/contracts/utils/Context.sol\n"
            "pragma solidity ^0.8.0;\nabstract contract Context {}\n\n// File: contracts/Token.sol\n"
            "pragma solidity ^0.8.0;\ncontract Token is Context {}\n")
    parts = split_flattened(flat)
    assert [p for p, _ in parts] == ["@openzeppelin/contracts/utils/Context.sol", "contracts/Token.sol"]
    assert all("SPDX-License-Identifier: MIT" in b for _, b in parts)
    assert library_of(parts[0][0], parts[0][1]) == "openzeppelin"
    assert library_of(parts[1][0], parts[1][1]) is None


def test_meta():
    assert meta.solidity_version(TOKEN) == ("^0.8.20", "0.8")
    assert meta.solidity_version("pragma solidity >=0.6.0 <0.9.0;") == (">=0.6.0 <0.9.0", "0.6")
    nf, nd = meta.natspec_stats(TOKEN)
    assert (nf, nd) == (2, 1)
    assert normalize.language(TOKEN) == "solidity"


def test_hashes_ignore_comments_and_renames():
    reformatted = TOKEN.replace("    ", "\t").replace("/// @notice Deposit ether\n", "")
    assert normalize.exact_hash(TOKEN) == normalize.exact_hash(reformatted)
    renamed = TOKEN.replace("balances", "bals").replace("Vault", "Safe")
    assert normalize.exact_hash(TOKEN) != normalize.exact_hash(renamed)
    assert normalize.structural_hash(TOKEN) == normalize.structural_hash(renamed)


def test_near_dup_clusters():
    a = TOKEN
    b = TOKEN.replace('"low"', '"insufficient"').replace("uint256 amount", "uint256 amt")
    c = "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.0;\ncontract Other { " + \
        " ".join(f"function f{i}(uint x) public pure returns(uint){{return x*{i}+{i*i};}}" for i in range(30)) + "}"
    cl = near_duplicate_clusters([a, b, c], threshold=0.7, processes=1)
    assert cl[0] == cl[1] and cl[2] != cl[0]


def test_decontam():
    idx = BenchmarkIndex()
    idx.add(TOKEN, "bench:vault")
    r = idx.check(TOKEN)
    assert r["bench_overlap"] == 1.0 and r["bench_struct_match"] == "bench:vault" and r["contaminated"]
    assert not idx.check("pragma solidity ^0.8.0; contract Z { function g() public {} }")["contaminated"]
    # a benchmark function hidden inside a long unrelated file is still caught
    fn = TOKEN[TOKEN.index("    function withdraw"):TOKEN.rindex("}")]
    idx2 = BenchmarkIndex()
    idx2.add(fn, "fnbench:withdraw")
    filler = " ".join(f"function f{i}(uint x) public pure returns(uint){{return x*{i};}}" for i in range(60))
    host = "pragma solidity ^0.8.0; contract Big { " + filler + fn + "}"
    r2 = idx2.check(host)
    assert r2["bench_overlap"] < 0.5 and r2["bench_item_cover"] >= 0.8 and r2["contaminated"]
