import pytest

from contract_corpus import verify

SOURCES = {
    "src/IOwned.sol": "// SPDX-License-Identifier: MIT\npragma solidity ^0.8.20;\n\ninterface IOwned { function owner() external view returns (address); }\n",
    "src/Vault.sol": """// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import {IOwned} from "./IOwned.sol";

contract Vault is IOwned {
    address public owner;
    mapping(address => uint256) public balances;

    event Withdrawn(address indexed who, uint256 amount);

    /// @notice Withdraw `amount` wei held for the caller.
    /// @dev Reverts if the caller's balance is too low. Emits Withdrawn.
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "low");
        balances[msg.sender] -= amount;
        (bool ok,) = msg.sender.call{value: amount}("");
        require(ok, "send");
        emit Withdrawn(msg.sender, amount);
    }

    function deposit() external payable { balances[msg.sender] += msg.value; }
}
""",
}
VERSION = "0.8.20+commit.a1b79de6"


@pytest.fixture(scope="module")
def compiled():
    if verify.solc_path(VERSION) is None:
        pytest.skip("solc 0.8.20 not installable here")
    res = verify.compile_sources(VERSION, SOURCES, verify.settings_for_ast('{"evmVersion": "paris"}'))
    assert res["ok"], res["error"]
    return res


def test_pairs_from_ast(compiled):
    ast = compiled["output"]["sources"]["src/Vault.sol"]["ast"]
    rows = verify.extract_pairs(ast, SOURCES["src/Vault.sol"], dict(compilation_id="c1", path="src/Vault.sol"))
    assert [r["function"] for r in rows] == ["withdraw"]          # deposit body is one line: too short
    r = rows[0]
    assert r["natspec"].startswith("@notice Withdraw")
    assert verify.HOLE in r["context"] and r["body"] not in r["context"]
    assert r["context"].startswith("pragma solidity") and 'import {IOwned}' in r["context"]
    # splicing the reference body back restores the file byte for byte
    holed = verify.splice(SOURCES["src/Vault.sol"], r["body_start"], r["body_len"], verify.HOLE)
    assert verify.splice(holed, r["body_start"], len(verify.HOLE.encode()), r["body"]) == SOURCES["src/Vault.sol"]


def test_gate_rejects_broken_completion(compiled):
    ast = compiled["output"]["sources"]["src/Vault.sol"]["ast"]
    r = verify.extract_pairs(ast, SOURCES["src/Vault.sol"], dict(compilation_id="c1", path="src/Vault.sol"))[0]
    for body, ok in [(r["body"], True), ("{ balances[msg.sender] -= amount; }", True), ("{ return amount; }", False),
                     ("{ undefinedCall(); }", False)]:
        src = dict(SOURCES)
        src["src/Vault.sol"] = verify.splice(src["src/Vault.sol"], r["body_start"], r["body_len"], body)
        assert verify.compile_sources(VERSION, src, verify.settings_for_ast(None))["ok"] is ok, body


def test_flattened_part_filter(compiled):
    ast = compiled["output"]["sources"]["src/Vault.sol"]["ast"]
    meta = dict(compilation_id="c1", path="src/Vault.sol")
    assert verify.extract_pairs(ast, SOURCES["src/Vault.sol"], meta, kept_parts=["contract Other {}"]) == []
    assert len(verify.extract_pairs(ast, SOURCES["src/Vault.sol"], meta, kept_parts=[SOURCES["src/Vault.sol"]])) == 1
