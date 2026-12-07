"""Local CPU and Apple MPS tests for the L0-L3 workload, 5 oracles, and blinded fault injector."""

from __future__ import annotations

import pytest
import torch

from axiom.faults.injector import BlindedCaseRegistry, get_fault_config
from axiom.harness.runner import execute_action


def test_blinded_case_registry_and_clean_l0_l3_cpu() -> None:
    reg = BlindedCaseRegistry()
    cid = reg.register_case("F00")
    assert cid.startswith("case_")
    assert "F00" not in cid
    fault = reg.resolve(cid)

    for action_id in ("A00", "A01", "A02", "A06", "A07", "A08", "A10", "A11", "A17", "A19"):
        obs = execute_action(
            action_id=action_id, fault=fault, seed=1001, device_str="cpu", case_id=cid
        )
        assert obs.symbol == "PASS", f"Expected PASS on F00/{action_id}, got {obs.symbol}: {obs.metrics}"
        assert obs.execution_cost.wall_seconds >= 0.0


def test_fault_signatures_discriminate_as_designed_on_cpu() -> None:
    # F05 (tile boundary): PASS on aligned A06 (seq=128), FAIL on unaligned A07 (seq=131)
    f05 = get_fault_config("F05")
    assert execute_action(action_id="A06", fault=f05, seed=1002, device_str="cpu").symbol == "PASS"
    assert execute_action(action_id="A07", fault=f05, seed=1002, device_str="cpu").symbol == "FAIL"

    # F07 (causal mask leak): caught cleanly by metamorphic A01
    f07 = get_fault_config("F07")
    assert execute_action(action_id="A01", fault=f07, seed=1002, device_str="cpu").symbol == "FAIL"

    # F08 (backward-only defect): forward A10 is 100% PASS, backward A08/A11 is FAIL
    f08 = get_fault_config("F08")
    assert execute_action(action_id="A10", fault=f08, seed=1002, device_str="cpu").symbol == "PASS"
    assert execute_action(action_id="A08", fault=f08, seed=1002, device_str="cpu").symbol == "FAIL"

    # F03 (silent grad corruption): forward A10 is PASS, backward A11 is FAIL
    f03 = get_fault_config("F03")
    assert execute_action(action_id="A10", fault=f03, seed=1002, device_str="cpu").symbol == "PASS"
    assert execute_action(action_id="A11", fault=f03, seed=1002, device_str="cpu").symbol == "FAIL"

    # F10 (checkpoint restore drift): caught by A17
    f10 = get_fault_config("F10")
    assert execute_action(action_id="A17", fault=f10, seed=1002, device_str="cpu").symbol == "FAIL"


@pytest.mark.mps
def test_macbook_mps_clean_and_fault_execution() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    f00 = get_fault_config("F00")
    obs_clean = execute_action(action_id="A10", fault=f00, seed=1005, device_str="mps")
    assert obs_clean.symbol == "PASS", f"MPS clean A10 failed: {obs_clean.metrics}"
    assert obs_clean.execution_cost.mps_seconds > 0.0

    # F07 on MPS
    f07 = get_fault_config("F07")
    obs_leak = execute_action(action_id="A01", fault=f07, seed=1005, device_str="mps")
    assert obs_leak.symbol == "FAIL"
