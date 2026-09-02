from pathlib import Path
import pytest

from .information_metrics import bit_density, bit_transition_rate, byte_entropy
from .vcd_metrics import alu_operation_trace, analyze_vcd


def test_information_metrics():
    assert byte_entropy(b"\x00" * 32) == 0.0
    assert byte_entropy(bytes(range(256))) == 8.0
    assert bit_density(b"\xff\x00") == 0.5
    assert bit_transition_rate(b"\x00\xff") == 1.0


def test_existing_vcd():
    path = Path(__file__).parents[2] / "simplestart" / "wave.vcd"
    if not path.exists():
        pytest.skip("optional simplestart/wave.vcd fixture is not present")
    report = analyze_vcd(path)
    assert report["signals"] > 0
    assert report["total_bit_toggles"] > 0
    assert [event["operation"] for event in alu_operation_trace(path)] == [
        "add", "subtract", "and", "xor"
    ]
