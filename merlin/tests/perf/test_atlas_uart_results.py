import pytest

from merlin.perf.atlas_uart_results import verify


def _transcript(*lines):
    return ("\n".join(lines) + "\n").encode("ascii")


def test_full_host_uart_requires_bound_workload_and_ordered_completion():
    raw = _transcript(
        "ATLAS_KERNEL_BEGIN name=gemma launches_expected=3 launches_completed=0",
        "ATLAS_KERNEL_PROGRESS name=gemma launches_expected=3 launches_completed=1 boundary=prefix",
        "ATLAS_KERNEL_PROGRESS name=gemma launches_expected=3 launches_completed=3 boundary=decode",
        "ATLAS_KERNEL_PASS name=gemma launches_expected=3 launches_completed=3",
    )
    assert verify(raw, "gemma", 3, progress_launches=[1, 3]) == {
        "begin": True,
        "progress_records": 2,
        "final": "PASS",
        "launches_completed": 3,
    }
    with pytest.raises(ValueError, match="workload or launch identity"):
        verify(raw, "pi05", 3)
    with pytest.raises(ValueError, match="progress coverage differs"):
        verify(raw, "gemma", 3, progress_launches=[1, 2, 3])


def test_full_host_uart_rejects_failed_or_incomplete_replay():
    begin = "ATLAS_KERNEL_BEGIN name=pi05 launches_expected=1 launches_completed=0"
    with pytest.raises(ValueError, match="reports failure"):
        verify(_transcript(begin, "ATLAS_KERNEL_FAIL name=pi05 launches_expected=1 launches_completed=0"), "pi05", 1)
    with pytest.raises(ValueError, match="final PASS record missing"):
        verify(_transcript(begin), "pi05", 1)
