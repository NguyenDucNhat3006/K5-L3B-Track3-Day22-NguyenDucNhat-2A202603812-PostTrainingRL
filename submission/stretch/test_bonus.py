import pytest

from submission.stretch.dr_grpo import dr_grpo_loss
from submission.stretch.json_verifier import verify_net_quantity


@pytest.mark.parametrize(("text", "expected"), [
    ('{"net_quantity": -12}', 1.0),
    ('{"net_quantity": 21}', 0.0),
    ('{"net_quantity": true}', 0.0),
    ('{"net_quantity": -12.0}', 0.0),
    ('{"net_quantity": 21, "net_quantity": -12}', 0.0),
    ('{"net_quantity": -12, "extra": {"key": 1, "key": 2}}', 0.0),
    ('{"net_quantity": -12, "extra": NaN}', 0.0),
])
def test_json_verifier(text, expected):
    assert verify_net_quantity(text, "-12") == expected
    assert verify_net_quantity('{"net_quantity": true}', "1") == 0.0


def test_dr_grpo_fixed_denominator():
    # The active sum is -1 + 1 + 1 + 1 = 2. Two completions at limit 4 give 2/8.
    assert dr_grpo_loss([[-1, 99], [1, 1, 1]], [[1, 0], [1, 1, 1]], 4) == 0.25
    assert dr_grpo_loss([[1]], [[0]], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 1]], [[1, 1]], 1)
