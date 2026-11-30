import pytest

from tau2.guards.consent import confirms_write


@pytest.mark.parametrize(
    "reply,approved",
    [
        ("Yes, please go ahead and update the address to Suite 641. Thank you!", True),
        ("Yes, please go ahead and update the address to Suite 642. Thank you!", False),
        ("Yes, but update the address to Suite 642.", False),
        ("Thanks!", False),
    ],
)
def test_repeated_value_is_bound_to_the_pending_field(reply, approved):
    assert (
        confirms_write(
            reply,
            "modify_pending_order_address",
            {"address2": "Suite 641", "order_id": "Suite 642"},
        )
        is approved
    )
