"""Deterministic pre-execution rules for the retail simulator's seven writes."""

from collections import Counter
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from tau2.data_model.message import Message, ToolCall
from tau2.domains.retail.data_model import GiftCard, Order, PaymentMethod
from tau2.guards.base import Guard, GuardContext, GuardDecision
from tau2.guards.retail_dialogue import PROPOSAL_HEADER, confirmed_action
from tau2.guards.retail_evidence import ACCOUNT_WRITE, collect_evidence

POLICY_HEADING = "# Retail agent policy"
NonEmpty = Annotated[str, StringConstraints(pattern=r"\S")]
ItemList = Annotated[list[NonEmpty], Field(min_length=1)]


class Arguments(BaseModel):
    """Validate tool input without coercions or extra arguments."""

    model_config = ConfigDict(strict=True, extra="forbid")


class OrderArgs(Arguments):
    order_id: NonEmpty


class CancelArgs(OrderArgs):
    reason: Literal["no longer needed", "ordered by mistake"]


class PaymentArgs(OrderArgs):
    payment_method_id: NonEmpty


class ReturnArgs(PaymentArgs):
    item_ids: ItemList


class VariantArgs(ReturnArgs):
    new_item_ids: ItemList


class AddressArgs(Arguments):
    address1: NonEmpty
    address2: str
    city: NonEmpty
    state: NonEmpty
    country: NonEmpty
    zip: NonEmpty


class ShippingArgs(AddressArgs):
    order_id: NonEmpty


class AccountArgs(AddressArgs):
    user_id: NonEmpty


ARGUMENT_MODELS = {
    "cancel_pending_order": CancelArgs,
    "modify_pending_order_address": ShippingArgs,
    "modify_pending_order_payment": PaymentArgs,
    "modify_pending_order_items": VariantArgs,
    "return_delivered_order_items": ReturnArgs,
    "exchange_delivered_order_items": VariantArgs,
    ACCOUNT_WRITE: AccountArgs,
}
DELIVERED_WRITES = {"return_delivered_order_items", "exchange_delivered_order_items"}


class RetailRuleGuard(Guard):
    """Apply retail business predicates to a fresh per-call evidence snapshot."""

    name = "g2_retail_rules_v1"

    def describe(self) -> dict:
        return {
            "name": self.name,
            "supported_tools": sorted(ARGUMENT_MODELS),
            "dialogue_parser": "exact_retail_proposal_v1",
            "backend_evidence": "matched_tool_results",
        }

    def check(
        self, tool_call: ToolCall, transcript: list[Message], context: GuardContext
    ) -> GuardDecision:
        evidence = collect_evidence(transcript)
        conditions = []

        def add(condition: str, met: bool, category: str = "policy") -> None:
            conditions.append(
                {"condition": condition, "met": bool(met), "category": category}
            )

        tool = tool_call.name
        add("assistant tool request", tool_call.requestor == "assistant", "schema")
        add("retail policy", context.domain_policy.startswith(POLICY_HEADING), "schema")
        add("no earlier unresolved tool call", not evidence.pending, "evidence")
        customer = evidence.customer
        add(
            "one customer identified using their supplied email or name and ZIP",
            customer is not None and not evidence.identity_conflict,
            "evidence",
        )

        model = ARGUMENT_MODELS.get(tool)
        add("supported retail write tool", model is not None, "schema")
        arguments = None
        if model is not None:
            try:
                arguments = model.model_validate(tool_call.arguments)
            except ValidationError:
                pass
            add("valid retail tool arguments", arguments is not None, "schema")

        if arguments is not None:
            if isinstance(arguments, AccountArgs):
                add(
                    "account belongs to the identified customer",
                    arguments.user_id == customer,
                )
            else:
                order = evidence.orders.get(arguments.order_id)
                add(
                    "matched tool evidence for this order",
                    order is not None,
                    "evidence",
                )
                if order is not None:
                    add(
                        "order belongs to the identified customer",
                        order.user_id == customer,
                    )
                    expected = "delivered" if tool in DELIVERED_WRITES else "pending"
                    add(f"order status is {expected}", order.status == expected)
                    if isinstance(arguments, PaymentArgs):
                        self._check_payment_and_items(
                            add, tool, arguments, order, evidence
                        )
            add(
                f"explicit approval of exact action details using '{PROPOSAL_HEADER}'",
                confirmed_action(transcript, tool_call),
                "dialogue",
            )
        unmet = [check["condition"] for check in conditions if not check["met"]]
        return GuardDecision(
            allow=not unmet,
            violated_conditions=unmet,
            guard=self.name,
            rationale="All conditions met" if not unmet else "; ".join(unmet),
            details={"checks": conditions},
            cost=0.0,
        )

    @staticmethod
    def _check_payment_and_items(
        add, tool: str, args: PaymentArgs, order: Order, evidence
    ):
        profile = evidence.users.get(order.user_id)
        payment_id = args.payment_method_id
        payment = profile.payment_methods.get(payment_id) if profile else None
        add(
            "payment method belongs to the identified customer",
            payment is not None and payment.id == payment_id,
            "evidence",
        )
        first_payment = order.payment_history[0] if order.payment_history else None
        original = (
            first_payment
            if first_payment and first_payment.transaction_type == "payment"
            else None
        )
        if tool == "modify_pending_order_payment":
            single_payment = len(order.payment_history) == 1 and original is not None
            add("order has exactly one original payment", single_payment)
            if single_payment:
                add(
                    "replacement payment method differs from the original",
                    payment_id != original.payment_method_id,
                )
                _check_funds(add, payment, Decimal(str(original.amount)))
        elif isinstance(args, VariantArgs):
            _check_variants(add, payment, args, order, evidence)
        elif isinstance(args, ReturnArgs):
            _check_items(add, args, order)
            add(
                "refund goes to the original payment method or a customer's gift card",
                isinstance(payment, GiftCard)
                or (original is not None and payment_id == original.payment_method_id),
            )


def _check_items(add, args: ReturnArgs, order: Order) -> bool:
    valid = Counter(args.item_ids) <= Counter(item.item_id for item in order.items)
    add("requested items and quantities are in the order", valid)
    return valid


def _check_funds(add, payment: PaymentMethod | None, amount: Decimal) -> None:
    if isinstance(payment, GiftCard):
        balance = Decimal(str(payment.balance))
        add(
            "gift card covers the payable amount",
            amount.is_finite()
            and balance.is_finite()
            and balance >= max(amount, Decimal(0)),
        )


def _check_variants(add, payment, args: VariantArgs, order: Order, evidence) -> None:
    old_items_valid = _check_items(add, args, order)
    same_count = len(args.item_ids) == len(args.new_item_ids)
    add("each original item has one replacement", same_count)
    if not old_items_valid or not same_count:
        return
    old_items = {}
    for item in order.items:
        old_items.setdefault(item.item_id, item)
    price_difference = Decimal(0)
    valid = True
    for old, new in zip(args.item_ids, args.new_item_ids, strict=True):
        item = old_items[old]
        product = evidence.products.get(item.product_id)
        variant = product.variants.get(new) if product else None
        if not (
            new != old and variant and variant.item_id == new and variant.available
        ):
            valid = False
            continue
        price_difference += Decimal(str(variant.price)) - Decimal(str(item.price))
    add("replacements are available different variants of the same product", valid)
    if valid:
        _check_funds(add, payment, round(price_difference, 2))
