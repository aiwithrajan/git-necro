"""Deterministic 40-commit haunted e-commerce repo generator for GitNecro.

Generates a loose-object Python repository (``gc.auto = 0``, no ``git gc``)
where commit #17 introduces a negative-total bug in ``calculate_order_total``
specifically when ``discount_pct > 50``, followed by 23 realistic commits that
do not touch the buggy branch so ``git revert --no-commit`` applies cleanly.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_HEX38_RE = re.compile(r"^[0-9a-f]{38}$")


@dataclass(frozen=True)
class HauntedRepoInfo:
    """Metadata describing a generated 40-commit haunted repository."""

    repo_path: Path
    good_sha: str
    culprit_sha: str
    head_sha: str
    commit_shas: tuple[str, ...]
    loose_object_count: int


def _run_git(
    repo_path: Path,
    args: list[str],
    env: dict[str, str] | None = None,
) -> str:
    """Execute a git command with ``shell=False`` inside ``repo_path``."""
    proc = subprocess.run(
        ["git", "-C", str(repo_path), *args],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _count_loose_objects(repo_path: Path) -> int:
    """Count loose ``<2-hex>/<38-hex>`` files in ``.git/objects``."""
    objects_dir = repo_path / ".git" / "objects"
    if not objects_dir.is_dir():
        return 0
    count = 0
    for subdir in objects_dir.iterdir():
        if subdir.is_dir() and _HEX2_RE.fullmatch(subdir.name.lower()):
            for obj_file in subdir.iterdir():
                if obj_file.is_file() and _HEX38_RE.fullmatch(obj_file.name.lower()):
                    count += 1
    return count


def _write_repo_file(repo_path: Path, rel_path: str, content: str) -> None:
    """Write UTF-8 file relative to ``repo_path``, creating parent directories."""
    target = repo_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _commit_step(
    repo_path: Path,
    step_index: int,
    message: str,
    files: dict[str, str],
) -> str:
    """Apply file updates, stage, commit with deterministic timestamp, return SHA."""
    for rel_path, content in files.items():
        _write_repo_file(repo_path, rel_path, content)

    _run_git(repo_path, ["add", "--", *files.keys()])

    commit_dt = datetime(2026, 10, 1, 9, 0, 0, tzinfo=timezone.utc) + timedelta(
        hours=6 * step_index
    )
    iso_ts = commit_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    authors = [
        ("Maya Lin", "maya@shopcheckout.dev"),
        ("Devon Brooks", "devon@shopcheckout.dev"),
        ("Priya Nair", "priya@shopcheckout.dev"),
    ]
    author_name, author_email = authors[step_index % len(authors)]

    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": author_name,
            "GIT_AUTHOR_EMAIL": author_email,
            "GIT_AUTHOR_DATE": iso_ts,
            "GIT_COMMITTER_NAME": author_name,
            "GIT_COMMITTER_EMAIL": author_email,
            "GIT_COMMITTER_DATE": iso_ts,
        }
    )

    _run_git(repo_path, ["commit", "-m", message], env=env)
    return _run_git(repo_path, ["rev-parse", "HEAD"])


def _build_pricing_source(
    *,
    has_validators: bool = False,
    has_tax_tiers: bool = False,
    has_shipping_param: bool = False,
    has_line_item: bool = False,
    has_round_helper: bool = False,
    has_bulk_tier: bool = False,
    bulk_tier_50: bool = False,
    has_compute_tax: bool = False,
    use_round_half_up_in_tax: bool = False,
    use_buggy_clearance: bool = False,
    docstring_v2: bool = False,
    has_batch_summary: bool = False,
    has_checkout_summary: bool = False,
) -> str:
    """Render deterministic ``src/shop_checkout/pricing.py`` variants across history."""
    lines: list[str] = ['"""Core pricing and order total calculations for shop_checkout."""', "", "from __future__ import annotations"]
    if has_checkout_summary:
        lines.append("from dataclasses import dataclass")
    lines.append("")

    if has_tax_tiers:
        lines.extend(
            [
                "",
                "TAX_TIERS: dict[str, float] = {",
                '    "OR": 0.0,',
                '    "CA": 0.0725,',
                '    "NY": 0.08875,',
                '    "WA": 0.065,',
                '    "TX": 0.0625,',
                "}",
                "",
                "",
                "def resolve_tax_rate(region: str) -> float:",
                '    """Look up regional sales tax rate, defaulting to 0.0 for unknown codes."""',
                "    return TAX_TIERS.get(region.strip().upper(), 0.0)",
            ]
        )

    if has_validators:
        lines.extend(
            [
                "",
                "",
                "def validate_subtotal(subtotal_cents: int) -> None:",
                '    """Ensure order subtotal is a non-negative integer cent amount."""',
                "    if subtotal_cents < 0:",
                '        raise ValueError("subtotal_cents must be non-negative")',
                "",
                "",
                "def validate_discount_pct(discount_pct: int) -> None:",
                '    """Ensure discount percentage falls within [0, 100]."""',
                "    if not 0 <= discount_pct <= 100:",
                '        raise ValueError("discount_pct must be between 0 and 100")',
            ]
        )

    if has_round_helper:
        lines.extend(
            [
                "",
                "",
                "def round_half_up_cents(amount: float) -> int:",
                '    """Round fractional cents half-up to the nearest integer cent."""',
                "    if amount >= 0:",
                "        return int(amount + 0.5)",
                "    return int(amount - 0.5)",
            ]
        )

    if has_compute_tax:
        tax_expr = (
            "round_half_up_cents(amount_cents * tax_rate)"
            if use_round_half_up_in_tax
            else "round(amount_cents * tax_rate)"
        )
        lines.extend(
            [
                "",
                "",
                "def _compute_tax_cents(amount_cents: int, tax_rate: float) -> int:",
                '    """Compute sales tax in integer cents for a discounted subtotal."""',
                f"    return {tax_expr}",
            ]
        )

    sig_params = [
        "    subtotal_cents: int,",
        "    discount_pct: int = 0,",
        "    tax_rate: float = 0.0,",
    ]
    if has_shipping_param:
        sig_params.append("    shipping_cents: int = 0,")

    doc_text = (
        '    """Calculate final order total in cents with discount, rounded tax, and shipping."""'
        if docstring_v2
        else '    """Calculate final order total in cents after discount and tax."""'
    )

    lines.extend(["", "", "def calculate_order_total(", *sig_params, ") -> int:", doc_text])

    if has_validators:
        lines.extend(
            [
                "    validate_subtotal(subtotal_cents)",
                "    validate_discount_pct(discount_pct)",
            ]
        )
    else:
        lines.extend(
            [
                "    if subtotal_cents < 0:",
                '        raise ValueError("subtotal_cents must be non-negative")',
                "    if not 0 <= discount_pct <= 100:",
                '        raise ValueError("discount_pct must be between 0 and 100")',
            ]
        )

    lines.extend(
        [
            "    if tax_rate < 0.0:",
            '        raise ValueError("tax_rate must be non-negative")',
        ]
    )
    if has_shipping_param:
        lines.extend(
            [
                "    if shipping_cents < 0:",
                '        raise ValueError("shipping_cents must be non-negative")',
            ]
        )
    lines.append("")

    if use_buggy_clearance:
        lines.extend(
            [
                "    if discount_pct > 50:",
                "        # Clearance tier fast-path: base 50% plus extra clearance slice",
                "        base_discount = subtotal_cents // 2",
                "        extra_discount = (subtotal_cents * discount_pct) // 100",
                "        discount_cents = base_discount + extra_discount",
                "        discounted_subtotal = subtotal_cents - discount_cents",
                "    else:",
                "        discount_cents = (subtotal_cents * discount_pct) // 100",
                "        discounted_subtotal = subtotal_cents - discount_cents",
            ]
        )
    else:
        lines.extend(
            [
                "    discount_cents = (subtotal_cents * discount_pct) // 100",
                "    discounted_subtotal = subtotal_cents - discount_cents",
            ]
        )

    lines.append("")
    if has_compute_tax:
        lines.append("    tax_cents = _compute_tax_cents(discounted_subtotal, tax_rate)")
    else:
        lines.append("    tax_cents = round(discounted_subtotal * tax_rate)")

    if has_shipping_param:
        lines.append("    return discounted_subtotal + tax_cents + shipping_cents")
    else:
        lines.append("    return discounted_subtotal + tax_cents")

    if has_line_item:
        lines.extend(
            [
                "",
                "",
                "def calculate_line_item_cents(unit_cents: int, quantity: int) -> int:",
                '    """Compute line item subtotal in cents."""',
                "    if unit_cents < 0 or quantity < 0:",
                '        raise ValueError("unit_cents and quantity must be non-negative")',
                "    return unit_cents * quantity",
            ]
        )

    if has_bulk_tier:
        tier_lines = [
            "    if total_units >= 50:" if bulk_tier_50 else "    if total_units >= 25:",
            "        return 15" if bulk_tier_50 else "        return 12",
            "    if total_units >= 25:" if bulk_tier_50 else "    if total_units >= 10:",
            "        return 12" if bulk_tier_50 else "        return 5",
            *(["    if total_units >= 10:", "        return 5"] if bulk_tier_50 else []),
            "    return 0",
        ]
        lines.extend(
            [
                "",
                "",
                "def apply_bulk_tier_discount(total_units: int) -> int:",
                '    """Return volume discount percentage based on unit count."""',
                "    if total_units < 0:",
                '        raise ValueError("total_units must be non-negative")',
                *tier_lines,
            ]
        )

    if has_batch_summary:
        lines.extend(
            [
                "",
                "",
                "def summarize_cart_totals(",
                "    subtotals: list[int], discount_pct: int = 0, tax_rate: float = 0.0",
                ") -> int:",
                '    """Sum order totals across a list of cart subtotals."""',
                "    return sum(",
                "        calculate_order_total(item, discount_pct=discount_pct, tax_rate=tax_rate)",
                "        for item in subtotals",
                "    )",
            ]
        )

    if has_checkout_summary:
        lines.extend(
            [
                "",
                "",
                "@dataclass(frozen=True)",
                "class CheckoutSummary:",
                '    """Structured breakdown of a finalized checkout calculation."""',
                "",
                "    subtotal_cents: int",
                "    discount_pct: int",
                "    total_cents: int",
                "",
                "",
                "def calculate_checkout_summary(",
                "    subtotal_cents: int,",
                "    discount_pct: int = 0,",
                "    tax_rate: float = 0.0,",
                "    shipping_cents: int = 0,",
                ") -> CheckoutSummary:",
                '    """Build a CheckoutSummary using calculate_order_total."""',
                "    total = calculate_order_total(",
                "        subtotal_cents=subtotal_cents,",
                "        discount_pct=discount_pct,",
                "        tax_rate=tax_rate,",
                "        shipping_cents=shipping_cents,",
                "    )",
                "    return CheckoutSummary(",
                "        subtotal_cents=subtotal_cents,",
                "        discount_pct=discount_pct,",
                "        total_cents=total,",
                "    )",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def _build_commit_plan() -> list[tuple[str, dict[str, str]]]:
    """Return the exact 40-commit sequence (index 16 = culprit commit #17)."""
    pyproject_v1 = """[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "shop-checkout"
version = "0.1.0"
description = "Sample e-commerce checkout pricing package"
requires-python = ">=3.11"

[tool.hatch.build.targets.wheel]
packages = ["src/shop_checkout"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
"""
    pyproject_v2 = pyproject_v1.replace('version = "0.1.0"', 'version = "0.2.0"')

    readme_v1 = "# shop-checkout\n\nDeterministic e-commerce checkout pricing library.\n"
    readme_v2 = (
        "# shop-checkout\n\n"
        "Deterministic e-commerce checkout pricing library.\n\n"
        "## Usage\n\n"
        "```python\n"
        "from shop_checkout.pricing import calculate_order_total\n"
        "total = calculate_order_total(10000, discount_pct=15, tax_rate=0.08)\n"
        "```\n"
    )
    readme_v3 = (
        readme_v2
        + "\n## Modules\n\n"
        "- `pricing`: order totals, tax tiers, bulk discounts\n"
        "- `coupons`: promo code lookup and validation\n"
        "- `receipt`: ASCII receipt rendering\n"
    )
    readme_v4 = readme_v3 + "\n## Changelog\n\n- `0.2.0`: Added audit logger, receipt borders, and checkout summary.\n"

    init_v1 = '"""E-commerce checkout calculation package."""\n\nfrom shop_checkout.pricing import calculate_order_total\n\n__all__ = ["calculate_order_total"]\n'
    init_v2 = (
        '"""E-commerce checkout calculation package."""\n\n'
        "from shop_checkout.coupons import lookup_coupon_discount\n"
        "from shop_checkout.formatting import format_cents\n"
        "from shop_checkout.pricing import calculate_order_total\n"
        "from shop_checkout.shipping import estimate_shipping_cents\n\n"
        '__all__ = [\n'
        '    "calculate_order_total",\n'
        '    "estimate_shipping_cents",\n'
        '    "format_cents",\n'
        '    "lookup_coupon_discount",\n'
        "]\n"
    )
    init_v3 = (
        '"""E-commerce checkout calculation package."""\n\n'
        "from shop_checkout.audit import format_audit_event\n"
        "from shop_checkout.coupons import lookup_coupon_discount\n"
        "from shop_checkout.formatting import format_cents\n"
        "from shop_checkout.loyalty import calculate_loyalty_points\n"
        "from shop_checkout.pricing import calculate_order_total\n"
        "from shop_checkout.shipping import estimate_shipping_cents\n\n"
        '__all__ = [\n'
        '    "calculate_loyalty_points",\n'
        '    "calculate_order_total",\n'
        '    "estimate_shipping_cents",\n'
        '    "format_audit_event",\n'
        '    "format_cents",\n'
        '    "lookup_coupon_discount",\n'
        "]\n"
    )

    test_v1 = """from shop_checkout.pricing import calculate_order_total


def test_basic_checkout_totals() -> None:
    assert calculate_order_total(10000, discount_pct=0) == 10000
    assert calculate_order_total(10000, discount_pct=20) == 8000
    assert calculate_order_total(10000, discount_pct=50, tax_rate=0.10) == 5500
"""
    test_v2 = test_v1 + """

def test_tax_tiers_and_shipping() -> None:
    from shop_checkout.pricing import resolve_tax_rate
    from shop_checkout.shipping import estimate_shipping_cents

    assert resolve_tax_rate("OR") == 0.0
    assert resolve_tax_rate("CA") == 0.0725
    assert estimate_shipping_cents(3000) == 799
    assert estimate_shipping_cents(8000) == 0
"""
    test_v3 = test_v2 + """

def test_line_items_and_loyalty() -> None:
    from shop_checkout.loyalty import calculate_loyalty_points
    from shop_checkout.pricing import calculate_line_item_cents

    assert calculate_line_item_cents(1250, 3) == 3750
    assert calculate_loyalty_points(5400) == 54
"""
    test_v4 = test_v3 + """

def test_receipt_and_coupons() -> None:
    from shop_checkout.coupons import lookup_coupon_discount
    from shop_checkout.receipt import render_receipt

    assert lookup_coupon_discount("VIP25") == 25
    text = render_receipt(subtotal_cents=5000, discount_pct=10, tax_rate=0.0)
    assert "$45.00" in text
"""

    shipping_v1 = """\"\"\"Shipping fee estimation helpers.\"\"\"

FREE_SHIPPING_THRESHOLD_CENTS = 7500
STANDARD_SHIPPING_CENTS = 799


def estimate_shipping_cents(subtotal_cents: int) -> int:
    \"\"\"Return standard shipping cost in cents, or 0 above free-shipping threshold.\"\"\"
    if subtotal_cents < 0:
        raise ValueError("subtotal_cents must be non-negative")
    if subtotal_cents >= FREE_SHIPPING_THRESHOLD_CENTS:
        return 0
    return STANDARD_SHIPPING_CENTS
"""
    shipping_v2 = shipping_v1 + """
EXPRESS_SHIPPING_CENTS = 1599
OVERNIGHT_SHIPPING_CENTS = 2999


def estimate_tiered_shipping_cents(subtotal_cents: int, tier: str = "standard") -> int:
    \"\"\"Estimate shipping cents for standard, express, or overnight tiers.\"\"\"
    normalized = tier.strip().lower()
    if normalized == "standard":
        return estimate_shipping_cents(subtotal_cents)
    if normalized == "express":
        return EXPRESS_SHIPPING_CENTS
    if normalized == "overnight":
        return OVERNIGHT_SHIPPING_CENTS
    raise ValueError(f"Unknown shipping tier: {tier!r}")
"""
    shipping_v3 = shipping_v2 + """

def estimate_customs_surcharge_cents(subtotal_cents: int, international: bool = False) -> int:
    \"\"\"Add flat customs handling fee for international orders.\"\"\"
    if not international or subtotal_cents == 0:
        return 0
    return max(500, (subtotal_cents * 4) // 100)
"""

    formatting_v1 = """\"\"\"Currency display helpers.\"\"\"


def format_cents(amount_cents: int, currency: str = "USD") -> str:
    \"\"\"Format integer cents as a human-readable currency string.\"\"\"
    sign = "-" if amount_cents < 0 else ""
    abs_cents = abs(amount_cents)
    dollars, cents = divmod(abs_cents, 100)
    symbol = "$" if currency.upper() == "USD" else f"{currency.upper()} "
    return f"{sign}{symbol}{dollars}.{cents:02d}"
"""
    formatting_v2 = """\"\"\"Currency display helpers.\"\"\"

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "EUR": "EUR ",
    "GBP": "GBP ",
}


def format_cents(amount_cents: int, currency: str = "USD") -> str:
    \"\"\"Format integer cents as a human-readable currency string.\"\"\"
    sign = "-" if amount_cents < 0 else ""
    abs_cents = abs(amount_cents)
    dollars, cents = divmod(abs_cents, 100)
    symbol = CURRENCY_SYMBOLS.get(currency.upper(), f"{currency.upper()} ")
    return f"{sign}{symbol}{dollars}.{cents:02d}"
"""
    formatting_v3 = formatting_v2 + """

def parse_dollars_to_cents(raw_amount: str) -> int:
    \"\"\"Parse a decimal dollar string such as '19.95' into integer cents.\"\"\"
    cleaned = raw_amount.strip().lstrip("$")
    if "." in cleaned:
        whole_str, frac_str = cleaned.split(".", 1)
        frac_padded = (frac_str + "00")[:2]
        return int(whole_str) * 100 + int(frac_padded)
    return int(cleaned) * 100
"""

    coupons_v1 = """\"\"\"Promotional coupon registry.\"\"\"

COUPON_CODES: dict[str, int] = {
    "WELCOME10": 10,
    "SUMMER15": 15,
    "VIP25": 25,
    "CLEARANCE60": 60,
}


def lookup_coupon_discount(code: str) -> int:
    \"\"\"Return discount percentage for a valid coupon code, else 0.\"\"\"
    return COUPON_CODES.get(code.strip().upper(), 0)
"""
    coupons_v2 = coupons_v1 + """
EXPIRED_CODES: frozenset[str] = frozenset({"SPRING05", "WINTER20"})


def is_coupon_active(code: str) -> bool:
    \"\"\"Return True when coupon exists in registry and is not expired.\"\"\"
    norm = code.strip().upper()
    return norm in COUPON_CODES and norm not in EXPIRED_CODES
"""
    coupons_v3 = coupons_v2 + """

def validate_coupon_minimum(code: str, subtotal_cents: int, minimum_cents: int = 1000) -> bool:
    \"\"\"Ensure subtotal meets minimum spend threshold before applying promo.\"\"\"
    return is_coupon_active(code) and subtotal_cents >= minimum_cents
"""

    loyalty_v1 = """\"\"\"Customer loyalty points calculations.\"\"\"


def calculate_loyalty_points(total_cents: int) -> int:
    \"\"\"Award 1 point per whole dollar spent.\"\"\"
    if total_cents <= 0:
        return 0
    return total_cents // 100
"""
    loyalty_v2 = loyalty_v1 + """

def calculate_vip_loyalty_points(total_cents: int, multiplier: int = 2) -> int:
    \"\"\"Award multiplied loyalty points for VIP tier members.\"\"\"
    if multiplier < 1:
        raise ValueError("multiplier must be >= 1")
    return calculate_loyalty_points(total_cents) * multiplier
"""
    loyalty_v3 = loyalty_v2 + """

def preview_points_redemption_cents(points: int) -> int:
    \"\"\"Convert redeemable loyalty points into cents (100 pts == $1.00).\"\"\"
    if points <= 0:
        return 0
    return points
"""

    receipt_v1 = """\"\"\"Order receipt formatting utilities.\"\"\"

from shop_checkout.formatting import format_cents
from shop_checkout.pricing import calculate_order_total


def render_receipt(
    subtotal_cents: int,
    discount_pct: int = 0,
    tax_rate: float = 0.0,
    shipping_cents: int = 0,
) -> str:
    \"\"\"Render a plain-text receipt summary for an order.\"\"\"
    total_cents = calculate_order_total(
        subtotal_cents=subtotal_cents,
        discount_pct=discount_pct,
        tax_rate=tax_rate,
        shipping_cents=shipping_cents,
    )
    return f"Order Total: {format_cents(total_cents)}"
"""
    receipt_v2 = """\"\"\"Order receipt formatting utilities.\"\"\"

from shop_checkout.formatting import format_cents
from shop_checkout.pricing import calculate_order_total


def render_receipt(
    subtotal_cents: int,
    discount_pct: int = 0,
    tax_rate: float = 0.0,
    shipping_cents: int = 0,
) -> str:
    \"\"\"Render a multi-line receipt breakdown for an order.\"\"\"
    total_cents = calculate_order_total(
        subtotal_cents=subtotal_cents,
        discount_pct=discount_pct,
        tax_rate=tax_rate,
        shipping_cents=shipping_cents,
    )
    lines = [
        f"Subtotal: {format_cents(subtotal_cents)}",
        f"Discount: {discount_pct}%",
        f"Shipping: {format_cents(shipping_cents)}",
        f"Order Total: {format_cents(total_cents)}",
    ]
    return "\\n".join(lines)
"""
    receipt_v3 = receipt_v2 + """

def render_bordered_receipt(
    subtotal_cents: int,
    discount_pct: int = 0,
    tax_rate: float = 0.0,
    shipping_cents: int = 0,
) -> str:
    \"\"\"Wrap rendered receipt inside an ASCII box border.\"\"\"
    body = render_receipt(subtotal_cents, discount_pct, tax_rate, shipping_cents)
    border = "-" * 28
    return f"{border}\\n{body}\\n{border}"
"""

    audit_v1 = """\"\"\"Structured audit log formatting for checkout events.\"\"\"


def format_audit_event(event_name: str, order_id: str, total_cents: int) -> str:
    \"\"\"Build a single-line structured audit record.\"\"\"
    return f"event={event_name} order_id={order_id} total_cents={total_cents}"
"""
    audit_v2 = audit_v1 + """

def redact_customer_note(note: str, max_len: int = 40) -> str:
    \"\"\"Truncate and sanitize free-form customer notes for audit logs.\"\"\"
    cleaned = " ".join(note.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."
"""

    # Shorthand builders for pricing.py progression
    p_base = dict(
        has_validators=True,
        has_tax_tiers=True,
        has_shipping_param=True,
        has_line_item=True,
        has_round_helper=True,
        has_bulk_tier=True,
        has_compute_tax=True,
    )

    plan: list[tuple[str, dict[str, str]]] = [
        # #1 (good baseline)
        (
            "chore: initialize shop_checkout baseline package and pricing engine",
            {
                "pyproject.toml": pyproject_v1,
                "README.md": readme_v1,
                "src/shop_checkout/__init__.py": init_v1,
                "src/shop_checkout/pricing.py": _build_pricing_source(),
                "tests/test_pricing.py": test_v1,
            },
        ),
        # #2
        ("docs: expand README with checkout pricing examples", {"README.md": readme_v2}),
        # #3
        (
            "refactor(pricing): extract validate_subtotal and validate_discount_pct helpers",
            {"src/shop_checkout/pricing.py": _build_pricing_source(has_validators=True)},
        ),
        # #4
        (
            "feat(pricing): add regional TAX_TIERS lookup and resolve_tax_rate",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    has_validators=True, has_tax_tiers=True
                )
            },
        ),
        # #5
        (
            "feat(pricing): support optional shipping_cents parameter in calculate_order_total",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    has_validators=True, has_tax_tiers=True, has_shipping_param=True
                )
            },
        ),
        # #6
        (
            "feat(shipping): add shipping estimator module with free-shipping threshold",
            {"src/shop_checkout/shipping.py": shipping_v1},
        ),
        # #7
        (
            "feat(formatting): add currency formatting helper format_cents",
            {"src/shop_checkout/formatting.py": formatting_v1},
        ),
        # #8
        (
            "feat(coupons): add promo coupon catalog and code validator",
            {"src/shop_checkout/coupons.py": coupons_v1},
        ),
        # #9
        (
            "feat(pricing): add calculate_line_item_cents for multi-unit line items",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    has_validators=True,
                    has_tax_tiers=True,
                    has_shipping_param=True,
                    has_line_item=True,
                )
            },
        ),
        # #10
        (
            "feat(loyalty): add loyalty points accrual calculator",
            {"src/shop_checkout/loyalty.py": loyalty_v1},
        ),
        # #11
        (
            "chore(pkg): re-export shipping, formatting, and coupon helpers from __init__",
            {"src/shop_checkout/__init__.py": init_v2},
        ),
        # #12
        (
            "feat(pricing): add round_half_up_cents helper for currency precision",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    has_validators=True,
                    has_tax_tiers=True,
                    has_shipping_param=True,
                    has_line_item=True,
                    has_round_helper=True,
                )
            },
        ),
        # #13
        (
            "feat(receipt): add itemized order receipt renderer",
            {"src/shop_checkout/receipt.py": receipt_v1},
        ),
        # #14
        (
            "test(pricing): add unit coverage for tax tiers and shipping estimator",
            {"tests/test_pricing.py": test_v2},
        ),
        # #15
        (
            "feat(pricing): add apply_bulk_tier_discount volume helper",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    has_validators=True,
                    has_tax_tiers=True,
                    has_shipping_param=True,
                    has_line_item=True,
                    has_round_helper=True,
                    has_bulk_tier=True,
                )
            },
        ),
        # #16 (last good commit before culprit)
        (
            "refactor(pricing): extract _compute_tax_cents helper before clearance work",
            {"src/shop_checkout/pricing.py": _build_pricing_source(**p_base)},
        ),
        # #17 (CULPRIT: index 16)
        (
            "perf(pricing): add clearance tier discount fast-path for high discounts",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base, use_buggy_clearance=True
                )
            },
        ),
        # #18
        (
            "feat(shipping): add express and overnight shipping tier rates",
            {"src/shop_checkout/shipping.py": shipping_v2},
        ),
        # #19
        (
            "feat(coupons): add seasonal promo codes and expiry check helper",
            {"src/shop_checkout/coupons.py": coupons_v2},
        ),
        # #20
        (
            "feat(receipt): include subtotal and discount breakdown lines in receipt",
            {"src/shop_checkout/receipt.py": receipt_v2},
        ),
        # #21
        (
            "feat(loyalty): add VIP tier multiplier for loyalty points",
            {"src/shop_checkout/loyalty.py": loyalty_v2},
        ),
        # #22
        (
            "docs(pricing): document rounding semantics in calculate_order_total docstring",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base, use_buggy_clearance=True, docstring_v2=True
                )
            },
        ),
        # #23
        (
            "feat(logging): add structured checkout audit logger helper",
            {"src/shop_checkout/audit.py": audit_v1},
        ),
        # #24
        (
            "feat(formatting): add compact USD/EUR/GBP symbol table in formatting",
            {"src/shop_checkout/formatting.py": formatting_v2},
        ),
        # #25
        (
            "feat(pricing): support 50-unit tier in apply_bulk_tier_discount",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base,
                    use_buggy_clearance=True,
                    docstring_v2=True,
                    bulk_tier_50=True,
                )
            },
        ),
        # #26
        (
            "test(pricing): add tests for line item calculations and loyalty points",
            {"tests/test_pricing.py": test_v3},
        ),
        # #27
        (
            "feat(shipping): support international customs surcharge estimation",
            {"src/shop_checkout/shipping.py": shipping_v3},
        ),
        # #28
        (
            "feat(receipt): add ASCII border styling option to render_receipt",
            {"src/shop_checkout/receipt.py": receipt_v3},
        ),
        # #29
        (
            "feat(coupons): add minimum order subtotal check for promo codes",
            {"src/shop_checkout/coupons.py": coupons_v3},
        ),
        # #30
        (
            "feat(pricing): add summarize_cart_totals batch helper",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base,
                    use_buggy_clearance=True,
                    docstring_v2=True,
                    bulk_tier_50=True,
                    has_batch_summary=True,
                )
            },
        ),
        # #31
        (
            "chore(pkg): export audit and loyalty symbols in __init__.py",
            {"src/shop_checkout/__init__.py": init_v3},
        ),
        # #32
        (
            "fix(pricing): use round_half_up_cents inside _compute_tax_cents",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base,
                    use_buggy_clearance=True,
                    docstring_v2=True,
                    bulk_tier_50=True,
                    has_batch_summary=True,
                    use_round_half_up_in_tax=True,
                )
            },
        ),
        # #33
        (
            "feat(audit): add redact_customer_note helper to audit logger",
            {"src/shop_checkout/audit.py": audit_v2},
        ),
        # #34
        (
            "feat(loyalty): add points redemption preview helper",
            {"src/shop_checkout/loyalty.py": loyalty_v3},
        ),
        # #35
        (
            "docs(readme): document receipt formatting and coupon validation APIs",
            {"README.md": readme_v3},
        ),
        # #36
        (
            "test(receipt): verify itemized receipt formatting and coupon lookups",
            {"tests/test_pricing.py": test_v4},
        ),
        # #37
        (
            "feat(formatting): add parse_dollars_to_cents helper",
            {"src/shop_checkout/formatting.py": formatting_v3},
        ),
        # #38
        (
            "feat(pricing): add calculate_checkout_summary dataclass helper",
            {
                "src/shop_checkout/pricing.py": _build_pricing_source(
                    **p_base,
                    use_buggy_clearance=True,
                    docstring_v2=True,
                    bulk_tier_50=True,
                    has_batch_summary=True,
                    use_round_half_up_in_tax=True,
                    has_checkout_summary=True,
                )
            },
        ),
        # #39
        (
            "chore(build): bump shop_checkout version to 0.2.0 in pyproject.toml",
            {"pyproject.toml": pyproject_v2},
        ),
        # #40
        (
            "chore(release): finalize v0.2.0 changelog notes in README",
            {"README.md": readme_v4},
        ),
    ]
    assert len(plan) == 40
    return plan


def create_haunted_repo(target_dir: Path | str | None = None) -> HauntedRepoInfo:
    """Create a 40-commit loose-object haunted Git repository at ``target_dir``."""
    if target_dir is None:
        repo_path = Path(tempfile.mkdtemp(prefix="gitnecro-haunted-"))
    else:
        repo_path = Path(target_dir)
        repo_path.mkdir(parents=True, exist_ok=True)
        if (repo_path / ".git").exists():
            raise FileExistsError(f"Target already contains a .git directory: {repo_path}")

    subprocess.run(
        ["git", "init", "-b", "main", str(repo_path)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )

    # Keep all objects loose: explicitly disable auto gc and pack limits.
    _run_git(repo_path, ["config", "gc.auto", "0"])
    _run_git(repo_path, ["config", "gc.autopacklimit", "0"])
    _run_git(repo_path, ["config", "maintenance.auto", "false"])
    _run_git(repo_path, ["config", "user.name", "GitNecro Fixture"])
    _run_git(repo_path, ["config", "user.email", "fixture@gitnecro.dev"])

    plan = _build_commit_plan()
    commit_shas: list[str] = []
    for idx, (message, files) in enumerate(plan):
        sha = _commit_step(repo_path, idx, message, files)
        commit_shas.append(sha)

    loose_count = _count_loose_objects(repo_path)

    return HauntedRepoInfo(
        repo_path=repo_path,
        good_sha=commit_shas[0],
        culprit_sha=commit_shas[16],
        head_sha=commit_shas[-1],
        commit_shas=tuple(commit_shas),
        loose_object_count=loose_count,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python tests/make_haunted_repo.py [target_dir]``."""
    args = sys.argv[1:] if argv is None else argv
    target = args[0] if args else None
    info = create_haunted_repo(target)
    payload = asdict(info)
    payload["repo_path"] = str(info.repo_path)
    payload["commit_shas"] = list(info.commit_shas)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
