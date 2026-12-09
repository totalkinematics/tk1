"""Build the bill of materials from bom/items.yaml, the spec and the CAD exports.

Usage: uv run python -m tools.bom      (run cad.export --files first)
Writes bom/bom.csv and docs/bom.md, and prints each order's sellers' prices and what it lands at: with import duty,
shipping and sales tax, all three from the stated estimates in the `landed` block of bom/items.yaml.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from spec.robot import ARM_JOINTS, JOINTS, LEG_JOINTS, SERVO_JOINTS, WHEELS

REPO = Path(__file__).resolve().parent.parent
ITEMS = REPO / "bom" / "items.yaml"
PARTS_CSV = REPO / "cad" / "out" / "parts.csv"
COMPONENTS_CSV = REPO / "cad" / "out" / "components.csv"
FASTENERS_CSV = REPO / "cad" / "out" / "fasteners.csv"
BOM_CSV = REPO / "bom" / "bom.csv"
BOM_MD = REPO / "docs" / "bom.md"

ORDER_NAMES = {
    1: "Order 1: bench kit and the stand",
    2: "Order 2: top half (torso, arms, head, power, computer)",
    3: "Order 3: wheeled base (optional, not planned)",
    4: "Order 4: legs",
}
PLANNED_ORDERS = (1, 2, 4)
"""The build as planned: the wheeled base (order 3) stays optional."""
BENCH_KIT_ACTUATORS = {"RS02": 1, "RS00": 1, "EL05": 1, "RS03": 1}
"""Bought first, for the bench tests (C3's angle after a power cycle, C4): one of each arm model, fitted to an arm
afterwards, and the legs' spare RS03, so C4 tests an RS03 before order 4 is paid for. Counted inside the robot's total,
not on top of it."""
LEG_TEST_ACTUATORS = {"RS06": 1}
"""Leg actuators bought with order 2 instead of order 4, counted inside the legs' total: one RS06, so C4b holds the
ankle pitch model at its walking torque on its own leg plate before the legs are paid for (R3-AC-1). The RS03's turn
came in order 1."""
LEG_TEST = "leg thermal test"
MODULE_ACTUATORS = {
    "top half": Counter(j.actuator.model for j in ARM_JOINTS),
    "wheeled base": Counter(j.actuator.model for j in WHEELS.lower_joints),
    "legs": Counter(j.actuator.model for j in LEG_JOINTS),
}
ORDER_OF = {"top half": 2, "wheeled base": 3, "legs": 4}


@dataclass(frozen=True)
class Line:
    order: int
    category: str
    name: str
    qty: int
    unit: float
    basis: str
    vendor: str
    url: str
    notes: str

    @property
    def total(self) -> float:
        return self.qty * self.unit


@dataclass(frozen=True)
class Seller:
    """What buying from one seller adds to its prices, and when its cart is placed. All estimates, from the `landed`
    block of bom/items.yaml."""

    duty: float
    shipping: float
    when: str
    lead: str


@dataclass(frozen=True)
class Cost:
    """What a set of lines costs at the door."""

    sticker: float
    duty: float
    shipping: float
    tax_rate: float
    contingency: float

    @property
    def landed(self) -> float:
        return self.sticker + self.duty + self.shipping

    @property
    def tax(self) -> float:
        return self.landed * self.tax_rate

    @property
    def budget(self) -> float:
        """Landed, with sales tax, and the contingency on top of both: the cash to set aside."""
        return (self.landed + self.tax) * (1.0 + self.contingency)

    def __add__(self, other: Cost) -> Cost:
        if self.tax_rate != other.tax_rate:
            raise ValueError(f"cannot add Cost with mismatched tax_rate ({self.tax_rate} != {other.tax_rate})")
        if self.contingency != other.contingency:
            raise ValueError(
                f"cannot add Cost with mismatched contingency ({self.contingency} != {other.contingency})"
            )
        return Cost(
            self.sticker + other.sticker,
            self.duty + other.duty,
            self.shipping + other.shipping,
            self.tax_rate,
            self.contingency,
        )


def seller(vendor: str, data: dict, order: int | None = None) -> Seller:
    rates = data["landed"]
    entry = dict(rates["sellers"].get(vendor, {}))
    lead_by_order = entry.pop("lead_by_order", None)
    when_by_order = entry.pop("when_by_order", None)
    merged = {**rates["default"], **entry}
    if order is not None and order != 1:
        merged["when"] = "With the order"
    if order is not None and isinstance(lead_by_order, dict) and order in lead_by_order:
        merged["lead"] = lead_by_order[order]
    if order is not None and isinstance(when_by_order, dict) and order in when_by_order:
        merged["when"] = when_by_order[order]
    return Seller(**merged)


def carts(lines: list[Line], order: int) -> dict[str, list[Line]]:
    """One order's lines by seller: each seller is one cart, with one shipping charge."""
    out: dict[str, list[Line]] = {}
    for line in lines:
        if line.order == order:
            out.setdefault(line.vendor, []).append(line)
    return dict(sorted(out.items()))


def cost(lines: list[Line], data: dict, order: int) -> Cost:
    """One order at the door: sellers' prices, import duty by seller, and one shipping charge for each paid cart."""
    sticker = duty = shipping = 0.0
    for vendor, cart in carts(lines, order).items():
        rates = seller(vendor, data, order)
        goods = sum(line.total for line in cart)
        sticker += goods
        duty += goods * rates.duty
        shipping += rates.shipping if goods else 0.0
    return Cost(sticker, duty, shipping, float(data["landed"]["sales_tax"]), float(data["landed"]["contingency"]))


def planned_cost(lines: list[Line], data: dict) -> Cost:
    """The planned build at the door: orders 1, 2 and 4."""
    first, *rest = (cost(lines, data, order) for order in PLANNED_ORDERS)
    for more in rest:
        first = first + more
    return first


def _components() -> dict[str, int]:
    """Each component's count over every module, summed over the mass groups components.csv lists it under."""
    totals: Counter[str] = Counter()
    with COMPONENTS_CSV.open() as handle:
        for row in csv.DictReader(handle):
            totals[row["component"]] += int(row["qty_on_robot"])
    return dict(totals)


def design_quantity(key: str, components: dict[str, int]) -> int:
    actuators = Counter(j.actuator.model for j in (*JOINTS, *WHEELS.lower_joints))
    if key in actuators:
        return actuators[key]
    if key == "servo":
        return len(SERVO_JOINTS)
    named = {
        "bearing": "626-2RS ball bearing, 6x19x6",
        "flanged-bearing": "F626-2RS flanged ball bearing, 6x19x6, flange 21 x 1.5",
        "standoff-60": "Aluminum standoff, M4 female both ends, 8 OD x 60.0",
        "standoff-70": "Aluminum standoff, M4 female both ends, 8 OD x 70.0",
    }
    return components[named[key]]


def is_vendor_supplied_fastener(spec: str) -> bool:
    """True for rows of fasteners.csv already supplied or installed by another vendor (not bought from McMaster-Carr).
    Conditional fallback rows ('if ...'/'otherwise ...', e.g. Xometry P02 clinch nuts) stay budgeted."""
    lower = spec.lower()
    if "otherwise" in lower or "if its quote" in lower:
        return False
    return "supplied in" in lower or "installed by " in lower


def fastener_sizes() -> dict[int, int]:
    """How many McMaster-Carr fastener sizes each order buys: rows of fasteners.csv with a count in that order's
    column, excluding rows already supplied by Misumi or installed by SendCutSend."""
    with FASTENERS_CSV.open() as handle:
        rows = list(csv.DictReader(handle))
    return {
        order: sum(
            1
            for row in rows
            if int(row[f"order_{order}"]) > 0 and not is_vendor_supplied_fastener(row["fastener"])
        )
        for order in ORDER_NAMES
    }


def cut_lengths() -> dict[str, str]:
    """Each module's column length in mm, as its plate's order note in parts.csv states it (`Column cut to 569 mm`),
    so the part number the BOM prints is the one the CAD needs."""
    with PARTS_CSV.open() as handle:
        notes = {row["id"]: row["notes"] for row in csv.DictReader(handle)}
    return {
        key: found.group(1)
        for key, part in (("stand-column", "S01"), ("wheel-column", "W02"))
        if (found := re.search(r"Column cut to (\d+) mm", notes.get(part, "")))
    }


def bought_lines(data: dict, components: dict[str, int]) -> list[Line]:
    lines = []
    lengths = cut_lengths()
    for item in data["items"]:
        if "<length>" in item["name"]:
            item = {**item, "name": item["name"].replace("<length>", lengths[item["key"]])}
        common = dict(
            category=item["category"],
            unit=float(item["unit"]),
            basis=item["basis"],
            vendor=item["vendor"],
            url=item.get("url", ""),
        )
        if item["key"] == "fasteners":  # one line for each order, one pack of each size that order needs
            for order, sizes in fastener_sizes().items():
                if sizes:
                    name = f"{item['name']} (order_{order})"
                    lines.append(Line(order=order, name=name, qty=sizes, notes=item.get("notes", ""), **common))
            continue
        if item["category"] == "actuators":
            model = item["key"]
            spares = int(item.get("spares", 0))
            counts = {where: module.get(model, 0) for where, module in MODULE_ACTUATORS.items()}
            spare_goes = "legs" if counts["legs"] else "top half"
            counts[spare_goes] += spares
            wanted = BENCH_KIT_ACTUATORS.get(model, 0)
            if counts["top half"]:
                bench, bench_note = min(wanted, counts["top half"]), ""
                counts["top half"] -= bench
            else:  # no arm unit to borrow: the bench takes the spare
                bench, bench_note = min(wanted, spares), "the legs' spare, bought early so C4 tests one before order 4"
                counts[spare_goes] -= bench
                spares -= bench
            early = min(LEG_TEST_ACTUATORS.get(model, 0), counts["legs"])
            counts["legs"] -= early
            early_note = "one of the legs' own, bought early so C4b tests it on its leg plate before order 4"
            buys = ((1, "bench kit", bench), (2, LEG_TEST, early), *((ORDER_OF[w], w, c) for w, c in counts.items()))
            for order, where, count in buys:
                if count > 0:
                    spare_note = f"includes {spares} spare" if spares and where == spare_goes else ""
                    if where == "bench kit":
                        spare_note = bench_note
                    if where == LEG_TEST:
                        spare_note = early_note
                    note = "; ".join(n for n in (item.get("notes", ""), spare_note) if n)
                    lines.append(Line(order=order, name=f"{item['name']} ({where})", qty=count, notes=note, **common))
            continue
        qty = design_quantity(item["key"], components) if item["qty"] == "design" else int(item["qty"])
        qty += int(item.get("spares", 0))
        lines.append(
            Line(order=int(item["order"]), name=item["name"], qty=qty, notes=item.get("notes", ""), **common)
        )
    return lines


def part_order(part_id: str) -> int:
    """Which order a custom part comes in, by the module it belongs to. cad.assembly gives each fastener the order of
    the part its use names, from this same function, so a part and its screws arrive together (R3-BP-10)."""
    if part_id in ("X01", "X02", "X03", "X09", "X11", "X13", "X14", "X15", "X16", "S01", "S02"):
        return 1
    if part_id == "P02" or part_id[0] == "L" or part_id == "X06":
        return 4
    if part_id[0] == "W":
        return 3
    return 2


def as_list(options: dict | list[dict]) -> list[dict]:
    return options if isinstance(options, list) else [options]


def cut_vendor(part: dict, vendors: dict) -> dict:
    """The vendor for a custom part: for laser and sheet, the first one that stocks its material at its thickness."""
    options = as_list(vendors[part["process"]])
    if part["process"] not in ("laser", "sheet"):
        return options[0]
    inches = float(part["thickness_mm"]) / 25.4
    for vendor in options:
        if any(abs(inches - size) < 0.001 for size in vendor["stock_in"].get(part["material"], [])):
            return vendor
    raise SystemExit(
        f"no {part['process']} vendor in bom/items.yaml stocks {part['material']} at {inches:.3f} in for {part['id']}:"
        " change the part to a stocked thickness or add a vendor that stocks it"
    )


def custom_lines(data: dict) -> list[Line]:
    costs = data["custom_parts"]["each"]
    vendors = data["custom_parts"]["vendors"]
    with PARTS_CSV.open() as handle:
        parts = list(csv.DictReader(handle))
    lines = []
    for part in parts:
        if part["id"] not in costs:
            raise SystemExit(f"bom/items.yaml has no cost for custom part {part['id']} {part['name']}")
        order = part_order(part["id"])
        vendor = cut_vendor(part, vendors)
        lines.append(
            Line(
                order=order,
                category="custom parts",
                name=f"{part['id']} {part['name']} ({part['material']}, {part['process']})",
                qty=int(part["qty"]),
                unit=float(costs[part["id"]]),
                basis="estimate",
                vendor=vendor["vendor"],
                url=vendor["url"],
                notes=part["files"],
            )
        )
    return lines


def uncovered(data: dict, components: dict[str, int]) -> list[str]:
    covered = {name for item in data["items"] for name in item.get("covers", [])}
    return sorted(name for name in components if name not in covered)


def build() -> list[Line]:
    data = yaml.safe_load(ITEMS.read_text())
    components = _components()
    missing = uncovered(data, components)
    if missing:
        raise SystemExit(f"components on the robot with no BOM line: {missing}")
    return sorted(
        bought_lines(data, components) + custom_lines(data),
        key=lambda line: (line.order, line.category, line.name),
    )


def landed_summary(lines: list[Line], data: dict) -> list[str]:
    """The landed table and the rates behind it, as Markdown."""
    rates = data["landed"]
    tax, contingency = float(rates["sales_tax"]), float(rates["contingency"])
    out = [
        "## What it costs at the door",
        "",
        "Sellers' prices are not what is paid. Each order below adds import duty by seller, one shipping charge for",
        f"each cart, {tax:.0%} sales tax on all of it, and {contingency:.0%} contingency on the sum. **The duty rates,",
        "shipping charges and tax rate are estimates** from the `landed` block of `bom/items.yaml`, not read at any",
        "checkout, and the prices marked `estimate` in the tables below are estimates too.",
        "",
        "| Order | Sellers' prices | Duty | Shipping | Landed | Sales tax | With tax | With contingency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def row(name: str, c: Cost) -> str:
        return (
            f"| {name} | ${c.sticker:,.0f} | ${c.duty:,.0f} | ${c.shipping:,.0f} | ${c.landed:,.0f} | ${c.tax:,.0f} |"
            f" ${c.landed + c.tax:,.0f} | ${c.budget:,.0f} |"
        )

    out += [row(ORDER_NAMES[order].split(":")[0], cost(lines, data, order)) for order in ORDER_NAMES]
    out += [row("**Planned build (orders 1, 2 and 4)**", planned_cost(lines, data)), ""]
    taxed = sorted(v for v in {line.vendor for line in lines} if seller(v, data).duty)
    out += [
        "Duty, as a share of the seller's price: "
        + ", ".join(f"{vendor} {seller(vendor, data).duty:.1%}" for vendor in taxed)
        + ". Every other seller ships from inside the US or duty paid.",
        "",
    ]
    return out


def cart_table(lines: list[Line], data: dict, order: int) -> list[str]:
    """One row for each paid seller an order buys from: what goes in the cart, when to place it and how long it takes."""
    out = [
        f"### Order {order} carts",
        "",
        "| Seller | Place it | Lead time | Lines | Sellers' prices | Duty and shipping |",
        "|---|---|---|---:|---:|---:|",
    ]
    no_cart: list[tuple[str, int]] = []
    for vendor, cart in carts(lines, order).items():
        goods = sum(line.total for line in cart)
        if goods == 0.0:
            no_cart.append((vendor, len(cart)))
            continue
        rates = seller(vendor, data, order)
        extra = goods * rates.duty + rates.shipping
        out.append(f"| {vendor} | {rates.when} | {rates.lead} | {len(cart)} | ${goods:,.2f} | ${extra:,.2f} |")
    if no_cart:
        summary = ", ".join(
            f"{vendor} ({count} {'line' if count == 1 else 'lines'}, $0.00)" for vendor, count in no_cart
        )
        out += ["", f"Already owned / shop-made (no cart): {summary}."]
    return [*out, ""]


def write(lines: list[Line], data: dict) -> None:
    BOM_CSV.parent.mkdir(parents=True, exist_ok=True)
    with BOM_CSV.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "order",
                "category",
                "item",
                "qty",
                "unit_usd",
                "total_usd",
                "price_basis",
                "vendor",
                "url",
                "notes",
            ]
        )
        for line in lines:
            writer.writerow(
                [
                    line.order,
                    line.category,
                    line.name,
                    line.qty,
                    f"{line.unit:.2f}",
                    f"{line.total:.2f}",
                    line.basis,
                    line.vendor,
                    line.url,
                    line.notes,
                ]
            )

    total = sum(line.total for line in lines)
    listed = sum(line.total for line in lines if line.basis == "listed")
    planned = planned_cost(lines, data)
    out = [
        "# Bill of materials",
        "",
        f"Generated by `tools/bom.py` from `bom/items.yaml`, the spec and the CAD exports. Prices checked {data['checked']}.",
        f"Every line, with the optional wheeled base: **${total:,.0f}** at sellers' prices. ${listed:,.0f} of it is sellers' listed prices.",
        f"The other ${total - listed:,.0f} is estimates (custom parts and commodity items).",
        f"The planned build (orders 1, 2 and 4) is ${planned.sticker:,.0f} at sellers' prices and lands at about",
        f"**${planned.landed:,.0f}** with duty and shipping, ${planned.landed + planned.tax:,.0f} with sales tax, and",
        f"**${planned.budget:,.0f}** with {planned.contingency:.0%} contingency on top: the cash to set aside.",
        "",
        "Custom-part prices are estimates. Upload `cad/out/step` (machined, MJF) and `cad/out/dxf` (laser, sheet) for real quotes.",
        "",
        *landed_summary(lines, data),
    ]
    for order, title in ORDER_NAMES.items():
        chunk = [line for line in lines if line.order == order]
        subtotal = sum(line.total for line in chunk)
        out += [
            f"## {title}: ${subtotal:,.0f}",
            "",
            "| Item | Qty | Each | Total | Basis | Where |",
            "|---|---:|---:|---:|---|---|",
        ]
        for line in chunk:
            where = f"[{line.vendor}]({line.url})" if line.url else line.vendor
            out.append(
                f"| {line.name} | {line.qty} | ${line.unit:,.2f} | ${line.total:,.2f} | {line.basis} | {where} |"
            )
        out += ["", *cart_table(lines, data, order)]
    by_category_all: Counter[str] = Counter()
    by_category_planned: Counter[str] = Counter()
    for line in lines:
        by_category_all[line.category] += line.total
        if line.order in PLANNED_ORDERS:
            by_category_planned[line.category] += line.total
    out += [
        "## By category",
        "",
        "| Category | Planned (orders 1, 2, 4) | All orders (incl. optional 3) |",
        "|---|---:|---:|",
    ]
    out += [
        f"| {category} | ${by_category_planned[category]:,.0f} | ${amount:,.0f} |"
        for category, amount in by_category_all.most_common()
    ]
    out.append(f"| **Total** | **${planned.sticker:,.0f}** | **${total:,.0f}** |")
    BOM_MD.parent.mkdir(parents=True, exist_ok=True)
    BOM_MD.write_text("\n".join(out) + "\n")


def main() -> int:
    data = yaml.safe_load(ITEMS.read_text())
    lines = build()
    write(lines, data)
    tax = float(data["landed"]["sales_tax"])
    print(f"{'':<36} {'sellers':>10} {'landed':>10} {'with tax':>10}")
    for order, title in ORDER_NAMES.items():
        c = cost(lines, data, order)
        print(f"{title[:36]:<36} ${c.sticker:>9,.2f} ${c.landed:>9,.2f} ${c.landed + c.tax:>9,.2f}")
    c = planned_cost(lines, data)
    print(f"{'planned build (orders 1, 2, 4)':<36} ${c.sticker:>9,.2f} ${c.landed:>9,.2f} ${c.landed + c.tax:>9,.2f}")
    print(
        f"landed: duty ${c.duty:,.0f} and shipping ${c.shipping:,.0f}; sales tax {tax:.0%} ${c.tax:,.0f}; "
        f"with {c.contingency:.0%} contingency ${c.budget:,.0f}. Duty, shipping and tax are estimates (bom/items.yaml)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
