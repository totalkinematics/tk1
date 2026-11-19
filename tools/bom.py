"""Build the bill of materials from bom/items.yaml, the spec and the CAD exports.

Usage: uv run python -m tools.bom      (run cad.export --files first)
Writes bom/bom.csv and docs/bom.md.
"""

from __future__ import annotations

import csv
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
BOM_CSV = REPO / "bom" / "bom.csv"
BOM_MD = REPO / "docs" / "bom.md"

ORDER_NAMES = {
    1: "Order 1: bench kit and the stand",
    2: "Order 2: top half (torso, arms, head, power, computer)",
    3: "Order 3: wheeled base (optional, not planned)",
    4: "Order 4: legs",
}
BENCH_KIT_ACTUATORS = {"RS02": 1, "RS00": 1, "EL05": 1, "RS03": 1}
"""Bought first, for the bench tests (C3's angle after a power cycle, C4): one of each arm model, fitted to an arm
afterwards, and the legs' spare RS03, so C4 tests an RS03 before order 4 is paid for. Counted inside the robot's total,
not on top of it."""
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


def _components() -> dict[str, int]:
    with COMPONENTS_CSV.open() as handle:
        return {row["component"]: int(row["qty_on_robot"]) for row in csv.DictReader(handle)}


def design_quantity(key: str, components: dict[str, int]) -> int:
    actuators = Counter(j.actuator.model for j in JOINTS)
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


def bought_lines(data: dict, components: dict[str, int]) -> list[Line]:
    lines = []
    for item in data["items"]:
        qty = design_quantity(item["key"], components) if item["qty"] == "design" else int(item["qty"])
        qty += int(item.get("spares", 0))
        common = dict(
            category=item["category"],
            unit=float(item["unit"]),
            basis=item["basis"],
            vendor=item["vendor"],
            url=item.get("url", ""),
        )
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
            for order, where, count in ((1, "bench kit", bench), *((ORDER_OF[w], w, c) for w, c in counts.items())):
                if count > 0:
                    spare_note = f"includes {spares} spare" if spares and where == spare_goes else ""
                    if where == "bench kit":
                        spare_note = bench_note
                    note = "; ".join(n for n in (item.get("notes", ""), spare_note) if n)
                    lines.append(Line(order=order, name=f"{item['name']} ({where})", qty=count, notes=note, **common))
            continue
        lines.append(
            Line(order=int(item["order"]), name=item["name"], qty=qty, notes=item.get("notes", ""), **common)
        )
    return lines


def part_order(part_id: str) -> int:
    """Which order a custom part comes in, by the module it belongs to."""
    if part_id in ("X01", "X02", "X03", "X09", "X11", "X13", "S01", "S02"):
        return 1
    if part_id == "P02" or part_id[0] == "L" or part_id in ("X06", "X07", "X10"):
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


def write(lines: list[Line], checked: str) -> None:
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
    out = [
        "# Bill of materials",
        "",
        f"Generated by `tools/bom.py` from `bom/items.yaml`, the spec and the CAD exports. Prices checked {checked}.",
        f"Total **${total:,.0f}** before shipping, import duty and sales tax. ${listed:,.0f} of it is sellers' listed prices.",
        f"The other ${total - listed:,.0f} is estimates (custom parts and commodity items). Add 15% contingency: **${total * 1.15:,.0f}**.",
        "",
        "Custom-part prices are estimates. Upload `cad/out/step` (machined, MJF) and `cad/out/dxf` (laser, sheet) for real quotes.",
        "",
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
        out.append("")
    by_category = Counter()
    for line in lines:
        by_category[line.category] += line.total
    out += ["## By category", "", "| Category | Total |", "|---|---:|"]
    out += [f"| {category} | ${amount:,.0f} |" for category, amount in by_category.most_common()]
    BOM_MD.parent.mkdir(parents=True, exist_ok=True)
    BOM_MD.write_text("\n".join(out) + "\n")


def main() -> int:
    data = yaml.safe_load(ITEMS.read_text())
    lines = build()
    write(lines, str(data["checked"]))
    for order, title in ORDER_NAMES.items():
        print(f"{title:<36} ${sum(line.total for line in lines if line.order == order):>9,.2f}")
    total = sum(line.total for line in lines)
    print(f"{'total':<36} ${total:>9,.2f}   with 15% contingency ${total * 1.15:,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
