"""Generate a realistic 1,000-test business/enterprise Excel pytest repository.

Simulates a real-world corporate Python codebase with:
- Real multi-sheet `.xlsx` input workbooks and golden reference `.xlsx` files on disk
- 24 pure business-logic unit test files (384 tests, zero heavy imports)
- 18 Polars + Excel pipeline test files (252 tests, `polars` + `fastexcel` + `xlsxwriter`)
- 16 Pandas + openpyxl reporting test files (224 tests, `pandas` + `openpyxl`, with skewed heavy files)
- 12 openpyxl golden-reference verification test files (132 tests, cell/formula/sheet diffing)
-  2 `@pytest.mark.serial` shared-workbook export test files (8 tests, mutating a shared `.xlsx`)

Total: 72 test files, 1,000 tests.
"""

from __future__ import annotations

import os
import random
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import openpyxl


def _remove_readonly(func, path, _exc) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.lstrip("\n"), encoding="utf-8")


def _generate_excel_fixtures(target: Path) -> None:
    """Create realistic multi-sheet .xlsx input files and matching golden reference .xlsx files."""
    inputs_dir = target / "data" / "inputs"
    refs_dir = target / "data" / "references"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20260401)
    regions = ["EMEA", "NA", "APAC", "LATAM"]
    skus = [f"SKU-{i:03d}" for i in range(1, 21)]
    tax_rates = {"EMEA": 0.20, "NA": 0.08, "APAC": 0.10, "LATAM": 0.15}

    # 1. Quarterly sales workbooks (Q1..Q4) + golden reference summaries
    for q in range(1, 5):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Transactions"
        ws.append(["tx_id", "quarter", "region", "sku", "units", "unit_price", "discount", "tax_rate"])

        region_totals: dict[str, list[float]] = {r: [0.0, 0.0, 0.0] for r in regions}
        for row_idx in range(1, 351):
            region = regions[(row_idx + q) % len(regions)]
            sku = skus[(row_idx * 3 + q) % len(skus)]
            units = rng.randint(1, 40)
            unit_price = round(rng.uniform(15.0, 450.0), 2)
            discount = rng.choice([0.0, 0.05, 0.10, 0.15])
            tax = tax_rates[region]
            ws.append([f"Q{q}-{row_idx:04d}", f"Q{q}", region, sku, units, unit_price, discount, tax])

            net = round(units * unit_price * (1.0 - discount), 2)
            gross = round(net * (1.0 + tax), 2)
            region_totals[region][0] += units
            region_totals[region][1] = round(region_totals[region][1] + net, 2)
            region_totals[region][2] = round(region_totals[region][2] + gross, 2)

        ws_lookup = wb.create_sheet("TaxRates")
        ws_lookup.append(["region", "tax_rate"])
        for r, rate in tax_rates.items():
            ws_lookup.append([r, rate])

        wb.save(inputs_dir / f"sales_q{q}.xlsx")

        # Golden reference workbook
        ref = openpyxl.Workbook()
        rws = ref.active
        rws.title = "RegionalSummary"
        rws.append(["region", "total_units", "net_revenue", "gross_revenue"])
        for r in sorted(regions):
            u, net_rev, gross_rev = region_totals[r]
            rws.append([r, int(u), round(net_rev, 2), round(gross_rev, 2)])

        kpi = ref.create_sheet("KPIs")
        kpi.append(["metric", "value"])
        kpi.append(["quarter", f"Q{q}"])
        kpi.append(["row_count", 350])
        kpi.append(["total_net_revenue", round(sum(v[1] for v in region_totals.values()), 2)])
        kpi.append(["total_gross_revenue", round(sum(v[2] for v in region_totals.values()), 2)])
        ref.save(refs_dir / f"ref_sales_q{q}.xlsx")

    # 2. Warehouse inventory workbooks (WH1..WH4) + golden reference valuations
    categories = ["Hardware", "Accessories", "Networking", "Storage"]
    for wh in range(1, 5):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Inventory"
        ws.append(["sku", "warehouse", "category", "on_hand", "reorder_point", "unit_cost"])

        cat_val: dict[str, list[float]] = {c: [0, 0.0, 0] for c in categories}
        for idx in range(1, 251):
            cat = categories[(idx + wh) % len(categories)]
            on_hand = rng.randint(0, 120)
            reorder = rng.randint(15, 45)
            cost = round(rng.uniform(8.0, 220.0), 2)
            ws.append([f"WH{wh}-SKU-{idx:04d}", f"WH{wh}", cat, on_hand, reorder, cost])

            cat_val[cat][0] += on_hand
            cat_val[cat][1] = round(cat_val[cat][1] + on_hand * cost, 2)
            if on_hand < reorder:
                cat_val[cat][2] += 1

        wb.save(inputs_dir / f"inventory_wh{wh}.xlsx")

        ref = openpyxl.Workbook()
        rws = ref.active
        rws.title = "Valuation"
        rws.append(["category", "total_units", "total_value", "reorder_alerts"])
        for c in sorted(categories):
            units, val, alerts = cat_val[c]
            rws.append([c, int(units), round(val, 2), int(alerts)])
        ref.save(refs_dir / f"ref_inventory_wh{wh}.xlsx")

    # 3. General ledger workbooks (eu, us, apac) + golden trial balance references
    accounts = ["1000-Cash", "2000-AP", "3000-Equity", "4000-Revenue", "5000-COGS", "6000-OpEx"]
    for entity in ["eu", "us", "apac"]:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Journal"
        ws.append(["entry_id", "entity", "account", "debit", "credit", "fx_rate"])

        acc_totals: dict[str, list[float]] = {a: [0.0, 0.0] for a in accounts}
        fx = {"eu": 1.08, "us": 1.0, "apac": 0.66}[entity]
        for idx in range(1, 401):
            acc = accounts[idx % len(accounts)]
            amt = round(rng.uniform(50.0, 5000.0), 2)
            debit = amt if idx % 2 == 0 else 0.0
            credit = amt if idx % 2 == 1 else 0.0
            ws.append([f"{entity.upper()}-{idx:05d}", entity.upper(), acc, debit, credit, fx])
            acc_totals[acc][0] = round(acc_totals[acc][0] + debit * fx, 2)
            acc_totals[acc][1] = round(acc_totals[acc][1] + credit * fx, 2)

        wb.save(inputs_dir / f"ledger_{entity}.xlsx")

        ref = openpyxl.Workbook()
        rws = ref.active
        rws.title = "TrialBalance"
        rws.append(["account", "debit_usd", "credit_usd", "net_usd"])
        for a in sorted(accounts):
            d, c = acc_totals[a]
            rws.append([a, round(d, 2), round(c, 2), round(d - c, 2)])
        ref.save(refs_dir / f"ref_ledger_{entity}.xlsx")


def _generate_bizapp(target: Path) -> None:
    """Create the business application modules with distinct import profiles."""
    write_text(target / "bizapp" / "__init__.py", "")

    write_text(
        target / "bizapp" / "rules.py",
        """
from __future__ import annotations

TAX_RATES = {"EMEA": 0.20, "NA": 0.08, "APAC": 0.10, "LATAM": 0.15}


def net_line_total(units: int, unit_price: float, discount: float = 0.0) -> float:
    if units < 0 or unit_price < 0:
        raise ValueError("units and unit_price must be non-negative")
    if not 0.0 <= discount <= 1.0:
        raise ValueError("discount must be between 0 and 1")
    return round(units * unit_price * (1.0 - discount), 2)


def gross_line_total(units: int, unit_price: float, discount: float, region: str) -> float:
    net = net_line_total(units, unit_price, discount)
    rate = TAX_RATES[region]
    return round(net * (1.0 + rate), 2)


def fiscal_quarter(month: int) -> str:
    if not 1 <= month <= 12:
        raise ValueError(f"invalid month: {month}")
    return f"Q{(month - 1) // 3 + 1}"


def needs_reorder(on_hand: int, reorder_point: int) -> bool:
    return on_hand < reorder_point


def convert_to_usd(amount: float, fx_rate: float) -> float:
    return round(amount * fx_rate, 2)
""",
    )

    write_text(
        target / "bizapp" / "polars_pipeline.py",
        """
from __future__ import annotations

from pathlib import Path
import polars as pl


def summarize_sales_xlsx(input_path: Path) -> pl.DataFrame:
    df = pl.read_excel(input_path, sheet_name="Transactions", engine="calamine")
    return (
        df.with_columns(
            (pl.col("units") * pl.col("unit_price") * (1.0 - pl.col("discount")))
            .round(2)
            .alias("net"),
        )
        .with_columns(
            (pl.col("net") * (1.0 + pl.col("tax_rate"))).round(2).alias("gross"),
        )
        .group_by("region")
        .agg(
            pl.col("units").sum().cast(pl.Int64).alias("total_units"),
            pl.col("net").sum().round(2).alias("net_revenue"),
            pl.col("gross").sum().round(2).alias("gross_revenue"),
        )
        .sort("region")
    )


def summarize_inventory_xlsx(input_path: Path) -> pl.DataFrame:
    df = pl.read_excel(input_path, sheet_name="Inventory", engine="calamine")
    return (
        df.with_columns(
            (pl.col("on_hand") * pl.col("unit_cost")).alias("line_value"),
            (pl.col("on_hand") < pl.col("reorder_point")).cast(pl.Int64).alias("is_alert"),
        )
        .group_by("category")
        .agg(
            pl.col("on_hand").sum().cast(pl.Int64).alias("total_units"),
            pl.col("line_value").sum().round(2).alias("total_value"),
            pl.col("is_alert").sum().cast(pl.Int64).alias("reorder_alerts"),
        )
        .sort("category")
    )


def summarize_ledger_xlsx(input_path: Path) -> pl.DataFrame:
    df = pl.read_excel(input_path, sheet_name="Journal", engine="calamine")
    return (
        df.with_columns(
            (pl.col("debit") * pl.col("fx_rate")).alias("debit_usd"),
            (pl.col("credit") * pl.col("fx_rate")).alias("credit_usd"),
        )
        .group_by("account")
        .agg(
            pl.col("debit_usd").sum().round(2).alias("debit_usd"),
            pl.col("credit_usd").sum().round(2).alias("credit_usd"),
        )
        .with_columns((pl.col("debit_usd") - pl.col("credit_usd")).round(2).alias("net_usd"))
        .sort("account")
    )


def export_summary_xlsx(df: pl.DataFrame, output_path: Path, worksheet: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_excel(workbook=output_path, worksheet=worksheet)
    return output_path


def assert_matches_reference(actual: pl.DataFrame, ref_path: Path, sheet_name: str, tol: float = 0.05) -> None:
    expected = pl.read_excel(ref_path, sheet_name=sheet_name, engine="calamine")
    assert actual.columns == expected.columns, f"Columns differ: {actual.columns} != {expected.columns}"
    assert actual.height == expected.height, f"Row count differs: {actual.height} != {expected.height}"
    for col in actual.columns:
        if actual[col].dtype.is_float() or expected[col].dtype.is_float():
            diffs = (actual[col].cast(pl.Float64) - expected[col].cast(pl.Float64)).abs()
            max_diff = diffs.max()
            assert max_diff is not None and max_diff <= tol, f"Col {col} max diff {max_diff} > {tol}"
        else:
            assert actual[col].to_list() == expected[col].to_list(), f"Col {col} mismatch"
""",
    )

    write_text(
        target / "bizapp" / "pandas_reports.py",
        """
from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_sales_report(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(input_path, sheet_name="Transactions", engine="openpyxl", keep_default_na=False)
    df["net"] = (df["units"] * df["unit_price"] * (1.0 - df["discount"])).round(2)
    df["gross"] = (df["net"] * (1.0 + df["tax_rate"])).round(2)
    summary = (
        df.groupby("region", as_index=False)
        .agg(
            total_units=("units", "sum"),
            net_revenue=("net", "sum"),
            gross_revenue=("gross", "sum"),
        )
        .sort_values("region")
        .reset_index(drop=True)
    )
    summary["net_revenue"] = summary["net_revenue"].round(2)
    summary["gross_revenue"] = summary["gross_revenue"].round(2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            summary.to_excel(writer, sheet_name="RegionalSummary", index=False)
    return summary


def build_inventory_report(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(input_path, sheet_name="Inventory", engine="openpyxl", keep_default_na=False)
    df["line_value"] = df["on_hand"] * df["unit_cost"]
    df["is_alert"] = (df["on_hand"] < df["reorder_point"]).astype(int)
    summary = (
        df.groupby("category", as_index=False)
        .agg(
            total_units=("on_hand", "sum"),
            total_value=("line_value", "sum"),
            reorder_alerts=("is_alert", "sum"),
        )
        .sort_values("category")
        .reset_index(drop=True)
    )
    summary["total_value"] = summary["total_value"].round(2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            summary.to_excel(writer, sheet_name="Valuation", index=False)
    return summary


def build_ledger_report(input_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    df = pd.read_excel(input_path, sheet_name="Journal", engine="openpyxl", keep_default_na=False)
    df["debit_usd"] = df["debit"] * df["fx_rate"]
    df["credit_usd"] = df["credit"] * df["fx_rate"]
    summary = (
        df.groupby("account", as_index=False)
        .agg(debit_usd=("debit_usd", "sum"), credit_usd=("credit_usd", "sum"))
        .sort_values("account")
        .reset_index(drop=True)
    )
    summary["debit_usd"] = summary["debit_usd"].round(2)
    summary["credit_usd"] = summary["credit_usd"].round(2)
    summary["net_usd"] = (summary["debit_usd"] - summary["credit_usd"]).round(2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            summary.to_excel(writer, sheet_name="TrialBalance", index=False)
    return summary


def compare_to_reference(actual: pd.DataFrame, ref_path: Path, sheet_name: str, tol: float = 0.05) -> None:
    expected = pd.read_excel(ref_path, sheet_name=sheet_name, engine="openpyxl", keep_default_na=False)
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    for col in actual.columns:
        if pd.api.types.is_numeric_dtype(actual[col]):
            diff = (actual[col].astype(float) - expected[col].astype(float)).abs().max()
            assert diff <= tol, f"Column {col} diff {diff} > {tol}"
        else:
            assert actual[col].tolist() == expected[col].tolist()
""",
    )

    write_text(
        target / "bizapp" / "excel_verifier.py",
        """
from __future__ import annotations

from pathlib import Path
import openpyxl


def read_sheet_rows(path: Path, sheet_name: str) -> list[tuple]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        ws = wb[sheet_name]
        return list(ws.iter_rows(values_only=True))
    finally:
        wb.close()


def diff_workbooks(actual_path: Path, ref_path: Path, sheet_name: str, tol: float = 0.05) -> None:
    actual_rows = read_sheet_rows(actual_path, sheet_name)
    ref_rows = read_sheet_rows(ref_path, sheet_name)
    assert len(actual_rows) == len(ref_rows), f"Row mismatch: {len(actual_rows)} != {len(ref_rows)}"
    for r_idx, (a_row, e_row) in enumerate(zip(actual_rows, ref_rows)):
        assert len(a_row) == len(e_row), f"Row {r_idx} width mismatch"
        for c_idx, (a_val, e_val) in enumerate(zip(a_row, e_row)):
            if isinstance(a_val, (int, float)) and isinstance(e_val, (int, float)):
                assert abs(float(a_val) - float(e_val)) <= tol, (
                    f"Cell ({r_idx},{c_idx}) mismatch: {a_val} vs {e_val}"
                )
            else:
                assert a_val == e_val, f"Cell ({r_idx},{c_idx}) mismatch: {a_val!r} vs {e_val!r}"
""",
    )


def _generate_tests(target: Path) -> tuple[int, int]:
    """Generate 72 test files totaling exactly 1,000 tests."""
    file_count = 0
    test_count = 0

    # Shared conftest only exposes DATA_DIR / REF_DIR paths (no heavy imports!)
    write_text(
        target / "tests" / "conftest.py",
        """
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
INPUTS_DIR = ROOT / "data" / "inputs"
REFS_DIR = ROOT / "data" / "references"


@pytest.fixture(scope="session")
def inputs_dir() -> Path:
    return INPUTS_DIR


@pytest.fixture(scope="session")
def refs_dir() -> Path:
    return REFS_DIR
""",
    )

    # 1. Pure business-logic unit tests: 24 files x 16 tests = 384 tests
    regions = ["EMEA", "NA", "APAC", "LATAM"]
    for i in range(1, 25):
        region = regions[(i - 1) % len(regions)]
        lines = [
            "import pytest",
            "from bizapp.rules import convert_to_usd, fiscal_quarter, gross_line_total, needs_reorder, net_line_total",
            "",
            "",
            "@pytest.mark.parametrize('units,price,disc,expected', [",
            f"    ({i}, 10.0, 0.0, {round(i * 10.0, 2)}),",
            f"    ({i + 2}, 25.5, 0.1, {round((i + 2) * 25.5 * 0.9, 2)}),",
            f"    ({i + 5}, 99.99, 0.05, {round((i + 5) * 99.99 * 0.95, 2)}),",
            f"    ({i + 1}, 120.0, 0.15, {round((i + 1) * 120.0 * 0.85, 2)}),",
            "])",
            f"def test_net_line_total_{i:02d}(units, price, disc, expected):",
            "    assert net_line_total(units, price, disc) == expected",
            "",
            "",
            "@pytest.mark.parametrize('month,expected', [(1, 'Q1'), (4, 'Q2'), (8, 'Q3'), (12, 'Q4')])",
            f"def test_fiscal_quarter_{i:02d}(month, expected):",
            "    assert fiscal_quarter(month) == expected",
            "",
            "",
            "@pytest.mark.parametrize('on_hand,reorder,expected', [(5, 20, True), (20, 20, False), (50, 20, False), (0, 1, True)])",
            f"def test_reorder_threshold_{i:02d}(on_hand, reorder, expected):",
            "    assert needs_reorder(on_hand, reorder) is expected",
            "",
            "",
            "@pytest.mark.parametrize('amount,fx', [(100.0, 1.08), (250.5, 1.0), (999.99, 0.66), (42.25, 1.12)])",
            f"def test_fx_and_gross_{i:02d}(amount, fx):",
            "    assert convert_to_usd(amount, fx) == round(amount * fx, 2)",
            f"    assert gross_line_total({i}, 19.99, 0.05, {region!r}) > net_line_total({i}, 19.99, 0.05)",
            "",
        ]
        write_text(target / "tests" / "unit" / f"test_rules_{i:02d}.py", "\n".join(lines))
        file_count += 1
        test_count += 16

    # 2. Polars + Excel pipeline tests: 18 files x 14 tests = 252 tests
    entities = ["eu", "us", "apac"]
    for i in range(1, 19):
        q = ((i - 1) % 4) + 1
        wh = ((i - 1) % 4) + 1
        entity = entities[(i - 1) % 3]
        lines = [
            "import pytest",
            "import polars as pl",
            "from bizapp.polars_pipeline import (",
            "    assert_matches_reference,",
            "    export_summary_xlsx,",
            "    summarize_inventory_xlsx,",
            "    summarize_ledger_xlsx,",
            "    summarize_sales_xlsx,",
            ")",
            "",
            "",
            "@pytest.mark.parametrize('quarter', [1, 2, 3, 4])",
            f"def test_polars_sales_matches_reference_{i:02d}(inputs_dir, refs_dir, quarter):",
            "    summary = summarize_sales_xlsx(inputs_dir / f'sales_q{quarter}.xlsx')",
            "    assert_matches_reference(summary, refs_dir / f'ref_sales_q{quarter}.xlsx', 'RegionalSummary')",
            "",
            "",
            "@pytest.mark.parametrize('wh', [1, 2, 3, 4])",
            f"def test_polars_inventory_matches_reference_{i:02d}(inputs_dir, refs_dir, wh):",
            "    summary = summarize_inventory_xlsx(inputs_dir / f'inventory_wh{wh}.xlsx')",
            "    assert_matches_reference(summary, refs_dir / f'ref_inventory_wh{wh}.xlsx', 'Valuation')",
            "",
            "",
            "@pytest.mark.parametrize('entity', ['eu', 'us', 'apac'])",
            f"def test_polars_ledger_matches_reference_{i:02d}(inputs_dir, refs_dir, entity):",
            "    summary = summarize_ledger_xlsx(inputs_dir / f'ledger_{entity}.xlsx')",
            "    assert_matches_reference(summary, refs_dir / f'ref_ledger_{entity}.xlsx', 'TrialBalance')",
            "",
            "",
            f"def test_polars_roundtrip_sales_export_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    summary = summarize_sales_xlsx(inputs_dir / 'sales_q{q}.xlsx')",
            f"    out = export_summary_xlsx(summary, tmp_path / 'sales_q{q}_out.xlsx', 'RegionalSummary')",
            "    reloaded = pl.read_excel(out, sheet_name='RegionalSummary', engine='calamine')",
            f"    assert_matches_reference(reloaded, refs_dir / 'ref_sales_q{q}.xlsx', 'RegionalSummary')",
            "",
            "",
            f"def test_polars_roundtrip_inventory_export_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    summary = summarize_inventory_xlsx(inputs_dir / 'inventory_wh{wh}.xlsx')",
            f"    out = export_summary_xlsx(summary, tmp_path / 'inv_wh{wh}_out.xlsx', 'Valuation')",
            "    reloaded = pl.read_excel(out, sheet_name='Valuation', engine='calamine')",
            f"    assert_matches_reference(reloaded, refs_dir / 'ref_inventory_wh{wh}.xlsx', 'Valuation')",
            "",
            "",
            f"def test_polars_roundtrip_ledger_export_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    summary = summarize_ledger_xlsx(inputs_dir / 'ledger_{entity}.xlsx')",
            f"    out = export_summary_xlsx(summary, tmp_path / 'ledger_{entity}_out.xlsx', 'TrialBalance')",
            "    reloaded = pl.read_excel(out, sheet_name='TrialBalance', engine='calamine')",
            f"    assert_matches_reference(reloaded, refs_dir / 'ref_ledger_{entity}.xlsx', 'TrialBalance')",
            "",
        ]
        write_text(target / "tests" / "polars_etl" / f"test_polars_pipeline_{i:02d}.py", "\n".join(lines))
        file_count += 1
        test_count += 14

    # 3. Pandas + openpyxl reporting tests: 16 files x 14 tests = 224 tests
    # Files 1..4 are heavier multi-workbook reconciliations (skewed duration for LPT cache benefit!)
    for i in range(1, 17):
        q = ((i - 1) % 4) + 1
        wh = ((i - 1) % 4) + 1
        entity = entities[(i - 1) % 3]
        heavy_extra = ""
        if i <= 4:
            # Extra full-year cross-workbook pass to create realistic duration skew
            heavy_extra = """
    for extra_q in (1, 2, 3, 4):
        s_extra = build_sales_report(inputs_dir / f'sales_q{extra_q}.xlsx')
        compare_to_reference(s_extra, refs_dir / f'ref_sales_q{extra_q}.xlsx', 'RegionalSummary')
"""
        lines = [
            "import pytest",
            "import pandas as pd",
            "from bizapp.pandas_reports import (",
            "    build_inventory_report,",
            "    build_ledger_report,",
            "    build_sales_report,",
            "    compare_to_reference,",
            ")",
            "",
            "",
            "@pytest.mark.parametrize('quarter', [1, 2, 3, 4])",
            f"def test_pandas_sales_report_{i:02d}(inputs_dir, refs_dir, quarter):",
            "    summary = build_sales_report(inputs_dir / f'sales_q{quarter}.xlsx')",
            "    compare_to_reference(summary, refs_dir / f'ref_sales_q{quarter}.xlsx', 'RegionalSummary')",
            "",
            "",
            "@pytest.mark.parametrize('wh', [1, 2, 3, 4])",
            f"def test_pandas_inventory_report_{i:02d}(inputs_dir, refs_dir, wh):",
            "    summary = build_inventory_report(inputs_dir / f'inventory_wh{wh}.xlsx')",
            "    compare_to_reference(summary, refs_dir / f'ref_inventory_wh{wh}.xlsx', 'Valuation')",
            "",
            "",
            "@pytest.mark.parametrize('entity', ['eu', 'us', 'apac'])",
            f"def test_pandas_ledger_report_{i:02d}(inputs_dir, refs_dir, entity):",
            "    summary = build_ledger_report(inputs_dir / f'ledger_{entity}.xlsx')",
            "    compare_to_reference(summary, refs_dir / f'ref_ledger_{entity}.xlsx', 'TrialBalance')",
            "",
            "",
            f"def test_pandas_write_and_check_sales_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    out = tmp_path / 'pd_sales_q{q}.xlsx'",
            f"    build_sales_report(inputs_dir / 'sales_q{q}.xlsx', out)",
            "    reloaded = pd.read_excel(out, sheet_name='RegionalSummary', engine='openpyxl', keep_default_na=False)",
            f"    compare_to_reference(reloaded, refs_dir / 'ref_sales_q{q}.xlsx', 'RegionalSummary')",
            heavy_extra,
            "",
            f"def test_pandas_write_and_check_inventory_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    out = tmp_path / 'pd_inv_wh{wh}.xlsx'",
            f"    build_inventory_report(inputs_dir / 'inventory_wh{wh}.xlsx', out)",
            "    reloaded = pd.read_excel(out, sheet_name='Valuation', engine='openpyxl', keep_default_na=False)",
            f"    compare_to_reference(reloaded, refs_dir / 'ref_inventory_wh{wh}.xlsx', 'Valuation')",
            "",
            "",
            f"def test_pandas_write_and_check_ledger_{i:02d}(inputs_dir, refs_dir, tmp_path):",
            f"    out = tmp_path / 'pd_ledger_{entity}.xlsx'",
            f"    build_ledger_report(inputs_dir / 'ledger_{entity}.xlsx', out)",
            "    reloaded = pd.read_excel(out, sheet_name='TrialBalance', engine='openpyxl', keep_default_na=False)",
            f"    compare_to_reference(reloaded, refs_dir / 'ref_ledger_{entity}.xlsx', 'TrialBalance')",
            "",
        ]
        write_text(target / "tests" / "pandas_reports" / f"test_pandas_report_{i:02d}.py", "\n".join(lines))
        file_count += 1
        test_count += 14

    # 4. Openpyxl golden reference verification tests: 12 files x 11 tests = 132 tests
    for i in range(1, 13):
        lines = [
            "import pytest",
            "from bizapp.excel_verifier import diff_workbooks, read_sheet_rows",
            "",
            "",
            "@pytest.mark.parametrize('quarter', [1, 2, 3, 4])",
            f"def test_ref_sales_structure_{i:02d}(refs_dir, quarter):",
            "    ref = refs_dir / f'ref_sales_q{quarter}.xlsx'",
            "    rows = read_sheet_rows(ref, 'RegionalSummary')",
            "    assert rows[0] == ('region', 'total_units', 'net_revenue', 'gross_revenue')",
            "    assert len(rows) == 5",
            "    kpis = dict(read_sheet_rows(ref, 'KPIs')[1:])",
            "    assert kpis['row_count'] == 350",
            "",
            "",
            "@pytest.mark.parametrize('wh', [1, 2, 3, 4])",
            f"def test_ref_inventory_structure_{i:02d}(refs_dir, wh):",
            "    ref = refs_dir / f'ref_inventory_wh{wh}.xlsx'",
            "    rows = read_sheet_rows(ref, 'Valuation')",
            "    assert rows[0] == ('category', 'total_units', 'total_value', 'reorder_alerts')",
            "    assert len(rows) == 5",
            "    diff_workbooks(ref, ref, 'Valuation')",
            "",
            "",
            "@pytest.mark.parametrize('entity', ['eu', 'us', 'apac'])",
            f"def test_ref_ledger_structure_{i:02d}(refs_dir, entity):",
            "    ref = refs_dir / f'ref_ledger_{entity}.xlsx'",
            "    rows = read_sheet_rows(ref, 'TrialBalance')",
            "    assert rows[0] == ('account', 'debit_usd', 'credit_usd', 'net_usd')",
            "    assert len(rows) == 7",
            "    diff_workbooks(ref, ref, 'TrialBalance')",
            "",
        ]
        write_text(target / "tests" / "reference_checks" / f"test_ref_verify_{i:02d}.py", "\n".join(lines))
        file_count += 1
        test_count += 11

    # 5. Serial shared-workbook export tests: 2 files x 4 tests = 8 tests
    for i in range(1, 3):
        lines = [
            "from pathlib import Path",
            "import pytest",
            "from bizapp.excel_verifier import diff_workbooks",
            "from bizapp.polars_pipeline import export_summary_xlsx, summarize_sales_xlsx",
            "",
            "pytestmark = pytest.mark.serial",
            "",
            "SHARED_EXPORT = Path(__file__).resolve().parent.parent.parent / 'exports' / 'master_summary.xlsx'",
            "",
            "",
            "@pytest.mark.parametrize('quarter', [1, 2, 3, 4])",
            f"def test_serial_master_export_{i:02d}(inputs_dir, refs_dir, quarter):",
            "    summary = summarize_sales_xlsx(inputs_dir / f'sales_q{quarter}.xlsx')",
            "    export_summary_xlsx(summary, SHARED_EXPORT, 'RegionalSummary')",
            "    diff_workbooks(SHARED_EXPORT, refs_dir / f'ref_sales_q{quarter}.xlsx', 'RegionalSummary')",
            "",
        ]
        write_text(target / "tests" / "serial" / f"test_shared_excel_{i:02d}.py", "\n".join(lines))
        file_count += 1
        test_count += 4

    return file_count, test_count


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / ".excel-suite"
    # Preserve .venv if it already exists inside target so repeated runs don't re-install packages
    venv_backup: Path | None = None
    venv_dir = target / ".venv"
    if venv_dir.exists():
        venv_backup = target.parent / ".excel-suite-venv-tmp"
        if venv_backup.exists():
            shutil.rmtree(venv_backup, onexc=_remove_readonly)
        shutil.move(str(venv_dir), str(venv_backup))

    if target.exists():
        shutil.rmtree(target, onexc=_remove_readonly)
    target.mkdir(parents=True)

    if venv_backup is not None:
        shutil.move(str(venv_backup), str(venv_dir))

    write_text(
        target / "pytest.ini",
        """
[pytest]
pythonpath = .
testpaths = tests
markers =
    serial: tests that write to a shared Excel workbook on disk and must run sequentially
""",
    )
    write_text(
        target / ".gitignore",
        """
.venv/
.pytest_cache/
.fast-pytest-cache.json
exports/
__pycache__/
""",
    )

    _generate_excel_fixtures(target)
    _generate_bizapp(target)
    file_count, test_count = _generate_tests(target)

    subprocess.run(["git", "init", "-q"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.email", "bench@example.com"], cwd=target, check=True)
    subprocess.run(["git", "config", "user.name", "Bench"], cwd=target, check=True)
    subprocess.run(["git", "add", "."], cwd=target, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init excel benchmark suite"], cwd=target, check=True)

    print(
        f"Generated Excel benchmark suite in {target} "
        f"({file_count} test files, {test_count} tests, 22 real .xlsx workbooks)"
    )


if __name__ == "__main__":
    main()
