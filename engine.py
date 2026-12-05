"""Inventory math. Everything numeric happens HERE, in plain pandas/Python.

The AI layer only explains and drafts from these results. It never calculates.

Formulas (per SKU)
------------------
avg_monthly      = mean of the last 12 months of units sold (months before a SKU's first sale are ignored)
avg_daily        = avg_monthly / 30
sigma_daily      = std_monthly / sqrt(30)                      (sample std, ddof=1)
safety_stock     = z * sqrt(L * sigma_daily^2 + avg_daily^2 * sigma_L^2)    z from service level, L = lead time (days)
reorder_point    = avg_daily * L + safety_stock
target_max       = reorder_point + avg_daily * review_days
position         = on shelf + in QA facility + supplier WIP
suggested_order  = ceil(target_max - position)   only when position <= reorder_point
stockout day     = first day the projected stock goes below 0, counting QA and WIP when they arrive
gap_if_order_now = max(0, L - stockout_day)     (days with no stock even if we order today)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import NormalDist

import numpy as np
import pandas as pd

from schema import NUMERIC_INVENTORY

DAYS_PER_MONTH = 30
SEVERITY_RANK = {"critical": 3, "high": 2, "medium": 1, "low": 0}
RANK_SEVERITY = {v: k for k, v in SEVERITY_RANK.items()}


@dataclass
class Params:
    service_level: float = 0.95
    review_days: int = 30
    qa_default_days: int = 5
    overstock_days: int = 270
    spike_ratio: float = 1.5
    drop_ratio: float = 0.5
    minmax_tolerance: float = 0.30
    horizon_days: int = 365

    @property
    def z(self) -> float:
        return NormalDist().inv_cdf(self.service_level)


# --------------------------------------------------------------------------- cleaning
def clean_inventory(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    d = df.copy()
    d["sku"] = d["sku"].astype(str).str.strip()
    d = d[(d["sku"] != "") & (d["sku"].str.lower() != "nan")]
    dup = d["sku"].duplicated(keep="first")
    if dup.any():
        issues.append(f"{int(dup.sum())} duplicate SKU row(s) in the inventory file; kept the first of each.")
        d = d[~dup]
    for col in NUMERIC_INVENTORY:
        if col not in d.columns:
            continue
        raw = d[col]
        conv = pd.to_numeric(raw, errors="coerce")
        bad = conv.isna() & raw.notna() & (raw.astype(str).str.strip() != "")
        if bad.any():
            issues.append(f"{int(bad.sum())} non-numeric value(s) in '{col}' were treated as missing.")
        d[col] = conv
    for col in ("qa_qty", "wip_qty"):
        if col not in d.columns:
            d[col] = 0.0
            issues.append(f"No '{col}' column found: treated as 0 for every SKU.")
        else:
            d[col] = d[col].fillna(0.0)
    return d.reset_index(drop=True), issues


def clean_demand(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    d = df.copy()
    d["sku"] = d["sku"].astype(str).str.strip()
    d["month"] = pd.to_datetime(d["month"], errors="coerce")
    bad_month = d["month"].isna()
    if bad_month.any():
        issues.append(f"{int(bad_month.sum())} demand row(s) had an unreadable month and were dropped.")
        d = d[~bad_month]
    raw_units = d["units"]
    d["units"] = pd.to_numeric(raw_units, errors="coerce")
    bad_units = d["units"].isna()
    if bad_units.any():
        issues.append(f"{int(bad_units.sum())} demand row(s) had blank or non-numeric units and were treated as 0 sales.")
        d["units"] = d["units"].fillna(0.0)
    neg = d["units"] < 0
    if neg.any():
        issues.append(f"{int(neg.sum())} demand row(s) had negative units (returns?) and were set to 0.")
        d.loc[neg, "units"] = 0.0
    d["period"] = d["month"].dt.to_period("M")
    d = d.groupby(["sku", "period"], as_index=False)["units"].sum()
    return d, issues


# --------------------------------------------------------------------------- helpers
def simulate_stockout(shelf: float, qa: float, wip: float, qa_days: float, wip_eta: float,
                      daily: float, horizon: int) -> int | None:
    """First whole day on which projected stock is below zero, or None inside the horizon."""
    if daily <= 0:
        return None
    for t in range(0, horizon + 1):
        supply = shelf + (qa if t >= qa_days else 0.0) + (wip if t >= wip_eta else 0.0)
        if supply - daily * t < 0:
            return t
    return None


def _val(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def _is_nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# --------------------------------------------------------------------------- main calculation
def compute(inv: pd.DataFrame, dem: pd.DataFrame, as_of: date, p: Params) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    notes: list[str] = []
    if dem.empty:
        window = pd.period_range(end=pd.Period(as_of, "M"), periods=12, freq="M")
    else:
        window = pd.period_range(end=dem["period"].max(), periods=12, freq="M")
        notes.append(
            f"Demand window: {window[0]} to {window[-1]}. Months with no row for a SKU count as zero sales "
            "once that SKU has had its first sale."
        )
    by_sku = {sku: g.set_index("period")["units"] for sku, g in dem.groupby("sku")}
    z = p.z

    rows: list[dict] = []
    exc: list[dict] = []

    def flag(sku, code, severity, detail):
        exc.append({"sku": sku, "code": code, "severity": severity, "detail": detail})

    for rec in inv.to_dict("records"):
        sku = rec["sku"]
        shelf = _val(rec.get("on_hand_shelf"))
        qa = float(rec.get("qa_qty") or 0.0)
        wip = float(rec.get("wip_qty") or 0.0)
        L = _val(rec.get("lead_time_days"))
        sigma_L = _val(rec.get("lead_time_std_days")) or 0.0
        qa_days = _val(rec.get("qa_release_days"))
        qa_days = p.qa_default_days if qa_days is None else qa_days
        wip_eta = _val(rec.get("wip_eta_days"))
        unit_cost = _val(rec.get("unit_cost"))

        row = {
            "sku": sku,
            "description": rec.get("description", ""),
            "supplier": rec.get("supplier", ""),
            "machine_fit": rec.get("machine_fit", ""),
            "on_shelf": shelf, "in_qa": qa, "supplier_wip": wip,
            "lead_time_days": L, "wip_eta_days": wip_eta, "qa_release_days": qa_days,
            "unit_cost": unit_cost,
            "existing_min": _val(rec.get("min_qty")), "existing_max": _val(rec.get("max_qty")),
        }

        # ---- data checks: can we calculate at all?
        series = by_sku.get(sku)
        problems = []
        if shelf is None:
            problems.append("on-shelf quantity is missing")
        elif shelf < 0:
            problems.append(f"on-shelf quantity is negative ({shelf:g})")
        if L is None or L <= 0:
            problems.append("lead time is missing or not positive")
        if series is None or series.empty:
            problems.append("no demand history for this SKU")
        if problems:
            flag(sku, "DATA_GAP", "high", "Cannot calculate reliably: " + "; ".join(problems) + ".")
            row.update({k: np.nan for k in (
                "avg_monthly", "std_monthly", "avg_daily", "safety_stock", "reorder_point", "target_max",
                "days_cover_shelf", "days_cover_total", "stockout_in_days", "gap_days_if_order_today",
                "suggested_order_qty", "order_value", "trend_ratio")})
            row.update({"position": (shelf or 0) + qa + wip, "stockout_date": None, "months_of_history": 0})
            rows.append(row)
            continue

        # ---- demand statistics (series starts at the SKU's first sale, inside the window)
        first = max(series.index.min(), window[0])
        s = series.reindex(window, fill_value=0.0).loc[first:]
        n = len(s)
        avg_m = float(s.mean())
        std_m = float(s.std(ddof=1)) if n >= 2 else 0.0
        avg_d = avg_m / DAYS_PER_MONTH
        sigma_d = std_m / math.sqrt(DAYS_PER_MONTH)

        ss = z * math.sqrt(L * sigma_d ** 2 + (avg_d ** 2) * (sigma_L ** 2))
        rop = avg_d * L + ss
        tmax = rop + avg_d * p.review_days
        position = shelf + qa + wip
        eta = L if wip_eta is None else wip_eta

        cover_shelf = shelf / avg_d if avg_d > 0 else float("inf")
        cover_total = position / avg_d if avg_d > 0 else float("inf")
        so_day = simulate_stockout(shelf, qa, wip, qa_days, eta, avg_d, p.horizon_days)
        gap = max(0, L - so_day) if so_day is not None else 0
        order_qty = math.ceil(max(0.0, tmax - position)) if (avg_d > 0 and position <= rop) else 0

        trend = np.nan
        if n >= 8:
            recent = float(s.iloc[-3:].mean())
            prior = float(s.iloc[:-3].mean())
            if prior > 0:
                trend = recent / prior

        row.update({
            "avg_monthly": round(avg_m, 2), "std_monthly": round(std_m, 2), "avg_daily": round(avg_d, 3),
            "safety_stock": math.ceil(ss), "reorder_point": math.ceil(rop), "target_max": math.ceil(tmax),
            "position": position,
            "days_cover_shelf": round(cover_shelf, 1) if math.isfinite(cover_shelf) else np.inf,
            "days_cover_total": round(cover_total, 1) if math.isfinite(cover_total) else np.inf,
            "stockout_in_days": so_day,
            "stockout_date": (as_of + timedelta(days=so_day)) if so_day is not None else None,
            "gap_days_if_order_today": gap,
            "suggested_order_qty": order_qty,
            "order_value": round(order_qty * unit_cost, 2) if unit_cost is not None else np.nan,
            "trend_ratio": round(trend, 2) if not np.isnan(trend) else np.nan,
            "months_of_history": n,
        })

        # ---- exceptions
        if n < 6:
            flag(sku, "DATA_GAP", "medium", f"Only {n} month(s) of demand history; the forecast is unreliable.")
        if avg_d > 0 and shelf <= 0:
            flag(sku, "STOCKOUT_NOW", "critical",
                 f"On-shelf stock is 0 while demand averages {avg_d:.2f} units/day. QA has {qa:g} units "
                 f"(release in about {qa_days:g} days); supplier WIP is {wip:g} units (ETA about {eta:g} days).")
        elif so_day is not None and so_day < L:
            sev = "critical" if so_day <= 14 else "high"
            flag(sku, "STOCKOUT_BEFORE_RESUPPLY", sev,
                 f"Projected to run out in about {so_day} days (around {as_of + timedelta(days=so_day)}), before a new order "
                 f"placed today could arrive ({L:g}-day lead time): roughly {gap:g} days without stock.")
        if avg_d > 0 and position <= rop:
            flag(sku, "BELOW_REORDER", "high" if gap > 0 else "medium",
                 f"Total position {position:g} (shelf {shelf:g} + QA {qa:g} + WIP {wip:g}) is at or below the reorder "
                 f"point {math.ceil(rop)}. Suggested order {order_qty} to reach target max {math.ceil(tmax)}.")
        dead = n >= 6 and float(s.iloc[-6:].sum()) == 0 and position > 0
        if dead:
            flag(sku, "DEAD_STOCK", "medium", f"No sales in the last 6 months but {position:g} units are on hand or on the way.")
        elif avg_d > 0 and cover_total > p.overstock_days:
            flag(sku, "OVERSTOCK", "medium",
                 f"Total position {position:g} is about {cover_total:.0f} days of demand (threshold {p.overstock_days}); target max is {math.ceil(tmax)}.")
        if not np.isnan(trend):
            if trend >= p.spike_ratio:
                flag(sku, "DEMAND_SPIKE", "medium",
                     f"Last 3 months average {float(s.iloc[-3:].mean()):.1f} units/month vs {float(s.iloc[:-3].mean()):.1f} before (x{trend:.2f}). Safety stock may be too low.")
            elif trend <= p.drop_ratio:
                flag(sku, "DEMAND_DROP", "medium",
                     f"Last 3 months average {float(s.iloc[-3:].mean()):.1f} units/month vs {float(s.iloc[:-3].mean()):.1f} before (x{trend:.2f}). Check before reordering.")
        if wip > 0 and wip_eta is not None and wip_eta > L * 1.2:
            sev = "high" if (so_day is not None and so_day < wip_eta) else "medium"
            flag(sku, "LEAD_TIME_SLIP", sev,
                 f"Supplier WIP ETA is {wip_eta:g} days vs the standard {L:g}-day lead time.")
        mn = row["existing_min"]
        if mn is not None and rop > 0:
            diff = abs(mn - rop) / max(rop, 1.0)
            if diff > p.minmax_tolerance and abs(mn - rop) >= 5:
                flag(sku, "MINMAX_MISMATCH", "low",
                     f"System min is {mn:g} but the calculated reorder point is {math.ceil(rop)} ({diff:.0%} apart).")
        rows.append(row)

    res = pd.DataFrame(rows)
    exdf = pd.DataFrame(exc, columns=["sku", "code", "severity", "detail"])

    # roll exceptions up to the SKU level
    if exdf.empty:
        res["top_severity"] = "none"
        res["exception_codes"] = ""
        res["n_exceptions"] = 0
        res["priority_score"] = 0.0
    else:
        exdf["rank"] = exdf["severity"].map(SEVERITY_RANK)
        agg = exdf.groupby("sku").agg(
            top_rank=("rank", "max"),
            exception_codes=("code", lambda c: ", ".join(c)),
            n_exceptions=("code", "count"),
        )
        res = res.merge(agg, left_on="sku", right_index=True, how="left")
        res["n_exceptions"] = res["n_exceptions"].fillna(0).astype(int)
        res["exception_codes"] = res["exception_codes"].fillna("")
        res["top_severity"] = res["top_rank"].map(RANK_SEVERITY).fillna("none")
        top = res["top_rank"].fillna(-1)
        gap_s = res["gap_days_if_order_today"].fillna(0).clip(upper=99)
        cover = res["days_cover_shelf"].replace([np.inf, -np.inf], 365).fillna(365).clip(upper=365)
        res["priority_score"] = np.where(top >= 0, 100 * (top + 1) + gap_s + (1 - cover / 365) * 10, 0.0)
        res = res.drop(columns=["top_rank"])
        exdf = exdf.drop(columns=["rank"])
    res = res.sort_values(["priority_score", "sku"], ascending=[False, True]).reset_index(drop=True)
    return res, exdf, notes


def run(inv_raw: pd.DataFrame, dem_raw: pd.DataFrame, as_of: date, p: Params):
    inv, issues_i = clean_inventory(inv_raw)
    dem, issues_d = clean_demand(dem_raw)
    res, exdf, notes = compute(inv, dem, as_of, p)
    return res, exdf, issues_i + issues_d + notes


def summary(res: pd.DataFrame) -> dict:
    return {
        "skus": int(len(res)),
        "with_exceptions": int((res["n_exceptions"] > 0).sum()),
        "critical": int((res["top_severity"] == "critical").sum()),
        "high": int((res["top_severity"] == "high").sum()),
        "order_value": float(res["order_value"].fillna(0).sum()),
    }
