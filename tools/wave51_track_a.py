#!/usr/bin/env python3
"""Track 51A (`wave51a-real-data-analytics`) — 28 train + 7 eval = 35 rows.

Harvests real OSS CSV/JSON/log/time-series datasets from `vega/vega-datasets` (BSD-3-Clause)
and `jbrownlee/Datasets` (MIT / UCI public datasets) in `runs/tinker-num-real-data/raw_repos/`.
Each prompt gives ONLY the analytical specification + real OSS input data slice (NO code!),
and asks for the exact computed JSON answer. Every row attaches a verified `mechanistic_trace`
with the compact reference algorithm and concrete intermediate execution checkpoints.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
from typing import Any

from wave51_code_as_reasoning import (
    REPO_ROOT,
    TRACK_51A,
    make_single_turn_row,
)

VEGA_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/vega-datasets/data"
JB_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/jbrownlee-Datasets"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path, *, has_header: bool = True) -> list[dict[str, str]] | list[list[str]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        if has_header:
            return list(csv.DictReader(fh))
        return [row for row in csv.reader(fh) if row]


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _quantile_linear(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _fmt_csv_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [",".join(str(h) for h in headers)]
    for r in rows:
        lines.append(",".join(str(x) for x in r))
    return "\n".join(lines)


def _trace_block(algo_code: str, checkpoints: list[str], expected: Any) -> str:
    cp_text = "\n".join(f"  - {c}" for c in checkpoints)
    return (
        "### Reference Algorithm (Code-as-Reasoning)\n"
        f"```python\n{algo_code.strip()}\n```\n\n"
        "### Verified Intermediate Checkpoints\n"
        f"{cp_text}\n\n"
        f"### Final Computed Output\n{json.dumps(expected, ensure_ascii=False, separators=(',', ':'))}"
    )


def _build_all_specs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(
        *,
        slug: str,
        split: str,
        oss_repo: str,
        oss_source_file: str,
        oss_source_key: str,
        oss_license: str,
        category: str,
        prompt: str,
        expected: Any,
        algo_code: str,
        checkpoints: list[str],
        atol: float = 1e-3,
        rtol: float = 1e-3,
    ) -> None:
        rows.append(
            make_single_turn_row(
                row_id=f"w51a-{split}-{slug}",
                family=f"w51a-{slug}",
                track=TRACK_51A,
                split=split,
                problem_prompt=prompt,
                expected=expected,
                mechanistic_trace=_trace_block(algo_code, checkpoints, expected),
                oss_repo=oss_repo,
                oss_source_file=oss_source_file,
                oss_source_key=oss_source_key,
                oss_license=oss_license,
                category=category,
                atol=atol,
                rtol=rtol,
            )
        )

    # =========================================================================
    # TRAIN (28 real-OSS analytics tasks from strictly train-only datasets)
    # =========================================================================

    # 1. cars.json — grouped aggregates by Origin with cylinder filter
    cars_raw = [
        c for c in _load_json(VEGA_DIR / "cars.json")
        if c.get("Miles_per_Gallon") is not None and c.get("Horsepower") is not None
    ][:24]
    cars_tbl = [
        [c["Name"], c["Origin"], int(c["Cylinders"]), float(c["Miles_per_Gallon"]), int(c["Horsepower"])]
        for c in cars_raw
    ]
    by_orig: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for _n, orig, cyl, mpg, hp in cars_tbl:
        if cyl <= 6:
            by_orig[orig].append((mpg, hp))
    exp1 = {
        "filtered_count": sum(len(v) for v in by_orig.values()),
        "by_origin": {
            k: {
                "count": len(v),
                "mean_mpg": _r(statistics.mean(x[0] for x in v)),
                "max_hp": max(x[1] for x in v),
            }
            for k, v in sorted(by_orig.items())
        },
    }
    add(
        slug="cars-origin-grouped",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/cars.json",
        oss_source_key="vega-datasets:cars.json",
        oss_license="BSD-3-Clause",
        category="grouped_aggregation",
        prompt=(
            "You are given a slice of the real `cars` automotive dataset (CSV: `name,origin,cylinders,mpg,hp`).\n"
            "Filter to rows with `cylinders <= 6`, then group by `origin` (sorted alphabetically) and compute:\n"
            "- `filtered_count`: total retained rows\n"
            "- `by_origin`: map from origin to `{\"count\": int, \"mean_mpg\": float (rounded to 4 decimals), \"max_hp\": int}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["name", "origin", "cylinders", "mpg", "hp"], cars_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp1,
        algo_code=(
            "groups = defaultdict(list)\n"
            "for name, orig, cyl, mpg, hp in rows:\n"
            "    if cyl <= 6:\n"
            "        groups[orig].append((mpg, hp))\n"
            "res = {'filtered_count': sum(len(v) for v in groups.values()),\n"
            "       'by_origin': {k: {'count': len(v), 'mean_mpg': round(sum(x[0] for x in v)/len(v), 4), 'max_hp': max(x[1] for x in v)} for k, v in sorted(groups.items())}}"
        ),
        checkpoints=[
            f"total_input_rows={len(cars_tbl)}, filtered_cyl_le_6={exp1['filtered_count']}",
            *[f"origin={k}: n={v['count']}, mean_mpg={v['mean_mpg']}, max_hp={v['max_hp']}" for k, v in exp1["by_origin"].items()],
        ],
    )

    # 2. barley.json — site x year yield reconciliation diff
    barley_raw = _load_json(VEGA_DIR / "barley.json")
    barley_sites = ["Morris", "Waseca", "Grand Rapids"]
    barley_vars = ["Manchuria", "Glabron", "Svansota", "Velvet"]
    barley_sub = [
        b for b in barley_raw
        if b["site"] in barley_sites and b["variety"] in barley_vars
    ]
    b_tbl = [[b["site"], b["variety"], int(b["year"]), _r(b["yield"], 5)] for b in barley_sub]
    b_pair: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    for s, v, y, yld in b_tbl:
        b_pair[(s, v)][y] = yld
    site_deltas: dict[str, list[float]] = defaultdict(list)
    pair_diffs: list[tuple[float, str, str]] = []
    for (s, v), ym in sorted(b_pair.items()):
        d = ym[1932] - ym[1931]
        site_deltas[s].append(d)
        pair_diffs.append((d, s, v))
    best_gain = max(pair_diffs, key=lambda t: (t[0], t[1], t[2]))
    exp2 = {
        "site_mean_delta_1932_minus_1931": {s: _r(statistics.mean(ds)) for s, ds in sorted(site_deltas.items())},
        "positive_delta_sites": sorted(s for s, ds in site_deltas.items() if statistics.mean(ds) > 0),
        "largest_gain": {"site": best_gain[1], "variety": best_gain[2], "delta": _r(best_gain[0])},
    }
    add(
        slug="barley-yield-reconciliation",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/barley.json",
        oss_source_key="vega-datasets:barley.json",
        oss_license="BSD-3-Clause",
        category="reconciliation_diff",
        prompt=(
            "Given historical Minnesota barley yields (`site,variety,year,yield`), reconcile 1932 vs 1931 yields for each `(site, variety)` pair (`delta = yield_1932 - yield_1931`).\n"
            "Compute:\n"
            "- `site_mean_delta_1932_minus_1931`: map from `site` to mean delta across its varieties (rounded to 4 decimals)\n"
            "- `positive_delta_sites`: sorted list of sites with strictly positive mean delta\n"
            "- `largest_gain`: `{\"site\": str, \"variety\": str, \"delta\": float (4 decimals)}` for the single `(site, variety)` pair with maximum `yield_1932 - yield_1931`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["site", "variety", "year", "yield"], b_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp2,
        algo_code=(
            "by_pair = defaultdict(dict)\n"
            "for site, var, yr, yld in rows: by_pair[(site, var)][yr] = yld\n"
            "deltas = [(ym[1932] - ym[1931], s, v) for (s, v), ym in by_pair.items()]\n"
            "site_mean = {s: round(mean(d for d, ss, _ in deltas if ss == s), 4) for s in sorted(sites)}"
        ),
        checkpoints=[
            f"reconciled_pairs={len(pair_diffs)}",
            *[f"site={s}: mean_delta={v}" for s, v in exp2["site_mean_delta_1932_minus_1931"].items()],
            f"largest_gain={exp2['largest_gain']}",
        ],
    )

    # 3. burtin.json — antibiotics MIC quantiles & gram staining ratios
    burtin = _load_json(VEGA_DIR / "burtin.json")
    bu_tbl = [
        [b["Bacteria"], b["Gram_Staining"], float(b["Penicillin"]), float(b["Streptomycin"]), float(b["Neomycin"])]
        for b in burtin
    ]
    g_groups: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for _name, gram, pen, strep, neo in bu_tbl:
        g_groups[gram].append((pen, strep, neo))
    exp3 = {
        "by_gram": {
            g: {
                "count": len(vals),
                "median_penicillin": _r(_quantile_linear([x[0] for x in vals], 0.5)),
                "neomycin_le_1_count": sum(1 for x in vals if x[2] <= 1.0),
                "min_best_mic_mean": _r(statistics.mean(min(x) for x in vals)),
            }
            for g, vals in sorted(g_groups.items())
        }
    }
    add(
        slug="burtin-antibiotics-quantiles",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/burtin.json",
        oss_source_key="vega-datasets:burtin.json",
        oss_license="BSD-3-Clause",
        category="grouped_quantiles",
        prompt=(
            "Given Burtin's classic antibiotic Minimum Inhibitory Concentration (MIC) table (`bacteria,gram,penicillin,streptomycin,neomycin`), group by `gram` (`negative` / `positive`) and compute for each group:\n"
            "- `count`: number of bacteria\n"
            "- `median_penicillin`: exact linear-interpolated median of `penicillin` (4 decimals)\n"
            "- `neomycin_le_1_count`: count of rows with `neomycin <= 1.0`\n"
            "- `min_best_mic_mean`: mean across bacteria in that group of `min(penicillin, streptomycin, neomycin)` (4 decimals).\n"
            "Output schema: `{\"by_gram\": {\"negative\": {...}, \"positive\": {...}}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["bacteria", "gram", "penicillin", "streptomycin", "neomycin"], bu_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp3,
        algo_code=(
            "for b, gram, p, s, n in rows: g[gram].append((p, s, n))\n"
            "median = linear_quantile(sorted(pen), 0.5)\n"
            "best_mean = sum(min(x) for x in vals) / len(vals)"
        ),
        checkpoints=[
            f"gram={k}: n={v['count']}, med_pen={v['median_penicillin']}, neo<=1={v['neomycin_le_1_count']}, min_mic_mean={v['min_best_mic_mean']}"
            for k, v in exp3["by_gram"].items()
        ],
    )

    # 4. crimea.json — rolling 3-month window deaths & pre/post sanitary split
    crimea = _load_json(VEGA_DIR / "crimea.json")
    cr_tbl = [[c["date"][:7], int(c["disease"]), int(c["wounds"]), int(c["other"]), int(c["army_size"])] for c in crimea]
    tot_deaths = [r[1] + r[2] + r[3] for r in cr_tbl]
    roll3 = [(sum(tot_deaths[i : i + 3]), cr_tbl[i + 2][0]) for i in range(len(tot_deaths) - 2)]
    peak_w = max(roll3, key=lambda t: (t[0], t[1]))
    pre = [r for r in cr_tbl if r[0] <= "1855-03"]
    post = [r for r in cr_tbl if r[0] > "1855-03"]
    exp4 = {
        "peak_3mo_rolling_deaths": {"end_month": peak_w[1], "total_deaths": peak_w[0]},
        "pre_sanitary_disease_share": _r(sum(r[1] for r in pre) / sum(r[1] + r[2] + r[3] for r in pre)),
        "post_sanitary_disease_share": _r(sum(r[1] for r in post) / sum(r[1] + r[2] + r[3] for r in post)),
        "disease_death_drop_ratio": _r(sum(r[1] for r in post) / sum(r[1] for r in pre)),
    }
    add(
        slug="crimea-rolling-sanitary-split",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/crimea.json",
        oss_source_key="vega-datasets:crimea.json",
        oss_license="BSD-3-Clause",
        category="rolling_window",
        prompt=(
            "Given Florence Nightingale's Crimean War monthly casualty table (`month,disease,wounds,other,army_size`, chronologically ordered):\n"
            "Define `total_deaths = disease + wounds + other`. Split the dataset into `pre` (`month <= '1855-03'`) and `post` (`month > '1855-03'`). Compute:\n"
            "- `peak_3mo_rolling_deaths`: `{\"end_month\": str, \"total_deaths\": int}` for the 3-consecutive-month window with maximum sum of `total_deaths`\n"
            "- `pre_sanitary_disease_share`: `sum(disease) / sum(total_deaths)` in `pre` (4 decimals)\n"
            "- `post_sanitary_disease_share`: `sum(disease) / sum(total_deaths)` in `post` (4 decimals)\n"
            "- `disease_death_drop_ratio`: `sum(disease in post) / sum(disease in pre)` (4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["month", "disease", "wounds", "other", "army_size"], cr_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp4,
        algo_code=(
            "tot = [d+w+o for _, d, w, o, _ in rows]\n"
            "roll3 = [(sum(tot[i:i+3]), rows[i+2][0]) for i in range(len(tot)-2)]\n"
            "pre = [r for r in rows if r[0] <= '1855-03']; post = [r for r in rows if r[0] > '1855-03']"
        ),
        checkpoints=[
            f"pre_months={len(pre)}, pre_disease={sum(r[1] for r in pre)}, pre_total={sum(r[1]+r[2]+r[3] for r in pre)}",
            f"post_months={len(post)}, post_disease={sum(r[1] for r in post)}, post_total={sum(r[1]+r[2]+r[3] for r in post)}",
            f"peak_3mo={peak_w}",
        ],
    )

    # 5. driving.json — YoY percentage deltas & sign-reversal counting
    driving = _load_json(VEGA_DIR / "driving.json")[:20]
    dr_tbl = [[int(d["year"]), int(d["miles"]), float(d["gas"])] for d in driving]
    yoy_miles = [((dr_tbl[i][1] - dr_tbl[i - 1][1]) / dr_tbl[i - 1][1], dr_tbl[i][0]) for i in range(1, len(dr_tbl))]
    gas_deltas = [dr_tbl[i][2] - dr_tbl[i - 1][2] for i in range(1, len(dr_tbl))]
    nonzero_signs = [1 if d > 0 else -1 for d in gas_deltas if abs(d) > 1e-12]
    reversals = sum(1 for i in range(1, len(nonzero_signs)) if nonzero_signs[i] != nonzero_signs[i - 1])
    max_yoy = max(yoy_miles, key=lambda t: t[0])
    min_yoy = min(yoy_miles, key=lambda t: t[0])
    exp5 = {
        "max_miles_yoy_pct": {"year": max_yoy[1], "pct": _r(max_yoy[0] * 100)},
        "min_miles_yoy_pct": {"year": min_yoy[1], "pct": _r(min_yoy[0] * 100)},
        "gas_direction_reversals": reversals,
        "cumulative_miles_growth_pct": _r(((dr_tbl[-1][1] - dr_tbl[0][1]) / dr_tbl[0][1]) * 100),
    }
    add(
        slug="driving-yoy-reversals",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/driving.json",
        oss_source_key="vega-datasets:driving.json",
        oss_license="BSD-3-Clause",
        category="time_series_deltas",
        prompt=(
            "Given U.S. annual driving mileage and real gas prices (`year,miles,gas`, sorted by year):\n"
            "Compute:\n"
            "- `max_miles_yoy_pct`: `{\"year\": int, \"pct\": float (4 decimals)}` for the year with the largest YoY percent change `100*(miles[t]-miles[t-1])/miles[t-1]`\n"
            "- `min_miles_yoy_pct`: same for the smallest (most negative or lowest) YoY percent change\n"
            "- `gas_direction_reversals`: number of times the sign of `gas[t] - gas[t-1]` changes between consecutive non-zero deltas\n"
            "- `cumulative_miles_growth_pct`: `100*(miles[-1] - miles[0])/miles[0]` (4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "miles", "gas"], dr_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp5,
        algo_code=(
            "yoy = [(100*(r[i][1]-r[i-1][1])/r[i-1][1], r[i][0]) for i in range(1, len(r))]\n"
            "signs = [1 if r[i][2]>r[i-1][2] else -1 for i in range(1, len(r)) if r[i][2]!=r[i-1][2]]\n"
            "reversals = sum(signs[i]!=signs[i-1] for i in range(1, len(signs)))"
        ),
        checkpoints=[
            f"years={dr_tbl[0][0]}..{dr_tbl[-1][0]}, nonzero_gas_deltas={len(nonzero_signs)}, reversals={reversals}",
            f"max_yoy={exp5['max_miles_yoy_pct']}, min_yoy={exp5['min_miles_yoy_pct']}",
        ],
    )

    # 6. anscombe.json — per-series mean, variance, Pearson r & OLS slope
    ans = _load_json(VEGA_DIR / "anscombe.json")
    ans_tbl = [[a["Series"], float(a["X"]), float(a["Y"])] for a in ans if a["Series"] in ("I", "II")]
    ans_by: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for s, x, y in ans_tbl:
        ans_by[s].append((x, y))
    exp6_series: dict[str, Any] = {}
    for s, pts in sorted(ans_by.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        sxy = sum((x - mx) * (y - my) for x, y in pts)
        slope = sxy / sxx
        intercept = my - slope * mx
        r_val = sxy / math.sqrt(sxx * syy)
        max_abs_resid = max(abs(y - (intercept + slope * x)) for x, y in pts)
        exp6_series[s] = {
            "mean_x": _r(mx),
            "mean_y": _r(my),
            "ols_slope": _r(slope),
            "pearson_r": _r(r_val),
            "max_abs_residual": _r(max_abs_resid),
        }
    exp6 = {"series": exp6_series}
    add(
        slug="anscombe-ols-residuals",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/anscombe.json",
        oss_source_key="vega-datasets:anscombe.json",
        oss_license="BSD-3-Clause",
        category="grouped_statistics",
        prompt=(
            "Given Series I and II of Anscombe's Quartet (`series,x,y`), compute for each series:\n"
            "`mean_x`, `mean_y`, `ols_slope` (`sum((x-mx)(y-my))/sum((x-mx)^2)`), `pearson_r`, and `max_abs_residual` (`max |y - (intercept + slope*x)|`), all rounded to 4 decimals.\n"
            "Output schema: `{\"series\": {\"I\": {...}, \"II\": {...}}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["series", "x", "y"], ans_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp6,
        algo_code=(
            "for s, pts in groups.items():\n"
            "    mx, my = mean(xs), mean(ys)\n"
            "    slope = sum((x-mx)*(y-my))/sum((x-mx)**2); intercept = my - slope*mx\n"
            "    r = sum((x-mx)*(y-my))/sqrt(sxx*syy); max_res = max(abs(y-(intercept+slope*x)))"
        ),
        checkpoints=[f"series={k}: {v}" for k, v in exp6_series.items()],
    )

    # 7. iowa-electricity.csv — pivot shares & largest YoY gain
    iowa_rows = _load_csv(VEGA_DIR / "iowa-electricity.csv")
    iowa_sub = [r for r in iowa_rows if r["year"][:4] in ("2010", "2011", "2012", "2013", "2014", "2015", "2016", "2017")]
    iw_tbl = [[r["year"][:4], r["source"], int(r["net_generation"])] for r in iowa_sub]
    yr_src: dict[str, dict[str, int]] = defaultdict(dict)
    for yr, src, gen in iw_tbl:
        yr_src[yr][src] = gen
    ren_shares = {yr: _r(m["Renewables"] / sum(m.values())) for yr, m in sorted(yr_src.items())}
    yoy_gains = []
    yrs = sorted(yr_src.keys())
    for i in range(1, len(yrs)):
        for src in ("Fossil Fuels", "Nuclear Energy", "Renewables"):
            yoy_gains.append((yr_src[yrs[i]][src] - yr_src[yrs[i - 1]][src], yrs[i], src))
    best_g = max(yoy_gains, key=lambda t: (t[0], t[1], t[2]))
    exp7 = {
        "renewables_share_by_year": ren_shares,
        "largest_yoy_gain": {"year": best_g[1], "source": best_g[2], "delta_mwh": best_g[0]},
        "total_2017_mwh": sum(yr_src["2017"].values()),
    }
    add(
        slug="iowa-electricity-pivot",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/iowa-electricity.csv",
        oss_source_key="vega-datasets:iowa-electricity.csv",
        oss_license="BSD-3-Clause",
        category="pivot_yoy",
        prompt=(
            "Given Iowa annual electricity net generation by source (`year,source,net_generation`, 2010–2017):\n"
            "Compute:\n"
            "- `renewables_share_by_year`: map from year string to `Renewables / total_generation_that_year` (4 decimals)\n"
            "- `largest_yoy_gain`: `{\"year\": str, \"source\": str, \"delta_mwh\": int}` for the single `(year, source)` with maximum `gen[year] - gen[year-1]`\n"
            "- `total_2017_mwh`: sum of generation across all sources in 2017.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "source", "net_generation"], iw_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp7,
        algo_code=(
            "pivot = defaultdict(dict)\n"
            "for yr, src, gen in rows:\n"
            "    pivot[yr][src] = gen\n"
            "yrs = sorted(pivot)\n"
            "ren_share = {yr: round(pivot[yr]['Renewables'] / sum(pivot[yr].values()), 4) for yr in yrs}\n"
            "gains = [(pivot[yrs[i]][s] - pivot[yrs[i - 1]][s], yrs[i], s) for i in range(1, len(yrs)) for s in pivot[yrs[i]]]\n"
            "best = max(gains, key=lambda t: (t[0], t[1], t[2]))"
        ),
        checkpoints=[
            f"years={yrs[0]}..{yrs[-1]}, total_2017={exp7['total_2017_mwh']}",
            f"renewables_share_2010={ren_shares['2010']}, renewables_share_2017={ren_shares['2017']}",
            f"largest_yoy_gain={exp7['largest_yoy_gain']}",
        ],
    )

    # 8. la-riots.csv — categorical crosstab & age quantiles
    la_rows = _load_csv(VEGA_DIR / "la-riots.csv")[:25]
    la_tbl = [[r["age"] or "NA", r["race"], r["type"], r["death_date"]] for r in la_rows]
    by_race = Counter(r[1] for r in la_tbl)
    by_type = Counter(r[2] for r in la_tbl)
    ages = sorted(int(r[0]) for r in la_tbl if r[0].isdigit())
    exp8 = {
        "row_count": len(la_tbl),
        "known_age_count": len(ages),
        "age_q25": _r(_quantile_linear([float(a) for a in ages], 0.25)),
        "age_median": _r(_quantile_linear([float(a) for a in ages], 0.50)),
        "age_q75": _r(_quantile_linear([float(a) for a in ages], 0.75)),
        "counts_by_race": dict(sorted(by_race.items())),
        "counts_by_type": dict(sorted(by_type.items())),
    }
    add(
        slug="la-riots-crosstab-quantiles",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/la-riots.csv",
        oss_source_key="vega-datasets:la-riots.csv",
        oss_license="BSD-3-Clause",
        category="crosstab_quantiles",
        prompt=(
            "Given a 25-row slice of the `la-riots` historical incident dataset (`age,race,type,death_date`, where `NA` denotes missing age):\n"
            "Compute:\n"
            "- `row_count`, `known_age_count`\n"
            "- `age_q25`, `age_median`, `age_q75`: exact linear-interpolated 25th, 50th, and 75th percentiles over non-missing integer ages (4 decimals)\n"
            "- `counts_by_race` and `counts_by_type` (maps of string -> int count).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["age", "race", "type", "death_date"], la_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp8,
        algo_code=(
            "ages = sorted(int(a) for a, *_ in rows if a.isdigit())\n"
            "q25, q50, q75 = [linear_quantile(ages, q) for q in (0.25, 0.5, 0.75)]\n"
            "counts_by_race = Counter(r[1]); counts_by_type = Counter(r[2])"
        ),
        checkpoints=[
            f"known_ages={ages}",
            f"q25={exp8['age_q25']}, med={exp8['age_median']}, q75={exp8['age_q75']}",
            f"counts_by_race={exp8['counts_by_race']}",
        ],
    )

    # 9. monarchs.json — interval duration stats & century coverage
    mon = _load_json(VEGA_DIR / "monarchs.json")
    mon_tbl = [[m["name"], int(m["start"]), int(m["end"])] for m in mon]
    durs = [(m[2] - m[1], m[0]) for m in mon_tbl]
    c17_cov = sum(max(0, min(m[2], 1700) - max(m[1], 1600)) for m in mon_tbl)
    c18_cov = sum(max(0, min(m[2], 1800) - max(m[1], 1700)) for m in mon_tbl)
    longest = max(durs, key=lambda t: (t[0], t[1]))
    shortest = min(durs, key=lambda t: (t[0], t[1]))
    exp9 = {
        "count": len(mon_tbl),
        "mean_reign_years": _r(statistics.mean(d[0] for d in durs)),
        "longest": {"name": longest[1], "years": longest[0]},
        "shortest": {"name": shortest[1], "years": shortest[0]},
        "years_in_1600_1700": c17_cov,
        "years_in_1700_1800": c18_cov,
    }
    add(
        slug="monarchs-reign-intervals",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/monarchs.json",
        oss_source_key="vega-datasets:monarchs.json",
        oss_license="BSD-3-Clause",
        category="interval_analytics",
        prompt=(
            "Given British monarch reign intervals (`name,start,end`, in years, duration = `end - start`):\n"
            "Compute:\n"
            "- `count`, `mean_reign_years` (4 decimals)\n"
            "- `longest` and `shortest`: `{\"name\": str, \"years\": int}`\n"
            "- `years_in_1600_1700`: sum of `max(0, min(end, 1700) - max(start, 1600))` across all rows\n"
            "- `years_in_1700_1800`: sum of `max(0, min(end, 1800) - max(start, 1700))` across all rows.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["name", "start", "end"], mon_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp9,
        algo_code=(
            "durs = [(e-s, n) for n, s, e in rows]\n"
            "c17 = sum(max(0, min(e, 1700) - max(s, 1600)) for _, s, e in rows)\n"
            "c18 = sum(max(0, min(e, 1800) - max(s, 1700)) for _, s, e in rows)"
        ),
        checkpoints=[
            f"durations={[(n, d) for d, n in durs]}",
            f"c17={c17_cov}, c18={c18_cov}, mean={exp9['mean_reign_years']}",
        ],
    )

    # 10. ohlc.json — True Range, bullish streak, max close-to-close drawdown
    ohlc = _load_json(VEGA_DIR / "ohlc.json")[:20]
    oh_tbl = [[o["date"], float(o["open"]), float(o["high"]), float(o["low"]), float(o["close"])] for o in ohlc]
    trs = [oh_tbl[0][2] - oh_tbl[0][3]]
    for i in range(1, len(oh_tbl)):
        pc = oh_tbl[i - 1][4]
        trs.append(max(oh_tbl[i][2] - oh_tbl[i][3], abs(oh_tbl[i][2] - pc), abs(oh_tbl[i][3] - pc)))
    best_streak = cur_streak = 0
    for r in oh_tbl:
        if r[4] > r[1]:
            cur_streak += 1
            best_streak = max(best_streak, cur_streak)
        else:
            cur_streak = 0
    peak_c = oh_tbl[0][4]
    max_dd = 0.0
    for r in oh_tbl:
        peak_c = max(peak_c, r[4])
        max_dd = max(max_dd, (peak_c - r[4]) / peak_c)
    exp10 = {
        "days": len(oh_tbl),
        "mean_true_range": _r(statistics.mean(trs)),
        "max_bullish_streak": best_streak,
        "bullish_days": sum(1 for r in oh_tbl if r[4] > r[1]),
        "max_close_drawdown_pct": _r(max_dd * 100),
    }
    add(
        slug="ohlc-true-range-drawdown",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/ohlc.json",
        oss_source_key="vega-datasets:ohlc.json",
        oss_license="BSD-3-Clause",
        category="financial_analytics",
        prompt=(
            "Given 20 trading days of OHLC market prices (`date,open,high,low,close`, chronological):\n"
            "Definitions:\n"
            "- True Range on day 0 is `high - low`; for day `t >= 1` it is `max(high[t]-low[t], |high[t]-close[t-1]|, |low[t]-close[t-1]|)`.\n"
            "- A day is bullish iff `close > open`.\n"
            "- Close drawdown on day `t` is `100 * (max_{j<=t}(close[j]) - close[t]) / max_{j<=t}(close[j])`.\n"
            "Compute `days`, `mean_true_range` (4 decimals), `max_bullish_streak`, `bullish_days`, and `max_close_drawdown_pct` (4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["date", "open", "high", "low", "close"], oh_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp10,
        algo_code=(
            "trs = [rows[0][2] - rows[0][3]] + [\n"
            "    max(r[2] - r[3], abs(r[2] - rows[i - 1][4]), abs(r[3] - rows[i - 1][4]))\n"
            "    for i, r in enumerate(rows[1:], 1)\n"
            "]\n"
            "best_streak = cur = 0\n"
            "for _, o, _, _, c in rows:\n"
            "    cur = cur + 1 if c > o else 0\n"
            "    best_streak = max(best_streak, cur)\n"
            "peak, max_dd = rows[0][4], 0.0\n"
            "for _, _, _, _, c in rows:\n"
            "    peak = max(peak, c)\n"
            "    max_dd = max(max_dd, 100.0 * (peak - c) / peak)"
        ),
        checkpoints=[
            f"first_5_TR={[round(x, 3) for x in trs[:5]]}, mean_TR={exp10['mean_true_range']}",
            f"bullish_days={exp10['bullish_days']}, max_streak={best_streak}, max_dd_pct={exp10['max_close_drawdown_pct']}",
        ],
    )

    # 11. stocks.csv — multi-symbol return & max drawdown ranking
    st_rows = _load_csv(VEGA_DIR / "stocks.csv")
    st_by_sym: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in st_rows:
        if r["symbol"] in ("MSFT", "AMZN", "AAPL", "IBM") and r["date"].endswith("2008"):
            st_by_sym[r["symbol"]].append((r["date"], float(r["price"])))
    st_tbl = [[sym, dt, pr] for sym in sorted(st_by_sym) for dt, pr in st_by_sym[sym][:6]]
    st_sub: dict[str, list[float]] = defaultdict(list)
    for sym, _dt, pr in st_tbl:
        st_sub[sym].append(pr)
    exp11_syms = {}
    for sym, prs in sorted(st_sub.items()):
        ret = (prs[-1] - prs[0]) / prs[0] * 100.0
        pk = prs[0]
        dd = 0.0
        for p in prs:
            pk = max(pk, p)
            dd = max(dd, (pk - p) / pk * 100.0)
        exp11_syms[sym] = {"return_pct": _r(ret), "max_drawdown_pct": _r(dd)}
    best_sym = max(exp11_syms.items(), key=lambda kv: kv[1]["return_pct"])[0]
    exp11 = {"by_symbol": exp11_syms, "best_return_symbol": best_sym}
    add(
        slug="stocks-2008-h1-returns",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/stocks.csv",
        oss_source_key="vega-datasets:stocks.csv",
        oss_license="BSD-3-Clause",
        category="financial_analytics",
        prompt=(
            "Given H1 2008 monthly stock prices for 4 tech tickers (`symbol,date,price`, chronological within each symbol):\n"
            "For each symbol compute `return_pct = 100*(last - first)/first` and `max_drawdown_pct = max_t 100*(peak_to_t - price[t])/peak_to_t` (both rounded to 4 decimals), plus `best_return_symbol`.\n"
            "Output schema: `{\"by_symbol\": {sym: {\"return_pct\": float, \"max_drawdown_pct\": float}}, \"best_return_symbol\": str}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["symbol", "date", "price"], st_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp11,
        algo_code=(
            "for sym, prices in grouped:\n"
            "    ret = 100*(prices[-1]-prices[0])/prices[0]\n"
            "    dd = max(100*(max(prices[:i+1])-p)/max(prices[:i+1]) for i, p in enumerate(prices))"
        ),
        checkpoints=[f"{k}: {v}" for k, v in exp11_syms.items()] + [f"best={best_sym}"],
    )

    # 12. github.csv — commit log sessionization (gap > 3h starts new session)
    gh_rows = _load_csv(VEGA_DIR / "github.csv")[:24]
    gh_tbl = [[r["time"], int(r["count"])] for r in gh_rows]
    ts_list = [(datetime.strptime(t, "%Y/%m/%d %H:%M:%S"), c) for t, c in gh_tbl]
    sessions: list[list[tuple[datetime, int]]] = [[ts_list[0]]]
    for dt, c in ts_list[1:]:
        gap_h = (dt - sessions[-1][-1][0]).total_seconds() / 3600.0
        if gap_h > 3.0:
            sessions.append([(dt, c)])
        else:
            sessions[-1].append((dt, c))
    sess_totals = [sum(x[1] for x in s) for s in sessions]
    exp12 = {
        "session_count": len(sessions),
        "session_commit_totals": sess_totals,
        "max_session_commits": max(sess_totals),
        "total_commits": sum(sess_totals),
    }
    add(
        slug="github-log-sessionization",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/github.csv",
        oss_source_key="vega-datasets:github.csv",
        oss_license="BSD-3-Clause",
        category="sessionization",
        prompt=(
            "Given chronological GitHub commit-burst timestamps (`time,count`, format `YYYY/MM/DD HH:MM:SS`):\n"
            "Sessionize consecutive rows using an inactivity timeout of strictly greater than 3 hours (`(t[i] - t[i-1]) > 3 hours` starts a new session).\n"
            "Compute:\n"
            "- `session_count`: total number of sessions\n"
            "- `session_commit_totals`: ordered list of total `count` summed within each session\n"
            "- `max_session_commits`: maximum session total\n"
            "- `total_commits`: grand total of `count`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["time", "count"], gh_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp12,
        algo_code=(
            "sessions = [[rows[0]]]\n"
            "for ts, cnt in rows[1:]:\n"
            "    if (ts - sessions[-1][-1][0]).total_seconds() > 3*3600: sessions.append([(ts, cnt)])\n"
            "    else: sessions[-1].append((ts, cnt))"
        ),
        checkpoints=[
            f"sessions={len(sessions)}, totals={sess_totals}",
            f"max_session={exp12['max_session_commits']}, total_commits={exp12['total_commits']}",
        ],
    )

    # 13. disasters.csv — MAD-based anomaly detection by entity
    dis_rows = _load_csv(VEGA_DIR / "disasters.csv")
    dis_sub = [r for r in dis_rows if r["Entity"] in ("Earthquake", "Flood") and 1995 <= int(r["Year"]) <= 2006]
    ds_tbl = [[r["Entity"], int(r["Year"]), int(r["Deaths"])] for r in dis_sub]
    ds_by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for ent, yr, dth in ds_tbl:
        ds_by[ent].append((yr, dth))
    exp13_ent = {}
    for ent, vals in sorted(ds_by.items()):
        ys = [v[1] for v in vals]
        med = _quantile_linear([float(x) for x in ys], 0.5)
        mad = _quantile_linear([abs(x - med) for x in ys], 0.5)
        thresh = med + 2.0 * mad
        anoms = sorted(yr for yr, dth in vals if dth > thresh)
        exp13_ent[ent] = {
            "median": _r(med),
            "mad": _r(mad),
            "anomaly_years": anoms,
            "anomaly_count": len(anoms),
        }
    exp13 = {"by_entity": exp13_ent}
    add(
        slug="disasters-mad-anomalies",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/disasters.csv",
        oss_source_key="vega-datasets:disasters.csv",
        oss_license="BSD-3-Clause",
        category="anomaly_detection",
        prompt=(
            "Given annual global disaster fatality counts (`entity,year,deaths`) for Earthquake and Flood (1995–2006):\n"
            "For each `entity`, compute:\n"
            "- `median`: linear-interpolated median of `deaths` (4 decimals)\n"
            "- `mad`: linear-interpolated median of `|deaths - median|` (4 decimals)\n"
            "- `anomaly_years`: sorted list of years where `deaths > median + 2 * mad`\n"
            "- `anomaly_count`: length of `anomaly_years`.\n"
            "Output schema: `{\"by_entity\": {\"Earthquake\": {...}, \"Flood\": {...}}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["entity", "year", "deaths"], ds_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp13,
        algo_code=(
            "med = linear_quantile(deaths, 0.5)\n"
            "mad = linear_quantile([abs(d - med) for d in deaths], 0.5)\n"
            "anoms = sorted(yr for yr, d in vals if d > med + 2*mad)"
        ),
        checkpoints=[f"{k}: {v}" for k, v in exp13_ent.items()],
    )

    # 14. penguins.json — species x island filtered IQR
    peng = _load_json(VEGA_DIR / "penguins.json")
    peng_clean = [
        p for p in peng
        if p.get("Body Mass (g)") is not None and p.get("Flipper Length (mm)") is not None
    ]
    # Take 8 from each species
    p_slice: list[dict[str, Any]] = []
    for sp in ("Adelie", "Chinstrap", "Gentoo"):
        p_slice.extend([p for p in peng_clean if p["Species"] == sp][:8])
    p_tbl = [[p["Species"], p["Island"], int(p["Flipper Length (mm)"]), int(p["Body Mass (g)"])] for p in p_slice]
    p_by: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sp, _isl, fl, bm in p_tbl:
        p_by[sp].append((fl, bm))
    exp14 = {
        "by_species": {
            sp: {
                "count": len(v),
                "body_mass_iqr": _r(
                    _quantile_linear([float(x[1]) for x in v], 0.75)
                    - _quantile_linear([float(x[1]) for x in v], 0.25)
                ),
                "mean_mass_per_flipper_mm": _r(statistics.mean(x[1] / x[0] for x in v)),
            }
            for sp, v in sorted(p_by.items())
        }
    }
    add(
        slug="penguins-species-iqr",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/penguins.json",
        oss_source_key="vega-datasets:penguins.json",
        oss_license="BSD-3-Clause",
        category="grouped_quantiles",
        prompt=(
            "Given Palmer Penguins measurements (`species,island,flipper_mm,body_mass_g`):\n"
            "Group by `species` and compute:\n"
            "- `count`: row count\n"
            "- `body_mass_iqr`: `Q75 - Q25` of `body_mass_g` using linear-interpolated quantiles (4 decimals)\n"
            "- `mean_mass_per_flipper_mm`: mean of `body_mass_g / flipper_mm` across the species (4 decimals).\n"
            "Output schema: `{\"by_species\": {species: {...}}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["species", "island", "flipper_mm", "body_mass_g"], p_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp14,
        algo_code=(
            "for sp, vals in grouped:\n"
            "    iqr = linear_quantile(mass, 0.75) - linear_quantile(mass, 0.25)\n"
            "    ratio = mean(m / fl for fl, m in vals)"
        ),
        checkpoints=[f"{k}: {v}" for k, v in exp14["by_species"].items()],
    )

    # 15. budgets.json — forecast vs actual reconciliation MAE & bias
    bud = _load_json(VEGA_DIR / "budgets.json")
    # Rows where budgetYear == forecastYear are actuals; compare 1-year-ahead forecast (forecastYear == budgetYear + 1)
    actuals = {int(b["forecastYear"]): float(b["value"]) for b in bud if int(b["budgetYear"]) == int(b["forecastYear"])}
    one_yr = [
        (int(b["forecastYear"]), float(b["value"]), actuals[int(b["forecastYear"])])
        for b in bud
        if int(b["forecastYear"]) == int(b["budgetYear"]) + 1 and int(b["forecastYear"]) in actuals
    ]
    one_yr = sorted(one_yr)[-15:]
    bud_tbl = [[yr, _r(fc, 3), _r(ac, 3)] for yr, fc, ac in one_yr]
    errs = [(fc - ac, abs(fc - ac), yr) for yr, fc, ac in bud_tbl]
    worst = max(errs, key=lambda t: (t[1], t[2]))
    exp15 = {
        "years_evaluated": len(bud_tbl),
        "mae": _r(statistics.mean(e[1] for e in errs)),
        "mean_bias_forecast_minus_actual": _r(statistics.mean(e[0] for e in errs)),
        "overestimate_count": sum(1 for e in errs if e[0] > 0),
        "worst_abs_error": {"year": worst[2], "abs_error": _r(worst[1])},
    }
    add(
        slug="budgets-forecast-reconciliation",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/budgets.json",
        oss_source_key="vega-datasets:budgets.json",
        oss_license="BSD-3-Clause",
        category="reconciliation_diff",
        prompt=(
            "Given U.S. federal budget 1-year-ahead forecasts vs actuals (`year,forecast,actual`):\n"
            "Define error `e = forecast - actual`. Compute:\n"
            "- `years_evaluated`, `mae` (`mean(|e|)`, 4 decimals), `mean_bias_forecast_minus_actual` (`mean(e)`, 4 decimals)\n"
            "- `overestimate_count`: number of years with `forecast > actual`\n"
            "- `worst_abs_error`: `{\"year\": int, \"abs_error\": float (4 decimals)}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "forecast", "actual"], bud_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp15,
        algo_code=(
            "errs = [(fc - ac, abs(fc - ac), yr) for yr, fc, ac in rows]\n"
            "mae = mean(ae); bias = mean(e); over = sum(e > 0)"
        ),
        checkpoints=[
            f"n={len(bud_tbl)}, mae={exp15['mae']}, bias={exp15['mean_bias_forecast_minus_actual']}",
            f"over={exp15['overestimate_count']}, worst={exp15['worst_abs_error']}",
        ],
    )

    # 16. wheat.json — Playfair wheat vs wages purchasing power + rolling 3-period avg
    wheat = [w for w in _load_json(VEGA_DIR / "wheat.json") if w.get("wages") is not None][-18:]
    wh_tbl = [[int(w["year"]), float(w["wheat"]), float(w["wages"])] for w in wheat]
    ratios = [r[2] / r[1] for r in wh_tbl]
    roll3_r = [statistics.mean(ratios[i : i + 3]) for i in range(len(ratios) - 2)]
    best_idx = max(range(len(ratios)), key=lambda i: ratios[i])
    worst_idx = min(range(len(ratios)), key=lambda i: ratios[i])
    exp16 = {
        "best_purchasing_power": {"year": wh_tbl[best_idx][0], "ratio": _r(ratios[best_idx])},
        "worst_purchasing_power": {"year": wh_tbl[worst_idx][0], "ratio": _r(ratios[worst_idx])},
        "max_3period_rolling_ratio": _r(max(roll3_r)),
        "min_3period_rolling_ratio": _r(min(roll3_r)),
    }
    add(
        slug="wheat-purchasing-power-rolling",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/wheat.json",
        oss_source_key="vega-datasets:wheat.json",
        oss_license="BSD-3-Clause",
        category="rolling_window",
        prompt=(
            "Given Playfair's historical wheat price and weekly wage series (`year,wheat,wages`, ordered chronologically):\n"
            "Define purchasing power `ratio = wages / wheat`.\n"
            "Compute (rounded to 4 decimals):\n"
            "- `best_purchasing_power`: `{\"year\": int, \"ratio\": float}`\n"
            "- `worst_purchasing_power`: `{\"year\": int, \"ratio\": float}`\n"
            "- `max_3period_rolling_ratio` and `min_3period_rolling_ratio`: max and min of the 3-consecutive-row moving average of `ratio`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "wheat", "wages"], wh_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp16,
        algo_code=(
            "ratios = [wages / wheat for _, wheat, wages in rows]\n"
            "roll3 = [mean(ratios[i:i+3]) for i in range(len(ratios)-2)]"
        ),
        checkpoints=[
            f"best={exp16['best_purchasing_power']}, worst={exp16['worst_purchasing_power']}",
            f"roll3_min={exp16['min_3period_rolling_ratio']}, roll3_max={exp16['max_3period_rolling_ratio']}",
        ],
    )

    # 17. gapminder.json — multi-year country growth rate & fertility drop
    gap = _load_json(VEGA_DIR / "gapminder.json")
    gap_ctrs = ["Argentina", "Brazil", "China", "Egypt", "France", "India", "Japan", "Mexico", "Nigeria", "United States"]
    gap_sub = [g for g in gap if g["country"] in gap_ctrs and int(g["year"]) in (1960, 2000)]
    gp_tbl = [[g["country"], int(g["year"]), int(g["pop"]), _r(g["life_expect"], 2), _r(g["fertility"], 2)] for g in gap_sub]
    gp_map: dict[str, dict[int, tuple[int, float, float]]] = defaultdict(dict)
    for c, y, pop, le, fert in gp_tbl:
        gp_map[c][y] = (pop, le, fert)
    pop_mult = {c: gp_map[c][2000][0] / gp_map[c][1960][0] for c in sorted(gp_map)}
    fert_drop = {c: gp_map[c][1960][2] - gp_map[c][2000][2] for c in sorted(gp_map)}
    le_gain = {c: gp_map[c][2000][1] - gp_map[c][1960][1] for c in sorted(gp_map)}
    top3_pop = [c for c, _ in sorted(pop_mult.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    top_fert = max(fert_drop.items(), key=lambda kv: (kv[1], kv[0]))
    exp17 = {
        "top3_pop_growth_countries": top3_pop,
        "largest_fertility_drop": {"country": top_fert[0], "drop": _r(top_fert[1])},
        "mean_life_expectancy_gain": _r(statistics.mean(le_gain.values())),
    }
    add(
        slug="gapminder-1960-2000-growth",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/gapminder.json",
        oss_source_key="vega-datasets:gapminder.json",
        oss_license="BSD-3-Clause",
        category="cohort_comparison",
        prompt=(
            "Given Gapminder country demographics for 1960 and 2000 (`country,year,pop,life_expect,fertility`):\n"
            "For each country compute population multiplier `pop_2000 / pop_1960`, fertility drop `fertility_1960 - fertility_2000`, and life expectancy gain `life_expect_2000 - life_expect_1960`.\n"
            "Return:\n"
            "- `top3_pop_growth_countries`: ordered list of the 3 countries with highest `pop_2000 / pop_1960`\n"
            "- `largest_fertility_drop`: `{\"country\": str, \"drop\": float (4 decimals)}`\n"
            "- `mean_life_expectancy_gain`: mean gain across all 10 countries (4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["country", "year", "pop", "life_expect", "fertility"], gp_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp17,
        algo_code=(
            "for c in countries:\n"
            "    mult[c] = p2000 / p1960; fdrop[c] = f1960 - f2000; lgain[c] = le2000 - le1960"
        ),
        checkpoints=[
            f"pop_mult_top3={[(c, round(pop_mult[c], 3)) for c in top3_pop]}",
            f"largest_fert_drop={exp17['largest_fertility_drop']}, mean_le_gain={exp17['mean_life_expectancy_gain']}",
        ],
    )

    # 18. countries.json — cohort threshold filter & fertility-to-life-expectancy correlation
    ctry = _load_json(VEGA_DIR / "countries.json")
    ctry_2000 = [c for c in ctry if int(c["year"]) == 2000][:20]
    ct_tbl = [[c["country"], _r(c["fertility"], 2), _r(c["life_expect"], 2)] for c in ctry_2000]
    hi_le = [r for r in ct_tbl if r[2] >= 75.0]
    lo_le = [r for r in ct_tbl if r[2] < 75.0]
    exp18 = {
        "high_le_count": len(hi_le),
        "low_le_count": len(lo_le),
        "high_le_mean_fertility": _r(statistics.mean(r[1] for r in hi_le)),
        "low_le_mean_fertility": _r(statistics.mean(r[1] for r in lo_le)),
        "fertility_gap": _r(statistics.mean(r[1] for r in lo_le) - statistics.mean(r[1] for r in hi_le)),
    }
    add(
        slug="countries-2000-cohort-split",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/countries.json",
        oss_source_key="vega-datasets:countries.json",
        oss_license="BSD-3-Clause",
        category="cohort_comparison",
        prompt=(
            "Given year-2000 country health indicators (`country,fertility,life_expect`):\n"
            "Partition rows into `high_le` (`life_expect >= 75.0`) and `low_le` (`life_expect < 75.0`).\n"
            "Compute `high_le_count`, `low_le_count`, `high_le_mean_fertility`, `low_le_mean_fertility`, and `fertility_gap = low_le_mean_fertility - high_le_mean_fertility` (all floats rounded to 4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["country", "fertility", "life_expect"], ct_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp18,
        algo_code=(
            "hi = [f for _, f, le in rows if le >= 75.0]; lo = [f for _, f, le in rows if le < 75.0]\n"
            "gap = mean(lo) - mean(hi)"
        ),
        checkpoints=[
            f"high_le_n={len(hi_le)}, mean_f={exp18['high_le_mean_fertility']}",
            f"low_le_n={len(lo_le)}, mean_f={exp18['low_le_mean_fertility']}, gap={exp18['fertility_gap']}",
        ],
    )

    # 19. income.json — regional weighted bracket totals
    inc = _load_json(VEGA_DIR / "income.json")
    inc_states = ["California", "Texas", "New York", "Florida"]
    inc_sub = [x for x in inc if x["name"] in inc_states and x["group"] in ("<10000", "50000 to 74999", "200000+")]
    in_tbl = [[x["name"], x["region"], x["group"], float(x["pct"]), int(x["total"])] for x in inc_sub]
    st_hi: dict[str, float] = {}
    st_lo: dict[str, float] = {}
    for st, _reg, grp, pct, tot in in_tbl:
        if grp == "200000+":
            st_hi[st] = pct * tot
        elif grp == "<10000":
            st_lo[st] = pct * tot
    ratios_in = {st: _r(st_hi[st] / st_lo[st]) for st in sorted(st_hi)}
    exp19 = {
        "high_to_low_ratio_by_state": ratios_in,
        "highest_ratio_state": max(ratios_in.items(), key=lambda kv: kv[1])[0],
        "total_200k_plus_households": _r(sum(st_hi.values()), 2),
    }
    add(
        slug="income-state-bracket-ratios",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/income.json",
        oss_source_key="vega-datasets:income.json",
        oss_license="BSD-3-Clause",
        category="weighted_aggregation",
        prompt=(
            "Given U.S. state household income bracket shares (`state,region,group,pct,total`), where estimated households in a bracket equals `pct * total`:\n"
            "Compute:\n"
            "- `high_to_low_ratio_by_state`: map from state to `(households in '200000+') / (households in '<10000')` (4 decimals)\n"
            "- `highest_ratio_state`: state with maximum ratio\n"
            "- `total_200k_plus_households`: sum of `pct * total` for `group == '200000+'` across all 4 states (2 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["state", "region", "group", "pct", "total"], in_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp19,
        algo_code=(
            "hi = {st: pct * total for st, _, grp, pct, total in rows if grp == '200000+'}\n"
            "lo = {st: pct * total for st, _, grp, pct, total in rows if grp == '<10000'}\n"
            "ratio = {st: round(hi[st] / lo[st], 4) for st in sorted(hi)}\n"
            "tot_hi = round(sum(hi.values()), 2)"
        ),
        checkpoints=[
            f"ratios={ratios_in}",
            f"highest={exp19['highest_ratio_state']}, total_200k={exp19['total_200k_plus_households']}",
        ],
    )

    # 20. jobs.json — gender share shift across decades
    jobs = _load_json(VEGA_DIR / "jobs.json")
    target_jobs = ["Accountant / Auditor", "Architect", "Dentist", "Lawyer / Judge", "Physician", "Teacher"]
    jb_sub = [j for j in jobs if j["job"] in target_jobs and int(j["year"]) in (1950, 2000)]
    jb_tbl = [[j["job"], j["sex"], int(j["year"]), int(j["count"])] for j in jb_sub]
    jb_map: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
    for job, sex, yr, cnt in jb_tbl:
        jb_map[(job, yr)][sex] = cnt
    shifts = {}
    for job in sorted({r[0] for r in jb_tbl}):
        w50 = jb_map[(job, 1950)].get("women", 0)
        t50 = w50 + jb_map[(job, 1950)].get("men", 0)
        w00 = jb_map[(job, 2000)].get("women", 0)
        t00 = w00 + jb_map[(job, 2000)].get("men", 0)
        shifts[job] = _r((w00 / t00) - (w50 / t50))
    top_shift = max(shifts.items(), key=lambda kv: kv[1])
    exp20 = {
        "women_share_shift_2000_minus_1950": shifts,
        "largest_shift_job": top_shift[0],
        "largest_shift_value": top_shift[1],
    }
    add(
        slug="jobs-gender-share-shift",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/jobs.json",
        oss_source_key="vega-datasets:jobs.json",
        oss_license="BSD-3-Clause",
        category="pivot_yoy",
        prompt=(
            "Given U.S. Census occupation counts by sex for 1950 and 2000 (`job,sex,year,count`):\n"
            "For each `job`, define `women_share(year) = women / (women + men)` and `shift = women_share(2000) - women_share(1950)`.\n"
            "Return `women_share_shift_2000_minus_1950` (map job -> shift rounded to 4 decimals), `largest_shift_job`, and `largest_shift_value`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["job", "sex", "year", "count"], jb_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp20,
        algo_code=(
            "def share(job, yr):\n"
            "    w = cnt[(job, yr)]['women']\n"
            "    return w / (w + cnt[(job, yr)]['men'])\n"
            "shift = {job: round(share(job, 2000) - share(job, 1950), 4) for job in sorted(jobs)}"
        ),
        checkpoints=[f"shifts={shifts}", f"top={top_shift}"],
    )

    # 21. birdstrikes.csv — multi-key grouped damage cost totals & severe count
    bs_rows = _load_csv(VEGA_DIR / "birdstrikes.csv")
    bs_sub = [
        r for r in bs_rows
        if r["Cost Total $"].replace(",", "").isdigit() and int(r["Cost Total $"].replace(",", "")) > 0
    ][:20]
    bs_tbl = [
        [r["Phase of flight"], r["Effect Amount of damage"], int(r["Cost Total $"].replace(",", ""))]
        for r in bs_sub
    ]
    by_phase: dict[str, list[int]] = defaultdict(list)
    for ph, _dmg, cost in bs_tbl:
        by_phase[ph].append(cost)
    exp21 = {
        "total_cost": sum(r[2] for r in bs_tbl),
        "substantial_or_destroyed_count": sum(1 for r in bs_tbl if r[1] in ("Substantial", "Destroyed")),
        "by_phase": {
            ph: {"count": len(cs), "total_cost": sum(cs), "max_cost": max(cs)}
            for ph, cs in sorted(by_phase.items())
        },
    }
    add(
        slug="birdstrikes-phase-damage-rollup",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/birdstrikes.csv",
        oss_source_key="vega-datasets:birdstrikes.csv",
        oss_license="BSD-3-Clause",
        category="grouped_aggregation",
        prompt=(
            "Given FAA birdstrike incident cost records (`phase,damage,cost_usd`):\n"
            "Compute:\n"
            "- `total_cost`: grand sum of `cost_usd`\n"
            "- `substantial_or_destroyed_count`: count of rows where `damage` is `'Substantial'` or `'Destroyed'`\n"
            "- `by_phase`: map from `phase` to `{\"count\": int, \"total_cost\": int, \"max_cost\": int}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["phase", "damage", "cost_usd"], bs_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp21,
        algo_code=(
            "for ph, dmg, cost in rows: by_phase[ph].append(cost)\n"
            "res = {'total_cost': sum(all), 'by_phase': {ph: {'count': len(c), 'total_cost': sum(c), 'max_cost': max(c)}}}"
        ),
        checkpoints=[
            f"total_cost={exp21['total_cost']}, severe={exp21['substantial_or_destroyed_count']}",
            *[f"phase={k}: {v}" for k, v in exp21["by_phase"].items()],
        ],
    )

    # 22. flights-2k.json — delay bucketization & late-rate per origin
    fl2k = _load_json(VEGA_DIR / "flights-2k.json")[:24]
    fl_tbl = [[f["origin"], f["destination"], int(f["delay"]), int(f["distance"])] for f in fl2k]
    buckets = {"early": 0, "ontime": 0, "moderate": 0, "severe": 0}
    orig_delays: dict[str, list[int]] = defaultdict(list)
    for org, _dst, dly, _dist in fl_tbl:
        orig_delays[org].append(dly)
        if dly < 0:
            buckets["early"] += 1
        elif dly <= 15:
            buckets["ontime"] += 1
        elif dly <= 60:
            buckets["moderate"] += 1
        else:
            buckets["severe"] += 1
    exp22 = {
        "delay_buckets": buckets,
        "mean_delay_all": _r(statistics.mean(r[2] for r in fl_tbl)),
        "late_gt15_count": buckets["moderate"] + buckets["severe"],
        "origin_counts": {k: len(v) for k, v in sorted(orig_delays.items())},
    }
    add(
        slug="flights2k-delay-buckets",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flights-2k.json",
        oss_source_key="vega-datasets:flights-2k.json",
        oss_license="BSD-3-Clause",
        category="bucketization",
        prompt=(
            "Given 24 flight records (`origin,destination,delay,distance`, delay in minutes):\n"
            "Bucket each flight by `delay`: `early` (`< 0`), `ontime` (`0 <= delay <= 15`), `moderate` (`16 <= delay <= 60`), `severe` (`> 60`).\n"
            "Compute `delay_buckets`, `mean_delay_all` (4 decimals), `late_gt15_count`, and `origin_counts` (map origin -> count).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["origin", "destination", "delay", "distance"], fl_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp22,
        algo_code=(
            "def bucket(d):\n"
            "    return 'early' if d < 0 else 'ontime' if d <= 15 else 'moderate' if d <= 60 else 'severe'\n"
            "buckets = {k: sum(1 for d in delays if bucket(d) == k) for k in ('early', 'ontime', 'moderate', 'severe')}\n"
            "mean_delay = round(sum(delays) / len(delays), 4)"
        ),
        checkpoints=[
            f"buckets={buckets}, mean_delay={exp22['mean_delay_all']}",
            f"origin_counts={exp22['origin_counts']}",
        ],
    )

    # 23. lookup_people.csv + lookup_groups.csv — real 2-table inner join & group stats
    ppl = _load_csv(VEGA_DIR / "lookup_people.csv")
    grps = _load_csv(VEGA_DIR / "lookup_groups.csv")
    ppl_tbl = [[r["name"], int(r["age"]), int(r["height"])] for r in ppl]
    grp_tbl = [[int(r["group"]), r["person"]] for r in grps]
    p_idx = {r[0]: (r[1], r[2]) for r in ppl_tbl}
    joined: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    unmatched = []
    for g, person in grp_tbl:
        if person in p_idx:
            joined[str(g)].append((person, p_idx[person][0], p_idx[person][1]))
        else:
            unmatched.append(person)
    exp23 = {
        "matched_rows": sum(len(v) for v in joined.values()),
        "unmatched_people": sorted(unmatched),
        "by_group": {
            g: {
                "members": sorted(x[0] for x in v),
                "mean_age": _r(statistics.mean(x[1] for x in v)),
                "mean_height": _r(statistics.mean(x[2] for x in v)),
            }
            for g, v in sorted(joined.items())
        },
    }
    add(
        slug="lookup-two-table-join",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/lookup_people.csv+lookup_groups.csv",
        oss_source_key="vega-datasets:lookup_people_groups.csv",
        oss_license="BSD-3-Clause",
        category="multi_table_join",
        prompt=(
            "Perform an inner join between `lookup_groups` (`group,person`) and `lookup_people` (`name,age,height`) on `person == name`.\n"
            "Compute:\n"
            "- `matched_rows`: count of joined rows\n"
            "- `unmatched_people`: sorted list of `person` values in `lookup_groups` missing from `lookup_people`\n"
            "- `by_group`: map from group string (`\"1\"`, `\"2\"`, ...) to `{\"members\": sorted list of names, \"mean_age\": float (4 decimals), \"mean_height\": float (4 decimals)}`.\n\n"
            "Table `lookup_people`:\n```csv\n"
            + _fmt_csv_table(["name", "age", "height"], ppl_tbl)
            + "\n```\nTable `lookup_groups`:\n```csv\n"
            + _fmt_csv_table(["group", "person"], grp_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp23,
        algo_code=(
            "idx = {name: (age, h) for name, age, h in people}\n"
            "for grp, person in groups:\n"
            "    if person in idx: joined[str(grp)].append((person, *idx[person]))\n"
            "    else: unmatched.append(person)"
        ),
        checkpoints=[
            f"matched={exp23['matched_rows']}, unmatched={exp23['unmatched_people']}",
            *[f"group {g}: {v}" for g, v in exp23["by_group"].items()],
        ],
    )

    # 24. population.json — demographic dependency ratio across decades
    pop = _load_json(VEGA_DIR / "population.json")
    pop_sub = [p for p in pop if int(p["year"]) in (1900, 1950, 2000)]
    # Aggregate by year and age bracket: youth (<20), working (20..60), senior (>=65)
    pop_agg: dict[tuple[int, str], int] = defaultdict(int)
    for p in pop_sub:
        age = int(p["age"])
        yr = int(p["year"])
        bkt = "youth" if age < 20 else ("working" if age < 65 else "senior")
        pop_agg[(yr, bkt)] += int(p["people"])
    pop_tbl = [[yr, bkt, pop_agg[(yr, bkt)]] for yr in (1900, 1950, 2000) for bkt in ("youth", "working", "senior")]
    exp24_yr = {}
    for yr in (1900, 1950, 2000):
        y, w, s = pop_agg[(yr, "youth")], pop_agg[(yr, "working")], pop_agg[(yr, "senior")]
        exp24_yr[str(yr)] = {
            "total": y + w + s,
            "dependency_ratio": _r((y + s) / w),
            "senior_share": _r(s / (y + w + s)),
        }
    exp24 = {"by_year": exp24_yr}
    add(
        slug="population-dependency-ratios",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/population.json",
        oss_source_key="vega-datasets:population.json",
        oss_license="BSD-3-Clause",
        category="demographic_rollup",
        prompt=(
            "Given U.S. Census population totals by age bracket (`year,bracket,people` with brackets `youth`, `working`, `senior`):\n"
            "For each year (`\"1900\"`, `\"1950\"`, `\"2000\"`), compute:\n"
            "- `total`: `youth + working + senior`\n"
            "- `dependency_ratio`: `(youth + senior) / working` (4 decimals)\n"
            "- `senior_share`: `senior / total` (4 decimals).\n"
            "Output schema: `{\"by_year\": {\"1900\": {...}, \"1950\": {...}, \"2000\": {...}}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "bracket", "people"], pop_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp24,
        algo_code=(
            "for yr in (1900, 1950, 2000):\n"
            "    tot = y + w + s; dep = (y + s) / w; sen = s / tot"
        ),
        checkpoints=[f"{yr}: {v}" for yr, v in exp24_yr.items()],
    )

    # 25. obesity.json — U.S. state obesity decile/threshold stratification
    ob = _load_json(VEGA_DIR / "obesity.json")[:25]
    ob_tbl = [[o["state"], _r(o["rate"], 4)] for o in ob]
    ob_vals = [r[1] for r in ob_tbl]
    med_ob = _quantile_linear(ob_vals, 0.5)
    top3_ob = sorted(ob_tbl, key=lambda r: (-r[1], r[0]))[:3]
    exp25 = {
        "count": len(ob_tbl),
        "mean_rate": _r(statistics.mean(ob_vals)),
        "median_rate": _r(med_ob),
        "above_30pct_count": sum(1 for v in ob_vals if v >= 0.30),
        "top3_states": [r[0] for r in top3_ob],
    }
    add(
        slug="obesity-state-stratification",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/obesity.json",
        oss_source_key="vega-datasets:obesity.json",
        oss_license="BSD-3-Clause",
        category="quantile_stratification",
        prompt=(
            "Given U.S. state adult obesity rates (`state,rate`, 25 states):\n"
            "Compute `count`, `mean_rate` (4 decimals), `median_rate` (linear-interpolated, 4 decimals), `above_30pct_count` (`rate >= 0.30`), and `top3_states` (ordered highest rate first, ties broken alphabetically).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["state", "rate"], ob_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp25,
        algo_code=(
            "rates = [r for _, r in rows]\n"
            "top3 = [s for s, _ in sorted(rows, key=lambda x: (-x[1], x[0]))[:3]]"
        ),
        checkpoints=[
            f"mean={exp25['mean_rate']}, med={exp25['median_rate']}, >=0.30={exp25['above_30pct_count']}",
            f"top3={top3_ob}",
        ],
    )

    # 26. jbrownlee: airline-passengers.csv — seasonal YoY ratio & peak-trough decomposition
    ap_rows = _load_csv(JB_DIR / "airline-passengers.csv")[:24]
    ap_tbl = [[r["Month"], int(r["Passengers"])] for r in ap_rows]
    y1 = [r[1] for r in ap_tbl[:12]]
    y2 = [r[1] for r in ap_tbl[12:24]]
    yoy_ratios = [y2[i] / y1[i] for i in range(12)]
    best_m = max(range(12), key=lambda i: yoy_ratios[i]) + 1
    exp26 = {
        "year1_total": sum(y1),
        "year2_total": sum(y2),
        "yoy_total_growth_pct": _r((sum(y2) - sum(y1)) / sum(y1) * 100),
        "max_yoy_month_number": best_m,
        "year2_peak_to_trough_ratio": _r(max(y2) / min(y2)),
    }
    add(
        slug="airline-passengers-seasonal-yoy",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="airline-passengers.csv",
        oss_source_key="jbrownlee:airline-passengers.csv",
        oss_license="MIT",
        category="time_series_seasonality",
        prompt=(
            "Given the first 24 months (1949 and 1950) of the Box-Jenkins international airline passengers dataset (`month,passengers`):\n"
            "Compute:\n"
            "- `year1_total` (1949 sum), `year2_total` (1950 sum)\n"
            "- `yoy_total_growth_pct`: `100*(year2_total - year1_total)/year1_total` (4 decimals)\n"
            "- `max_yoy_month_number`: calendar month (1..12) with maximum `passengers_1950[m] / passengers_1949[m]`\n"
            "- `year2_peak_to_trough_ratio`: `max(1950) / min(1950)` (4 decimals).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["month", "passengers"], ap_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp26,
        algo_code=(
            "y1 = vals[:12]; y2 = vals[12:24]\n"
            "ratios = [y2[i]/y1[i] for i in range(12)]; best_m = argmax(ratios) + 1"
        ),
        checkpoints=[
            f"y1_sum={sum(y1)}, y2_sum={sum(y2)}, growth={exp26['yoy_total_growth_pct']}%",
            f"best_month={best_m}, peak/trough={max(y2)}/{min(y2)}={exp26['year2_peak_to_trough_ratio']}",
        ],
    )

    # 27. jbrownlee: daily-total-female-births.csv — rolling 7-day window max & z-score anomalies
    fb_rows = _load_csv(JB_DIR / "daily-total-female-births.csv")[:21]
    fb_tbl = [[r["Date"], int(r["Births"])] for r in fb_rows]
    b_vals = [r[1] for r in fb_tbl]
    roll7 = [(sum(b_vals[i : i + 7]), fb_tbl[i + 6][0]) for i in range(len(b_vals) - 6)]
    max_r7 = max(roll7, key=lambda t: (t[0], t[1]))
    mu = statistics.mean(b_vals)
    sd = statistics.pstdev(b_vals)
    z_anoms = [fb_tbl[i][0] for i, v in enumerate(b_vals) if abs(v - mu) / sd > 1.5]
    exp27 = {
        "mean_daily_births": _r(mu),
        "pop_std_births": _r(sd),
        "max_7day_window": {"end_date": max_r7[1], "total_births": max_r7[0]},
        "abs_z_gt_1_5_dates": z_anoms,
    }
    add(
        slug="female-births-rolling7-zscore",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="daily-total-female-births.csv",
        oss_source_key="jbrownlee:daily-total-female-births.csv",
        oss_license="MIT",
        category="rolling_window",
        prompt=(
            "Given the first 21 days of the 1959 California daily female births series (`date,births`):\n"
            "Compute:\n"
            "- `mean_daily_births` and `pop_std_births` (population std `sqrt(mean((x-mu)^2))`, both 4 decimals)\n"
            "- `max_7day_window`: `{\"end_date\": str, \"total_births\": int}` for the 7-consecutive-day window with maximum sum\n"
            "- `abs_z_gt_1_5_dates`: ordered list of dates where `|births - mean| / pop_std > 1.5`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["date", "births"], fb_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp27,
        algo_code=(
            "mu = mean(x); sd = sqrt(mean((v-mu)**2))\n"
            "roll7 = [(sum(x[i:i+7]), dates[i+6]) for i in range(len(x)-6)]\n"
            "anoms = [dates[i] for i, v in enumerate(x) if abs(v-mu)/sd > 1.5]"
        ),
        checkpoints=[
            f"mu={exp27['mean_daily_births']}, sd={exp27['pop_std_births']}",
            f"max_7day={exp27['max_7day_window']}, anoms={z_anoms}",
        ],
    )

    # 28. jbrownlee: longley.csv — labor-force share reconciliation & YoY deltas
    lg_raw = _load_csv(JB_DIR / "longley.csv", has_header=False)
    # Columns: GNP.deflator, GNP, Unemployed, Armed.Forces, Population, Year, Employed
    lg_tbl = [[int(float(r[5])), float(r[1]), float(r[2]), float(r[6])] for r in lg_raw]
    unemp_rates = [(r[2] / (r[2] + r[3]) * 100.0, r[0]) for r in lg_tbl]
    gnp_yoy = [((lg_tbl[i][1] - lg_tbl[i - 1][1]) / lg_tbl[i - 1][1] * 100.0, lg_tbl[i][0]) for i in range(1, len(lg_tbl))]
    peak_u = max(unemp_rates, key=lambda t: t[0])
    peak_g = max(gnp_yoy, key=lambda t: t[0])
    exp28 = {
        "years": len(lg_tbl),
        "mean_unemp_rate_pct": _r(statistics.mean(u[0] for u in unemp_rates)),
        "peak_unemp_rate": {"year": peak_u[1], "rate_pct": _r(peak_u[0])},
        "max_gnp_yoy_pct": {"year": peak_g[1], "pct": _r(peak_g[0])},
    }
    add(
        slug="longley-labor-reconciliation",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="longley.csv",
        oss_source_key="jbrownlee:longley.csv",
        oss_license="MIT",
        category="reconciliation_diff",
        prompt=(
            "Given the Longley macroeconomic time series (`year,gnp,unemployed,employed`):\n"
            "Define `unemp_rate_pct = 100 * unemployed / (unemployed + employed)`.\n"
            "Compute (rounded to 4 decimals):\n"
            "- `years`: row count\n"
            "- `mean_unemp_rate_pct`: mean of `unemp_rate_pct`\n"
            "- `peak_unemp_rate`: `{\"year\": int, \"rate_pct\": float}`\n"
            "- `max_gnp_yoy_pct`: `{\"year\": int, \"pct\": float}` for the largest YoY percent change `100*(gnp[t]-gnp[t-1])/gnp[t-1]`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["year", "gnp", "unemployed", "employed"], lg_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp28,
        algo_code=(
            "ur = [(100*u/(u+e), yr) for yr, g, u, e in rows]\n"
            "gy = [(100*(rows[i][1]-rows[i-1][1])/rows[i-1][1], rows[i][0]) for i in range(1, len(rows))]"
        ),
        checkpoints=[
            f"mean_ur={exp28['mean_unemp_rate_pct']}, peak_ur={exp28['peak_unemp_rate']}",
            f"max_gnp_yoy={exp28['max_gnp_yoy_pct']}",
        ],
    )

    # =========================================================================
    # EVAL (7 strictly disjoint held-out real-OSS datasets NEVER used in train!)
    # =========================================================================

    # E1. seattle-weather.csv — grouped precipitation, max wet streak, temp spread
    sw_rows = _load_csv(VEGA_DIR / "seattle-weather.csv")[:24]
    sw_tbl = [
        [r["date"], float(r["precipitation"]), float(r["temp_max"]), float(r["temp_min"]), r["weather"]]
        for r in sw_rows
    ]
    sw_by: dict[str, list[float]] = defaultdict(list)
    best_wet = cur_wet = 0
    for _dt, pr, tmax, tmin, w in sw_tbl:
        sw_by[w].append(pr)
        if pr > 0:
            cur_wet += 1
            best_wet = max(best_wet, cur_wet)
        else:
            cur_wet = 0
    exp_e1 = {
        "total_precipitation": _r(sum(r[1] for r in sw_tbl)),
        "max_wet_day_streak": best_wet,
        "mean_diurnal_range": _r(statistics.mean(r[2] - r[3] for r in sw_tbl)),
        "precip_by_weather": {k: {"days": len(v), "total_precip": _r(sum(v))} for k, v in sorted(sw_by.items())},
    }
    add(
        slug="seattle-weather-streaks",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/seattle-weather.csv",
        oss_source_key="vega-datasets:seattle-weather.csv",
        oss_license="BSD-3-Clause",
        category="grouped_aggregation",
        prompt=(
            "Given 24 consecutive days of Seattle weather observations (`date,precip,temp_max,temp_min,weather`):\n"
            "Compute (floats rounded to 4 decimals):\n"
            "- `total_precipitation`: sum of `precip`\n"
            "- `max_wet_day_streak`: longest consecutive run of days with `precip > 0`\n"
            "- `mean_diurnal_range`: mean of `temp_max - temp_min`\n"
            "- `precip_by_weather`: map from `weather` to `{\"days\": int, \"total_precip\": float}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["date", "precip", "temp_max", "temp_min", "weather"], sw_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e1,
        algo_code=(
            "best_wet = cur_wet = 0\n"
            "for _, precip, _, _, _ in rows:\n"
            "    cur_wet = cur_wet + 1 if precip > 0 else 0\n"
            "    best_wet = max(best_wet, cur_wet)\n"
            "diurnal = round(sum(tmax - tmin for _, _, tmax, tmin, _ in rows) / len(rows), 4)\n"
            "precip_by_weather = {w: {'days': len(v), 'total_precip': round(sum(v), 4)} for w, v in sorted(by_w.items())}"
        ),
        checkpoints=[
            f"total_precip={exp_e1['total_precipitation']}, max_wet_streak={best_wet}, mean_diurnal={exp_e1['mean_diurnal_range']}",
            f"precip_by_weather={exp_e1['precip_by_weather']}",
        ],
    )

    # E2. us-employment.csv — sector delta & rolling 3-month momentum
    ue_rows = _load_csv(VEGA_DIR / "us-employment.csv")[:15]
    ue_tbl = [
        [r["month"], int(r["manufacturing"]), int(r["construction"]), int(r["information"]), int(r["government"])]
        for r in ue_rows
    ]
    sectors = ("manufacturing", "construction", "information", "government")
    sec_idx = {s: i + 1 for i, s in enumerate(sectors)}
    sec_deltas = {s: ue_tbl[-1][sec_idx[s]] - ue_tbl[0][sec_idx[s]] for s in sectors}
    mfg_deltas = [ue_tbl[i][1] - ue_tbl[i - 1][1] for i in range(1, len(ue_tbl))]
    roll3_mfg = [sum(mfg_deltas[i : i + 3]) for i in range(len(mfg_deltas) - 2)]
    exp_e2 = {
        "sector_net_change": sec_deltas,
        "strongest_sector": max(sec_deltas.items(), key=lambda kv: (kv[1], kv[0]))[0],
        "mfg_min_3mo_net_change": min(roll3_mfg),
        "mfg_max_3mo_net_change": max(roll3_mfg),
    }
    add(
        slug="us-employment-sector-momentum",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/us-employment.csv",
        oss_source_key="vega-datasets:us-employment.csv",
        oss_license="BSD-3-Clause",
        category="rolling_window",
        prompt=(
            "Given 15 monthly U.S. nonfarm payroll employment readings (in thousands) across 4 sectors (`month,manufacturing,construction,information,government`):\n"
            "Compute:\n"
            "- `sector_net_change`: map from sector name to `last_month - first_month`\n"
            "- `strongest_sector`: sector with maximum `sector_net_change`\n"
            "- `mfg_min_3mo_net_change` and `mfg_max_3mo_net_change`: min and max of 3-month cumulative manufacturing change (`mfg[t] - mfg[t-3]`, for `t = 3..14`).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["month", "manufacturing", "construction", "information", "government"], ue_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e2,
        algo_code=(
            "net[s] = last[s] - first[s]\n"
            "roll3_mfg = [mfg[t] - mfg[t-3] for t in range(3, len(rows))]"
        ),
        checkpoints=[
            f"sector_net_change={sec_deltas}",
            f"roll3_mfg_min={min(roll3_mfg)}, max={max(roll3_mfg)}",
        ],
    )

    # E3. football.json — league points table reconciliation & goal-diff ranking
    fb_all = _load_json(VEGA_DIR / "football.json")
    fb_sub = [m for m in fb_all if m.get("division") == "premier" and str(m.get("date", "")).startswith("2015-08")][:20]
    fb_t = [[m["home_team"], m["away_team"], int(m["home_score"]), int(m["away_score"])] for m in fb_sub]
    pts: dict[str, int] = defaultdict(int)
    gd: dict[str, int] = defaultdict(int)
    gf: dict[str, int] = defaultdict(int)
    for ht, at, hs, as_ in fb_t:
        gf[ht] += hs
        gf[at] += as_
        gd[ht] += hs - as_
        gd[at] += as_ - hs
        if hs > as_:
            pts[ht] += 3
            pts[at] += 0
        elif hs < as_:
            pts[at] += 3
            pts[ht] += 0
        else:
            pts[ht] += 1
            pts[at] += 1
    ranked = sorted(pts.keys(), key=lambda t: (-pts[t], -gd[t], -gf[t], t))
    top3 = [{"team": t, "points": pts[t], "goal_diff": gd[t]} for t in ranked[:3]]
    exp_e3 = {
        "matches": len(fb_t),
        "total_goals": sum(r[2] + r[3] for r in fb_t),
        "draws": sum(1 for r in fb_t if r[2] == r[3]),
        "top3_table": top3,
    }
    add(
        slug="football-league-table-reconciliation",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/football.json",
        oss_source_key="vega-datasets:football.json",
        oss_license="BSD-3-Clause",
        category="reconciliation_diff",
        prompt=(
            "Given 20 English Premier League August 2015 matches (`home_team,away_team,home_score,away_score`):\n"
            "Award 3 points for a win, 1 for a draw, 0 for a loss. Rank teams by `(-points, -goal_diff, -goals_for, team_name_asc)`.\n"
            "Compute `matches`, `total_goals`, `draws`, and `top3_table` (list of 3 objects `{\"team\": str, \"points\": int, \"goal_diff\": int}`).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["home_team", "away_team", "home_score", "away_score"], fb_t)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e3,
        algo_code=(
            "for ht, at, hs, as_ in matches:\n"
            "    gd[ht]+=hs-as_; gd[at]+=as_-hs; gf[ht]+=hs; gf[at]+=as_\n"
            "    pts[ht]+=3 if hs>as_ else (1 if hs==as_ else 0); pts[at]+=3 if as_>hs else (1 if hs==as_ else 0)"
        ),
        checkpoints=[
            f"matches={len(fb_t)}, total_goals={exp_e3['total_goals']}, draws={exp_e3['draws']}",
            f"top3={top3}",
        ],
    )

    # E4. political-contributions.json — party rollup & net cash reconciliation
    pc_raw = _load_json(VEGA_DIR / "political-contributions.json")[:18]
    pc_tbl = [
        [
            p["Candidate_Name"].replace(",", ""),
            str(p["Party_Affiliation"] or p["Party_Code"]),
            float(p["Total_Receipts"]),
            float(p["Total_Disbursements"]),
            float(p["Refunds_to_Individuals"]),
        ]
        for p in pc_raw
    ]
    by_party: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for _nm, pty, rec, disb, ref in pc_tbl:
        by_party[pty].append((rec, disb, ref))
    top_cand = max(pc_tbl, key=lambda r: (r[2] - r[3], r[0]))
    exp_e4 = {
        "by_party": {
            p: {
                "candidates": len(v),
                "total_receipts": _r(sum(x[0] for x in v), 2),
                "net_receipts_minus_disbursements": _r(sum(x[0] - x[1] for x in v), 2),
                "total_refunds": _r(sum(x[2] for x in v), 2),
            }
            for p, v in sorted(by_party.items())
        },
        "top_net_candidate": {"name": top_cand[0], "net": _r(top_cand[2] - top_cand[3], 2)},
    }
    add(
        slug="political-contributions-party-rollup",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/political-contributions.json",
        oss_source_key="vega-datasets:political-contributions.json",
        oss_license="BSD-3-Clause",
        category="reconciliation_diff",
        prompt=(
            "Given FEC campaign finance summaries (`candidate,party,receipts,disbursements,refunds`):\n"
            "Group by `party` and compute `candidates`, `total_receipts`, `net_receipts_minus_disbursements` (`sum(receipts - disbursements)`), and `total_refunds` (all currency floats rounded to 2 decimals).\n"
            "Also return `top_net_candidate`: `{\"name\": str, \"net\": float}` for the single candidate with largest `receipts - disbursements`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["candidate", "party", "receipts", "disbursements", "refunds"], pc_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e4,
        algo_code=(
            "for name, party, rec, disb, ref in rows: by_party[party].append((rec, disb, ref))\n"
            "top_cand = max(rows, key=lambda r: (r[2]-r[3], r[0]))"
        ),
        checkpoints=[
            *[f"party={p}: {v}" for p, v in exp_e4["by_party"].items()],
            f"top_net={exp_e4['top_net_candidate']}",
        ],
    )

    # E5. unemployment-across-industries.json — industry pivot & volatility rank
    unemp = _load_json(VEGA_DIR / "unemployment-across-industries.json")
    u_inds = ["Construction", "Finance", "Manufacturing", "Transportation and Utilities"]
    u_sub = [u for u in unemp if u["series"] in u_inds and int(u["year"]) == 2009 and int(u["month"]) <= 6]
    u_tbl = [[u["series"], int(u["month"]), int(u["count"]), float(u["rate"])] for u in u_sub]
    u_by: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for ser, m, _c, rt in u_tbl:
        u_by[ser].append((m, rt))
    exp_e5_ind = {}
    for ser, vals in sorted(u_by.items()):
        rates = [x[1] for x in vals]
        pk = max(vals, key=lambda x: (x[1], -x[0]))
        exp_e5_ind[ser] = {
            "mean_rate": _r(statistics.mean(rates)),
            "rate_range": _r(max(rates) - min(rates)),
            "peak_month": pk[0],
        }
    exp_e5 = {
        "by_industry": exp_e5_ind,
        "most_volatile_industry": max(exp_e5_ind.items(), key=lambda kv: (kv[1]["rate_range"], kv[0]))[0],
    }
    add(
        slug="unemployment-industry-volatility",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/unemployment-across-industries.json",
        oss_source_key="vega-datasets:unemployment-across-industries.json",
        oss_license="BSD-3-Clause",
        category="pivot_yoy",
        prompt=(
            "Given H1 2009 monthly U.S. unemployment by industry (`industry,month,count,rate`):\n"
            "For each `industry`, compute `mean_rate` (4 decimals), `rate_range = max(rate) - min(rate)` (4 decimals), and `peak_month` (earliest month if tied).\n"
            "Also return `most_volatile_industry` (industry with largest `rate_range`).\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["industry", "month", "count", "rate"], u_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e5,
        algo_code=(
            "for ind, vals in grouped:\n"
            "    mean_r = mean(rates); rng = max(rates)-min(rates); pk_m = argmax(rates)"
        ),
        checkpoints=[f"{k}: {v}" for k, v in exp_e5_ind.items()] + [f"most_volatile={exp_e5['most_volatile_industry']}"],
    )

    # E6. jbrownlee: shampoo.csv — rolling 4-period smoothing & MoM surge count
    sh_rows = _load_csv(JB_DIR / "shampoo.csv")[:20]
    sh_tbl = [[r["Month"], float(r["Sales"])] for r in sh_rows]
    sh_vals = [r[1] for r in sh_tbl]
    r4 = [statistics.mean(sh_vals[i : i + 4]) for i in range(len(sh_vals) - 3)]
    surges = [sh_tbl[i][0] for i in range(1, len(sh_vals)) if (sh_vals[i] - sh_vals[i - 1]) / sh_vals[i - 1] > 0.30]
    exp_e6 = {
        "cumulative_sales": _r(sum(sh_vals), 2),
        "max_4period_ma": _r(max(r4)),
        "min_4period_ma": _r(min(r4)),
        "mom_gt_30pct_surge_months": surges,
        "surge_count": len(surges),
    }
    add(
        slug="shampoo-rolling4-surges",
        split="eval",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="shampoo.csv",
        oss_source_key="jbrownlee:shampoo.csv",
        oss_license="MIT",
        category="rolling_window",
        prompt=(
            "Given the first 20 months of the Makridakis shampoo sales dataset (`month,sales`):\n"
            "Compute:\n"
            "- `cumulative_sales` (2 decimals)\n"
            "- `max_4period_ma` and `min_4period_ma`: max and min of the 4-consecutive-month moving average (4 decimals)\n"
            "- `mom_gt_30pct_surge_months`: ordered list of months where `(sales[t] - sales[t-1]) / sales[t-1] > 0.30`\n"
            "- `surge_count`: length of that list.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["month", "sales"], sh_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e6,
        algo_code=(
            "ma4 = [mean(s[i:i+4]) for i in range(len(s)-3)]\n"
            "surges = [m[i] for i in range(1, len(s)) if (s[i]-s[i-1])/s[i-1] > 0.30]"
        ),
        checkpoints=[
            f"cum={exp_e6['cumulative_sales']}, ma4_min={exp_e6['min_4period_ma']}, ma4_max={exp_e6['max_4period_ma']}",
            f"surges={surges}",
        ],
    )

    # E7. jbrownlee: monthly-robberies.csv — half-year grouped quantiles & peak-to-median ratio
    mr_rows = _load_csv(JB_DIR / "monthly-robberies.csv")[:24]
    mr_tbl = [[r["Month"], int(r["Robberies"])] for r in mr_rows]
    mr_by: dict[str, list[int]] = defaultdict(list)
    for m, val in mr_tbl:
        yr, mo = m.split("-")
        half = f"{yr}-H1" if int(mo) <= 6 else f"{yr}-H2"
        mr_by[half].append(val)
    exp_e7 = {
        "by_half_year": {
            h: {
                "q25": _r(_quantile_linear([float(x) for x in vs], 0.25)),
                "median": _r(_quantile_linear([float(x) for x in vs], 0.50)),
                "q75": _r(_quantile_linear([float(x) for x in vs], 0.75)),
                "peak_to_median": _r(max(vs) / _quantile_linear([float(x) for x in vs], 0.50)),
            }
            for h, vs in sorted(mr_by.items())
        }
    }
    add(
        slug="monthly-robberies-halfyear-quantiles",
        split="eval",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="monthly-robberies.csv",
        oss_source_key="jbrownlee:monthly-robberies.csv",
        oss_license="MIT",
        category="grouped_quantiles",
        prompt=(
            "Given 24 months (1966–1967) of Boston monthly armed robberies (`month,robberies`):\n"
            "Group rows into half-year buckets (`YYYY-H1` for months `01..06`, `YYYY-H2` for `07..12`).\n"
            "For each bucket compute linear-interpolated `q25`, `median`, `q75`, and `peak_to_median = max(robberies) / median` (all rounded to 4 decimals).\n"
            "Output schema: `{\"by_half_year\": {\"1966-H1\": {...}, ...}}`.\n\n"
            "Input CSV:\n```csv\n"
            + _fmt_csv_table(["month", "robberies"], mr_tbl)
            + "\n```\nReturn ONLY the fenced JSON object."
        ),
        expected=exp_e7,
        algo_code=(
            "bucket = f'{yr}-H1' if int(mo)<=6 else f'{yr}-H2'\n"
            "for b, vals in groups: q25, med, q75 = quantiles(vals); ratio = max(vals)/med"
        ),
        checkpoints=[f"{h}: {v}" for h, v in exp_e7["by_half_year"].items()],
    )

    return rows


def build_track_51a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows = _build_all_specs()
    train = [r for r in all_rows if r["split"] == "train"]
    ev = [r for r in all_rows if r["split"] == "eval"]
    return train, ev
