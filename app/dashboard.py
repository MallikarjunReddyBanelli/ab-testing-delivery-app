"""Executive dashboard for the ETA-promise checkout experiment.

Run `make dashboard` after `make seed transform analyze`. The app opens the DuckDB warehouse
read-only (one short-lived connection per load) and reads the JSON reports, so it never blocks
or mutates the pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt  # noqa: E402
import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import formatting as fmt  # noqa: E402
from src.config import get_settings  # noqa: E402

CONTROL_COLOR = "#94A3B8"
TREATMENT_COLOR = "#0F766E"
VARIANT_SCALE = alt.Scale(domain=["control", "treatment"], range=[CONTROL_COLOR, TREATMENT_COLOR])
STATUS_ICON = {"pass": "🟢", "warn": "🟠", "breach": "🔴", "fail": "🔴"}


def pp_axis(title: str | None = None, decimals: int = 1, **kwargs) -> alt.Axis:
    """Axis for differences of rates: 0.012 -> '+1.2 pp' (a '%' label would be ambiguous)."""
    return alt.Axis(
        title=title,
        labelExpr=f"format(datum.value * 100, '+.{decimals}f') + ' pp'",
        **kwargs,
    )


DECISION_STYLE = {
    "ship": ("success", "✅"),
    "iterate": ("warning", "🔁"),
    "rollback": ("error", "⛔"),
}

FUNNEL_SQL = """
select
    variant,
    count(*)                                                    as exposed,
    sum(conversion_flag)                                        as placed_an_order,
    count(*) filter (where orders_completed > 0)                as completed_an_order,
    count(*) filter (where orders_delivered - orders_late > 0)  as got_an_on_time_delivery
from marts.fct_experiment_user_metrics
group by variant
order by variant
"""
FUNNEL_STAGES = {
    "exposed": "Exposed at checkout",
    "placed_an_order": "Placed an order",
    "completed_an_order": "Completed an order",
    "got_an_on_time_delivery": "Got an on-time delivery",
}


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def load_warehouse(db_path: str, version: float) -> dict:
    con = duckdb.connect(db_path, read_only=True)
    try:
        return {
            "run_id": con.execute("select run_id from marts.mart_pipeline_run").fetchone()[0],
            "summary": con.execute(
                "select * from marts.mart_experiment_summary order by is_control desc"
            ).df(),
            "funnel": con.execute(FUNNEL_SQL).df(),
            "audit": con.execute(
                """
                select source_table, check_name, action, description, affected_rows
                from marts.mart_data_quality_audit order by check_order
                """
            ).df(),
        }
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def load_json(path: str, version: float) -> dict:
    return json.loads(Path(path).read_text())


def metric_row(stats: dict, name: str, estimator: str = "raw") -> dict:
    return next(m for m in stats["metrics"] if m["metric"] == name and m["estimator"] == estimator)


# --------------------------------------------------------------------------- sections


def render_header(stats: dict, readout: dict | None, summary: pd.DataFrame) -> None:
    st.title("🚚 ETA promise at checkout")
    hypothesis = readout["evidence"]["hypothesis"] if readout else ""
    st.caption(
        f"Experiment `{stats['experiment_id']}` · {stats['start_at'][:10]} → {stats['end_at'][:10]}"
        f" (exclusive) · {hypothesis}"
    )
    if readout:
        kind, icon = DECISION_STYLE[readout["decision"]]
        getattr(st, kind)(f"{icon} {readout['memo']['headline']}")
    else:
        st.info("No decision memo yet: run `make analyze` to generate it.")

    primary = metric_row(stats, "conversion_rate", "cuped")
    treatment = summary[~summary["is_control"]].iloc[0]
    guardrails = [m for m in stats["metrics"] if m["role"] == "guardrail"]
    counts = {
        s: sum(1 for g in guardrails if g["guardrail_status"] == s)
        for s in ("pass", "warn", "breach")
    }
    cols = st.columns(5)
    cols[0].metric("Users analysed", fmt.count(stats["users_analyzed"]), border=True)
    cols[1].metric(
        "Checkout conversion (treatment)",
        fmt.rate(treatment["conversion_rate"]),
        delta=f"{fmt.pp(primary['abs_diff'])} (CUPED)",
        border=True,
    )
    cols[2].metric(
        "CUPED variance reduction",
        fmt.share(primary["variance_reduction"] or 0.0),
        help="Share of the primary metric's variance removed by adjusting for each user's "
        "pre-experiment order frequency.",
        border=True,
    )
    srm = stats["srm"]
    cols[3].metric(
        "Sample ratio check",
        "PASS" if srm["passed"] else "FAIL",
        delta=fmt.p_text(srm["p_value"]),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[4].metric(
        "Guardrails",
        f"{counts['breach']} breach",
        delta=f"{counts['warn']} warn · {counts['pass']} pass",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )


def render_memo(readout: dict | None) -> None:
    if not readout:
        st.info("Run `make analyze` to generate the AI decision memo.")
        return
    memo, policy = readout["memo"], readout["policy"]
    left, right = st.columns([2, 1], gap="large")
    with left:
        st.subheader(memo["headline"])
        st.write(memo["executive_summary"])
        st.markdown("**Statistical reliability**")
        st.write(memo["reliability_notes"])
        st.markdown("**Investigation**")
        st.write(memo["investigation_summary"])
        st.markdown("**Next steps**")
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(memo["next_steps"], 1)))
    with right, st.container(border=True):
        st.markdown(f"**Decision:** `{memo['decision']}` · confidence `{memo['confidence']}`")
        st.markdown(
            f"**Policy rule:** `{policy['rule']}`  \n**Allowed:** "
            + ", ".join(f"`{d}`" for d in policy["allowed"])
        )
        writer = f"`{readout['provider']}` · {readout['model']}"
        if readout["fallback_used"]:
            writer += f"  \n⚠️ fallback: {readout['fallback_reason']}"
        st.markdown(f"**Written by:** {writer}  \n**Attempts:** {len(readout['attempts'])}")
        for check in readout["checks_passed"]:
            st.markdown(f"✅ {check}")

    st.markdown("#### Guardrails and health checks")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Check": r["metric"],
                    "Status": f"{STATUS_ICON[r['status']]} {r['status']}",
                    "Severity": r["severity"],
                    "Detail": r["explanation"],
                }
                for r in memo["guardrail_risks"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### Evidence: every number is reproducible with its SQL")
    facts = {f["fact_id"]: f for f in readout["evidence"]["facts"]}
    for citation in memo["citations"]:
        fact = facts.get(citation["fact_id"], {})
        with st.expander(f"{citation['claim']}"):
            st.caption(
                f"fact `{citation['fact_id']}` · value {fact.get('display', citation['value'])}"
            )
            st.code(citation["sql"], language="sql", wrap_lines=True)


def render_funnel(funnel: pd.DataFrame) -> None:
    long = funnel.melt(id_vars="variant", var_name="stage", value_name="users")
    exposed = funnel.set_index("variant")["exposed"]
    long["share"] = long.apply(lambda r: r["users"] / exposed[r["variant"]], axis=1)
    long["stage_label"] = long["stage"].map(FUNNEL_STAGES)
    long["label"] = long["share"].map(fmt.rate)
    order = list(FUNNEL_STAGES.values())
    base = alt.Chart(long).encode(
        x=alt.X(
            "stage_label:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=240)
        ),
        xOffset=alt.XOffset("variant:N"),
        y=alt.Y("share:Q", title="Share of exposed users", axis=alt.Axis(format="%")),
        color=alt.Color("variant:N", scale=VARIANT_SCALE, title="Variant"),
        tooltip=["variant", "stage_label", alt.Tooltip("users:Q", format=","), "label"],
    )
    chart = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3) + base.mark_text(
        dy=-8, fontSize=11
    ).encode(text="label:N")
    st.altair_chart(chart.properties(height=360), width="stretch")
    table = funnel.set_index("variant").rename(columns=FUNNEL_STAGES).T
    st.dataframe(table.style.format("{:,.0f}"), width="stretch")


def _ci_chart(rows: pd.DataFrame, axis_format: str, tolerance: float | None = None):
    """Interval plot of treatment minus control. Reference lines use the same data source:
    layering separate DataFrames (or a chart title) squashes the plot inside Streamlit."""
    x_title = "Treatment − control (95% CI)"
    colors = alt.Scale(domain=["raw", "CUPED"], range=[CONTROL_COLOR, TREATMENT_COLOR])
    base = alt.Chart(rows).encode(y=alt.Y("estimator:N", title=None, sort=["raw", "CUPED"]))
    layers = [
        base.mark_rule(strokeWidth=4).encode(
            x=alt.X(
                "low:Q",
                title=x_title,
                axis=pp_axis(x_title, 2 if "2" in axis_format else 1, tickCount=8)
                if axis_format.startswith("pp")
                else alt.Axis(format=axis_format, tickCount=8),
            ),
            x2="high:Q",
            color=alt.Color("estimator:N", scale=colors, legend=None),
            tooltip=["estimator", "label", "p"],
        ),
        base.mark_point(filled=True, size=110).encode(
            x=alt.X("estimate:Q", title=x_title),
            color=alt.Color("estimator:N", scale=colors, legend=None),
            tooltip=["estimator", "label", "p"],
        ),
        alt.Chart(rows).mark_rule(color="#475569").encode(x=alt.datum(0)),
    ]
    if tolerance is not None:
        layers.append(
            alt.Chart(rows)
            .mark_rule(color="#DC2626", strokeDash=[6, 4], strokeWidth=2)
            .encode(x=alt.datum(tolerance))
        )
    return alt.layer(*layers)


def _ci_rows(stats: dict, metric: str, estimators: tuple[str, ...], unit: str) -> pd.DataFrame:
    rows = []
    for est in estimators:
        m = metric_row(stats, metric, est)
        rows.append(
            {
                "estimator": "CUPED" if est == "cuped" else "raw",
                "estimate": m["abs_diff"],
                "low": m["abs_ci_low"],
                "high": m["abs_ci_high"],
                "label": f"{fmt.diff(unit, m['abs_diff'])} [{fmt.diff(unit, m['abs_ci_low'])}, "
                f"{fmt.diff(unit, m['abs_ci_high'])}]",
                "p": fmt.p_value(m["p_value"]),
            }
        )
    return pd.DataFrame(rows)


def render_lift(stats: dict) -> None:
    st.markdown(
        "CUPED subtracts the part of each user's outcome that their **pre-experiment order "
        "frequency** already predicts: `Y' = Y − θ·(X − mean(X))`, with `θ = Cov(Y, X) / Var(X)`. "
        "The covariate is measured before assignment, so the estimate stays unbiased and the "
        "interval gets narrower."
    )
    for metric, title, unit, axis in (
        ("conversion_rate", "Checkout conversion (percentage points)", "rate", "pp"),
        ("net_order_value_per_user", "Net order value per user (USD)", "usd", "$.2f"),
    ):
        rows = _ci_rows(stats, metric, ("raw", "cuped"), unit)
        raw, adj = metric_row(stats, metric, "raw"), metric_row(stats, metric, "cuped")
        st.markdown(f"**{title}**")
        left, right = st.columns([3, 1])
        left.altair_chart(_ci_chart(rows, axis), width="stretch", height=170)
        width_raw = raw["abs_ci_high"] - raw["abs_ci_low"]
        width_adj = adj["abs_ci_high"] - adj["abs_ci_low"]
        right.metric(
            "CI width, CUPED vs raw",
            fmt.diff(unit, width_adj).lstrip("+"),
            delta=f"{(1 - width_adj / width_raw) * 100:.1f}% narrower than raw",
            delta_color="normal",
            delta_arrow="off",
        )
        right.caption(
            f"Variance reduction {fmt.share(adj['variance_reduction'] or 0)} · "
            f"θ = {adj['cuped_theta']:.3f} · raw {fmt.p_text(raw['p_value'])} · "
            f"CUPED {fmt.p_text(adj['p_value'])}"
        )


def render_guardrails(stats: dict, summary: pd.DataFrame) -> None:
    st.markdown(
        "Guardrails are ratio metrics over orders, while users are randomised, so they are "
        "tested with the **delta method** (user-level variance of a ratio of sums). "
        "🔴 breach = significant harm beyond tolerance (blocks shipping) · 🟠 warn = "
        "significant but within tolerance, or a non-significant move past it · 🟢 pass."
    )
    control = summary[summary["is_control"]].iloc[0]
    treatment = summary[~summary["is_control"]].iloc[0]
    rows = []
    for g in (m for m in stats["metrics"] if m["role"] == "guardrail"):
        unit = g["unit"]
        axis = "pp2" if unit == "rate" else "+.1f"
        chart_rows = _ci_rows(stats, g["metric"], ("raw",), unit)
        st.markdown(
            f"**{STATUS_ICON[g['guardrail_status']]} {g['label']} · {g['guardrail_status']}**"
        )
        st.altair_chart(
            _ci_chart(chart_rows, axis, g["guardrail_tolerance"]), width="stretch", height=120
        )
        rows.append(
            {
                "Guardrail": g["label"],
                "Control": fmt.level(unit, control[g["metric"]]),
                "Treatment": fmt.level(unit, treatment[g["metric"]]),
                "Difference": fmt.diff(unit, g["abs_diff"]),
                "95% CI": f"[{fmt.diff(unit, g['abs_ci_low'])}, {fmt.diff(unit, g['abs_ci_high'])}]",
                "p": fmt.p_value(g["p_value"]),
                "Tolerance": fmt.diff(unit, g["guardrail_tolerance"]),
                "Status": f"{STATUS_ICON[g['guardrail_status']]} {g['guardrail_status']}",
            }
        )
    st.caption("Red dashed line: pre-registered tolerance. Grey line: no change.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_health(stats: dict) -> None:
    srm = stats["srm"]
    st.markdown(
        f"**Sample ratio mismatch:** {'✅ PASS' if srm['passed'] else '❌ FAIL'}: "
        f"{fmt.count(srm['control_users'])} control vs {fmt.count(srm['treatment_users'])} "
        f"treatment users, treatment share {fmt.rate(srm['observed_treatment_share'])} against "
        f"a {fmt.share(srm['expected_treatment_share'])} target (χ² = {srm['chi2']:.2f}, "
        f"{fmt.p_text(srm['p_value'])}; fails below {fmt.trimmed(stats['srm_threshold'])})."
    )
    segments = pd.DataFrame(stats["srm_segments"])
    segments["status"] = segments["passed"].map({True: "pass", False: "fail"})
    points = (
        alt.Chart(segments)
        .mark_circle(size=260, opacity=1)
        .encode(
            x=alt.X("segment:N", title="Platform", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "observed_treatment_share:Q",
                title="Treatment share of users",
                scale=alt.Scale(zero=False, padding=20),
                axis=alt.Axis(format=".1%"),
            ),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=["pass", "fail"], range=[TREATMENT_COLOR, "#DC2626"]),
                title="SRM",
            ),
            tooltip=["segment", alt.Tooltip("observed_treatment_share:Q", format=".2%"), "p_value"],
        )
    )
    expected = (
        alt.Chart(segments)
        .mark_rule(strokeDash=[6, 4], color="#475569")
        .encode(y=alt.datum(srm["expected_treatment_share"]))
    )
    left, right = st.columns([2, 3])
    left.altair_chart(points + expected, width="stretch", height=280)
    right.dataframe(
        segments.assign(
            observed_treatment_share=segments["observed_treatment_share"].map(fmt.rate),
            p_value=segments["p_value"].map(fmt.p_value),
            passed=segments["passed"].map({True: "✅", False: "❌"}),
        )[
            [
                "segment",
                "control_users",
                "treatment_users",
                "observed_treatment_share",
                "p_value",
                "passed",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    balance = pd.DataFrame(stats["balance"])
    st.markdown(
        "**Pre-period covariate balance:** "
        + "; ".join(
            f"`{b['covariate']}` {b['control_mean']:.3f} vs {b['treatment_mean']:.3f} "
            f"(standardised difference {b['standardized_mean_difference']:+.3f}, "
            f"{'balanced' if b['balanced'] else 'IMBALANCED'})"
            for b in balance.to_dict("records")
        )
    )


PLACEBO_UNITS = {"pre_period_conversion": "rate", "pre_period_net_value": "usd"}


def _units(stats: dict) -> dict[str, str]:
    return {**{m["metric"]: m["unit"] for m in stats["metrics"]}, **PLACEBO_UNITS}


def _interval(unit: str, low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return ""
    return f"[{fmt.diff(unit, low)}, {fmt.diff(unit, high)}]"


def _day(value: int | None) -> str:
    return f"day {value}" if value is not None else "never"


def render_reliability(stats: dict) -> None:
    rel = stats["reliability"]
    units = _units(stats)
    primary = next(
        m for m in stats["metrics"] if m["role"] == "primary" and m["is_decision_estimator"]
    )
    seq = next(
        s
        for s in rel["sequential"]
        if s["metric"] == primary["metric"] and s["estimator"] == primary["estimator"]
    )
    peek = rel["peeking"]
    verdict = "✅ robust" if rel["robust"] else "❌ not robust: " + ", ".join(rel["failed_checks"])
    st.markdown(
        f"**Can the result be trusted?** {verdict}. A win is only shippable if every check the "
        f"policy requires agrees with it ({', '.join(rel['required_checks'])})."
    )

    st.markdown("#### Safe to check every day: always-valid sequential testing")
    cols = st.columns(4)
    cols[0].metric(
        "Naive daily peeking",
        fmt.rate(peek["naive_peeking_fpr"]),
        help="False-positive rate when a fixed-horizon z-test is checked every day and the "
        f"experiment stops at the first p < {fmt.trimmed(stats['alpha'])} "
        f"({fmt.count(peek['simulations'])} A/A simulations on this test's traffic).",
        border=True,
    )
    cols[1].metric(
        "Always-valid (mSPRT)",
        fmt.rate(peek["always_valid_fpr"]),
        help="False-positive rate of the mixture SPRT checked every day.",
        border=True,
    )
    cols[2].metric(
        "One look at the planned end",
        fmt.rate(peek["fixed_horizon_fpr"]),
        border=True,
    )
    cols[3].metric(
        "Earliest safe call",
        _day(seq["first_always_valid_significant_day"]),
        delta=f"naive test: {_day(seq['first_naive_significant_day'])}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    looks = pd.DataFrame(
        [
            lk
            for lk in rel["sequential_looks"]
            if lk["metric"] == primary["metric"] and lk["estimator"] == primary["estimator"]
        ]
    )
    naive_label, valid_label = "Naive 95% CI", "Always-valid 95% interval"
    bands = pd.concat(
        [
            looks.assign(band=valid_label, low=looks["cs_low"], high=looks["cs_high"]),
            looks.assign(band=naive_label, low=looks["naive_ci_low"], high=looks["naive_ci_high"]),
        ]
    )
    band_scale = alt.Scale(domain=[valid_label, naive_label], range=[TREATMENT_COLOR, "#F59E0B"])
    x = alt.X("day_index:Q", title="Experiment day", axis=alt.Axis(tickMinStep=1, format="d"))
    chart = alt.layer(
        alt.Chart(bands)
        .mark_area(opacity=0.28)
        .encode(
            x=x,
            y=alt.Y("low:Q", axis=pp_axis("Treatment − control, CUPED")),
            y2="high:Q",
            color=alt.Color(
                "band:N",
                scale=band_scale,
                sort=[valid_label, naive_label],
                title=None,
                legend=alt.Legend(orient="top", labelLimit=320),
            ),
        ),
        alt.Chart(looks)
        .mark_line(point=True, color="#0F172A")
        .encode(
            x=x,
            y="estimate:Q",
            tooltip=[
                alt.Tooltip("day_index:Q", title="day"),
                alt.Tooltip("estimate:Q", format="+.2%"),
                alt.Tooltip("naive_p_value:Q", format=".4f", title="naive p"),
                alt.Tooltip("always_valid_p_value:Q", format=".4f", title="always-valid p"),
            ],
        ),
        alt.Chart(looks).mark_rule(color="#475569").encode(y=alt.datum(0)),
    )
    st.altair_chart(chart, width="stretch", height=300)
    st.caption(
        "The naive interval is only valid at a single, pre-planned look. The always-valid "
        "interval (a confidence sequence) covers the true effect at every look at once, so the "
        "experiment can be stopped the first day it excludes zero."
    )
    guardrail_rows = [
        {
            "Guardrail": next(m["label"] for m in stats["metrics"] if m["metric"] == s["metric"]),
            "Always-valid p (final)": fmt.p_value(s["final_always_valid_p_value"]),
            "Always-valid interval": _interval(
                units[s["metric"]], s["final_cs_low"], s["final_cs_high"]
            ),
            "First significant": _day(s["first_always_valid_significant_day"]),
            "First breach": _day(s["first_always_valid_breach_day"]),
        }
        for s in rel["sequential"]
        if s["role"] == "guardrail"
    ]
    st.dataframe(pd.DataFrame(guardrail_rows), hide_index=True, width="stretch")

    st.markdown("#### Robustness: does the conclusion depend on how it is measured?")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Check": r["label"],
                    "Metric": r["metric"],
                    "Estimate": fmt.diff(units[r["metric"]], r["estimate"])
                    if r["estimate"] is not None
                    else "",
                    "95% interval": _interval(units[r["metric"]], r["ci_low"], r["ci_high"]),
                    "p": fmt.p_value(r["p_value"]) if r["p_value"] is not None else "",
                    "Agrees": "✅" if r["agrees"] else "❌",
                    "Required to ship": "yes" if r["required"] else "",
                }
                for r in rel["robustness"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Bootstrap vs analytic intervals")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": b["metric"],
                        "Estimator": b["estimator"],
                        "Analytic 95% CI": _interval(
                            units[b["metric"]], b["analytic_ci_low"], b["analytic_ci_high"]
                        ),
                        "Bootstrap 95% CI": _interval(
                            units[b["metric"]], b["bootstrap_ci_low"], b["bootstrap_ci_high"]
                        ),
                        "SE ratio": f"{b['se_ratio']:.3f}",
                    }
                    for b in rel["bootstrap"]
                ]
            ),
            hide_index=True,
            width="stretch",
            height=36 * (len(rel["bootstrap"]) + 1) + 3,
        )
        st.caption(
            f"{fmt.count(rel['bootstrap'][0]['resamples'])} user-level resamples per arm. An SE "
            "ratio near 1 means the normal approximation and the delta method hold."
        )
    with right:
        st.markdown("#### Secondary metrics after Holm's correction")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": m["label"],
                        "Estimator": m["estimator"],
                        "Difference": fmt.diff(m["unit"], m["abs_diff"]),
                        "p": fmt.p_value(m["p_value"]),
                        "Holm p": fmt.p_value(m["p_value_adjusted"]),
                        "Significant after correction": "✅" if m["significant_adjusted"] else "—",
                    }
                    for m in stats["metrics"]
                    if m["role"] == "secondary" and m["is_decision_estimator"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "The secondary metrics are one family (family-wise error control). Guardrails are "
            "deliberately not corrected: a correction would make harm harder to detect."
        )

    power = rel["power"]
    st.markdown("#### Power: could this test have detected the effect it was designed for?")
    curve = pd.DataFrame(power["curve"])
    curve["estimator"] = curve["estimator"].map({"raw": "raw", "cuped": "CUPED"})
    est_scale = alt.Scale(domain=["raw", "CUPED"], range=[CONTROL_COLOR, TREATMENT_COLOR])
    power_chart = alt.layer(
        alt.Chart(curve)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("effect_abs:Q", axis=pp_axis("True lift")),
            y=alt.Y(
                "power:Q", title="Power", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color(
                "estimator:N", scale=est_scale, title=None, legend=alt.Legend(orient="top")
            ),
            tooltip=[
                "estimator",
                alt.Tooltip("effect_abs:Q", format="+.2%", title="lift"),
                alt.Tooltip("power:Q", format=".1%"),
            ],
        ),
        alt.Chart(curve)
        .mark_rule(color="#DC2626", strokeDash=[6, 4])
        .encode(x=alt.datum(power["planned_effect"])),
        alt.Chart(curve)
        .mark_rule(color="#475569", strokeDash=[2, 3])
        .encode(y=alt.datum(power["target_power"])),
    )
    left, right = st.columns([3, 2], gap="large")
    left.altair_chart(power_chart, width="stretch", height=280)
    sizes = pd.DataFrame(power["sample_size"])
    table = sizes.pivot(index="effect_abs", columns="estimator", values="users_per_arm")
    days = sizes.pivot(index="effect_abs", columns="estimator", values="days_needed")
    right.dataframe(
        pd.DataFrame(
            {
                "Lift to detect": [fmt.pp(e) for e in table.index],
                "Users per arm (raw)": [fmt.count(v) for v in table["raw"]],
                "Users per arm (CUPED)": [fmt.count(v) for v in table["cuped"]],
                "Days (CUPED)": [f"{v:.1f}" for v in days["cuped"]],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    right.caption(
        f"Red line: the planned {fmt.pp(power['planned_effect'])} lift. At this sample size CUPED "
        f"has {fmt.share(power['power_at_planned_effect_cuped'])} power for it (raw: "
        f"{fmt.share(power['power_at_planned_effect_raw'])}). Days assume this test's average "
        f"enrolment of {fmt.count(power['avg_daily_users_per_arm'])} users per arm per day."
    )


HYPOTHESIS_ICON = {"supported": "✅", "refuted": "❌", "inconclusive": "❔"}
SEVERITY_ICON = {"high": "🔴", "medium": "🟠"}


def _segment_chart(call: dict, stats: dict) -> alt.LayerChart:
    """Forest plot of a segment_effect / effect_trend call, or treatment shares of an SRM call."""
    if call["srm"]:
        rows = pd.DataFrame(call["srm"])
        rows["verdict"] = rows.apply(
            lambda r: "localises" if r["localizes"] else ("fails" if r["fails"] else "passes"),
            axis=1,
        )
        scale = alt.Scale(
            domain=["localises", "fails", "passes"], range=["#DC2626", "#F59E0B", CONTROL_COLOR]
        )
        y = alt.Y(
            "segment:N",
            sort=alt.EncodingSortField("treatment_share", order="ascending"),
            title=None,
            axis=alt.Axis(labelLimit=240, labelOverlap=False),
        )
        return alt.layer(
            alt.Chart(rows)
            .mark_circle(size=220, opacity=1)
            .encode(
                y=y,
                x=alt.X(
                    "treatment_share:Q",
                    title="Treatment share of users",
                    scale=alt.Scale(zero=False, padding=20),
                    axis=alt.Axis(format=".1%"),
                ),
                color=alt.Color(
                    "verdict:N", scale=scale, title=None, legend=alt.Legend(orient="top")
                ),
                tooltip=[
                    "segment",
                    alt.Tooltip("treatment_share:Q", format=".2%"),
                    alt.Tooltip("q_value:Q", format=".2g", title="BH q"),
                    alt.Tooltip("complement_p_value:Q", format=".4f", title="p outside"),
                ],
            ),
            alt.Chart(rows)
            .mark_rule(color="#475569", strokeDash=[6, 4])
            .encode(x=alt.datum(rows["expected_share"].iloc[0])),
        )
    rows = pd.DataFrame(call["effects"])
    unit = next(m["unit"] for m in stats["metrics"] if m["metric"] == rows["metric"].iloc[0])
    overall = next(
        m["abs_diff"]
        for m in stats["metrics"]
        if m["metric"] == rows["metric"].iloc[0] and m["estimator"] == "raw"
    )
    rows["verdict"] = rows["qualifies"].map({True: "root cause", False: "not a cause"})
    axis = (
        pp_axis("Treatment − control (95% CI)")
        if unit == "rate"
        else alt.Axis(title="Treatment − control (95% CI)", format="+.2f")
    )
    scale = alt.Scale(domain=["root cause", "not a cause"], range=["#DC2626", CONTROL_COLOR])
    y = alt.Y(
        "segment:N",
        sort=alt.EncodingSortField("abs_diff", order="descending"),
        title=None,
        axis=alt.Axis(labelLimit=240, labelOverlap=False),
    )
    tooltip = [
        "segment",
        alt.Tooltip("abs_diff:Q", format="+.4f"),
        alt.Tooltip("q_value:Q", format=".2g", title="BH q"),
        alt.Tooltip("interaction_q_value:Q", format=".2g", title="BH q vs rest"),
        alt.Tooltip("complement_abs_diff:Q", format="+.4f", title="effect outside"),
    ]
    return alt.layer(
        alt.Chart(rows)
        .mark_rule(strokeWidth=4)
        .encode(
            y=y,
            x=alt.X("ci_low:Q", axis=axis),
            x2="ci_high:Q",
            color=alt.Color("verdict:N", scale=scale, title=None, legend=alt.Legend(orient="top")),
            tooltip=tooltip,
        ),
        alt.Chart(rows)
        .mark_point(filled=True, size=90)
        .encode(y=y, x="abs_diff:Q", color=alt.Color("verdict:N", scale=scale), tooltip=tooltip),
        alt.Chart(rows).mark_rule(color="#475569").encode(x=alt.datum(0)),
        alt.Chart(rows).mark_rule(color="#0F172A", strokeDash=[6, 4]).encode(x=alt.datum(overall)),
    )


def _call_title(call: dict) -> str:
    args = ", ".join(a for a in (call["call"]["metric"], call["call"]["dimension"]) if a)
    return f"{call['call_id']} · {call['call']['tool']}({args})"


def render_investigation(run: dict | None, stats: dict) -> None:
    if not run:
        st.info("No investigation yet: run `make analyze`.")
        return
    if not run["triggers"]:
        st.success("Nothing needed explaining: the readout raised no trigger.")
        return
    report = run["report"]
    st.markdown(
        "**Symptoms investigated:** "
        + " · ".join(f"{SEVERITY_ICON[t['severity']]} `{t['name']}`" for t in run["triggers"])
        + f"  \n{len(run['results'])} tool calls in {len(run['rounds'])} round(s), out of a "
        f"budget of {run['budget']}. The model picks whitelisted tools; it never writes SQL."
    )
    if run["root_causes"]:
        for cause in run["root_causes"]:
            st.warning(f"🔎 Root cause of `{cause['trigger']}`: **{cause['label']}**")
    else:
        st.info(
            "🔎 No segment explains the symptoms after false-discovery control: they are "
            "broad-based, so there is nothing to fix in one place."
        )
    st.write(report["summary"])
    st.markdown("**Hypotheses** (each status is checked against the statistics)")
    st.markdown(
        "\n".join(
            f"- {HYPOTHESIS_ICON[h['status']]} **{h['hypothesis_id']} · "
            f"{h['kind'].replace('_', ' ')}** (`{h['trigger']}`, {h['status']}): {h['statement']}"
            for h in report["hypotheses"]
        )
    )
    st.markdown("**Recommended actions**")
    st.markdown("\n".join(f"{i}. {a}" for i, a in enumerate(report["recommended_actions"], 1)))

    calls = {c["call_id"]: c for c in run["results"]}
    shown = list(dict.fromkeys(c["call_id"] for c in run["root_causes"]))
    for call_id in shown:
        st.markdown(f"#### Where it lives: `{_call_title(calls[call_id])}`")
        st.altair_chart(
            _segment_chart(calls[call_id], stats),
            width="stretch",
            height=120 + 32 * len(calls[call_id]["srm"] or calls[call_id]["effects"]),
        )
    st.caption(
        "A segment counts as a root cause only if its effect is significant after "
        "Benjamini-Hochberg correction across every test of the run, differs from the rest of the "
        "traffic, and disappears outside it. Dashed line: the overall effect (or the expected share)."
    )
    charted = [c for c in run["results"] if c["srm"] or c["effects"]]
    with st.expander(f"All tool results ({len(run['results'])} calls)"):
        choice = st.selectbox(
            "Tool call", [_call_title(c) for c in charted], key="investigation_call"
        )
        picked = next(c for c in charted if _call_title(c) == choice)
        st.altair_chart(
            _segment_chart(picked, stats),
            width="stretch",
            height=120 + 32 * len(picked["srm"] or picked["effects"]),
        )
        for c in run["results"]:
            if c["quality"]:
                st.markdown("**Data quality by variant**")
                st.dataframe(pd.DataFrame(c["quality"]), hide_index=True, width="stretch")
            if c["stages"]:
                st.markdown("**Treatment share by pipeline stage**")
                st.dataframe(pd.DataFrame(c["stages"]), hide_index=True, width="stretch")
    with st.expander("Plan and validation"):
        for rnd in run["rounds"]:
            st.markdown(f"**Round {rnd['round']}** ({rnd['source']}): {rnd['rationale']}")
            st.markdown(
                "\n".join(
                    f"- `{_call_title(calls[cid])}`: {calls[cid]['call']['rationale']}"
                    for cid in rnd["call_ids"]
                )
            )
        writer = f"`{run['provider']}` · {run['model']}"
        if run["fallback_used"]:
            writer += "  \n⚠️ fallback: " + "; ".join(run["fallback_reasons"])
        st.markdown(f"**Written by:** {writer}")
        for check in run["checks_passed"]:
            st.markdown(f"✅ {check}")


def render_quality(audit: pd.DataFrame) -> None:
    st.markdown(
        "Every edge case the event generator injects is counted here, and CI asserts each count "
        "equals the generator's ground truth: the pipeline removes exactly what it should."
    )
    chart = (
        alt.Chart(audit)
        .mark_bar(color=TREATMENT_COLOR)
        .encode(
            y=alt.Y("check_name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
            x=alt.X("affected_rows:Q", title="Rows affected"),
            color=alt.Color(
                "action:N",
                title="Action",
                scale=alt.Scale(
                    domain=["removed", "excluded", "repaired"],
                    range=["#64748B", TREATMENT_COLOR, "#F59E0B"],
                ),
            ),
            tooltip=[
                "source_table",
                "check_name",
                "action",
                "description",
                alt.Tooltip("affected_rows:Q", format=","),
            ],
        )
    )
    st.altair_chart(chart, width="stretch", height=420)
    st.dataframe(audit, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="ETA promise · experiment readout", page_icon="🚚", layout="wide")
    settings = get_settings()
    db_path, reports = settings.duckdb_path, settings.reports_dir
    stats_path, memo_path = reports / "stats_results.json", reports / "decision_memo.json"
    investigation_path = reports / "investigation.json"
    if not db_path.exists() or not stats_path.exists():
        st.title("🚚 ETA promise at checkout")
        st.info("No results yet. Run `make seed transform analyze` (or `make all`), then refresh.")
        st.stop()

    data = load_warehouse(str(db_path), _mtime(db_path))
    stats = load_json(str(stats_path), _mtime(stats_path))
    readout = load_json(str(memo_path), _mtime(memo_path)) if memo_path.exists() else None
    investigation = (
        load_json(str(investigation_path), _mtime(investigation_path))
        if investigation_path.exists()
        else None
    )
    # The reports are files and the marts are tables: nothing but `run_id` ties them together.
    stale = [
        path.name
        for path, artifact in (
            (stats_path, stats),
            (memo_path, readout),
            (investigation_path, investigation),
        )
        if artifact is not None and artifact.get("run_id") != data["run_id"]
    ]
    if stale:
        st.title("🚚 ETA promise at checkout")
        st.error(
            f"{', '.join(stale)} were computed from a different data batch than the warehouse "
            f"holds (batch `{data['run_id']}`). Run `make analyze`, then refresh."
        )
        st.stop()

    render_header(stats, readout, data["summary"])
    tabs = st.tabs(
        [
            "Decision memo",
            "Funnel",
            "Lift: raw vs CUPED",
            "Guardrails",
            "Reliability",
            "Investigation",
            "Experiment health",
            "Data quality",
        ]
    )
    with tabs[0]:
        render_memo(readout)
    with tabs[1]:
        render_funnel(data["funnel"])
    with tabs[2]:
        render_lift(stats)
    with tabs[3]:
        render_guardrails(stats, data["summary"])
    with tabs[4]:
        render_reliability(stats)
    with tabs[5]:
        render_investigation(investigation, stats)
    with tabs[6]:
        render_health(stats)
    with tabs[7]:
        render_quality(data["audit"])
    st.caption(
        f"Warehouse `{db_path.name}` (read-only) · statistics `{stats_path.name}` · "
        "src/stats_engine.py · src/investigator.py · src/ai_readout.py"
    )


main()
