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
def load_warehouse(db_path: str, version: float) -> dict[str, pd.DataFrame]:
    con = duckdb.connect(db_path, read_only=True)
    try:
        return {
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
            x=alt.X("low:Q", title=x_title, axis=alt.Axis(format=axis_format, tickCount=8)),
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
        ("conversion_rate", "Checkout conversion (percentage points)", "rate", "+.1%"),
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
        axis = "+.2%" if unit == "rate" else "+.1f"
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
    if not db_path.exists() or not stats_path.exists():
        st.title("🚚 ETA promise at checkout")
        st.info("No results yet. Run `make seed transform analyze` (or `make all`), then refresh.")
        st.stop()

    data = load_warehouse(str(db_path), _mtime(db_path))
    stats = load_json(str(stats_path), _mtime(stats_path))
    readout = load_json(str(memo_path), _mtime(memo_path)) if memo_path.exists() else None

    render_header(stats, readout, data["summary"])
    tabs = st.tabs(
        [
            "Decision memo",
            "Funnel",
            "Lift: raw vs CUPED",
            "Guardrails",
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
        render_health(stats)
    with tabs[5]:
        render_quality(data["audit"])
    st.caption(
        f"Warehouse `{db_path.name}` (read-only) · statistics `{stats_path.name}` · "
        "src/stats_engine.py · src/ai_readout.py"
    )


main()
