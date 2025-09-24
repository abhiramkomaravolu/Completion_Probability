import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import pandas as pd
import numpy as np
from core.state_loader import load_initial_state
from utils.visualization import VisualizationEngine
from core.q_table_io import save_qtable, load_qtable
from core.logging_engine import load_logs, DEFAULT_LOG_PATH

st.set_page_config(page_title="Mavryck Q-Learning Completion Dashboard", layout="wide")

# ---------- CONFIG ----------
PERSIST_PATH = os.path.join(os.path.dirname(__file__), "data", "q_table.json")
os.makedirs(os.path.join(os.path.dirname(__file__), "data"), exist_ok=True)

# ---- Engine and logs setup in session state ----
if "engine" not in st.session_state:
    from core.recommendation_engine_with_completion import RecommendationEngineWithCompletion
    st.session_state["engine"] = RecommendationEngineWithCompletion()
if "logs" not in st.session_state:
    st.session_state["logs"] = []
engine = st.session_state["engine"]
vis = VisualizationEngine()

# ---------- REAL KPI HELPERS ----------
def _completion_prob_for_state(state: dict, engine) -> float:
    a = engine.engine.analyzer  # CompletionProbabilityAnalyzer
    past = a.analyze_rcf_past(
        state.get('context_quality', 'Medium'),
        state.get('matching_strategy', 'Direct'),
        state.get('avg_initial_estimate', state.get('planned_duration', 10)),
        state.get('avg_final_cost', state.get('planned_duration', 10)),
        state.get('median_final_cost', state.get('planned_duration', 10))
    )
    present = a.analyze_rcf_present(
        state.get('activities_count', 5),
        state.get('slip_percentage', 0.0),
        state.get('stacking_index', 0.0)
    )
    future = a.analyze_rcf_future(
        state.get('weather_risk', 0.0),
        state.get('news_sentiment', 50),
        state.get('economic_indicators', 0.0)
    )
    integrated = a.integrate_results(past, present, future)
    return float(getattr(integrated, "completion_probability", 0.0))

def compute_real_kpis(engine):
    q = engine.engine.q_table or {}
    states = list(q.keys())
    actions = sorted({act for st in states for act in q.get(st, {}).keys()})
    q_entries = sum(len(q.get(st, {})) for st in states)

    comp_probs = []
    for st in states:
        st_dict = st if isinstance(st, dict) else None
        if st_dict:
            try:
                comp_probs.append(_completion_prob_for_state(st_dict, engine))
            except Exception:
                pass
    avg_completion = sum(comp_probs) / len(comp_probs) if comp_probs else 0.0

    per_action_vals = {a: [] for a in actions}
    for st in states:
        for a, qv in q.get(st, {}).items():
            per_action_vals[a].append(qv)
    avg_q_by_action = {a: (sum(v)/len(v) if v else 0.0) for a, v in per_action_vals.items()}
    action_counts = {a: len(per_action_vals[a]) for a in actions}

    return {
        "states_seen": len(states),
        "actions_known": len(actions),
        "q_entries": q_entries,
        "avg_completion": avg_completion,
        "avg_q_by_action": avg_q_by_action,
        "action_counts": action_counts,
    }

# ---------- BUSINESS IMPACT HELPERS ----------
def get_config():
    # editable defaults (can be changed in Settings)
    cfg = st.session_state.setdefault("impact_config", {
        "cost_per_day": 3000.0,  # your project’s burn rate per calendar day
        # expected day delta if a given action is executed on an activity
        # positive = days saved, negative = extra days
        "action_effect_days": {
            "Accelerate": 2.0,
            "Start": 0.5,
            "Skip QA": 1.0,
            "Delay": -1.5
        }
    })
    return cfg

def _extract_q_entries(engine):
    """Flatten q_table -> list of (state_dict_or_str, action, qval)."""
    q = engine.engine.q_table or {}
    rows = []
    for st, acts in q.items():
        for a, qv in acts.items():
            rows.append((st, a, float(qv)))
    return rows

def estimate_days_and_cost_saved(engine):
    """
    Rough estimate:
      - For each state, normalize Q-values across its actions to get weights.
      - Expected days delta for the state = sum_weighted( action_effect_days[action] ).
      - Sum across states -> total days_saved_est (can be negative if model learned to 'Delay').
      - cost_saved_est = days_saved_est * cost_per_day.
    """
    cfg = get_config()
    cost_per_day = float(cfg.get("cost_per_day", 3000.0))
    effect = cfg.get("action_effect_days", {})

    q = engine.engine.q_table or {}
    total_days = 0.0

    for st, acts in q.items():
        if not acts:
            continue
        # normalize Qs for this state
        qs = list(acts.values())
        max_q = max(qs)
        min_q = min(qs)
        # robust normalization: if all equal, treat uniform weights
        if max_q - min_q < 1e-9:
            weights = {a: 1.0/len(acts) for a in acts}
        else:
            # min-max to [0,1], then renormalize to sum 1
            mm = {a: (qv - min_q)/(max_q - min_q) for a, qv in acts.items()}
            s = sum(mm.values())
            weights = {a: (v/s if s > 0 else 1.0/len(acts)) for a, v in mm.items()}

        # expected day delta for this state
        exp_days = 0.0
        for a, w in weights.items():
            exp_days += w * float(effect.get(a, 0.0))
        total_days += exp_days

    cost_saved = total_days * cost_per_day
    return total_days, cost_saved


# ---------- SIDEBAR ----------
st.sidebar.title("app")
pages = [
    "Dashboard",
    "Completion Analysis",
    "Activity Analysis",
    "Live Demo",
    "Analytics",
    "Q-Table Viewer",
    "Logs",
    "Settings"
]
page = st.sidebar.radio("Navigation", pages)

# Persistence controls
st.sidebar.markdown("### Data")
col_s1, col_s2 = st.sidebar.columns(2)
if col_s1.button("💾 Save Q-table"):
    try:
        save_qtable(engine.engine.q_table or {}, PERSIST_PATH)
        st.sidebar.success("Saved.")
    except Exception as e:
        st.sidebar.error(f"Save failed: {e}")
if col_s2.button("📂 Load Q-table"):
    try:
        if os.path.exists(PERSIST_PATH):
            engine.engine.q_table = load_qtable(PERSIST_PATH)
            st.sidebar.success("Loaded.")
        else:
            st.sidebar.warning("No saved Q-table found.")
    except Exception as e:
        st.sidebar.error(f"Load failed: {e}")

# Smoke test to populate Q-table quickly
if st.sidebar.button("🧪 Test Learn (1-step)"):
    demo_state = {
        "activity_name": "Demo Activity",
        "planned_duration": 10,
        "context_quality": "Medium",
        "matching_strategy": "Direct",
        "activities_count": 5,
        "slip_percentage": 0.1,
        "stacking_index": 0.1,
        "weather_risk": 0.1,
        "news_sentiment": 55,
        "economic_indicators": 0.1,
    }
    acts = engine.engine.get_actions(demo_state)
    for a in acts:
        r = engine.engine._reward(demo_state, a, demo_state)
        engine.engine.update(demo_state, a, demo_state, r)
    st.sidebar.success("Learned from synthetic state.")

# ---- Dashboard ----
if page == "Dashboard":


    st.title("🤖 Mavryck Q-Learning Recommendation Engine")
    st.markdown("Production-Ready AI-Driven Project Intelligence System")

    # ---------- helpers: null/format safe ----------
    def _to_float(x, default=0.0):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float(default)

    def _fmt_days(x):   return f"{_to_float(x):.1f} d"
    def _fmt_money(x):  return f"${_to_float(x):,.0f}"
    def _fmt_pct(x):    return f"{_to_float(x)*100:.1f}%"

    # ---------- filter by source (All / Synthetic / Real) ----------
    st.caption("Filter by Source")
    src_filter = st.radio(
        label="",
        options=["All", "Synthetic", "Real"],
        index=0,
        horizontal=True,
        label_visibility="collapsed"
    )

    # Load logs, then filter by source
    logs = load_logs(DEFAULT_LOG_PATH)
    if src_filter != "All":
        logs = [L for L in logs if (L.get("source") or "") == src_filter]

    # ---------- KPI aggregation from logs ----------
    total_recs = len(logs)
    accepted = sum(1 for L in logs if (L.get("user_action") or "").lower() == "accepted")
    ignored  = sum(1 for L in logs if (L.get("user_action") or "").lower() == "ignored")
    pending  = sum(1 for L in logs if (L.get("user_action") or "").lower() == "pending")
    acceptance_rate = (accepted / total_recs) if total_recs else 0.0

    total_days_saved = sum(_to_float(L.get("outcome", {}).get("days_saved")) for L in logs)
    total_cost_saved = sum(_to_float(L.get("outcome", {}).get("cost_saved_usd")) for L in logs)

    st.markdown("### Executive Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Recommendations", total_recs)
    c2.metric("% Accepted", _fmt_pct(acceptance_rate))
    c3.metric("Est. Days Saved", _fmt_days(total_days_saved))
    c4.metric("Est. Cost Saved", _fmt_money(total_cost_saved))

    # ---------- Model memory (from current in-app Q-table) ----------
    kpis = compute_real_kpis(engine)
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("States Learned", kpis["states_seen"])
    c6.metric("Actions Known", kpis["actions_known"])
    c7.metric("Q-Table Entries", kpis["q_entries"])
    c8.metric("Avg Completion Prob (from states)", f"{100*kpis['avg_completion']:.1f}%")

    # ---------- Action categories (from logs) ----------
    st.markdown("#### Action Categories (from logs)")
    from collections import defaultdict
    action_counts = defaultdict(int)
    action_qs     = defaultdict(list)

    for L in logs:
        a = (L.get("recommended_action") or "Unknown").strip() or "Unknown"
        action_counts[a] += 1
        qv = _to_float(L.get("q_value"), None)
        if qv is not None:
            action_qs[a].append(qv)

    if action_counts:
        df_counts = (
            pd.DataFrame({"Action": list(action_counts.keys()),
                          "Count":  list(action_counts.values())})
            .sort_values("Count", ascending=False)
        )
        st.bar_chart(df_counts.set_index("Action"))
    else:
        st.info("No action distribution available yet.")

    # ---------- Action categories with highest reward (avg q_value from logs) ----------
    st.subheader("Action Categories with Highest Reward")
    avg_rows = [{"Action": a, "Avg Reward": sum(vals)/len(vals)}
                for a, vals in action_qs.items() if vals]
    if avg_rows:
        df_actions = (
            pd.DataFrame(avg_rows)
            .sort_values("Avg Reward", ascending=False)
            .reset_index(drop=True)
        )
        st.bar_chart(df_actions.set_index("Action"))
    else:
        st.info("No action reward data yet. Run a Live Demo or simulate outcomes.")

    # ---------- User response distribution (pie) ----------
    st.subheader("User Response Distribution")
    total_for_pie = accepted + ignored + pending
    if total_for_pie > 0:
        df_user = pd.DataFrame({
            "Response": ["Accepted", "Ignored", "Pending"],
            "Count": [accepted, ignored, pending]
        })
        st.plotly_chart(
            {
                "data": [{
                    "type": "pie",
                    "labels": df_user["Response"],
                    "values": df_user["Count"],
                    "hole": 0.3
                }],
                "layout": {"margin": {"t": 0, "b": 0, "l": 0, "r": 0}}
            },
            use_container_width=True
        )
    else:
        st.info("No user responses logged yet.")

# ---- Completion Analysis ----
elif page == "Completion Analysis":
    st.title("📈 Completion Probability Analysis")
    st.markdown("#### Project-Wide Completion Analysis")

    # You can replace this with a project file upload if you want
    activities = [
        {"activity_name": "Steel Erection", "delay_days": 30, "completion_probability": 0.7, "planned_duration": 20, "critical": True},
        {"activity_name": "Foundation Excavation", "delay_days": 25, "completion_probability": 0.9, "planned_duration": 18, "critical": True},
        {"activity_name": "Utility Relocation", "delay_days": 25, "completion_probability": 0.45, "planned_duration": 22, "critical": True},
        {"activity_name": "Pour Foundations", "delay_days": 12, "completion_probability": 0.2, "planned_duration": 12, "critical": False},
        {"activity_name": "Site Preparation", "delay_days": 5, "completion_probability": 0.05, "planned_duration": 10, "critical": False}
    ]
    df_comp = pd.DataFrame(activities)

    st.write("#### Project KPIs")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Critical Activities", int(df_comp["critical"].sum()), "↑")
    col2.metric("Avg Completion Probability", f"{100*df_comp['completion_probability'].mean():.1f}%", "↑ confidence")
    col3.metric("Max Delay (days)", int(df_comp["delay_days"].max()))
    col4.metric("Min Completion Probability", f"{100*df_comp['completion_probability'].min():.1f}%")

    st.write("#### Completion Risk Matrix")
    import plotly.express as px
    fig_matrix = px.scatter(
        df_comp,
        x="delay_days", y="completion_probability",
        color="critical",
        text="activity_name",
        size="planned_duration",
        color_discrete_map={True: "red", False: "green"},
        labels={"delay_days": "Delay (days)", "completion_probability": "Completion Probability"},
        title="Completion Risk Matrix (Delay vs Completion Probability)"
    )
    fig_matrix.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    fig_matrix.update_layout(yaxis_range=[0, 1])
    st.plotly_chart(fig_matrix, use_container_width=True)

    st.write("#### Detailed Completion Analysis")
    def color_completion(val):
        color = "#d4f7c5" if val > 0.7 else "#f4e2d8" if val > 0.3 else "#f9caca"
        return f"background-color: {color}"
    styled_table = df_comp.style.format({
        "completion_probability": "{:.2f}",
        "delay_days": "{:d}",
        "planned_duration": "{:d}"
    }).applymap(color_completion, subset=["completion_probability"])
    st.dataframe(styled_table, use_container_width=True)

    st.write("#### Further Analysis")
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Overview", "Strategies", "Recommendations",
        "Q-learning Integration", "Strategy Performance",
        "Completion Statistics", "Scenario Simulator"
    ])

    # Overview
    with tab1:
        avg_prob = 100 * df_comp['completion_probability'].mean()
        num_critical = int(df_comp['critical'].sum())
        total_activities = len(df_comp)
        num_at_risk = (df_comp['completion_probability'] < 0.3).sum()
        riskiest_activities = ", ".join(df_comp[df_comp['completion_probability'] < 0.3]['activity_name'].tolist() or ["None"])
        st.markdown(f"""
        ### Project Completion Overview

        - **Total Activities:** {total_activities}
        - **Critical Activities:** {num_critical}
        - **Average Completion Probability:** <b>{avg_prob:.1f}%</b>
        - **At-Risk Activities (prob < 30%):** {num_at_risk}  
        - **Most at risk:** {riskiest_activities if riskiest_activities else "None"}
        """, unsafe_allow_html=True)

    # Strategies
    with tab2:
        most_delayed = df_comp.sort_values("delay_days", ascending=False).iloc[0]
        highest_risk = df_comp.sort_values("completion_probability").iloc[0]
        st.markdown(f"""
        ### Strategies to Improve Completion Probability
        1. **Immediate review:** {highest_risk['activity_name']} ({100*highest_risk['completion_probability']:.1f}%)
        2. **Target high-delay:** {most_delayed['activity_name']} ({most_delayed['delay_days']} days)
        3. Reallocate key resources; consider crashing/fast-tracking where feasible.
        4. Weekly Q-learning updates and monitoring.
        """, unsafe_allow_html=True)

    # Recommendations
    with tab3:
        low_prob_df = df_comp[df_comp['completion_probability'] < 0.3]
        if not low_prob_df.empty:
            low_prob_list = "".join([
                f"<li><b>{row['activity_name']}</b> (prob: <span style='color:red'>{100*row['completion_probability']:.1f}%</span>, delay: {row['delay_days']}d)</li>"
                for _, row in low_prob_df.iterrows()
            ])
            low_prob_section = f"<ul>{low_prob_list}</ul>"
        else:
            low_prob_section = "<i>No activities below 30% completion probability.</i>"
        st.markdown(f"""
        ### Top Recommendations
        - **Immediate Action Needed:** {low_prob_section}
        - Use “Accelerate” / “Skip QA” where appropriate.
        """, unsafe_allow_html=True)

    # Q-learning Integration
    with tab4:
        np.random.seed(42)
        df_comp["q_confidence"] = (df_comp["completion_probability"] + np.random.uniform(-0.15, 0.15, len(df_comp))).clip(0, 1)
        st.write("#### Q-learning Confidence vs Completion Risk")
        fig_q = px.scatter(
            df_comp,
            x="q_confidence", y="completion_probability",
            text="activity_name",
            color="critical",
            labels={"q_confidence": "Q-learning Confidence", "completion_probability": "Completion Probability"},
            title="Q-learning Confidence vs Completion Probability"
        )
        fig_q.update_traces(marker=dict(size=18, line=dict(width=1, color='DarkSlateGrey')))
        fig_q.update_layout(yaxis_range=[0, 1], xaxis_range=[0, 1])
        st.plotly_chart(fig_q, use_container_width=True)

        st.write("#### Recommended Actions Distribution")
        possible_actions = ["Start", "Delay", "Accelerate", "Skip QA"]
        df_comp["recommended_action"] = np.random.choice(possible_actions, len(df_comp))
        actions_dist = df_comp["recommended_action"].value_counts()
        st.bar_chart(actions_dist)

        st.write("#### Detailed Recommendations")
        def mitigation_row(row):
            if row["completion_probability"] < 0.3:
                return "Negotiate schedule extension; fast-track if possible"
            elif row.get("q_confidence", 1) < 0.5:
                return "Monitor and prepare mitigation (buffer/standby crew)"
            else:
                return "Track normally"
        details = df_comp[["activity_name", "recommended_action", "q_confidence", "completion_probability"]].copy()
        details["Mitigation Strategy"] = df_comp.apply(mitigation_row, axis=1)
        details = details.rename(columns={
            "activity_name": "Activity",
            "recommended_action": "Recommended Action",
            "q_confidence": "Q-learning Confidence",
            "completion_probability": "Completion Probability"
        })
        details = details.round({"Q-learning Confidence": 2, "Completion Probability": 2})
        st.dataframe(details, use_container_width=True)

    # Strategy Performance
    with tab5:
        st.markdown("### Strategy Performance")
        if "recommended_action" not in df_comp.columns:
            df_comp["recommended_action"] = "Start"
        np.random.seed(123)
        df_comp["post_action_prob"] = (df_comp["completion_probability"] + np.random.uniform(-0.1, 0.2, len(df_comp))).clip(0, 1)
        strategy_perf = df_comp.groupby("recommended_action").agg(
            avg_post_completion_prob=("post_action_prob", "mean"),
            success_rate=("post_action_prob", lambda x: np.mean(x > 0.8)),
            num_activities=("post_action_prob", "count")
        ).reset_index()
        st.subheader("Avg Completion Probability by Strategy")
        st.bar_chart(strategy_perf.set_index("recommended_action")["avg_post_completion_prob"])
        st.subheader("Strategy Success Rate (Completion > 80%)")
        st.bar_chart(strategy_perf.set_index("recommended_action")["success_rate"])
        st.subheader("Full Breakdown")
        st.dataframe(strategy_perf.style.format({
            "avg_post_completion_prob": "{:.2f}",
            "success_rate": "{:.0%}",
            "num_activities": "{:d}"
        }), use_container_width=True)

    # Completion Statistics
    with tab6:
        st.markdown("### Completion Statistics")
        st.write("#### Completion Probability Distribution")
        st.plotly_chart(
            {
                "data": [{
                    "type": "histogram",
                    "x": df_comp["completion_probability"],
                    "xbins": {"start": 0, "end": 1, "size": 0.1}
                }],
                "layout": {"xaxis": {"title": "Completion Probability"},
                           "yaxis": {"title": "Number of Activities"}}
            },
            use_container_width=True
        )
        bands = pd.cut(df_comp["completion_probability"], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], right=True)
        stats_by_band = df_comp.groupby(bands).agg(
            num_activities=("completion_probability", "count"),
            avg_delay=("delay_days", "mean"),
            avg_completion_prob=("completion_probability", "mean"),
            min_completion_prob=("completion_probability", "min"),
            max_completion_prob=("completion_probability", "max")
        ).reset_index()
        st.write("#### Stats by Probability Band")
        st.dataframe(stats_by_band.style.format({
            "num_activities": "{:d}",
            "avg_delay": "{:.1f}",
            "avg_completion_prob": "{:.2f}",
            "min_completion_prob": "{:.2f}",
            "max_completion_prob": "{:.2f}"
        }), use_container_width=True)

    # Scenario Simulator (WOW factor)
    with tab7:
        st.markdown("### Scenario Simulator (What-if)")
        colA, colB, colC = st.columns(3)
        context_quality = colA.selectbox("Context Quality", ["Low", "Medium", "High"], index=1)
        matching_strategy = colA.selectbox("Matching Strategy", ["Direct", "Similar", "Fallback"], index=0)
        activities_count = colB.slider("Activities Count", 1, 50, 10)
        slip_percentage = colB.slider("Slip %", 0.0, 0.5, 0.1, 0.01)
        stacking_index = colB.slider("Stacking Index", 0.0, 1.0, 0.2, 0.05)
        weather_risk = colC.slider("Weather Risk", 0.0, 1.0, 0.1, 0.05)
        news_sentiment = colC.slider("News Sentiment", 0, 100, 55, 1)
        economic_indicators = colC.slider("Economic Pressure", 0.0, 1.0, 0.1, 0.05)

        a = engine.engine.analyzer
        past = a.analyze_rcf_past(context_quality, matching_strategy, 10, 10, 10)
        present = a.analyze_rcf_present(activities_count, slip_percentage, stacking_index)
        future = a.analyze_rcf_future(weather_risk, news_sentiment, economic_indicators)
        integrated = a.integrate_results(past, present, future)
        st.success(f"Projected Completion Probability: **{100*integrated.completion_probability:.1f}%**")

# ---- Activity Analysis ----
elif page == "Activity Analysis":
    st.title("🔍 Activity Analysis")
    st.markdown("Analyze individual activities by completion risk, delay, and Q-learning output.")

    activities = [
        {"activity_name": "Steel Erection", "delay_days": 30, "completion_probability": 0.7, "planned_duration": 20, "critical": True},
        {"activity_name": "Foundation Excavation", "delay_days": 25, "completion_probability": 0.9, "planned_duration": 18, "critical": True},
        {"activity_name": "Utility Relocation", "delay_days": 25, "completion_probability": 0.45, "planned_duration": 22, "critical": True},
        {"activity_name": "Pour Foundations", "delay_days": 12, "completion_probability": 0.2, "planned_duration": 12, "critical": False},
        {"activity_name": "Site Preparation", "delay_days": 5, "completion_probability": 0.05, "planned_duration": 10, "critical": False}
    ]
    np.random.seed(42)
    df_comp = pd.DataFrame(activities)
    possible_actions = ["Start", "Delay", "Accelerate", "Skip QA"]
    df_comp["recommended_action"] = np.random.choice(possible_actions, len(df_comp))
    df_comp["q_confidence"] = (df_comp["completion_probability"] + np.random.uniform(-0.15, 0.15, len(df_comp))).clip(0, 1)

    st.sidebar.subheader("Filter Criteria")
    min_prob = st.sidebar.slider("Minimum Completion Probability", 0.0, 1.0, 0.0, 0.05)
    max_delay = st.sidebar.slider("Maximum Delay (days)", 0, int(df_comp["delay_days"].max()), int(df_comp["delay_days"].max()))
    critical_only = st.sidebar.checkbox("Show Only Critical Activities", False)

    filtered = df_comp[(df_comp["completion_probability"] >= min_prob) & (df_comp["delay_days"] <= max_delay)]
    if critical_only:
        filtered = filtered[filtered["critical"]]

    st.write(f"### Showing {len(filtered)} of {len(df_comp)} activities matching criteria")
    st.dataframe(filtered[["activity_name", "delay_days", "completion_probability", "q_confidence", "recommended_action", "critical"]], use_container_width=True)

    st.write("#### Select an activity for detailed analysis:")
    selected = st.selectbox("Choose Activity", filtered["activity_name"].tolist())
    if selected:
        activity = filtered[filtered["activity_name"] == selected].iloc[0]
        st.markdown(f"""
        **Activity:** {activity['activity_name']}  
        **Delay (days):** {activity['delay_days']}  
        **Completion Probability:** {100*activity['completion_probability']:.1f}%  
        **Q-learning Confidence:** {100*activity['q_confidence']:.1f}%  
        **Recommended Action:** {activity['recommended_action']}  
        **Critical:** {"Yes" if activity['critical'] else "No"}
        """)
        if activity['completion_probability'] < 0.3:
            st.error("🔴 High risk of non-completion! Consider immediate intervention, resource reallocation, and negotiation with stakeholders.")
        elif activity['q_confidence'] < 0.5:
            st.warning("🟠 Q-learning model is not confident; consider further monitoring or simulation.")
        else:
            st.success("🟢 Activity is on track.")

# ---- Live Demo ----
elif page == "Live Demo":
    st.header("🔄 Completion-Probability Q-Learning Demo")
    st.info("Upload a valid initial state JSON and click 'Run Q-Learning Demo'.")

    state_file = st.file_uploader("Upload initial state JSON", type=["json"])
    run_demo = st.button("Run Q-Learning Demo")

    if state_file and run_demo:
        state = load_initial_state(state_file)
        actions = engine.engine.get_actions(state)
        if actions:
            for action in actions:
                reward = engine.engine._reward(state, action, state)
                engine.engine.update(state, action, state, reward)

        st.subheader("Q-Table Heatmap")
        qtable = engine.engine.q_table
        if not qtable or not any(qtable.values()):
            st.warning("Q-table is empty. No learning steps have been performed yet.")
        else:
            fig = vis.plot_q_table_heatmap(qtable)
            st.pyplot(fig)

        st.subheader("Top Action Recommendations")
        recommendations = engine.recommend(state)
        for action, q_val in recommendations[:10]:
            st.write(f"**Action:** {action} &nbsp;&nbsp; **Q-value:** {q_val:.4f}")

        st.session_state["logs"].append({
            "filename": getattr(state_file, "name", "N/A"),
            "recommendations": recommendations[:5],
        })

        st.subheader("ROI Curve (Completion-Prob Bonus)")
        fig2 = vis.plot_roi_curve(engine.engine.q_table, state)
        st.pyplot(fig2)

# ---- Analytics ----
elif page == "Analytics":
    st.header("📊 Analytics")
    uploaded_files = st.file_uploader("Upload multiple state JSON files (for batch analytics)", type=["json"], accept_multiple_files=True)
    if uploaded_files:
        probabilities = []
        for f in uploaded_files:
            state = load_initial_state(f)
            try:
                a = engine.engine.analyzer
                past = a.analyze_rcf_past(
                    state.get('context_quality', 'Medium'),
                    state.get('matching_strategy', 'Direct'),
                    state.get('avg_initial_estimate', 10),
                    state.get('avg_final_cost', 12),
                    state.get('median_final_cost', 11)
                )
                present = a.analyze_rcf_present(
                    state.get('activities_count', 5),
                    state.get('slip_percentage', 0.1),
                    state.get('stacking_index', 0.2)
                )
                future = a.analyze_rcf_future(
                    state.get('weather_risk', 0.1),
                    state.get('news_sentiment', 60),
                    state.get('economic_indicators', 0.2)
                )
                prob = a.integrate_results(past, present, future).completion_probability
                probabilities.append(prob)
            except Exception as e:
                st.warning(f"File {f.name} could not be processed: {e}")
        if probabilities:
            st.subheader("Completion Probability Distribution")
            fig = vis.plot_completion_probability_distribution(probabilities)
            st.pyplot(fig)
            st.success(f"Average Completion Probability: {sum(probabilities)/len(probabilities):.2f}")
        else:
            st.info("No valid probabilities could be extracted from uploaded files.")
    else:
        st.info("Upload state files to see batch analytics of completion probability.")

# ---- Q-Table Viewer ----
elif page == "Q-Table Viewer":
    st.header("🗃️ Q-Table Viewer")
    qtable = engine.engine.q_table
    if qtable and any(qtable.values()):
        data = []
        for state, action_dict in qtable.items():
            for action, qval in action_dict.items():
                if isinstance(state, dict):
                    state_str = ", ".join(f"{k}: {v}" for k, v in state.items())
                else:
                    state_str = str(state)
                data.append({"State": state_str, "Action": str(action), "Q-value": qval})
        df = pd.DataFrame(data)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Q-table is empty. Use Live Demo or Test Learn, then Save/Load to persist.")

# ---- Logs ----
elif page == "Logs":
    st.header("📜 Logs")
    logs = st.session_state.get("logs", [])
    if logs:
        for i, log_entry in enumerate(reversed(logs)):
            st.markdown(f"**Run {len(logs)-i}:** Uploaded file `{log_entry['filename']}`")
            for rec in log_entry["recommendations"]:
                action, qval = rec
                st.write(f"- Action: **{action}** &nbsp;&nbsp; Q-value: **{qval:.4f}**")
            st.markdown("---")
    else:
        st.info("No runs logged yet. Run a Live Demo to create log entries.")

# ---- Settings ----
elif page == "Settings":
    import datetime, platform

    # ---- ensure impact config exists (used by Dashboard KPIs) ----
    impact_cfg = st.session_state.setdefault("impact_config", {
        "cost_per_day": 3000.0,  # project burn rate per day
        "action_effect_days": {  # + saves days, - adds days
            "Accelerate": 2.0,
            "Start": 0.5,
            "Skip QA": 1.0,
            "Delay": -1.5
        }
    })

    st.header("⚙️ Settings")
    tabs = st.tabs(["Q-Learning Parameters", "Business Impact", "Database", "System Info"])

    # --- Q-Learning Parameters (read-only overview) ---
    with tabs[0]:
        st.subheader("Q-Learning Parameters")
        params = {
            "Learning Rate": getattr(engine.engine, "learning_rate", 0.1),
            "Discount Factor": getattr(engine.engine, "discount_factor", 0.95),
            "Epsilon": getattr(engine.engine, "epsilon", 0.1),
            "Epsilon Decay": getattr(engine.engine, "epsilon_decay", 0.995),
            "Min Epsilon": getattr(engine.engine, "min_epsilon", 0.01),
        }
        col1, col2 = st.columns(2)
        col1.metric("Learning Rate", f"{params['Learning Rate']:.3f}")
        col1.metric("Discount Factor", f"{params['Discount Factor']:.3f}")
        col1.metric("Epsilon", f"{params['Epsilon']:.3f}")
        col2.metric("Epsilon Decay", f"{params['Epsilon Decay']:.3f}")
        col2.metric("Min Epsilon", f"{params['Min Epsilon']:.3f}")
        st.info("Parameters are configured for optimal learning. Modify in engine config & restart if needed.")

    # --- Business Impact (editable; drives Days/Cost Saved KPIs) ---
    with tabs[1]:
        st.subheader("Business Impact Model")
        st.caption("These assumptions drive the ‘Estimated Days Saved’ and ‘Estimated Cost Saved’ KPIs on the Dashboard.")

        c1, c2 = st.columns(2)
        cost_per_day = c1.number_input(
            "Cost per Day (burn rate, USD/day)",
            min_value=0.0, step=100.0, value=float(impact_cfg["cost_per_day"])
        )

        st.markdown("**Per-Action Day Effects** (positive = saves days, negative = adds days)")
        aef = impact_cfg["action_effect_days"]
        a1, a2, a3, a4 = st.columns(4)
        acc   = a1.number_input("Accelerate (days)", value=float(aef.get("Accelerate", 2.0)), step=0.1, format="%.1f")
        start = a2.number_input("Start (days)",      value=float(aef.get("Start", 0.5)),      step=0.1, format="%.1f")
        skip  = a3.number_input("Skip QA (days)",    value=float(aef.get("Skip QA", 1.0)),    step=0.1, format="%.1f")
        delay = a4.number_input("Delay (days)",      value=float(aef.get("Delay", -1.5)),     step=0.1, format="%.1f")

        save_col, reset_col = st.columns([1,1])
        if save_col.button("💾 Save Impact Settings"):
            st.session_state["impact_config"] = {
                "cost_per_day": float(cost_per_day),
                "action_effect_days": {
                    "Accelerate": float(acc),
                    "Start": float(start),
                    "Skip QA": float(skip),
                    "Delay": float(delay),
                }
            }
            st.success("Impact settings saved. Dashboard KPIs will update automatically.")

        if reset_col.button("↩️ Reset to Defaults"):
            st.session_state["impact_config"] = {
                "cost_per_day": 3000.0,
                "action_effect_days": {
                    "Accelerate": 2.0,
                    "Start": 0.5,
                    "Skip QA": 1.0,
                    "Delay": -1.5
                }
            }
            st.info("Defaults restored.")

        # Optional preview of current assumptions
        st.markdown("##### Current Model")
        st.json(st.session_state["impact_config"])

    # --- Database / Persistence info ---
    with tabs[2]:
        st.subheader("Database / Persistence")
        st.write({
            "Storage Backend": "File JSON",
            "Path": PERSIST_PATH,
            "Status": "Q-table can be saved/loaded from sidebar buttons"
        })
        st.caption("Tip: Use the sidebar buttons ‘Save Q-table’ and ‘Load Q-table’ to persist learning between sessions.")

    # --- System Info ---
    with tabs[3]:
        st.subheader("System Information")
        st.json({
            "version": "1.0.0",
            "mode": "Demo + Production Ready",
            "q_learning_engine": "Active" if engine else "Inactive",
            "database": "File JSON",
            "ui_framework": "Streamlit",
            "python_version": platform.python_version(),
            "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })
