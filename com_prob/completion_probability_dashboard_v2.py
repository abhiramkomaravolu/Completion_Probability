import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import pandas as pd
import numpy as np
from core.state_loader import load_initial_state
from utils.visualization import VisualizationEngine

st.set_page_config(page_title="Mavryck Q-Learning Completion Dashboard", layout="wide")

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
    """
    Compute completion probability for a single state using the engine's analyzer.
    """
    a = engine.engine.analyzer  # must exist on the engine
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
    """
    Build real metrics from the current Q-table:
    - states_seen, actions_known, q_entries
    - avg_completion (via analyzer per unique dict-state)
    - avg_q_by_action, action_counts
    """
    q = engine.engine.q_table or {}
    states = list(q.keys())
    actions = sorted({act for st in states for act in q.get(st, {}).keys()})
    q_entries = sum(len(q.get(st, {})) for st in states)

    # average completion prob across dict-like states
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


# ---- Sidebar Navigation ----
st.sidebar.title("app")
pages = [
    "Dashboard",
    "Completion Analysis",
    "Activity Analysis",  # NEW PAGE
    "Live Demo",
    "Analytics",
    "Q-Table Viewer",
    "Logs",
    "Settings"
]
page = st.sidebar.radio("Navigation", pages)

# ---- DUMMY/PLACEHOLDER data for metrics ----
kpi_data = {
    "total_recs": 27,
    "acceptance_rate": 0.583,
    "days_saved": 28,
    "cost_saved": 51134,
    "actions": ["Start", "Delay", "Accelerate", "Skip QA"],
    "avg_reward": [0.82, 0.78, 0.87, 0.9],
    "user_response": {"Accepted": 13, "Ignored": 8, "Pending": 6}
}


# ---- Dashboard ----
if page == "Dashboard":
    st.title("🤖 Mavryck Q-Learning Recommendation Engine")
    st.markdown("Production-Ready AI-Driven Project Intelligence System")

    # REAL metrics from Q-table / analyzer
    kpis = compute_real_kpis(engine)

    st.markdown("### Executive Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("States Learned", kpis["states_seen"])
    c2.metric("Actions Known", kpis["actions_known"])
    c3.metric("Q-Table Entries", kpis["q_entries"])
    c4.metric("Avg Completion Probability", f"{100*kpis['avg_completion']:.1f}%")

    # Top Performing Actions (avg Q)
    st.subheader("Top Performing Actions (avg Q-value)")
    if kpis["avg_q_by_action"]:
        df_actions = (
            pd.DataFrame([{"Action": a, "Avg Q": v} for a, v in kpis["avg_q_by_action"].items()])
            .sort_values("Avg Q", ascending=False)
            .reset_index(drop=True)
        )
        st.bar_chart(df_actions.set_index("Action"))
    else:
        st.info("No actions yet. Populate the Q-table via Live Demo.")

    # Action Distribution (counts from Q-table)
    st.subheader("Action Distribution (from Q-Table)")
    if kpis["action_counts"]:
        df_dist = pd.DataFrame({"Action": list(kpis["action_counts"].keys()),
                                "Count": list(kpis["action_counts"].values())})
        st.plotly_chart(
            {
                "data": [{
                    "type": "pie",
                    "labels": df_dist["Action"],
                    "values": df_dist["Count"],
                    "hole": 0.35
                }],
                "layout": {"margin": {"t": 0, "b": 0, "l": 0, "r": 0}}
            },
            use_container_width=True
        )
    else:
        st.info("No action distribution available yet.")

# ---- Completion Analysis ----
elif page == "Completion Analysis":
    st.title("📈 Completion Probability Analysis")
    st.markdown("#### Project-Wide Completion Analysis")

    # ---- Demo/placeholder completion activities ----
    # Replace with your actual data loading logic!
    activities = [
        {"activity_name": "Steel Erection", "delay_days": 30, "completion_probability": 0.7, "planned_duration": 20, "critical": True},
        {"activity_name": "Foundation Excavation", "delay_days": 25, "completion_probability": 0.9, "planned_duration": 18, "critical": True},
        {"activity_name": "Utility Relocation", "delay_days": 25, "completion_probability": 0.45, "planned_duration": 22, "critical": True},
        {"activity_name": "Pour Foundations", "delay_days": 12, "completion_probability": 0.2, "planned_duration": 12, "critical": False},
        {"activity_name": "Site Preparation", "delay_days": 5, "completion_probability": 0.05, "planned_duration": 10, "critical": False}
    ]
    df_comp = pd.DataFrame(activities)

    # ---- KPIs ----
    st.write("#### Project KPIs")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Critical Activities", int(df_comp["critical"].sum()), "↑")
    col2.metric("Avg Completion Probability", f"{100*df_comp['completion_probability'].mean():.1f}%", "↑ confidence")
    col3.metric("Max Delay (days)", int(df_comp["delay_days"].max()))
    col4.metric("Min Completion Probability", f"{100*df_comp['completion_probability'].min():.1f}%")

    # ---- Completion Risk Matrix ----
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

    # ---- Detailed Completion Analysis Table ----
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

    # ---- Tabs for further analysis ----
    st.write("#### Further Analysis")
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "Strategies",
    "Recommendations",
    "Q-learning Integration",
    "Strategy Performance",
    "Completion Statistics"
])


    # --- Dynamic Overview Tab ---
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

        <span style='color:#3a7ca5'><b>Note:</b></span> Focus on activities with the lowest completion probability for maximum impact.
        """, unsafe_allow_html=True)

    # --- Dynamic Strategies Tab ---
    with tab2:
        most_delayed = df_comp.sort_values("delay_days", ascending=False).iloc[0]
        highest_risk = df_comp.sort_values("completion_probability").iloc[0]
        st.markdown(f"""
        ### Strategies to Improve Completion Probability

        1. **Immediate review:**  
           - Prioritize <b>{highest_risk['activity_name']}</b> (completion probability: <b>{100*highest_risk['completion_probability']:.1f}%</b>)
        2. **Target high-delay task:**  
           - Investigate <b>{most_delayed['activity_name']}</b> (delay: <b>{most_delayed['delay_days']} days</b>)
        3. **Resource Optimization:**  
           - Reallocate resources to critical at-risk activities.
        4. **Schedule Compression:**  
           - Consider fast-tracking or crashing for delayed tasks with low completion probability.
        5. **Continuous Monitoring:**  
           - Use weekly Q-learning recommendations for dynamic risk adaptation.
        """, unsafe_allow_html=True)

    # --- Dynamic Recommendations Tab ---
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
        ### Top Recommendations for Project Team

        - **Immediate Action Needed for:**  
          {low_prob_section}
        - **Recommended AI Actions:**  
          Use “Accelerate” and “Skip QA” for activities where completion probability is critically low.
        - **Monitor dependencies:**  
          Ensure high-risk tasks do not jeopardize milestones.

        <span style='color:#3a7ca5'><b>Tip:</b></span> Review the Q-Table for action values and further insights.
        """, unsafe_allow_html=True)

    # --- Q-learning Integration Tab ---
    with tab4:
        st.markdown("### Q-learning Integration")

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
            elif row["q_confidence"] < 0.5:
                return "Monitor and prepare mitigation (resource buffer, standby crews)"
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


    with tab5:
        st.markdown("### Strategy Performance")

        # You should replace the below with your real, post-action completion probabilities if available.
        # For demo: we'll simulate a post-action completion probability.
        np.random.seed(123)
        df_comp["post_action_prob"] = (df_comp["completion_probability"] + np.random.uniform(-0.1, 0.2, len(df_comp))).clip(0, 1)

        # Group by strategy/recommended_action
        strategy_perf = df_comp.groupby("recommended_action").agg(
            avg_post_completion_prob=("post_action_prob", "mean"),
            success_rate=("post_action_prob", lambda x: np.mean(x > 0.8)),
            num_activities=("post_action_prob", "count")
        ).reset_index()

        st.write("#### Average Completion Probability by Strategy")
        st.bar_chart(strategy_perf.set_index("recommended_action")["avg_post_completion_prob"])

        st.write("#### Strategy Success Rate (Completion > 80%)")
        st.bar_chart(strategy_perf.set_index("recommended_action")["success_rate"])

        st.write("#### Full Breakdown by Strategy")
        st.dataframe(strategy_perf.style.format({
            "avg_post_completion_prob": "{:.2f}",
            "success_rate": "{:.0%}",
            "num_activities": "{:d}"
        }), use_container_width=True)

        # Highlight best strategy
        best_strategy = strategy_perf.sort_values("avg_post_completion_prob", ascending=False).iloc[0]
        st.success(
            f"**{best_strategy['recommended_action']}** was the most effective strategy, "
            f"raising completion probability to an average of {100*best_strategy['avg_post_completion_prob']:.1f}%."
        )
        
    
    with tab6:
        st.markdown("### Completion Statistics")

        # Histogram of completion probability across all activities
        st.write("#### Completion Probability Distribution")
        st.plotly_chart(
            {
                "data": [{
                    "type": "histogram",
                    "x": df_comp["completion_probability"],
                    "xbins": {"start": 0, "end": 1, "size": 0.1},
                    "marker": {"color": "royalblue"}
                }],
                "layout": {
                    "xaxis": {"title": "Completion Probability"},
                    "yaxis": {"title": "Number of Activities"},
                    "bargap": 0.2
                }
            },
            use_container_width=True
        )

        # Statistics table for different probability bands
        bands = pd.cut(df_comp["completion_probability"], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], right=True)
        stats_by_band = df_comp.groupby(bands).agg(
            num_activities=("completion_probability", "count"),
            avg_delay=("delay_days", "mean"),
            avg_completion_prob=("completion_probability", "mean"),
            min_completion_prob=("completion_probability", "min"),
            max_completion_prob=("completion_probability", "max")
        ).reset_index()

        st.write("#### Statistics by Completion Probability Band")
        st.dataframe(stats_by_band.style.format({
            "num_activities": "{:d}",
            "avg_delay": "{:.1f}",
            "avg_completion_prob": "{:.2f}",
            "min_completion_prob": "{:.2f}",
            "max_completion_prob": "{:.2f}"
        }), use_container_width=True)

        # Text insight
        highest_risk_band = stats_by_band.sort_values("num_activities", ascending=False).iloc[0]
        st.info(
            f"Most activities ({highest_risk_band['num_activities']}) fall in the completion probability band "
            f"{highest_risk_band['completion_probability']}. Use this to focus improvement efforts."
        )


# ---- Activity Analysis ----
elif page == "Activity Analysis":
    st.title("🔍 Activity Analysis")
    st.markdown("Analyze individual activities by completion risk, delay, and Q-learning output.")

    # Use same df_comp as Completion Analysis (or load from your pipeline)
    if "df_comp" not in locals():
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

    filtered = df_comp[
        (df_comp["completion_probability"] >= min_prob) &
        (df_comp["delay_days"] <= max_delay)
    ]
    if critical_only:
        filtered = filtered[filtered["critical"]]

    st.write(f"### Showing {len(filtered)} of {len(df_comp)} activities matching criteria")

    st.dataframe(
        filtered[["activity_name", "delay_days", "completion_probability", "q_confidence", "recommended_action", "critical"]],
        use_container_width=True
    )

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

    uploaded_files = st.file_uploader(
        "Upload multiple state JSON files (for batch analytics)", 
        type=["json"], 
        accept_multiple_files=True
    )

    if uploaded_files:
        probabilities = []
        for f in uploaded_files:
            state = load_initial_state(f)
            try:
                past_mod = engine.engine.analyzer.analyze_rcf_past(
                    state.get('context_quality', 'Medium'),
                    state.get('matching_strategy', 'Direct'),
                    state.get('avg_initial_estimate', 10),
                    state.get('avg_final_cost', 12),
                    state.get('median_final_cost', 11)
                )
                present_mod = engine.engine.analyzer.analyze_rcf_present(
                    state.get('activities_count', 5),
                    state.get('slip_percentage', 0.1),
                    state.get('stacking_index', 0.2)
                )
                future_mod = engine.engine.analyzer.analyze_rcf_future(
                    state.get('weather_risk', 0.1),
                    state.get('news_sentiment', 60),
                    state.get('economic_indicators', 0.2)
                )
                completion_prob_obj = engine.engine.analyzer.integrate_results(past_mod, present_mod, future_mod)
                prob = completion_prob_obj.completion_probability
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
        st.info("Q-table is empty. Please run a Live Demo to populate the Q-table.")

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
    import datetime
    import platform

    st.header("⚙️ Settings")
    tabs = st.tabs(["Q-Learning Parameters", "Database", "System Info"])

    with tabs[0]:
        st.subheader("Q-Learning Parameters")
        params = {
            "Learning Rate": engine.engine.learning_rate if hasattr(engine.engine, "learning_rate") else 0.1,
            "Discount Factor": engine.engine.discount_factor if hasattr(engine.engine, "discount_factor") else 0.95,
            "Epsilon": engine.engine.epsilon if hasattr(engine.engine, "epsilon") else 0.1,
            "Epsilon Decay": engine.engine.epsilon_decay if hasattr(engine.engine, "epsilon_decay") else 0.995,
            "Min Epsilon": engine.engine.min_epsilon if hasattr(engine.engine, "min_epsilon") else 0.01,
        }
        col1, col2 = st.columns(2)
        col1.metric("Learning Rate", f"{params['Learning Rate']:.3f}")
        col1.metric("Discount Factor", f"{params['Discount Factor']:.3f}")
        col1.metric("Epsilon", f"{params['Epsilon']:.3f}")
        col2.metric("Epsilon Decay", f"{params['Epsilon Decay']:.3f}")
        col2.metric("Min Epsilon", f"{params['Min Epsilon']:.3f}")
        st.info("Parameters are configured for optimal learning. Modification requires restart.")

    with tabs[1]:
        st.subheader("Database")
        db_info = {
            "Storage Backend": "None",  # or "SQLite", "File", "MongoDB", etc.
            "Status": "Demo (in-memory Q-table)"
        }
        st.write(db_info)

    with tabs[2]:
        st.subheader("System Information")
        sys_info = {
            "version": "1.0.0",
            "mode": "Demo + Production Ready",
            "q_learning_engine": "Active" if engine else "Inactive",
            "database": db_info["Storage Backend"],
            "ui_framework": "Streamlit",
            "python_version": platform.python_version(),
            "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        st.json(sys_info)
