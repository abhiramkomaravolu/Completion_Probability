import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import pandas as pd
from core.state_loader import load_initial_state
from utils.visualization import VisualizationEngine

st.set_page_config(page_title="Mavryck Q-Learning Completion Dashboard", layout="wide")

# ---- Engine and logs setup in session state ----
if "engine" not in st.session_state:
    from core.recommendation_engine_with_completion import RecommendationEngineWithCompletion
    st.session_state["engine"] = RecommendationEngineWithCompletion()
if "logs" not in st.session_state:
    st.session_state["logs"] = []
engine = st.session_state["engine"]  # <- Use this engine everywhere!
vis = VisualizationEngine()

# ---- Sidebar navigation ----
st.sidebar.title("app")
pages = [
    "Dashboard",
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

    st.markdown("### Executive Dashboard")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Recommendations", kpi_data["total_recs"], "+0 updates")
    col2.metric("Acceptance Rate", f"{100*kpi_data['acceptance_rate']:.1f}%", "+8.3%")
    col3.metric("Days Saved", kpi_data["days_saved"], "Cumulative")
    col4.metric("Cost Saved", f"${kpi_data['cost_saved']:,}", "USD")

    st.subheader("Top Performing Actions")
    df_actions = pd.DataFrame({
        "Action": kpi_data["actions"],
        "Avg Reward": kpi_data["avg_reward"]
    }).sort_values("Avg Reward", ascending=False)
    st.bar_chart(df_actions.set_index("Action"))

    st.subheader("User Response Distribution")
    df_user = pd.DataFrame({
        "Response": list(kpi_data["user_response"].keys()),
        "Count": list(kpi_data["user_response"].values())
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
        }
    )

# ---- Live Demo ----
elif page == "Live Demo":
    st.header("🔄 Completion-Probability Q-Learning Demo")
    st.info("Upload a valid initial state JSON and click 'Run Q-Learning Demo'.")

    state_file = st.file_uploader("Upload initial state JSON", type=["json"])
    run_demo = st.button("Run Q-Learning Demo")

    if state_file and run_demo:
        # Load state
        state = load_initial_state(state_file)

        # Simulate Q-learning updates for all actions (for demo: next_state = state)
        actions = engine.engine.get_actions(state)
        if actions:
            for action in actions:
                reward = engine.engine._reward(state, action, state)
                engine.engine.update(state, action, state, reward)

        # Display Q-table heatmap
        st.subheader("Q-Table Heatmap")
        qtable = engine.engine.q_table
        if not qtable or not any(qtable.values()):
            st.warning("Q-table is empty. No learning steps have been performed yet.")
        else:
            fig = vis.plot_q_table_heatmap(qtable)
            st.pyplot(fig)

        # Generate and display recommendations
        st.subheader("Top Action Recommendations")
        recommendations = engine.recommend(state)
        for action, q_val in recommendations[:10]:
            st.write(f"**Action:** {action} &nbsp;&nbsp; **Q-value:** {q_val:.4f}")

        # Log this demo run
        st.session_state["logs"].append({
            "filename": getattr(state_file, "name", "N/A"),
            "recommendations": recommendations[:5],  # top 5 actions
        })

        # Display ROI curve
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

    # --- 1. Q-Learning Parameters (Read-only, or add editable fields if you wish) ---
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

    # --- 2. Database Info (show storage backend) ---
    with tabs[1]:
        st.subheader("Database")
        db_info = {
            "Storage Backend": "None",  # or "SQLite", "File", "MongoDB", etc.
            "Status": "Demo (in-memory Q-table)"
        }
        st.write(db_info)

    # --- 3. System Info ---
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
