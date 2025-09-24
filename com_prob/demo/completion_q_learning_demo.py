import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
from core.state_loader import load_initial_state
from core.recommendation_engine_with_completion import RecommendationEngineWithCompletion
from utils.visualization import VisualizationEngine

st.set_page_config(page_title="Completion-Probability Q-Learning Demo")

st.title("Completion-Probability Q-Learning Demo")

# Sidebar: upload initial state
state_file = st.sidebar.file_uploader("Upload initial state JSON", type=["json"])
run_demo = st.sidebar.button("Run Q-Learning Demo")

if state_file and run_demo:
    # Load state
    state = load_initial_state(state_file)
    # Instantiate recommendation engine
    engine = RecommendationEngineWithCompletion()

    # Simulate Q-learning updates for all actions (for demo: next_state = state)
    actions = engine.engine.get_actions(state)
    if actions:
        for action in actions:
            reward = engine.engine._reward(state, action, state)  # Use real next_state in production!
            engine.engine.update(state, action, state, reward)

    # Display Q-table heatmap
    st.subheader("Q-Table Heatmap")
    vis = VisualizationEngine()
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

    # Display ROI curve
    st.subheader("ROI Curve (Completion-Prob Bonus)")
    fig2 = vis.plot_roi_curve(engine.engine.q_table, state)
    st.pyplot(fig2)

else:
    st.info("Upload a valid initial state JSON and click 'Run Q-Learning Demo'.")
