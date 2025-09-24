import matplotlib.pyplot as plt
import numpy as np

class VisualizationEngine:
    """
    Provides functions to plot Q-table heatmaps and ROI curves.
    Can be used in Streamlit apps or regular Python scripts.
    """

    def plot_q_table_heatmap(self, q_table):
        """
        Plots a heatmap for a Q-table (Q[state][action] = value).
        Returns a matplotlib Figure.
        """
        # Extract all unique states and actions
        states = sorted(q_table.keys())
        actions = sorted({a for st in states for a in q_table[st].keys()})

        # Defensive: If Q-table is empty, show a message instead of crashing
        if not states or not actions:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "Q-table is empty", ha='center', va='center', fontsize=16)
            ax.axis('off')
            fig.tight_layout()
            return fig

        # Build matrix: rows = states, cols = actions
        mat = np.zeros((len(states), len(actions)))
        for i, st in enumerate(states):
            for j, a in enumerate(actions):
                mat[i, j] = q_table[st].get(a, np.nan)

        fig, ax = plt.subplots(figsize=(min(8, 0.6*len(actions)), min(8, 0.4*len(states))+1))
        c = ax.imshow(mat, aspect='auto', cmap='viridis')

        # Axis ticks/labels
        ax.set_xticks(np.arange(len(actions)))
        ax.set_xticklabels([str(a)[:15] for a in actions], rotation=45, ha="right")
        ax.set_yticks(np.arange(len(states)))
        ax.set_yticklabels([str(s)[:20] for s in states])
        ax.set_xlabel('Actions')
        ax.set_ylabel('States')
        fig.colorbar(c, ax=ax, label='Q-value')

        ax.set_title("Q-Table Heatmap")
        fig.tight_layout()
        return fig

    def plot_roi_curve(self, q_table, state):
        """
        Plots a (dummy) ROI curve for available actions from a given state.
        X: Action index, Y: Q-value
        Returns a matplotlib Figure.
        """
        actions = sorted(q_table.get(str(state), {}).keys())
        qvals = [q_table[str(state)][a] for a in actions]

        fig, ax = plt.subplots(figsize=(max(4, len(actions)), 4))
        ax.plot(range(len(actions)), qvals, marker='o', linestyle='-')
        ax.set_xticks(range(len(actions)))
        ax.set_xticklabels([str(a)[:15] for a in actions], rotation=45, ha="right")
        ax.set_ylabel("Q-value")
        ax.set_xlabel("Actions")
        ax.set_title("ROI Curve (Q-values for Actions)")
        ax.grid(True)
        fig.tight_layout()
        return fig

    def plot_completion_probability_distribution(self, probabilities, bins=10):
        """
        Plots a histogram of completion probabilities.
        """
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(probabilities, bins=bins, color='steelblue', edgecolor='k', alpha=0.7)
        ax.set_xlabel("Completion Probability")
        ax.set_ylabel("Frequency")
        ax.set_title("Distribution of Completion Probabilities")
        fig.tight_layout()
        return fig
