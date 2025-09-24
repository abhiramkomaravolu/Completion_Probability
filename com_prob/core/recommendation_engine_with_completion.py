from core.recommendation_engine import BaseRecommendationEngine
from core.completion_q_learning_engine import CompletionProbabilityQEngine


class RecommendationEngineWithCompletion(BaseRecommendationEngine):
    """
    Recommendation wrapper that uses the CompletionProbabilityQEngine
    to generate and rank action suggestions based on completion probability.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Instantiate the completion-probability Q-engine
        self.engine = CompletionProbabilityQEngine(*args, **kwargs)

    def recommend(self, state):
        """
        Given a state, returns a sorted list of (action, q_value) tuples,
        ordered by descending Q-value (incorporating completion-probability bonus).
        """
        # Train/update Q-table if needed
        self.engine.update(state)
        # Fetch available actions
        actions = self.engine.get_actions(state)
        # Compute Q-values for each action
        scored = [(a, self.engine.q_value(state, a)) for a in actions]
        # Sort by descending Q-value
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
