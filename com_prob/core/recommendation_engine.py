class BaseRecommendationEngine:
    """
    Base class for all recommendation engines.
    Handles initialization and standardizes the recommendation interface.
    """

    def __init__(self, *args, **kwargs):
        # Placeholder for possible future config or engine instantiation.
        self.config = kwargs.get('config', None)

    def recommend(self, state):
        """
        Main method to generate action recommendations given a state.
        Returns a list of (action, q_value) tuples sorted by descending q_value.
        Must be implemented in subclasses.
        """
        raise NotImplementedError(
            "The 'recommend' method must be implemented in a subclass."
        )

    def recommend_top_n(self, state, n=5):
        """
        Utility to get top-N recommended actions.
        """
        recs = self.recommend(state)
        return recs[:n] if recs else []

    def explain_recommendation(self, state, action):
        """
        Optional: Provide an explanation for why a certain action is recommended.
        By default, not implemented.
        """
        return "No explanation available for this recommendation."

    def evaluate_state(self, state):
        """
        Optional: Compute and return a score/diagnostic for the input state.
        """
        return None
