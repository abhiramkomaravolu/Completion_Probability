import unittest
from core.completion_q_learning_engine import CompletionProbabilityQEngine
from core.state_loader import load_initial_state

class TestCompletionIntegration(unittest.TestCase):
    def setUp(self):
        # Load or mock two states: one with high and one with low completion probability
        self.high_prob_state = load_initial_state('tests/data/high_completion_state.json')
        self.low_prob_state = load_initial_state('tests/data/low_completion_state.json')
        self.engine = CompletionProbabilityQEngine()

    def test_high_completion_gives_higher_q(self):
        # Recommend for both states
        recs_high = self.engine.get_actions(self.high_prob_state)
        recs_low = self.engine.get_actions(self.low_prob_state)
        # Pick first action as example
        action_high = recs_high[0]
        action_low = recs_low[0]
        q_high = self.engine.q_value(self.high_prob_state, action_high)
        q_low = self.engine.q_value(self.low_prob_state, action_low)
        # Assert high-prob state yields higher Q-value
        self.assertGreaterEqual(q_high, q_low, "High-completion state should have >= Q-value than low-completion state.")

    def test_recommendations_not_empty(self):
        # Both should yield at least one recommendation
        self.assertTrue(self.engine.get_actions(self.high_prob_state))
        self.assertTrue(self.engine.get_actions(self.low_prob_state))

if __name__ == '__main__':
    unittest.main()
