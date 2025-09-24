import numpy as np
from collections import defaultdict

class QLearningEngine:
    """
    Generic Q-learning engine for schedule analytics and completion-probability optimization.
    Q-table is stored as Q[state][action] = value.
    """

    def __init__(self, alpha=0.1, gamma=0.95, epsilon=0.1):
        self.alpha = alpha      # learning rate
        self.gamma = gamma      # discount factor
        self.epsilon = epsilon  # exploration rate

        # Q-table: dict-of-dicts (hashable state & action)
        self.q_table = defaultdict(lambda: defaultdict(float))

    def get_actions(self, state):
        """
        Returns all possible actions for a given state.
        Must be implemented in subclasses or provided via the state dict.
        """
        # For demo: expects state dict to have 'available_actions' list
        if isinstance(state, dict):
            return state.get("available_actions", [])
        return []

    def q_value(self, state, action):
        """
        Returns the Q-value for a given state-action pair.
        """
        return self.q_table[self._state_key(state)][self._action_key(action)]

    def update(self, state, action=None, next_state=None, reward=None):
        """
        Performs the Q-learning update for (state, action, reward, next_state).
        If action/reward/next_state are omitted, skip update.
        """
        if action is None or reward is None or next_state is None:
            return

        s = self._state_key(state)
        a = self._action_key(action)
        ns = self._state_key(next_state)

        # Q-learning update rule
        max_next = max(self.q_table[ns].values()) if self.q_table[ns] else 0.0
        old_value = self.q_table[s][a]
        self.q_table[s][a] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * max_next)

    def choose_action(self, state):
        """
        Epsilon-greedy action selection.
        """
        actions = self.get_actions(state)
        if not actions:
            return None
        if np.random.rand() < self.epsilon:
            return np.random.choice(actions)
        qvals = [self.q_value(state, a) for a in actions]
        return actions[int(np.argmax(qvals))]

    def _state_key(self, state):
        """
        Converts the state to a hashable key.
        Override for complex state types; here we just use str().
        """
        return str(state)

    def _action_key(self, action):
        """
        Converts the action to a hashable key.
        Override for complex action types; here we just use str().
        """
        return str(action)

    def _reward(self, state, action, next_state):
        """
        Computes the reward for a transition (override in subclasses).
        For completion-probability Q-learning, you override this in your CompletionProbabilityQEngine.
        """
        return 1.0 if state != next_state else 0.0
