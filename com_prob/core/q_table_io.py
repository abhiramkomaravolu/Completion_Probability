# core/q_table_io.py
import json
from typing import Dict, Any

def save_qtable(q_table: Dict[Any, Dict[str, float]], path: str) -> None:
    """
    Save q_table to disk. Keys must be JSON-serializable.
    We convert dict-state keys to a stable string rep to store, and keep action->qvalue mapping.
    """
    serializable = {}
    for state, actions in q_table.items():
        if isinstance(state, dict):
            key = json.dumps(state, sort_keys=True)
        else:
            key = str(state)
        serializable[key] = actions
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

def load_qtable(path: str) -> Dict[Any, Dict[str, float]]:
    """
    Load q_table from disk. Try to parse dict-state keys back to dict; fall back to str.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    q_table = {}
    for key, actions in data.items():
        try:
            state = json.loads(key)
            if not isinstance(state, dict):
                state = key
        except Exception:
            state = key
        q_table[state] = actions
    return q_table
