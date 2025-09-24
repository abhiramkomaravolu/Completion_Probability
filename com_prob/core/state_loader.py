import json
import os

def load_initial_state(fp):
    """
    Loads a state from a JSON file object, JSON string, or a file path.
    Enriches state with defaults if fields are missing.
    """
    # Accept: file-like (has .read), file path (str), or direct JSON string
    if hasattr(fp, 'read'):
        state = json.load(fp)
    elif isinstance(fp, str):
        # Try file path first
        if os.path.isfile(fp):
            with open(fp, 'r') as f:
                state = json.load(f)
        else:
            # Try parsing as JSON string
            try:
                state = json.loads(fp)
            except Exception:
                raise ValueError(f"String is neither a valid file path nor a valid JSON: {fp[:100]}")
    else:
        raise ValueError("Input must be a file path, a file-like object, or a JSON string.")

    # Enrich with defaults as needed (customize these fields as per your state schema)
    defaults = {
        "available_actions": [],
        "activity_id": "unknown",
        "planned_duration": 0,
        "context": {},
        "predecessors": [],
        "successors": [],
        "resources": [],
        "activity_type": None
    }
    for k, v in defaults.items():
        state.setdefault(k, v)

    # Optionally: validate required fields
    required = ["available_actions", "activity_id", "planned_duration"]
    missing = [k for k in required if k not in state]
    if missing:
        raise ValueError(f"State missing required fields: {missing}")

    return state
