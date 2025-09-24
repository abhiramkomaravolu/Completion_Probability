import argparse
from core.state_loader import load_initial_state
from core.recommendation_engine_with_completion import RecommendationEngineWithCompletion

def main():
    parser = argparse.ArgumentParser(
        description="Run integrated Q-learning with completion probability mode"
    )
    parser.add_argument(
        '--state-file', type=str, required=True,
        help='Path to initial state definition (JSON or DB)'
    )
    args = parser.parse_args()

    # Load initial state
    state = load_initial_state(args.state_file)

    # Instantiate recommendation engine (completion probability only)
    engine = RecommendationEngineWithCompletion()
    print("Using Completion-Probability Q-learning mode")

    # Generate recommendations
    recommendations = engine.recommend(state)

    # Display results
    for action, score in recommendations:
        print(f"Action: {action}, Q-value: {score:.4f}")

if __name__ == '__main__':
    main()
