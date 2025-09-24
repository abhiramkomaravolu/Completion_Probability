from core.state_loader import load_initial_state
from core.recommendation_engine_with_completion import RecommendationEngineWithCompletion
import json
import os


def generate_sample_outputs(state_files_folder, output_file):
    engine = RecommendationEngineWithCompletion()
    all_results = []

    for fname in os.listdir(state_files_folder):
        if fname.endswith('.json'):
            with open(os.path.join(state_files_folder, fname), 'r') as f:
                state = load_initial_state(f)
            recs = engine.recommend(state)
            result = {
                "input_state_file": fname,
                "top_action": recs[0][0] if recs else None,
                "top_q_value": recs[0][1] if recs else None,
                "all_actions": [str(x[0]) for x in recs],
                "all_q_values": [float(x[1]) for x in recs]
            }
            all_results.append(result)

    with open(output_file, 'w') as fout:
        json.dump(all_results, fout, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--state-folder', type=str, required=True, help='Folder of JSON state files')
    parser.add_argument('--output-file', type=str, default='sample_outputs_completion.json')
    args = parser.parse_args()
    generate_sample_outputs(args.state_folder, args.output_file)
    print(f"Sample outputs written to {args.output_file}")
