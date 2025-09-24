# ENHANCED_README.md

## Completion-Probability Q-Learning System

This project implements a modular Q-learning engine designed to optimize decisions for project scheduling and activity management using **completion probability** as the primary reward signal.  
The system supports interactive demos, batch evaluation, and easy integration with P6-like project data.

---

## Features

- **Q-learning agent** for sequential project/activity decision-making  
- **Completion probability** as a bonus reward, derived from past, present, and future analytics  
- **Streamlit app** for uploading project state and visualizing Q-table heatmaps and ROI curves  
- **SQLite-based storage** for completion probabilities  
- **Configurable and testable pipeline** with unit tests and sample data  
- **Batch sample output generator** for documentation or evaluation  
- **Easy-to-extend Python codebase**

---

## Directory Structure

```
project_root/
│
├── core/
│   ├── q_learning_engine.py
│   ├── completion_q_learning_engine.py
│   ├── recommendation_engine.py
│   ├── recommendation_engine_with_completion.py
│   └── state_loader.py
│
├── data/
│   └── completion_database.py
│
├── demo/
│   └── completion_q_learning_demo.py
│
├── tests/
│   ├── test_completion_integration.py
│   └── data/
│       ├── high_completion_state.json
│       └── low_completion_state.json
│
├── utils/
│   └── visualization.py
│
├── sample_outputs_completion.py
├── integrated_q_learning_system.py
├── requirements.txt
└── ENHANCED_README.md
```

---

## Getting Started

### 1. Install Requirements

```bash
pip install -r requirements.txt
```

---

### 2. Prepare Data and States

- Create your initial activity state as a JSON file (see `tests/data/high_completion_state.json` for an example).
- (Optional) Add completion probabilities to the SQLite database using `data/completion_database.py`.

---

### 3. Run the Integrated Q-Learning System

For CLI evaluation of recommendations:

```bash
python integrated_q_learning_system.py --mode completion --state-file path/to/your_state.json
```

---

### 4. Run the Streamlit Demo

Launch the interactive dashboard:

```bash
streamlit run demo/completion_q_learning_demo.py
```

- Upload your initial state as JSON.
- View Q-table heatmap, ROI curve, and top recommended actions.

---

### 5. Batch Sample Output Generation

Produce a batch of sample outputs for multiple states:

```bash
python sample_outputs_completion.py --state-folder path/to/states/ --output-file sample_outputs_completion.json
```

---

### 6. Run Unit Tests

Validate your system with provided tests:

```bash
pytest tests/
# or
python -m unittest discover tests/
```

---

## Completion Probability Analysis

This system computes **completion probability** using a combination of:

- **RCF Past:** Reference Class Forecasting, matching current activity to historical benchmarks.
- **Present Analytics:** Schedule slippage, stacking index, and other real-time indicators.
- **Future Foresight:** Weather, sentiment, and economic signals.

The Q-learning agent is incentivized to select actions that maximize estimated completion probability, guiding your project toward timely and reliable delivery.

---

## Example Initial State (JSON)

```json
{
  "activity_id": "A1001",
  "activity_name": "Install Major Equipment",
  "planned_duration": 10,
  "wbs_id": "WBS-EQP",
  "wbs_name": "Equipment Installation",
  "context": {
    "location": "Site A",
    "sector": "Infrastructure",
    "project_size_class": "Large"
  },
  "predecessors": [],
  "successors": ["A1002"],
  "resources": ["Crane", "Crew A"],
  "activity_type": "Installation",
  "available_actions": ["Start", "Delay", "Accelerate", "Skip QA"],
  "activities_count": 5,
  "slip_percentage": 0.0,
  "stacking_index": 0.05,
  "weather_risk": 0.0,
  "news_sentiment": 85,
  "economic_indicators": 0.1
}
```

---

## Contribution

Contributions, issues, and suggestions are welcome!  
Please include relevant tests and documentation with any major code changes.

---

## License

MIT License

---
