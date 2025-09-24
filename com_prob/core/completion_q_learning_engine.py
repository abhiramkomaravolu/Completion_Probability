from core.q_learning_engine import QLearningEngine
from RCF_PPF import EnhancedActivityEstimate, EnhancedActivityRCFEngine
from streamlit_completion_probability import CompletionProbabilityAnalyzer




class CompletionProbabilityQEngine(QLearningEngine):
    """
    Q-learning engine that incorporates a completion-probability bonus into its reward function.
    Uses the RCF-based past analysis, present metrics, and future indicators via CompletionProbabilityAnalyzer.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # RCF engine for similarity-based past analysis
        self.rcf_engine = EnhancedActivityRCFEngine()
        # Analyzer for past/present/future modules (main logic)
        self.cp_analyzer = CompletionProbabilityAnalyzer()
        # Alias for analytics and batch processing compatibility
        self.analyzer = self.cp_analyzer

    def _reward(self, state, action, next_state):
        # 1) Base reward from the parent QLearningEngine
        base_reward = super()._reward(state, action, next_state)

        # 2) Build an EnhancedActivityEstimate from the next_state
        est = EnhancedActivityEstimate(
            name=next_state.get('activity_name'),
            estimate_days=next_state.get('planned_duration'),
            wbs_name=next_state.get('wbs_name') or next_state.get('wbs_id'),
            context=next_state.get('context', {}),
            predecessors=next_state.get('predecessors', []),
            successors=next_state.get('successors', []),
            resources=next_state.get('resources', []),
            activity_type=next_state.get('activity_type')
        )

        # 3) Past module: similarity & RCF-based estimate
        rcf_result = self.rcf_engine.analyze_activity_with_enhanced_matching(est)
        # Extract inputs for the past module analyzer
        context_quality   = rcf_result.get('confidence', 'Medium')
        matching_strategy = rcf_result.get('match_type', 'Fallback')
        avg_initial       = est.estimate_days
        avg_final         = rcf_result.get('mean_duration', est.estimate_days)
        median_final      = rcf_result.get('median_duration', est.estimate_days)
        past_mod = self.cp_analyzer.analyze_rcf_past(
            context_quality, matching_strategy,
            avg_initial, avg_final, median_final
        )

        # 4) Present module: use dict access for compatibility
        activities_count = next_state.get('activities_count', 0)
        slip_percentage  = next_state.get('slip_percentage', 0.0)
        stacking_index   = next_state.get('stacking_index', 0.0)
        present_mod = self.cp_analyzer.analyze_rcf_present(
            activities_count, slip_percentage, stacking_index
        )

        # 5) Future module: use dict access for compatibility
        weather_risk        = next_state.get('weather_risk', 0.0)
        news_sentiment      = next_state.get('news_sentiment', 50)
        economic_indicators = next_state.get('economic_indicators', 0.0)
        future_mod = self.cp_analyzer.analyze_rcf_future(
            weather_risk, news_sentiment, economic_indicators
        )

        # 6) Integrate modules into final completion probability
        integrated = self.cp_analyzer.integrate_results(past_mod, present_mod, future_mod)
        p_complete = integrated.completion_probability

        # 7) Shape bonus: encourage high completion probability (range: -1.0 to +1.0)
        bonus = (p_complete - 0.5) * 2.0

        return base_reward + bonus
