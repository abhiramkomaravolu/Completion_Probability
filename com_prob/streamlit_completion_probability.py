import numpy as np

class CompletionProbabilityAnalyzer:
    """
    Provides methods to analyze completion probability based on past (RCF),
    present (performance/stacking/slippage), and future (external risks) modules.
    Returns a unified completion probability for Q-learning reward shaping.
    """

    def analyze_rcf_past(self, context_quality, matching_strategy, avg_initial_estimate, avg_final_cost, median_final_cost):
        """
        Past Module: Analyzes historical similarity, benchmarking, and bias-corrected estimates.
        Arguments:
            context_quality: str or float (e.g. 'High', 'Medium', 'Low' or a 0-1 score)
            matching_strategy: str (e.g. 'Direct', 'Fallback', etc.)
            avg_initial_estimate: float (average planned duration)
            avg_final_cost: float (average actual duration from matched historicals)
            median_final_cost: float (median actual duration from matched historicals)
        Returns:
            dict with normalized score and details
        """
        # Score for context_quality
        context_score = {
            'High': 0.95, 'Medium': 0.75, 'Low': 0.6
        }.get(str(context_quality), 0.7) if isinstance(context_quality, str) else float(context_quality)
        # Score for matching_strategy
        matching_bonus = 0.05 if matching_strategy == 'Direct' else 0.0
        # Heuristic: closer actual to planned is better
        duration_ratio = min(float(avg_final_cost) / (float(avg_initial_estimate) + 1e-6), 2.0)
        bias_penalty = max(0, 1 - abs(duration_ratio - 1))
        # Weighted past score
        past_score = 0.5 * context_score + 0.3 * bias_penalty + 0.2 * (1 + matching_bonus)
        return {"past_score": min(max(past_score, 0.0), 1.0)}

    def analyze_rcf_present(self, activities_count, slip_percentage, stacking_index):
        """
        Present Module: Uses project performance indicators.
        Arguments:
            activities_count: int (number of open/running tasks)
            slip_percentage: float (schedule slippage, 0=on time, 1=fully late)
            stacking_index: float (how much is stacked or risked, 0=ideal, 1=fully stacked)
        Returns:
            dict with normalized score and details
        """
        slip_score = max(0.0, 1.0 - float(slip_percentage))
        stacking_score = max(0.0, 1.0 - float(stacking_index))
        # Fewer running tasks is slightly better
        count_score = 0.9 if activities_count <= 5 else 0.7 if activities_count <= 15 else 0.5
        # Weighted present score
        present_score = 0.5 * slip_score + 0.3 * stacking_score + 0.2 * count_score
        return {"present_score": min(max(present_score, 0.0), 1.0)}

    def analyze_rcf_future(self, weather_risk, news_sentiment, economic_indicators):
        """
        Future Module: Factors in external future-facing risk indicators.
        Arguments:
            weather_risk: float (0=none, 1=severe risk)
            news_sentiment: int or float (0=negative, 100=positive)
            economic_indicators: float (0=good, 1=critical)
        Returns:
            dict with normalized score and details
        """
        weather_score = max(0.0, 1.0 - float(weather_risk))
        sentiment_score = float(news_sentiment) / 100.0 if news_sentiment is not None else 0.5
        economic_score = max(0.0, 1.0 - float(economic_indicators))
        # Weighted future score
        future_score = 0.4 * weather_score + 0.4 * sentiment_score + 0.2 * economic_score
        return {"future_score": min(max(future_score, 0.0), 1.0)}

    def integrate_results(self, past_mod, present_mod, future_mod):
        """
        Integrates all three modules into a unified completion probability.
        Returns an object with a .completion_probability attribute.
        """
        past_score = past_mod.get("past_score", 0.7)
        present_score = present_mod.get("present_score", 0.7)
        future_score = future_mod.get("future_score", 0.7)
        # Weighted integration; tune as needed
        completion_probability = 0.4 * past_score + 0.4 * present_score + 0.2 * future_score

        # Return a result object with a .completion_probability attribute for compatibility
        class Result:
            def __init__(self, value):
                self.completion_probability = value
        return Result(completion_probability)
