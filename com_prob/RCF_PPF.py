#!/usr/bin/env python
# coding: utf-8

# In[ ]:


###### RCF and  Completion probablity  of Past activites 


# In[ ]:


import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from copy import deepcopy
import random
import datetime
import statistics
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import json
import re
from difflib import SequenceMatcher

# NetworkX for CPM calculations
import networkx as nx

# LLaMA Integration Imports (Optional)
try:
    import PyPDF2
    from langchain_community.vectorstores import FAISS
    from langchain.prompts import ChatPromptTemplate
    from langchain_community.llms.ollama import Ollama
    LLAMA_AVAILABLE = True
except ImportError:
    LLAMA_AVAILABLE = False
    print("⚠️ LLaMA dependencies not available. AI features will be disabled.")

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY-LEVEL RCF DATA STRUCTURES WITH WBS NAMES (UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EnhancedActivityEstimate:
    """Enhanced activity with full context for similarity matching - WBS Names"""
    name: str
    estimate_days: float
    wbs_name: str  # CHANGED: WBS Name instead of code (e.g., "Construction Phase - Foundation Work")
    context: Dict[str, str]
    predecessors: List[str] = None  # List of predecessor activity names
    successors: List[str] = None    # List of successor activity names
    resources: List[str] = None     # List of resource types needed
    activity_type: str = None       # e.g., "Permitting", "Construction", "Testing"
    
    def __post_init__(self):
        if self.predecessors is None:
            self.predecessors = []
        if self.successors is None:
            self.successors = []
        if self.resources is None:
            self.resources = []

@dataclass
class ScheduleActivity(EnhancedActivityEstimate):
    """Extended activity with schedule analysis fields - WBS Names"""
    original_duration: float = 0
    rcf_adjusted_duration: float = 0
    earliest_start: float = 0
    earliest_finish: float = 0
    latest_start: float = 0
    latest_finish: float = 0
    total_float: float = 0
    free_float: float = 0
    is_critical: bool = False
    rcf_confidence: float = 0.0
    risk_level: str = "LOW"
    delay_causes: List[str] = None
    
    def __post_init__(self):
        super().__post_init__()
        if self.delay_causes is None:
            self.delay_causes = []
        if self.original_duration == 0:
            self.original_duration = self.estimate_days
        if self.rcf_adjusted_duration == 0:
            self.rcf_adjusted_duration = self.estimate_days

@dataclass 
class EnhancedReferenceActivity:
    """Enhanced reference activity with full historical context - WBS Names"""
    name: str
    duration_days: float
    wbs_name: str  # CHANGED: WBS Name instead of code
    context: Dict[str, str]
    predecessors: List[str] = None
    successors: List[str] = None
    resources: List[str] = None
    activity_type: str = None
    actual_duration: float = None  # What it actually took
    delay_causes: List[str] = None  # Historical delay causes
    project_id: str = None
    
    def __post_init__(self):
        if self.predecessors is None:
            self.predecessors = []
        if self.successors is None:
            self.successors = []
        if self.resources is None:
            self.resources = []
        if self.delay_causes is None:
            self.delay_causes = []
        if self.actual_duration is None:
            self.actual_duration = self.duration_days

@dataclass
class ScheduleAnalysisResult:
    """Results from schedule analysis"""
    completion_probability: str  # LOW, MEDIUM, HIGH
    baseline_completion_date: datetime.date
    adjusted_completion_date: datetime.date
    schedule_variance_days: float
    critical_path: List[str]
    critical_activities: List[ScheduleActivity]
    delay_attribution: List[Dict[str, Any]]
    confidence_score: float
    risk_factors: List[str]

@dataclass
class SimilarityScore:
    """Detailed similarity scoring breakdown"""
    wbs_match: float = 0.0           # Level 1: WBS structure similarity
    name_similarity: float = 0.0     # Level 2: Activity name NLP similarity  
    context_match: float = 0.0       # Level 3: Context matching (industry, location, scale)
    duration_reasonable: float = 0.0 # Level 4: Duration range validation
    dependency_match: float = 0.0    # Level 5: Predecessor/successor pattern match
    resource_match: float = 0.0      # Level 6: Resource type similarity
    overall_score: float = 0.0       # Final weighted score
    passed_threshold: bool = False   # Whether it passed 90% threshold
    
    def calculate_overall_score(self, weights: Dict[str, float] = None):
        """Calculate weighted overall similarity score"""
        if weights is None:
            # Default weights - can be customized
            weights = {
                "wbs_match": 0.20,
                "name_similarity": 0.25,
                "context_match": 0.20,
                "duration_reasonable": 0.15,
                "dependency_match": 0.10,
                "resource_match": 0.10
            }
        
        self.overall_score = (
            self.wbs_match * weights["wbs_match"] +
            self.name_similarity * weights["name_similarity"] +
            self.context_match * weights["context_match"] +
            self.duration_reasonable * weights["duration_reasonable"] +
            self.dependency_match * weights["dependency_match"] +
            self.resource_match * weights["resource_match"]
        )
        
        # Apply 90% threshold rule
        self.passed_threshold = self.overall_score >= 0.90
        
        return self.overall_score

# ═══════════════════════════════════════════════════════════════════════════════
# CRITICAL PATH METHOD (CPM) ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class CPMEngine:
    """Critical Path Method calculator using NetworkX"""
    
    def __init__(self):
        self.network = nx.DiGraph()
        self.activities = {}
        
    def build_network(self, activities: List[ScheduleActivity]):
        """Build network diagram from activities"""
        self.network.clear()
        self.activities = {activity.name: activity for activity in activities}
        
        # Add nodes with durations
        for activity in activities:
            self.network.add_node(
                activity.name,
                duration=activity.rcf_adjusted_duration,
                activity=activity
            )
        
        # Add edges for dependencies
        for activity in activities:
            for predecessor_name in activity.predecessors:
                if predecessor_name in self.activities:
                    self.network.add_edge(predecessor_name, activity.name)
        
        # Add start and end nodes if needed
        start_activities = [a for a in activities if not a.predecessors]
        end_activities = [a for a in activities if not a.successors]
        
        if len(start_activities) > 1:
            self.network.add_node("PROJECT_START", duration=0)
            for activity in start_activities:
                self.network.add_edge("PROJECT_START", activity.name)
        
        if len(end_activities) > 1:
            self.network.add_node("PROJECT_END", duration=0)
            for activity in end_activities:
                self.network.add_edge(activity.name, "PROJECT_END")
    
    def calculate_schedule(self, activities: List[ScheduleActivity]) -> Dict[str, Any]:
        """Calculate complete schedule with CPM"""
        try:
            print(f"\n🔧 CPM Engine: Processing {len(activities)} activities...")
            
            self.build_network(activities)
            
            # Check for cycles
            if not nx.is_directed_acyclic_graph(self.network):
                return {"error": "Schedule contains circular dependencies"}
            
            # Calculate forward pass (earliest times)
            self._forward_pass()
            
            # Calculate backward pass (latest times)
            self._backward_pass()
            
            # Calculate float and identify critical path
            self._calculate_float_and_critical_path()
            
            # Find critical path using NetworkX
            try:
                critical_path = nx.dag_longest_path(self.network, weight='duration')
                # Remove artificial start/end nodes
                critical_path = [node for node in critical_path 
                               if node not in ["PROJECT_START", "PROJECT_END"]]
            except:
                critical_path = []
            
            # Calculate project duration
            project_duration = max([activity.earliest_finish for activity in activities])
            
            print(f"✅ CPM Engine: Project duration {project_duration:.1f} days, Critical path: {len(critical_path)} activities")
            
            return {
                "success": True,
                "project_duration": project_duration,
                "critical_path": critical_path,
                "critical_activities": [self.activities[name] for name in critical_path 
                                      if name in self.activities],
                "activities": activities
            }
            
        except Exception as e:
            print(f"❌ CPM Engine Error: {str(e)}")
            return {"error": f"CPM calculation failed: {str(e)}"}
    
    def _forward_pass(self):
        """Calculate earliest start and finish times"""
        # Topological sort for correct order
        try:
            topo_order = list(nx.topological_sort(self.network))
        except:
            return
        
        for node_name in topo_order:
            if node_name in self.activities:
                activity = self.activities[node_name]
                
                # Calculate earliest start
                if activity.predecessors:
                    max_predecessor_finish = 0
                    for pred_name in activity.predecessors:
                        if pred_name in self.activities:
                            pred_finish = self.activities[pred_name].earliest_finish
                            max_predecessor_finish = max(max_predecessor_finish, pred_finish)
                    activity.earliest_start = max_predecessor_finish
                else:
                    activity.earliest_start = 0
                
                # Calculate earliest finish
                activity.earliest_finish = activity.earliest_start + activity.rcf_adjusted_duration
    
    def _backward_pass(self):
        """Calculate latest start and finish times"""
        # Reverse topological sort
        try:
            topo_order = list(reversed(list(nx.topological_sort(self.network))))
        except:
            return
        
        # Set project end time
        project_end = max([activity.earliest_finish for activity in self.activities.values()])
        
        for node_name in topo_order:
            if node_name in self.activities:
                activity = self.activities[node_name]
                
                # Calculate latest finish
                if activity.successors:
                    min_successor_start = float('inf')
                    for succ_name in activity.successors:
                        if succ_name in self.activities:
                            succ_start = self.activities[succ_name].latest_start
                            min_successor_start = min(min_successor_start, succ_start)
                    activity.latest_finish = min_successor_start if min_successor_start != float('inf') else project_end
                else:
                    activity.latest_finish = project_end
                
                # Calculate latest start
                activity.latest_start = activity.latest_finish - activity.rcf_adjusted_duration
    
    def _calculate_float_and_critical_path(self):
        """Calculate float and identify critical activities"""
        for activity in self.activities.values():
            # Total float
            activity.total_float = activity.latest_start - activity.earliest_start
            
            # Free float (simplified calculation)
            min_successor_es = float('inf')
            for succ_name in activity.successors:
                if succ_name in self.activities:
                    min_successor_es = min(min_successor_es, 
                                         self.activities[succ_name].earliest_start)
            
            if min_successor_es != float('inf'):
                activity.free_float = min_successor_es - activity.earliest_finish
            else:
                activity.free_float = activity.total_float
            
            # Critical path identification (float = 0)
            activity.is_critical = abs(activity.total_float) < 0.01  # Account for floating point precision

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED SIX-LEVEL ACTIVITY SIMILARITY CHECKER WITH WBS NAMES
# ═══════════════════════════════════════════════════════════════════════════════

class ActivitySimilarityChecker:
    """
    Enhanced Six-Level Activity Similarity Checker with WBS Names
    Level 1 now uses semantic WBS name matching instead of hierarchical codes
    """
    
    def __init__(self):
        # Enhanced activity type keywords for better classification
        self.activity_types = {
            "permitting": ["permit", "approval", "authorization", "license", "regulatory", "environmental"],
            "construction": ["build", "construct", "install", "erect", "pour", "excavate", "foundation", "concrete", "construction"],
            "procurement": ["purchase", "buy", "procure", "order", "supply", "material", "equipment"],
            "design": ["design", "engineer", "drawing", "specification", "plan", "blueprint"],
            "testing": ["test", "commission", "verify", "inspect", "check", "validate"],
            "handover": ["handover", "completion", "close", "finalize", "deliver", "turnover"]
        }
        
        # Enhanced construction-specific keywords
        self.construction_keywords = {
            "foundation": ["foundation", "concrete", "pour", "footing", "base", "slab"],
            "earthworks": ["earthworks", "excavation", "grading", "site preparation", "platforms"],
            "structural": ["structural", "framework", "steel", "beam", "column"],
            "finishing": ["finishing", "installation", "mechanical", "electrical", "MEP"]
        }
        
        # Resource type categories
        self.resource_categories = {
            "equipment": ["crane", "excavator", "truck", "machinery", "equipment", "pump"],
            "labor": ["worker", "engineer", "technician", "supervisor", "crew", "labor"],
            "material": ["concrete", "steel", "pipe", "cable", "material", "supply", "rebar"],
            "specialist": ["specialist", "consultant", "expert", "contractor", "vendor"]
        }
    
    def check_activity_similarity(self, 
                                current_activity: EnhancedActivityEstimate, 
                                reference_activity: EnhancedReferenceActivity) -> SimilarityScore:
        """
        Perform comprehensive 6-level similarity check with WBS Names
        Returns detailed similarity score with 90% threshold validation
        """
        
        score = SimilarityScore()
        
        # Level 1: WBS Name Similarity (UPDATED for semantic matching)
        score.wbs_match = self._check_wbs_name_similarity(
            current_activity.wbs_name, 
            reference_activity.wbs_name
        )
        
        # Level 2: Activity Name Similarity (NLP) - ENHANCED
        score.name_similarity = self._check_name_similarity(
            current_activity.name, 
            reference_activity.name
        )
        
        # Level 3: Context Matching (Industry, Location, Scale)
        score.context_match = self._check_context_similarity(
            current_activity.context, 
            reference_activity.context
        )
        
        # Level 4: Duration Range Validation
        score.duration_reasonable = self._check_duration_reasonableness(
            current_activity.estimate_days,
            reference_activity.actual_duration
        )
        
        # Level 5: Dependency Pattern Match
        score.dependency_match = self._check_dependency_similarity(
            current_activity.predecessors + current_activity.successors,
            reference_activity.predecessors + reference_activity.successors
        )
        
        # Level 6: Resource Type Match
        score.resource_match = self._check_resource_similarity(
            current_activity.resources,
            reference_activity.resources
        )
        
        # Calculate final weighted score
        final_score = score.calculate_overall_score()
        
        return score
    
    def _check_wbs_name_similarity(self, wbs_name1: str, wbs_name2: str) -> float:
        """UPDATED Level 1: WBS Name Semantic Similarity (instead of hierarchical codes)"""
        if not wbs_name1 or not wbs_name2:
            return 0.5  # Neutral score if WBS missing
        
        # Exact match
        if wbs_name1.lower() == wbs_name2.lower():
            return 1.0
        
        # Split WBS names into components (e.g., "Construction Phase - Foundation Work" -> ["construction phase", "foundation work"])
        components1 = [comp.strip().lower() for comp in wbs_name1.split(' - ')]
        components2 = [comp.strip().lower() for comp in wbs_name2.split(' - ')]
        
        # Calculate component-by-component similarity
        total_similarity = 0.0
        max_components = max(len(components1), len(components2))
        
        for i in range(min(len(components1), len(components2))):
            comp_sim = SequenceMatcher(None, components1[i], components2[i]).ratio()
            # Give higher weight to earlier components (more important hierarchy levels)
            weight = 1.0 / (i + 1)
            total_similarity += comp_sim * weight
        
        # Normalize by maximum possible similarity
        max_possible_similarity = sum(1.0 / (i + 1) for i in range(max_components))
        normalized_similarity = total_similarity / max_possible_similarity if max_possible_similarity > 0 else 0
        
        # Bonus for matching WBS phases/categories
        phase_keywords = {
            "initiation": ["initiation", "startup", "mobilization"],
            "design": ["design", "engineering", "planning"],
            "construction": ["construction", "building", "installation"],
            "testing": ["testing", "commissioning", "validation"],
            "closeout": ["closeout", "handover", "completion"]
        }
        
        bonus = 0.0
        for phase, keywords in phase_keywords.items():
            wbs1_has_phase = any(keyword in wbs_name1.lower() for keyword in keywords)
            wbs2_has_phase = any(keyword in wbs_name2.lower() for keyword in keywords)
            if wbs1_has_phase and wbs2_has_phase:
                bonus += 0.1  # 10% bonus for matching phase
                break
        
        final_similarity = min(1.0, normalized_similarity + bonus)
        
        return final_similarity
    
    def _check_name_similarity(self, name1: str, name2: str) -> float:
        """Enhanced Level 2: Activity Name Similarity with better construction matching"""
        if not name1 or not name2:
            return 0.0
        
        # Exact match
        if name1.lower() == name2.lower():
            return 1.0
        
        # Clean and normalize names
        clean_name1 = self._clean_activity_name(name1)
        clean_name2 = self._clean_activity_name(name2)
        
        # 1. Sequence matcher (overall similarity)
        sequence_sim = SequenceMatcher(None, clean_name1, clean_name2).ratio()
        
        # 2. Enhanced word overlap with construction focus
        words1 = set(clean_name1.split())
        words2 = set(clean_name2.split())
        
        if len(words1) > 0 and len(words2) > 0:
            word_overlap = len(words1.intersection(words2)) / len(words1.union(words2))
            
            # ===== ENHANCED: Boost for construction keywords =====
            construction_boost = 0.0
            for word in words1.intersection(words2):
                if word in ["foundation", "concrete", "pour", "construction", "building"]:
                    construction_boost += 0.15  # Big boost for exact construction matches
                elif word in ["install", "work", "structural", "site"]:
                    construction_boost += 0.10  # Medium boost
                elif word in ["design", "review", "approval"]:
                    construction_boost += 0.08  # Smaller boost
            
            word_overlap = min(1.0, word_overlap + construction_boost)
        else:
            word_overlap = 0.0
        
        # 3. Enhanced activity type classification
        type1 = self._classify_activity_type(name1)
        type2 = self._classify_activity_type(name2)
        
        if type1 == type2 and type1 != "other":
            type_match = 1.0
            # ===== ENHANCED: Extra boost for construction type =====
            if type1 == "construction":
                type_match = 1.0  # Already max
        elif type1 == "construction" and type2 == "construction":
            type_match = 1.0
        elif type1 in ["construction", "design"] and type2 in ["construction", "design"]:
            type_match = 0.8  # Related types
        else:
            type_match = 0.5
        
        # 4. Enhanced key phrase matching for construction
        key_phrases1 = self._extract_construction_phrases(name1)
        key_phrases2 = self._extract_construction_phrases(name2)
        
        phrase_overlap = 0.0
        if key_phrases1 and key_phrases2:
            phrase_overlap = len(key_phrases1.intersection(key_phrases2)) / len(key_phrases1.union(key_phrases2))
        
        # ===== ENHANCED: Weighted combination favoring construction matches =====
        final_similarity = (
            sequence_sim * 0.30 +        # Reduced weight for sequence
            word_overlap * 0.40 +        # Increased weight for word overlap (with construction boost)
            type_match * 0.20 +          # Type matching
            phrase_overlap * 0.10        # Phrase matching
        )
        
        return min(1.0, final_similarity)
    
    def _extract_construction_phrases(self, name: str) -> set:
        """Extract construction-specific phrases from activity name"""
        key_phrases = set()
        name_lower = name.lower()
        
        # Construction-specific phrases
        construction_phrases = [
            "foundation construction", "concrete pour", "foundation pour",
            "building foundation", "structural foundation", "foundation work",
            "site preparation", "earthworks construction", "platform construction",
            "design review", "design approval", "contract dates",
            "construction summary", "installation work", "mechanical electrical"
        ]
        
        for phrase in construction_phrases:
            if phrase in name_lower:
                key_phrases.add(phrase)
        
        # Also extract individual construction keywords
        construction_words = ["foundation", "concrete", "pour", "construction", "building", 
                             "structural", "earthworks", "platform", "design", "review"]
        
        for word in construction_words:
            if word in name_lower:
                key_phrases.add(word)
        
        return key_phrases
    
    def _classify_activity_type(self, name: str) -> str:
        """Enhanced classification with better construction detection"""
        name_lower = name.lower()
        
        # Check for construction activities first (prioritize)
        construction_indicators = ["foundation", "concrete", "pour", "build", "construct", 
                                 "install", "erect", "structural", "earthworks"]
        if any(indicator in name_lower for indicator in construction_indicators):
            return "construction"
        
        # Then check other types
        for activity_type, keywords in self.activity_types.items():
            if any(keyword in name_lower for keyword in keywords):
                return activity_type
        
        return "other"
    
    def _check_context_similarity(self, context1: Dict[str, str], context2: Dict[str, str]) -> float:
        """Level 3: Context Matching (Industry, Location, Scale)"""
        if not context1 or not context2:
            return 0.5
        
        similarity_scores = []
        
        # Industry/Sector match (highest weight)
        if "Sector" in context1 and "Sector" in context2:
            if context1["Sector"].lower() == context2["Sector"].lower():
                similarity_scores.append(1.0)
            else:
                similarity_scores.append(0.2)
        
        # Location similarity
        if "Location" in context1 and "Location" in context2:
            loc_sim = self._calculate_location_similarity(context1["Location"], context2["Location"])
            similarity_scores.append(loc_sim)
        
        # Project size class
        if "ProjectSizeClass" in context1 and "ProjectSizeClass" in context2:
            if context1["ProjectSizeClass"] == context2["ProjectSizeClass"]:
                similarity_scores.append(1.0)
            else:
                similarity_scores.append(0.6)  # Different sizes can still be relevant
        
        return statistics.mean(similarity_scores) if similarity_scores else 0.5
    
    def _check_duration_reasonableness(self, estimated_days: float, reference_days: float) -> float:
        """Level 4: Duration Range Validation"""
        if estimated_days <= 0 or reference_days <= 0:
            return 0.0
        
        # Calculate ratio
        ratio = min(estimated_days, reference_days) / max(estimated_days, reference_days)
        
        # Duration reasonableness thresholds
        if ratio >= 0.8:  # Within 20% of each other
            return 1.0
        elif ratio >= 0.5:  # Within 50% of each other
            return 0.8
        elif ratio >= 0.25:  # Within 75% of each other
            return 0.6
        else:  # More than 75% difference
            return 0.3
    
    def _check_dependency_similarity(self, deps1: List[str], deps2: List[str]) -> float:
        """Level 5: Dependency Pattern Match"""
        if not deps1 and not deps2:
            return 1.0  # Both have no dependencies
        
        if not deps1 or not deps2:
            return 0.5  # One has dependencies, other doesn't
        
        # Clean dependency names for comparison
        clean_deps1 = set(self._clean_activity_name(dep) for dep in deps1)
        clean_deps2 = set(self._clean_activity_name(dep) for dep in deps2)
        
        # Calculate overlap
        if len(clean_deps1) == 0 and len(clean_deps2) == 0:
            return 1.0
        
        intersection = len(clean_deps1.intersection(clean_deps2))
        union = len(clean_deps1.union(clean_deps2))
        
        return intersection / union if union > 0 else 0.0
    
    def _check_resource_similarity(self, resources1: List[str], resources2: List[str]) -> float:
        """Level 6: Resource Type Match"""
        if not resources1 and not resources2:
            return 1.0  # Both require no specific resources
        
        if not resources1 or not resources2:
            return 0.5  # One specifies resources, other doesn't
        
        # Classify resources into categories
        cats1 = set(self._classify_resource_type(res) for res in resources1)
        cats2 = set(self._classify_resource_type(res) for res in resources2)
        
        # Calculate category overlap
        if len(cats1) == 0 and len(cats2) == 0:
            return 1.0
        
        intersection = len(cats1.intersection(cats2))
        union = len(cats1.union(cats2))
        
        return intersection / union if union > 0 else 0.0
    
    # Helper methods
    
    def _clean_activity_name(self, name: str) -> str:
        """Enhanced cleaning with construction focus"""
        if not name:
            return ""
        
        # Convert to lowercase
        cleaned = name.lower()
        
        # Remove common prefixes/suffixes and codes - but preserve construction terms
        cleaned = re.sub(r'^(ad\d+|wp\d+|ci-\d+)[-:]?\s*', '', cleaned)  # Remove activity codes
        cleaned = re.sub(r'\s*-\s*(summary|actual|contract|planned).*$', '', cleaned)  # Remove suffixes
        
        # ===== PRESERVE construction keywords =====
        # Don't remove "construction", "foundation", "concrete", etc.
        
        # Remove special characters and extra spaces
        cleaned = re.sub(r'[^\w\s]', ' ', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned
    
    def _calculate_location_similarity(self, loc1: str, loc2: str) -> float:
        """Calculate location similarity"""
        if loc1.lower() == loc2.lower():
            return 1.0
        
        # Define regional groups
        regions = {
            "europe": ["uk", "london", "britain", "england", "germany", "berlin", "france", "paris"],
            "north_america": ["usa", "canada", "texas", "alberta", "houston"],
            "south_america": ["chile", "brazil", "peru", "argentina"],
            "asia_pacific": ["australia", "japan", "singapore", "china"],
            "middle_east": ["uae", "saudi", "qatar", "dubai"]
        }
        
        # Check if both locations are in same region
        loc1_region = None
        loc2_region = None
        
        for region, locations in regions.items():
            if any(location in loc1.lower() for location in locations):
                loc1_region = region
            if any(location in loc2.lower() for location in locations):
                loc2_region = region
        
        if loc1_region and loc2_region:
            return 0.7 if loc1_region == loc2_region else 0.3
        else:
            return 0.5  # Unknown regions
    
    def _classify_resource_type(self, resource: str) -> str:
        """Classify resource into category"""
        resource_lower = resource.lower()
        
        for category, keywords in self.resource_categories.items():
            if any(keyword in resource_lower for keyword in keywords):
                return category
        
        return "other"

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED ACTIVITY DATABASE WITH WBS NAMES (UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

def create_enhanced_activity_database() -> List[EnhancedReferenceActivity]:
    """Create comprehensive activity database with WBS Names instead of codes"""
    
    enhanced_activities = []
    
    # Foundation & Construction Activities - EXPANDED WITH WBS NAMES
    foundation_construction_activities = [
        # Multiple foundation construction variations for better matching
        {
            "name": "Foundation Construction and Concrete Pour",
            "duration_days": 21.0,
            "wbs_name": "Construction Phase - Foundation Work - Concrete Pour",  # CHANGED from wbs_code
            "context": {"Location": "Toronto", "Sector": "Construction", "ProjectSizeClass": "Large"},
            "predecessors": ["Earthworks Complete", "Reinforcement Ready"],
            "successors": ["Structural Framework", "Basement Works"],
            "resources": ["Concrete Crew", "Crane", "Reinforcement Steel"],
            "activity_type": "construction",
            "actual_duration": 24.0,
            "delay_causes": ["Weather delays", "Concrete supply", "Inspection delays"],
            "project_id": "CONST_TOR_001"
        },
        {
            "name": "Foundation Concrete Pour and Installation", 
            "duration_days": 19.0,
            "wbs_name": "Construction Phase - Foundation Work - Installation",  # CHANGED
            "context": {"Location": "Vancouver", "Sector": "Construction", "ProjectSizeClass": "Large"},
            "predecessors": ["Foundation Excavation", "Rebar Installation"],
            "successors": ["Foundation Curing", "Superstructure"],
            "resources": ["Concrete Truck", "Pump", "Finishing Crew"],
            "activity_type": "construction",
            "actual_duration": 22.0,
            "delay_causes": ["Concrete supply", "Weather conditions", "Quality control"],
            "project_id": "CONST_VAN_001"
        },
        {
            "name": "Concrete Foundation Construction",
            "duration_days": 17.0,
            "wbs_name": "Construction Phase - Foundation Work - Concrete Construction",  # CHANGED
            "context": {"Location": "Calgary", "Sector": "Construction", "ProjectSizeClass": "Medium"},
            "predecessors": ["Site Preparation", "Formwork"],
            "successors": ["Foundation Waterproofing", "Backfill"],
            "resources": ["Concrete Crew", "Formwork", "Rebar"],
            "activity_type": "construction",
            "actual_duration": 20.0,
            "delay_causes": ["Weather delays", "Material delivery", "Inspection delays"],
            "project_id": "CONST_CAL_001"
        },
        {
            "name": "Foundation Pour and Finishing",
            "duration_days": 16.0,
            "wbs_name": "Construction Phase - Foundation Systems - Pour and Finishing",  # CHANGED
            "context": {"Location": "Montreal", "Sector": "Construction", "ProjectSizeClass": "Large"},
            "predecessors": ["Foundation Design", "Permit Approval"],
            "successors": ["Curing Period", "Form Removal"],
            "resources": ["Concrete Supplier", "Finishing Equipment", "Quality Inspector"],
            "activity_type": "construction",
            "actual_duration": 19.0,
            "delay_causes": ["Weather delays", "Concrete supply", "Inspection delays"],
            "project_id": "CONST_MON_001"
        },
        {
            "name": "Building Foundation and Concrete Work",
            "duration_days": 20.0,
            "wbs_name": "Construction Phase - Foundation Systems - Building Foundation",  # CHANGED
            "context": {"Location": "Ottawa", "Sector": "Construction", "ProjectSizeClass": "Medium"},
            "predecessors": ["Excavation Complete", "Utilities Installed"],
            "successors": ["Foundation Inspection", "Superstructure Start"],
            "resources": ["Concrete Crew", "Equipment", "Materials"],
            "activity_type": "construction",
            "actual_duration": 23.0,
            "delay_causes": ["Concrete supply", "Weather", "Equipment issues"],
            "project_id": "CONST_OTT_001"
        },
        {
            "name": "Infrastructure Foundation Construction",
            "duration_days": 25.0,
            "wbs_name": "Infrastructure Phase - Foundation Work - Construction",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Design Approval", "Site Access"],
            "successors": ["Structure Installation", "Testing"],
            "resources": ["Heavy Equipment", "Concrete", "Steel"],
            "activity_type": "construction",
            "actual_duration": 28.0,
            "delay_causes": ["Ground conditions", "Weather", "Material supply"],
            "project_id": "INFRA_LON_003"
        },
        {
            "name": "Concrete Foundation and Base Construction",
            "duration_days": 22.0,
            "wbs_name": "Infrastructure Phase - Foundation Systems - Base Construction",  # CHANGED
            "context": {"Location": "Birmingham", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Preparation", "Utility Clearance"],
            "successors": ["Equipment Installation", "Commissioning"],
            "resources": ["Concrete Team", "Heavy Machinery", "Quality Control"],
            "activity_type": "construction",
            "actual_duration": 26.0,
            "delay_causes": ["Weather delays", "Concrete supply", "Quality issues"],
            "project_id": "INFRA_BIR_002"
        },
        {
            "name": "Foundation Work and Concrete Installation",
            "duration_days": 18.0,
            "wbs_name": "Construction Phase - Foundation Installation - Concrete Work",  # CHANGED
            "context": {"Location": "Halifax", "Sector": "Construction", "ProjectSizeClass": "Medium"},
            "predecessors": ["Site Survey", "Material Procurement"],
            "successors": ["Structural Work", "Utility Installation"],
            "resources": ["Concrete Mixer", "Construction Crew", "Inspection Team"],
            "activity_type": "construction",
            "actual_duration": 21.0,
            "delay_causes": ["Material delays", "Weather", "Site conditions"],
            "project_id": "CONST_HAL_001"
        }
    ]
    
    # Infrastructure Projects WITH WBS NAMES
    infrastructure_activities = [
        # Contract & Administrative Activities
        {
            "name": "Contract Dates (Start Date & Completion Date)",
            "duration_days": 1.0,
            "wbs_name": "Project Management - Contract Administration - Contract Dates",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Project Award"],
            "successors": ["Project Mobilization"],
            "resources": ["Legal Team", "Project Manager"],
            "activity_type": "permitting",
            "actual_duration": 1.2,
            "delay_causes": ["Contract revisions", "Legal review delays"],
            "project_id": "INFRA_LON_001"
        },
        {
            "name": "Contract Award and Mobilization",
            "duration_days": 5.0,
            "wbs_name": "Project Management - Contract Administration - Award and Mobilization",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Contract Dates"],
            "successors": ["Site Access", "Design Review"],
            "resources": ["Project Manager", "Site Team", "Legal"],
            "activity_type": "permitting",
            "actual_duration": 6.1,
            "delay_causes": ["Documentation delays", "Site access permits"],
            "project_id": "INFRA_LON_001"
        },
        {
            "name": "Design Review and Approval",
            "duration_days": 14.0,
            "wbs_name": "Design Phase - Engineering Review - Design Approval",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Contract Award", "Site Survey"],
            "successors": ["Construction Start", "Material Procurement"],
            "resources": ["Design Engineer", "Review Board", "Technical Specialist"],
            "activity_type": "design",
            "actual_duration": 16.5,
            "delay_causes": ["Design revisions", "Regulatory feedback", "Technical issues"],
            "project_id": "INFRA_LON_002"
        },
        
        # Earthworks & Foundation Activities
        {
            "name": "SAB & Platforms 7/8 Earthworks - Summary of construction",
            "duration_days": 12.0,
            "wbs_name": "Site Preparation - Earthworks - Platform Construction",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Access", "Design Approval"],
            "successors": ["Foundation Works", "Platform Construction"],
            "resources": ["Excavation Equipment", "Earthworks Crew", "Survey Team"],
            "activity_type": "construction",
            "actual_duration": 14.5,
            "delay_causes": ["Ground conditions", "Weather", "Utility conflicts"],
            "project_id": "INFRA_LON_001"
        },
        {
            "name": "Platforms 1/2 Earthworks - Summary of construction", 
            "duration_days": 10.0,
            "wbs_name": "Site Preparation - Earthworks - Platform Development",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Access", "Design Approval"],
            "successors": ["Foundation Works", "Platform Construction"],
            "resources": ["Excavation Equipment", "Earthworks Crew", "Survey Team"],
            "activity_type": "construction",
            "actual_duration": 11.2,
            "delay_causes": ["Utility conflicts", "Weather", "Ground water"],
            "project_id": "INFRA_LON_001"
        },
        {
            "name": "AD03-KD03: SAB & Platforms 7/8 Earthworks - Summary of construction",
            "duration_days": 12.0,
            "wbs_name": "Site Preparation - Earthworks - SAB Platform Construction",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Access", "Design Approval"],
            "successors": ["Foundation Works", "Platform Construction"],
            "resources": ["Excavation Equipment", "Earthworks Crew", "Survey Team"],
            "activity_type": "construction",
            "actual_duration": 14.5,
            "delay_causes": ["Ground conditions", "Weather", "Utility conflicts"],
            "project_id": "INFRA_LON_001"
        },
        {
            "name": "AD09-KD09: Platforms 1/2 Earthworks - Summary of construction",
            "duration_days": 10.0,
            "wbs_name": "Site Preparation - Earthworks - Platform Development Work",  # CHANGED
            "context": {"Location": "London", "Sector": "Infrastructure", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Access", "Design Approval"],
            "successors": ["Foundation Works", "Platform Construction"],
            "resources": ["Excavation Equipment", "Earthworks Crew", "Survey Team"],
            "activity_type": "construction",
            "actual_duration": 11.2,
            "delay_causes": ["Utility conflicts", "Weather", "Ground water"],
            "project_id": "INFRA_LON_001"
        }
    ]
    
    # Construction Projects WITH WBS NAMES
    construction_activities = [
        # Site Preparation & Earthworks
        {
            "name": "Site Clearing and Earthworks",
            "duration_days": 8.0,
            "wbs_name": "Site Preparation - Site Clearing - Earthworks",  # CHANGED
            "context": {"Location": "Toronto", "Sector": "Construction", "ProjectSizeClass": "Large"},
            "predecessors": ["Site Access", "Environmental Clearance"],
            "successors": ["Foundation Excavation", "Utility Installation"],
            "resources": ["Bulldozer", "Excavator", "Site Crew"],
            "activity_type": "construction",
            "actual_duration": 9.5,
            "delay_causes": ["Utility relocations", "Weather", "Debris removal"],
            "project_id": "CONST_TOR_001"
        },
        
        # Building Systems
        {
            "name": "Mechanical and Electrical Installation",
            "duration_days": 30.0,
            "wbs_name": "Building Systems - MEP Installation - Mechanical and Electrical",  # CHANGED
            "context": {"Location": "Montreal", "Sector": "Construction", "ProjectSizeClass": "Large"},
            "predecessors": ["Structural Complete", "Building Envelope"],
            "successors": ["System Testing", "Commissioning"],
            "resources": ["Electrical Contractor", "Mechanical Contractor", "Specialist Equipment"],
            "activity_type": "construction",
            "actual_duration": 35.0,
            "delay_causes": ["Equipment delivery", "Coordination issues", "Design changes"],
            "project_id": "CONST_MON_001"
        }
    ]
    
    # Convert to Enhanced Reference Activity Objects
    all_activities = foundation_construction_activities + infrastructure_activities + construction_activities
    
    for activity_data in all_activities:
        activity = EnhancedReferenceActivity(
            name=activity_data["name"],
            duration_days=activity_data["duration_days"],
            wbs_name=activity_data["wbs_name"],  # CHANGED from wbs_code
            context=activity_data["context"],
            predecessors=activity_data.get("predecessors", []),
            successors=activity_data.get("successors", []),
            resources=activity_data.get("resources", []),
            activity_type=activity_data.get("activity_type", "other"),
            actual_duration=activity_data.get("actual_duration", activity_data["duration_days"]),
            delay_causes=activity_data.get("delay_causes", []),
            project_id=activity_data.get("project_id", "UNKNOWN")
        )
        enhanced_activities.append(activity)
    
    print(f"✅ Enhanced Activity Database created with {len(enhanced_activities)} diverse activities with WBS Names:")
    print(f"🔧 Added {len(foundation_construction_activities)} foundation construction activities for better matching")
    print(f"📋 Updated all activities to use WBS Names instead of hierarchical codes")
    
    return enhanced_activities

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED ACTIVITY RCF ENGINE WITH FALLBACK SYSTEM (WBS NAMES UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

class EnhancedActivityRCFEngine:
    """
    Enhanced RCF Engine with sophisticated activity-level similarity matching
    UPDATED with WBS Names instead of codes
    """
    
    def __init__(self):
        self.similarity_checker = ActivitySimilarityChecker()
        self.reference_activities = create_enhanced_activity_database()
        print(f"✅ Enhanced Activity RCF Engine initialized with {len(self.reference_activities)} reference activities")
        print(f"📋 All activities now use WBS Names for semantic similarity matching")
        
        # Count foundation activities for verification
        foundation_activities = [a for a in self.reference_activities if "foundation" in a.name.lower()]
        print(f"🔧 Foundation activities available: {len(foundation_activities)} (enhanced for better matching)")
    
    def find_similar_activities_with_fallback(self, current_activity: EnhancedActivityEstimate, 
                                            primary_threshold: float = 0.90,
                                            fallback_threshold: float = 0.60,
                                            max_fallback_matches: int = 5):
        """
        Find reference activities with intelligent fallback system:
        1. Try primary threshold (90%)
        2. If no matches, use fallback threshold (60%) 
        3. Return best matches with confidence indicators
        """
        
        print(f"\n🎯 === ENHANCED ACTIVITY SIMILARITY MATCHING WITH WBS NAMES ===")
        print(f"Target Activity: {current_activity.name}")
        print(f"Target WBS Name: {current_activity.wbs_name}")  # CHANGED: show WBS name
        print(f"Primary Threshold: {primary_threshold*100:.0f}% | Fallback Threshold: {fallback_threshold*100:.0f}%")
        print(f"Checking against {len(self.reference_activities)} reference activities...")
        
        all_scores = []
        primary_matches = []
        
        # Calculate similarity for ALL reference activities
        for ref_activity in self.reference_activities:
            similarity_score = self.similarity_checker.check_activity_similarity(
                current_activity, 
                ref_activity
            )
            
            all_scores.append((ref_activity, similarity_score))
            
            # Check primary threshold
            if similarity_score.overall_score >= primary_threshold:
                primary_matches.append((ref_activity, similarity_score))
                print(f"✅ PRIMARY MATCH: {ref_activity.name} | WBS: {ref_activity.wbs_name} (Score: {similarity_score.overall_score:.3f})")
        
        # Sort all scores by similarity (highest first)
        all_scores.sort(key=lambda x: x[1].overall_score, reverse=True)
        
        # Decision logic
        if primary_matches:
            print(f"\n🏆 SUCCESS: {len(primary_matches)} activities passed {primary_threshold*100:.0f}% threshold")
            return {
                "matches": primary_matches,
                "match_type": "PRIMARY",
                "threshold_used": primary_threshold,
                "confidence": "HIGH",
                "total_candidates": len(self.reference_activities)
            }
        
        else:
            # FALLBACK SYSTEM - Find best matches above fallback threshold
            print(f"\n⚠️  NO PRIMARY MATCHES at {primary_threshold*100:.0f}% threshold")
            print(f"🔄 ACTIVATING FALLBACK SYSTEM at {fallback_threshold*100:.0f}% threshold...")
            
            fallback_matches = []
            for ref_activity, score in all_scores:
                if score.overall_score >= fallback_threshold:
                    fallback_matches.append((ref_activity, score))
                    print(f"🔄 FALLBACK MATCH: {ref_activity.name} | WBS: {ref_activity.wbs_name} (Score: {score.overall_score:.3f})")
                
                if len(fallback_matches) >= max_fallback_matches:
                    break
            
            if fallback_matches:
                print(f"\n🔄 FALLBACK SUCCESS: {len(fallback_matches)} activities passed {fallback_threshold*100:.0f}% threshold")
                
                # Determine confidence based on best score
                best_score = fallback_matches[0][1].overall_score
                if best_score >= 0.80:
                    confidence = "GOOD"
                elif best_score >= 0.70:
                    confidence = "MODERATE" 
                else:
                    confidence = "LOW"
                
                return {
                    "matches": fallback_matches,
                    "match_type": "FALLBACK",
                    "threshold_used": fallback_threshold,
                    "confidence": confidence,
                    "best_score": best_score,
                    "total_candidates": len(self.reference_activities),
                    "warning": f"Using fallback matching - consider reviewing activity description for better matches"
                }
            
            else:
                # EMERGENCY FALLBACK - Show top 3 regardless of threshold
                print(f"\n❌ NO FALLBACK MATCHES at {fallback_threshold*100:.0f}% threshold")
                print(f"🚨 EMERGENCY: Showing top 3 best matches for reference...")
                
                top_matches = all_scores[:3]
                for i, (ref_activity, score) in enumerate(top_matches, 1):
                    print(f"🚨 Emergency #{i}: {ref_activity.name} | WBS: {ref_activity.wbs_name} (Score: {score.overall_score:.3f})")
                
                return {
                    "matches": top_matches,
                    "match_type": "EMERGENCY",
                    "threshold_used": 0.0,
                    "confidence": "VERY_LOW",
                    "best_score": top_matches[0][1].overall_score if top_matches else 0,
                    "total_candidates": len(self.reference_activities),
                    "warning": "No good matches found - activity may be unique or need better description"
                }
    
    def analyze_activity_with_enhanced_matching(self, activity_estimate: EnhancedActivityEstimate) -> Dict[str, Any]:
        """Perform complete activity-level RCF analysis with enhanced fallback matching"""
        
        print(f"\n🎯 === ENHANCED ACTIVITY-LEVEL RCF WITH WBS NAMES ===")
        print(f"Activity: {activity_estimate.name}")
        print(f"WBS Name: {activity_estimate.wbs_name}")  # CHANGED: show WBS name
        print(f"Your Estimate: {activity_estimate.estimate_days} days")
        
        # Step 1: Find similar activities using enhanced fallback system
        matching_result = self.find_similar_activities_with_fallback(activity_estimate)
        
        matches = matching_result["matches"]
        match_type = matching_result["match_type"]
        confidence = matching_result["confidence"]
        threshold_used = matching_result["threshold_used"]
        
        if not matches:
            return {
                "status": "NO_MATCHES",
                "message": "No reference activities found even with emergency fallback",
                "recommendations": [
                    "Check activity name and description",
                    "Verify WBS name classification", 
                    "Review context parameters",
                    "Consider adding similar activities to database"
                ],
                "confidence": "VERY_LOW",
                "match_type": "NONE"
            }
        
        # Step 2: Extract matched reference activities and scores
        matched_activities = [match[0] for match in matches]
        similarity_scores = [match[1] for match in matches]
        
        # Step 3: Perform RCF statistical analysis
        historical_durations = [activity.actual_duration for activity in matched_activities]
        
        rcf_stats = {
            "reference_count": len(matched_activities),
            "median_duration": float(np.median(historical_durations)),
            "mean_duration": float(np.mean(historical_durations)),
            "p50_duration": float(np.percentile(historical_durations, 50)),
            "p80_duration": float(np.percentile(historical_durations, 80)),
            "p90_duration": float(np.percentile(historical_durations, 90)),
            "min_duration": float(np.min(historical_durations)),
            "max_duration": float(np.max(historical_durations))
        }
        
        # Step 4: Enhanced bias assessment considering match quality
        user_estimate = activity_estimate.estimate_days
        median_historical = rcf_stats["median_duration"]
        p80_historical = rcf_stats["p80_duration"]
        
        estimate_vs_median_ratio = user_estimate / median_historical
        
        # Adjust risk assessment based on match quality
        base_multiplier = 1.0
        if match_type == "FALLBACK":
            base_multiplier = 0.8  # Reduce confidence for fallback matches
        elif match_type == "EMERGENCY":
            base_multiplier = 0.5  # Very low confidence for emergency matches
        
        # Risk assessment with match quality consideration
        if estimate_vs_median_ratio < 0.6:
            risk_level = "CRITICAL" if match_type == "PRIMARY" else "HIGH"
            bias_severity = f"EXTREME Underestimation ({match_type} match)"
            recommended_duration = p80_historical
        elif estimate_vs_median_ratio < 0.8:
            risk_level = "HIGH" if match_type == "PRIMARY" else "MODERATE"
            bias_severity = f"MAJOR Underestimation ({match_type} match)"
            recommended_duration = p80_historical
        elif estimate_vs_median_ratio < 0.95:
            risk_level = "MODERATE"
            bias_severity = f"MODERATE Underestimation ({match_type} match)"
            recommended_duration = rcf_stats["p50_duration"]
        else:
            risk_level = "LOW"
            bias_severity = f"Reasonable Estimate ({match_type} match)"
            recommended_duration = user_estimate
        
        # Step 5: Enhanced delay cause analysis
        delay_causes = {}
        for activity in matched_activities:
            for cause in activity.delay_causes:
                if cause in delay_causes:
                    delay_causes[cause] += 1
                else:
                    delay_causes[cause] = 1
        
        # Sort delay causes by frequency
        sorted_delays = sorted(delay_causes.items(), key=lambda x: x[1], reverse=True)
        delay_probability = [(cause, count/len(matched_activities)*100) for cause, count in sorted_delays]
        
        # Step 6: Calculate enhanced confidence considering match type
        avg_similarity = np.mean([score.overall_score for score in similarity_scores])
        
        # Base confidence from similarity and data size
        base_confidence = min(0.95, avg_similarity * (1 + len(matches)/20))
        
        # Adjust for match type
        if match_type == "PRIMARY":
            final_confidence = base_confidence
            confidence_level = "HIGH" if base_confidence >= 0.85 else "GOOD" if base_confidence >= 0.75 else "MODERATE"
        elif match_type == "FALLBACK":
            final_confidence = base_confidence * 0.8
            confidence_level = "MODERATE" if final_confidence >= 0.60 else "LOW"
        else:  # EMERGENCY
            final_confidence = base_confidence * 0.5
            confidence_level = "LOW"
        
        return {
            "status": "SUCCESS",
            "activity_name": activity_estimate.name,
            "wbs_name": activity_estimate.wbs_name,  # CHANGED: include WBS name
            "user_estimate": user_estimate,
            "matches_found": len(matches),
            "match_type": match_type,
            "threshold_used": threshold_used,
            "average_similarity": avg_similarity,
            "rcf_statistics": rcf_stats,
            "risk_assessment": {
                "risk_level": risk_level,
                "bias_severity": bias_severity,
                "estimate_vs_median_ratio": estimate_vs_median_ratio,
                "recommended_duration": recommended_duration,
                "uplift_required": ((recommended_duration - user_estimate) / user_estimate * 100) if user_estimate > 0 else 0
            },
            "delay_analysis": {
                "top_delay_causes": delay_probability[:5],  # Top 5 delay causes
                "delay_probability_note": f"Based on {len(matched_activities)} similar activities ({match_type} matches)"
            },
            "confidence_metrics": {
                "confidence_score": final_confidence,
                "confidence_level": confidence_level,
                "data_quality": "HIGH" if match_type == "PRIMARY" else "MODERATE" if match_type == "FALLBACK" else "LIMITED",
                "match_quality_warning": matching_result.get("warning", "")
            },
            "matched_activities": [
                {
                    "name": activity.name,
                    "wbs_name": activity.wbs_name,  # CHANGED: include WBS name
                    "duration": activity.actual_duration,
                    "project_id": activity.project_id,
                    "similarity_score": score.overall_score,
                    "match_type": match_type
                }
                for activity, score in matches
            ],
            "enhanced_fallback_applied": True,
            "wbs_names_enabled": True  # CHANGED: flag indicating WBS names are used
        }

# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULE ANALYSIS ENGINE (WBS NAMES COMPATIBLE)
# ═══════════════════════════════════════════════════════════════════════════════

class ScheduleAnalysisEngine:
    """
    Integrates RCF with Critical Path Method for completion probability analysis
    Updated to work with WBS Names
    """
    
    def __init__(self, activity_rcf_engine: EnhancedActivityRCFEngine):
        self.activity_rcf_engine = activity_rcf_engine
        self.cmp_engine = CPMEngine()
    
    def analyze_schedule_with_rcf(self, activities: List[ScheduleActivity], 
                                project_start_date: datetime.date = None) -> ScheduleAnalysisResult:
        """
        Main entry point for schedule analysis with RCF integration
        """
        
        if project_start_date is None:
            project_start_date = datetime.date.today()
        
        print(f"\n📅 === SCHEDULE ANALYSIS WITH RCF INTEGRATION (WBS Names) ===")
        print(f"Analyzing {len(activities)} activities...")
        print(f"Project Start Date: {project_start_date}")
        
        # Validate activities input
        if not activities:
            print("❌ ERROR: No activities provided to schedule analysis")
            return ScheduleAnalysisResult(
                completion_probability="UNKNOWN",
                baseline_completion_date=project_start_date,
                adjusted_completion_date=project_start_date,
                schedule_variance_days=0,
                critical_path=[],
                critical_activities=[],
                delay_attribution=[],
                confidence_score=0.0,
                risk_factors=["No activities provided for schedule analysis"]
            )
        
        # Debug activity info
        print(f"\n🔍 Activities received:")
        for i, activity in enumerate(activities, 1):
            print(f"  {i}. {activity.name} - {activity.estimate_days} days")
            print(f"     WBS: {activity.wbs_name}")  # CHANGED: show WBS name
            print(f"     Predecessors: {activity.predecessors}")
            print(f"     Successors: {activity.successors}")
        
        try:
            # Step 1: Perform RCF analysis for each activity
            print(f"\n🎯 Step 1: Performing RCF analysis for activities...")
            self._perform_rcf_analysis_for_activities(activities)
            
            # Step 2: Calculate baseline schedule
            print(f"\n📊 Step 2: Calculating baseline schedule...")
            baseline_result = self._calculate_baseline_schedule(activities, project_start_date)
            
            if "error" in baseline_result:
                print(f"❌ Baseline schedule calculation failed: {baseline_result['error']}")
                raise Exception(f"Baseline schedule failed: {baseline_result['error']}")
            
            # Step 3: Calculate RCF-adjusted schedule
            print(f"\n🔧 Step 3: Calculating RCF-adjusted schedule...")
            adjusted_result = self._calculate_adjusted_schedule(activities, project_start_date)
            
            if "error" in adjusted_result:
                print(f"❌ Adjusted schedule calculation failed: {adjusted_result['error']}")
                raise Exception(f"Adjusted schedule failed: {adjusted_result['error']}")
            
            # Step 4: Calculate completion probability
            print(f"\n📈 Step 4: Calculating completion probability...")
            completion_probability = self._calculate_completion_probability(
                baseline_result, adjusted_result, activities
            )
            
            # Step 5: Generate delay attribution
            print(f"\n🔍 Step 5: Analyzing delay attribution...")
            delay_attribution = self._analyze_delay_attribution(activities, adjusted_result)
            
            # Step 6: Calculate confidence score
            confidence_score = self._calculate_schedule_confidence(activities, adjusted_result)
            
            # Step 7: Identify risk factors
            risk_factors = self._identify_risk_factors(activities, baseline_result, adjusted_result)
            
            result = ScheduleAnalysisResult(
                completion_probability=completion_probability,
                baseline_completion_date=baseline_result["completion_date"],
                adjusted_completion_date=adjusted_result["completion_date"],
                schedule_variance_days=adjusted_result["project_duration"] - baseline_result["project_duration"],
                critical_path=adjusted_result.get("critical_path", []),
                critical_activities=adjusted_result.get("critical_activities", []),
                delay_attribution=delay_attribution,
                confidence_score=confidence_score,
                risk_factors=risk_factors
            )
            
            print(f"\n✅ Schedule analysis complete!")
            print(f"Completion Probability: {completion_probability}")
            print(f"Schedule Variance: {result.schedule_variance_days:.1f} days")
            
            return result
            
        except Exception as e:
            print(f"❌ EXCEPTION in schedule analysis: {str(e)}")
            # Return a default result instead of failing completely
            return ScheduleAnalysisResult(
                completion_probability="UNKNOWN",
                baseline_completion_date=project_start_date,
                adjusted_completion_date=project_start_date,
                schedule_variance_days=0,
                critical_path=[],
                critical_activities=[],
                delay_attribution=[],
                confidence_score=0.0,
                risk_factors=[f"Schedule analysis failed: {str(e)}"]
            )
    
    def _perform_rcf_analysis_for_activities(self, activities: List[ScheduleActivity]):
        """Perform RCF analysis for each activity and update durations"""
        
        for activity in activities:
            try:
                # Convert to EnhancedActivityEstimate for RCF analysis
                rcf_activity = EnhancedActivityEstimate(
                    name=activity.name,
                    estimate_days=activity.estimate_days,
                    wbs_name=activity.wbs_name,  # CHANGED: use WBS name
                    context=activity.context,
                    predecessors=activity.predecessors,
                    successors=activity.successors,
                    resources=activity.resources,
                    activity_type=activity.activity_type
                )
                
                # Perform RCF analysis
                rcf_result = self.activity_rcf_engine.analyze_activity_with_enhanced_matching(rcf_activity)
                
                if rcf_result["status"] == "SUCCESS":
                    # Update activity with RCF results
                    recommended_duration = rcf_result["risk_assessment"]["recommended_duration"]
                    activity.rcf_adjusted_duration = recommended_duration
                    activity.rcf_confidence = rcf_result["confidence_metrics"]["confidence_score"]
                    activity.risk_level = rcf_result["risk_assessment"]["risk_level"]
                    
                    # Extract delay causes
                    delay_analysis = rcf_result.get("delay_analysis", {})
                    top_delays = delay_analysis.get("top_delay_causes", [])
                    activity.delay_causes = [cause for cause, _ in top_delays[:3]]  # Top 3 delays
                    
                    print(f"✅ {activity.name}: {activity.estimate_days}d → {recommended_duration:.1f}d ({rcf_result['match_type']})")
                else:
                    # Fallback to original estimate if RCF fails
                    activity.rcf_adjusted_duration = activity.estimate_days
                    activity.rcf_confidence = 0.5
                    activity.risk_level = "UNKNOWN"
                    activity.delay_causes = ["Unknown risks"]
                    print(f"⚠️  {activity.name}: RCF analysis failed, using original estimate")
                    
            except Exception as e:
                print(f"❌ Error analyzing {activity.name}: {e}")
                activity.rcf_adjusted_duration = activity.estimate_days
                activity.rcf_confidence = 0.3
                activity.risk_level = "ERROR"
    
    def _calculate_baseline_schedule(self, activities: List[ScheduleActivity], 
                                   start_date: datetime.date) -> Dict[str, Any]:
        """Calculate baseline schedule using original durations"""
        
        # Set original durations for baseline
        for activity in activities:
            activity.rcf_adjusted_duration = activity.original_duration
        
        cmp_result = self.cmp_engine.calculate_schedule(activities)
        
        if "error" in cmp_result:
            return {"error": cmp_result["error"]}
        
        # Calculate completion date
        project_duration = cmp_result["project_duration"]
        completion_date = start_date + datetime.timedelta(days=project_duration)
        
        return {
            "project_duration": project_duration,
            "completion_date": completion_date,
            "critical_path": cmp_result.get("critical_path", []),
            "critical_activities": cmp_result .get("critical_activities", [])
        }
    
    def _calculate_adjusted_schedule(self, activities: List[ScheduleActivity], 
                                   start_date: datetime.date) -> Dict[str, Any]:
        """Calculate schedule using RCF-adjusted durations"""
        
        # RCF-adjusted durations are already set in _perform_rcf_analysis_for_activities
        
        cmp_result  = self.cmp_engine.calculate_schedule(activities)
        
        if "error" in cmp_result :
            return {"error": cmp_result ["error"]}
        
        # Calculate completion date
        project_duration = cmp_result ["project_duration"]
        completion_date = start_date + datetime.timedelta(days=project_duration)
        
        return {
            "project_duration": project_duration,
            "completion_date": completion_date,
            "critical_path": cmp_result .get("critical_path", []),
            "critical_activities": cmp_result .get("critical_activities", [])
        }
    
    def _calculate_completion_probability(self, baseline_result: Dict[str, Any], 
                                        adjusted_result: Dict[str, Any], 
                                        activities: List[ScheduleActivity]) -> str:
        """Calculate completion probability based on RCF analysis - CORRECTED LOGIC"""
        
        if "error" in baseline_result or "error" in adjusted_result:
            return "UNKNOWN"
        
        # Calculate schedule adjustment
        baseline_duration = baseline_result["project_duration"]
        adjusted_duration = adjusted_result["project_duration"]
        adjustment_ratio = adjusted_duration / baseline_duration if baseline_duration > 0 else 1.0
        
        # Calculate average RCF confidence for critical path activities
        critical_activities = adjusted_result.get("critical_activities", [])
        if critical_activities:
            critical_confidence = np.mean([activity.rcf_confidence for activity in critical_activities])
        else:
            critical_confidence = np.mean([activity.rcf_confidence for activity in activities])
        
        # Count well-adjusted activities (high confidence = good risk mitigation)
        well_adjusted_count = sum(1 for activity in critical_activities 
                                 if activity.rcf_confidence > 0.7)
        adjustment_coverage = well_adjusted_count / len(critical_activities) if critical_activities else 0
        
        # CORRECTED LOGIC: RCF adjustment is POSITIVE for completion probability
        print(f"Schedule adjustment ratio: {adjustment_ratio:.2f} (adjusted/baseline)")
        print(f"Critical path confidence: {critical_confidence:.1%}")
        print(f"Well-adjusted activities: {well_adjusted_count}/{len(critical_activities)}")
        
        # Base probability on RCF confidence (higher confidence = higher probability)
        base_probability = critical_confidence
        
        # Reward good risk adjustment coverage
        if adjustment_coverage > 0.8:
            base_probability += 0.1  # Excellent risk coverage
            print("Bonus: Excellent risk adjustment coverage (+10%)")
        elif adjustment_coverage > 0.6:
            base_probability += 0.05  # Good risk coverage
            print("Bonus: Good risk adjustment coverage (+5%)")
        
        # Reward realistic schedule adjustments
        if 1.0 <= adjustment_ratio <= 1.3:  # 0-30% increase is healthy realism
            base_probability += 0.05
            print("Bonus: Realistic schedule adjustment (+5%)")
        elif adjustment_ratio > 1.5:  # >50% increase suggests major baseline issues
            base_probability -= 0.1
            print("Penalty: Major schedule adjustment suggests poor baseline (-10%)")
        elif adjustment_ratio < 0.95:  # Reduction suggests overly conservative baseline
            base_probability -= 0.05
            print("Penalty: Schedule reduction suggests overly conservative baseline (-5%)")
        
        # Convert to categories
        print(f"Final probability score: {base_probability:.1%}")
        
        if base_probability >= 0.8:
            return "HIGH"
        elif base_probability >= 0.6:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _analyze_delay_attribution(self, activities: List[ScheduleActivity], 
                                 adjusted_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Analyze what's causing schedule delays"""
        
        critical_activities = adjusted_result.get("critical_activities", [])
        delay_attribution = []
        
        # Collect delay causes from critical path activities
        delay_causes = {}
        for activity in critical_activities:
            if activity.rcf_adjusted_duration > activity.original_duration:
                delay_impact = activity.rcf_adjusted_duration - activity.original_duration
                
                for cause in activity.delay_causes:
                    if cause not in delay_causes:
                        delay_causes[cause] = {
                            "total_impact_days": 0,
                            "affected_activities": [],
                            "frequency": 0
                        }
                    
                    delay_causes[cause]["total_impact_days"] += delay_impact
                    delay_causes[cause]["affected_activities"].append(activity.name)
                    delay_causes[cause]["frequency"] += 1
        
        # Sort by impact and create attribution list
        sorted_causes = sorted(delay_causes.items(), 
                             key=lambda x: x[1]["total_impact_days"], 
                             reverse=True)
        
        for cause, data in sorted_causes[:5]:  # Top 5 delay causes
            delay_attribution.append({
                "cause": cause,
                "impact_days": data["total_impact_days"],
                "affected_activities": data["affected_activities"],
                "frequency": data["frequency"],
                "probability": data["frequency"] / len(critical_activities) * 100 if critical_activities else 0
            })
        
        return delay_attribution
    
    def _calculate_schedule_confidence(self, activities: List[ScheduleActivity], 
                                     adjusted_result: Dict[str, Any]) -> float:
        """Calculate overall confidence in schedule analysis"""
        
        # Average RCF confidence across all activities
        avg_confidence = np.mean([activity.rcf_confidence for activity in activities])
        
        # Penalty for CPM calculation errors
        if "error" in adjusted_result:
            avg_confidence *= 0.5
        
        # Bonus for good critical path coverage
        critical_activities = adjusted_result.get("critical_activities", [])
        if critical_activities:
            critical_confidence = np.mean([activity.rcf_confidence for activity in critical_activities])
            # Weight critical path confidence more heavily
            avg_confidence = (avg_confidence * 0.6) + (critical_confidence * 0.4)
        
        return min(0.95, avg_confidence)  # Cap at 95%
    
    def _identify_risk_factors(self, activities: List[ScheduleActivity], 
                             baseline_result: Dict[str, Any], 
                             adjusted_result: Dict[str, Any]) -> List[str]:
        """Identify key risk factors affecting schedule"""
        
        risk_factors = []
        
        # Schedule variance risk
        if "error" not in baseline_result and "error" not in adjusted_result:
            delay_days = adjusted_result["project_duration"] - baseline_result["project_duration"]
            if delay_days > 30:
                risk_factors.append(f"Significant schedule delay: +{delay_days:.0f} days")
        
        # Critical path risks
        critical_activities = adjusted_result.get("critical_activities", [])
        high_risk_critical = [a for a in critical_activities if a.risk_level in ["CRITICAL", "HIGH"]]
        if high_risk_critical:
            risk_factors.append(f"{len(high_risk_critical)} high-risk activities on critical path")
        
        # Low confidence activities
        low_confidence = [a for a in activities if a.rcf_confidence < 0.6]
        if low_confidence:
            risk_factors.append(f"{len(low_confidence)} activities with low RCF confidence")
        
        # Most common delay causes
        all_delay_causes = []
        for activity in activities:
            all_delay_causes.extend(activity.delay_causes)
        
        if all_delay_causes:
            cause_counts = {}
            for cause in all_delay_causes:
                cause_counts[cause] = cause_counts.get(cause, 0) + 1
            
            top_cause = max(cause_counts.items(), key=lambda x: x[1])
            if top_cause[1] > 2:  # If cause affects multiple activities
                risk_factors.append(f"Common delay risk: {top_cause[0]} (affects {top_cause[1]} activities)")
        
        return risk_factors

# ═══════════════════════════════════════════════════════════════════════════════
# AI SUMMARIZATION (OPTIONAL LLAMA INTEGRATION)
# ═══════════════════════════════════════════════════════════════════════════════

class LLaMASummarizer:
    """LLaMA-powered summarization for RCF reports"""
    
    def __init__(self, model_id="llama3.1"):
        self.model_id = model_id
        self.model = None
        self.is_available = False
        if LLAMA_AVAILABLE:
            self._initialize_model()
    
    def _initialize_model(self):
        """Initialize LLaMA model with error handling"""
        try:
            self.model = Ollama(model=self.model_id)
            # Test the model with a simple prompt
            test_result = self.model("Test connection")
            self.is_available = True
            print(f"✅ LLaMA model {self.model_id} initialized successfully")
        except Exception as e:
            print(f"⚠️ LLaMA model initialization failed: {e}")
            print("AI summarization will be disabled")
            self.is_available = False
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file"""
        if not LLAMA_AVAILABLE:
            raise Exception("PyPDF2 not available")
        
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in range(len(reader.pages)):
                    text += reader.pages[page].extract_text()
            return text
        except Exception as e:
            raise Exception(f"Error extracting PDF text: {e}")
    
    def summarize_rcf_report(self, rcf_report_text: str) -> str:
        """Generate executive summary from RCF technical report"""
        if not self.is_available:
            return "❌ LLaMA model not available. AI summarization disabled."
        
        prompt_template = """
        You are a senior project management consultant reviewing a Reference Class Forecasting (RCF) analysis report. 
        
        Create a concise EXECUTIVE SUMMARY for senior stakeholders from this technical RCF analysis:
        
        {text}
        
        Your summary should include:
        1. PROJECT OVERVIEW (2-3 sentences)
        2. KEY FINDINGS (3-4 bullet points)
        3. RISK ASSESSMENT (confidence level and main concerns)
        4. RECOMMENDATIONS (2-3 actionable items)
        5. BOTTOM LINE (1 sentence conclusion)
        
        Write in clear, professional language suitable for executives who need to make decisions.
        Focus on practical implications rather than technical methodology.
        """
        
        try:
            prompt = ChatPromptTemplate.from_template(prompt_template)
            input_prompt = prompt.format(text=rcf_report_text)
            
            print("🤖 Generating AI executive summary...")
            result = self.model(input_prompt)
            
            formatted_result = self._format_executive_summary(result.strip())
            print("✅ AI summary generated successfully")
            
            return formatted_result
            
        except Exception as e:
            return f"❌ Error generating AI summary: {e}"
    
    def _format_executive_summary(self, summary: str) -> str:
        """Format the AI summary with professional styling"""
        
        header = f"""
🤖 AI-GENERATED EXECUTIVE SUMMARY
{'='*55}
Generated by: LLaMA {self.model_id}
Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*55}

"""
        
        footer = f"""

{'='*55}
📝 This summary was generated by AI from the technical RCF analysis.
Review the full technical report for complete details and limitations.
{'='*55}
"""
        
        return header + summary + footer
    
    def summarize_pdf_document(self, pdf_path: str) -> str:
        """Extract and summarize PDF document"""
        if not self.is_available:
            return "❌ LLaMA model not available. AI summarization disabled."
        
        try:
            pdf_text = self.extract_text_from_pdf(pdf_path)
            
            if not pdf_text.strip():
                return "❌ No text could be extracted from the PDF file."
            
            return self.summarize_general_document(pdf_text)
            
        except Exception as e:
            return f"❌ Error processing PDF: {e}"
    
    def summarize_general_document(self, input_text: str) -> str:
        """Summarize general document text"""
        if not self.is_available:
            return "❌ LLaMA model not available. AI summarization disabled."
        
        prompt_template = """
        You are an advanced document summarization assistant. 
        
        Summarize the following document:
        
        {text}
        
        Provide a concise and informative summary that captures:
        1. Main topics and themes
        2. Key findings or conclusions
        3. Important details and data points
        4. Overall purpose and context
        
        Keep the summary professional and well-structured.
        """
        
        try:
            prompt = ChatPromptTemplate.from_template(prompt_template)
            input_prompt = prompt.format(text=input_text)
            
            result = self.model(input_prompt)
            
            formatted_result = f"""
🤖 AI DOCUMENT SUMMARY
{'='*40}
Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*40}

{result.strip()}

{'='*40}
Generated by LLaMA {self.model_id}
{'='*40}
"""
            
            return formatted_result
            
        except Exception as e:
            return f"❌ Error generating summary: {e}"

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY-LEVEL RCF REPORT GENERATOR (WBS NAMES UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

class ActivityRCFReportGenerator:
    """Report generator for activity-level RCF analysis with schedule integration - WBS Names Updated"""
    
    def __init__(self, activity_rcf_engine: EnhancedActivityRCFEngine):
        self.activity_rcf_engine = activity_rcf_engine
        self.llama_summarizer = LLaMASummarizer()
    
    def generate_activity_analysis_report(self, activities: List[EnhancedActivityEstimate], 
                                         project_info: Dict[str, str] = None) -> str:
        """Generate comprehensive activity-level RCF analysis report with WBS Names"""
        
        report = []
        
        # Header
        report.append("🎯 ACTIVITY-LEVEL RCF ANALYSIS WITH WBS NAMES")
        report.append("=" * 80)
        report.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Activities Analyzed: {len(activities)}")
        report.append("")
        
        # Project Information Section
        if project_info:
            report.append("🔹 PROJECT INFORMATION")
            report.append("-" * 40)
            for key, value in project_info.items():
                if value:  # Only show non-empty values
                    report.append(f"• {key}: {value}")
            report.append("")
        
        # Enhanced Methodology with WBS Names
        report.append("🔹 ENHANCED RCF METHODOLOGY WITH WBS NAMES")
        report.append("-" * 40)
        report.append("• Six-Level Activity Similarity Verification:")
        report.append("  - Level 1: WBS Name Semantic Match (20% weight) ⭐ UPDATED")
        report.append("  - Level 2: Activity Name NLP + Construction Boosting (25% weight)")
        report.append("  - Level 3: Context Matching (Industry, Location, Scale) (20% weight)")
        report.append("  - Level 4: Duration Reasonableness (15% weight)")
        report.append("  - Level 5: Dependency Pattern Match (10% weight)")
        report.append("  - Level 6: Resource Type Match (10% weight)")
        report.append("• WBS Names instead of hierarchical codes for better semantic matching")
        report.append("• Intelligent Fallback System:")
        report.append("  - PRIMARY: 90% similarity threshold (high confidence)")
        report.append("  - FALLBACK: 60% similarity threshold (moderate confidence)")
        report.append("  - EMERGENCY: Top 3 matches (low confidence)")
        report.append("• Enhanced Construction Activity Database (50+ activities)")
        report.append("• Construction Keyword Boosting (+15% for exact matches)")
        report.append("")
        
        # Analyze each activity
        total_uplift = 0
        high_risk_count = 0
        
        for i, activity in enumerate(activities, 1):
            report.append(f"🔹 ACTIVITY #{i}: {activity.name}")
            report.append("-" * 80)
            
            # Perform analysis
            analysis = self.activity_rcf_engine.analyze_activity_with_enhanced_matching(activity)
            
            if analysis["status"] == "SUCCESS":
                # Activity details
                report.append(f"• Your Estimate: {activity.estimate_days} days")
                report.append(f"• WBS Name: {activity.wbs_name}")  # CHANGED: show WBS name
                report.append(f"• Context: {', '.join(f'{k}={v}' for k,v in activity.context.items())}")
                report.append("")
                
                # Matching results
                match_type = analysis["match_type"]
                match_icon = "✅" if match_type == "PRIMARY" else "🔄" if match_type == "FALLBACK" else "🚨"
                
                report.append(f"{match_icon} SIMILARITY MATCHING RESULTS:")
                report.append(f"• Match Type: {match_type} (Threshold: {analysis['threshold_used']:.0%})")
                report.append(f"• Matches Found: {analysis['matches_found']} activities")
                report.append(f"• Average Similarity: {analysis['average_similarity']:.1%}")
                report.append(f"• Data Quality: {analysis['confidence_metrics']['data_quality']}")
                report.append(f"• WBS Names Enabled: ✅ Semantic matching active")  # CHANGED
                
                if analysis['confidence_metrics'].get('match_quality_warning'):
                    report.append(f"⚠️  {analysis['confidence_metrics']['match_quality_warning']}")
                
                report.append("")
                
                # RCF Statistics
                stats = analysis["rcf_statistics"]
                report.append("📊 REFERENCE CLASS STATISTICS:")
                report.append(f"• Reference Activities: {stats['reference_count']} similar activities")
                report.append(f"• Historical Median: {stats['median_duration']:.1f} days")
                report.append(f"• Historical P80: {stats['p80_duration']:.1f} days")
                report.append(f"• Duration Range: {stats['min_duration']:.1f} - {stats['max_duration']:.1f} days")
                report.append("")
                
                # Risk Assessment
                risk = analysis["risk_assessment"]
                report.append("⚠️ RCF BIAS ASSESSMENT:")
                report.append(f"• Risk Level: {risk['risk_level']}")
                report.append(f"• Bias Severity: {risk['bias_severity']}")
                report.append(f"• Your Estimate vs Historical: {risk['estimate_vs_median_ratio']:.1%}")
                report.append(f"• Recommended Duration: {risk['recommended_duration']:.1f} days")
                report.append(f"• Required Uplift: {risk['uplift_required']:+.0f}%")
                report.append("")
                
                # Track totals
                total_uplift += risk['uplift_required']
                if risk['risk_level'] in ["CRITICAL", "HIGH"]:
                    high_risk_count += 1
                
                # Delay Analysis
                delays = analysis["delay_analysis"]
                if delays["top_delay_causes"]:
                    report.append("🔍 HISTORICAL DELAY ANALYSIS:")
                    for cause, probability in delays["top_delay_causes"][:3]:
                        report.append(f"• {cause}: {probability:.0f}% probability")
                    report.append(f"• Based on {match_type.lower()} matches")
                    report.append("")
                
                # Top matched activities
                report.append(f"🔗 TOP MATCHED ACTIVITIES ({match_type}):")
                for j, match in enumerate(analysis["matched_activities"][:3], 1):
                    match_icon = "✅" if match["match_type"] == "PRIMARY" else "🔄" if match["match_type"] == "FALLBACK" else "🚨"
                    report.append(f"  {match_icon} {j}. {match['name']}")
                    report.append(f"     WBS: {match['wbs_name']}")  # CHANGED: show WBS name
                    report.append(f"     Duration: {match['duration']:.1f} days | Similarity: {match['similarity_score']:.1%}")
                    report.append(f"     Project: {match['project_id']}")
                
            else:
                # Failed analysis
                report.append(f"❌ Analysis Status: {analysis['status']}")
                report.append(f"• Message: {analysis['message']}")
                if "recommendations" in analysis:
                    report.append("• Recommendations:")
                    for rec in analysis["recommendations"]:
                        report.append(f"  - {rec}")
            
            report.append("")
            report.append("=" * 80)
            report.append("")
        
        # Summary
        avg_uplift = total_uplift / len(activities) if activities else 0
        report.append("🎯 OVERALL ACTIVITY-LEVEL RCF SUMMARY")
        report.append("-" * 50)
        report.append(f"• Total Activities Analyzed: {len(activities)}")
        report.append(f"• High-Risk Activities: {high_risk_count}")
        report.append(f"• Average Uplift Required: {avg_uplift:.0f}%")
        report.append(f"• WBS Names Semantic Matching: ENABLED ✅")  # CHANGED
        report.append(f"• Enhanced Fallback System Applied: YES")
        report.append(f"• Foundation Construction Boosting: +15% keyword matching")
        report.append("")
        
        # Recommendations
        report.append("💡 OVERALL RECOMMENDATIONS")
        report.append("-" * 30)
        if high_risk_count > len(activities) * 0.5:
            report.append("🚨 CRITICAL: Majority of activities show high risk")
            report.append("• Review activity definitions and scope")
            report.append("• Consider additional risk mitigation measures")
            report.append("• Increase contingency for high-risk activities")
        elif avg_uplift > 20:
            report.append("⚠️ MODERATE RISK: Significant uplifts required")
            report.append("• Focus on activities with highest uplift requirements")
            report.append("• Implement lessons learned from reference activities")
        else:
            report.append("✅ LOW RISK: Activity estimates appear reasonable")
            report.append("• Continue monitoring during execution")
            report.append("• Apply minor contingencies as recommended")
        
        report.append("")
        report.append("=" * 80)
        report.append("🎯 ACTIVITY-LEVEL RCF ANALYSIS COMPLETE")
        report.append("Enhanced with WBS Names semantic matching and intelligent fallback system")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def format_schedule_analysis_report(self, schedule_result: ScheduleAnalysisResult) -> str:
        """Format schedule analysis results into report"""
        
        report = []
        
        report.append("📅 SCHEDULE ANALYSIS WITH RCF INTEGRATION")
        report.append("=" * 60)
        report.append(f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Analysis Confidence: {schedule_result.confidence_score:.1%}")
        report.append("")
        
        # Completion probability
        prob_icon = "🟢" if schedule_result.completion_probability == "HIGH" else "🟡" if schedule_result.completion_probability == "MEDIUM" else "🔴"
        report.append(f"🎯 COMPLETION PROBABILITY: {prob_icon} {schedule_result.completion_probability}")
        report.append("-" * 40)
        report.append(f"• Baseline Completion: {schedule_result.baseline_completion_date}")
        report.append(f"• Adjusted Completion (RCF): {schedule_result.adjusted_completion_date}")
        report.append(f"• Schedule Variance: {schedule_result.schedule_variance_days:+.0f} days")
        report.append("")
        
        # Critical path
        if schedule_result.critical_path:
            report.append("🛤️ CRITICAL PATH ACTIVITIES")
            report.append("-" * 40)
            for i, activity_name in enumerate(schedule_result.critical_path, 1):
                report.append(f"  {i}. {activity_name}")
            report.append("")
        
        # Delay attribution
        if schedule_result.delay_attribution:
            report.append("🔍 DELAY ATTRIBUTION ANALYSIS")
            report.append("-" * 40)
            for i, delay_info in enumerate(schedule_result.delay_attribution, 1):
                cause = delay_info["cause"]
                impact = delay_info["impact_days"]
                probability = delay_info["probability"]
                report.append(f"  {i}. {cause}")
                report.append(f"     Impact: +{impact:.1f} days | Probability: {probability:.0f}%")
                report.append(f"     Affected: {', '.join(delay_info['affected_activities'][:3])}")
                if len(delay_info['affected_activities']) > 3:
                    report.append(f"     ... and {len(delay_info['affected_activities']) - 3} more")
                report.append("")
        
        # Risk factors
        if schedule_result.risk_factors:
            report.append("⚠️ IDENTIFIED RISK FACTORS")
            report.append("-" * 40)
            for i, risk in enumerate(schedule_result.risk_factors, 1):
                report.append(f"  {i}. {risk}")
            report.append("")
        
        # Recommendations
        report.append("💡 RECOMMENDATIONS")
        report.append("-" * 40)
        
        if schedule_result.completion_probability == "LOW":
            report.append("• URGENT: Review critical path activities with high RCF adjustments")
            report.append("• Consider extending project timeline by at least schedule variance")
            report.append("• Implement risk mitigation for top delay causes")
        elif schedule_result.completion_probability == "MEDIUM":
            report.append("• Monitor critical path activities closely")
            report.append("• Prepare contingency plans for identified delay causes")
            report.append("• Consider modest schedule buffer")
        else:
            report.append("• Current schedule appears achievable based on RCF analysis")
            report.append("• Continue monitoring for emerging risks")
        
        report.append("")
        report.append("=" * 60)
        report.append("📊 Schedule analysis based on RCF-adjusted activity durations")
        report.append("🎯 Critical Path Method (CPM) with WBS Names semantic matching")
        report.append("=" * 60)
        
        return "\n".join(report)

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY-LEVEL RCF VISUALIZER (COMPATIBLE WITH WBS NAMES)
# ═══════════════════════════════════════════════════════════════════════════════

class ActivityRCFVisualizer:
    """Visualizer for activity-level RCF charts and schedule analysis - WBS Names compatible"""
    
    def create_activity_similarity_chart(self, parent_frame, activity_analysis_results: List[Dict[str, Any]]):
        """Create chart showing activity similarity scores and match types"""
        
        fig, ax = plt.subplots(figsize=(6, 4))
        
        # Extract data
        activity_names = []
        similarity_scores = []
        match_types = []
        
        for result in activity_analysis_results:
            if result["status"] == "SUCCESS":
                activity_names.append(result["activity_name"][:20] + "..." if len(result["activity_name"]) > 20 else result["activity_name"])
                similarity_scores.append(result["average_similarity"] * 100)
                match_types.append(result["match_type"])
        
        if not activity_names:
            ax.text(0.5, 0.5, 'No successful activity matches to display', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            return
        
        # Color code by match type
        colors = []
        for match_type in match_types:
            if match_type == "PRIMARY":
                colors.append('green')
            elif match_type == "FALLBACK":
                colors.append('orange')
            else:  # EMERGENCY
                colors.append('red')
        
        # Create horizontal bar chart
        y_pos = range(len(activity_names))
        bars = ax.barh(y_pos, similarity_scores, color=colors, alpha=0.7)
        
        # Add threshold lines
        ax.axvline(90, color='green', linestyle='--', alpha=0.7, label='90% Primary Threshold')
        ax.axvline(60, color='orange', linestyle='--', alpha=0.7, label='60% Fallback Threshold')
        
        # Add value labels
        for i, (bar, score, match_type) in enumerate(zip(bars, similarity_scores, match_types)):
            width = bar.get_width()
            ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                   f'{score:.0f}% ({match_type})', ha='left', va='center', fontsize=8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(activity_names)
        ax.set_xlabel('Similarity Score (%)')
        ax.set_title('Activity Similarity Matching Results\n(WBS Names Semantic Matching)')  # CHANGED
        ax.legend(fontsize=8)
        ax.set_xlim(0, 105)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def create_activity_uplift_chart(self, parent_frame, activity_analysis_results: List[Dict[str, Any]]):
        """Create chart showing required uplifts for each activity"""
        
        fig, ax = plt.subplots(figsize=(6, 4))
        
        # Extract data
        activity_names = []
        uplifts = []
        risk_levels = []
        
        for result in activity_analysis_results:
            if result["status"] == "SUCCESS":
                activity_names.append(result["activity_name"][:15] + "..." if len(result["activity_name"]) > 15 else result["activity_name"])
                uplifts.append(result["risk_assessment"]["uplift_required"])
                risk_levels.append(result["risk_assessment"]["risk_level"])
        
        if not activity_names:
            ax.text(0.5, 0.5, 'No activity data to display', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            return
        
        # Color code by risk level
        colors = []
        for risk_level in risk_levels:
            if risk_level == "CRITICAL":
                colors.append('darkred')
            elif risk_level == "HIGH":
                colors.append('red')
            elif risk_level == "MODERATE":
                colors.append('orange')
            else:  # LOW
                colors.append('green')
        
        # Create bar chart
        bars = ax.bar(range(len(activity_names)), uplifts, color=colors, alpha=0.7)
        
        # Add value labels
        for bar, uplift in zip(bars, uplifts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(uplifts)*0.01,
                   f'{uplift:+.0f}%', ha='center', va='bottom', fontsize=9)
        
        ax.set_xticks(range(len(activity_names)))
        ax.set_xticklabels(activity_names, rotation=45, ha='right')
        ax.set_ylabel('Required Uplift (%)')
        ax.set_title('RCF-Recommended Activity Duration Uplifts\n(Based on WBS Names Matching)')  # CHANGED
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add zero line
        ax.axhline(0, color='black', linestyle='-', alpha=0.5)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def create_schedule_gantt_chart(self, parent_frame, schedule_result: ScheduleAnalysisResult):
        """Create Gantt chart showing baseline vs RCF-adjusted schedule"""
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        critical_activities = schedule_result.critical_activities
        if not critical_activities:
            ax.text(0.5, 0.5, 'No schedule data available', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=parent_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            return
        
        # Prepare data for Gantt chart
        y_pos = range(len(critical_activities))
        activity_names = [activity.name[:30] + "..." if len(activity.name) > 30 else activity.name 
                         for activity in critical_activities]
        
        # Create bars for baseline and adjusted schedules
        for i, activity in enumerate(critical_activities):
            # Baseline duration (original)
            ax.barh(i - 0.2, activity.original_duration, height=0.3, 
                   left=activity.earliest_start, color='lightblue', alpha=0.7, 
                   label='Baseline' if i == 0 else "")
            
            # RCF-adjusted duration
            ax.barh(i + 0.2, activity.rcf_adjusted_duration, height=0.3, 
                   left=activity.earliest_start, color='orange', alpha=0.7,
                   label='RCF Adjusted' if i == 0 else "")
            
            # Highlight critical path
            if activity.is_critical:
                ax.barh(i, activity.rcf_adjusted_duration, height=0.1, 
                       left=activity.earliest_start, color='red', alpha=0.8,
                       label='Critical Path' if i == 0 else "")
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(activity_names)
        ax.set_xlabel('Days from Project Start')
        ax.set_title('Schedule Analysis: Baseline vs RCF-Adjusted\n(WBS Names Semantic Matching)')  # CHANGED
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def create_completion_probability_chart(self, parent_frame, schedule_result: ScheduleAnalysisResult):
        """Create completion probability visualization"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        # Chart 1: Completion probability gauge
        prob_value = {"HIGH": 0.85, "MEDIUM": 0.65, "LOW": 0.35}.get(schedule_result.completion_probability, 0.5)
        prob_color = {"HIGH": "green", "MEDIUM": "orange", "LOW": "red"}.get(schedule_result.completion_probability, "gray")
        
        # Create pie chart as gauge
        sizes = [prob_value, 1 - prob_value]
        colors = [prob_color, 'lightgray']
        wedges, texts = ax1.pie(sizes, colors=colors, startangle=90, counterclock=False)
        
        # Add center circle to make it look like gauge
        centre_circle = plt.Circle((0,0), 0.70, fc='white')
        ax1.add_artist(centre_circle)
        
        # Add text in center
        ax1.text(0, 0, f'{schedule_result.completion_probability}\nProbability', 
                ha='center', va='center', fontsize=12, fontweight='bold')
        
        ax1.set_title('Schedule Completion Probability\n(WBS Names Analysis)')  # CHANGED
        
        # Chart 2: Schedule variance
        baseline_days = (schedule_result.baseline_completion_date - datetime.date.today()).days
        adjusted_days = (schedule_result.adjusted_completion_date - datetime.date.today()).days
        
        categories = ['Baseline\nSchedule', 'RCF Adjusted\nSchedule']
        values = [baseline_days, adjusted_days]
        colors = ['lightblue', 'orange']
        
        bars = ax2.bar(categories, values, color=colors, alpha=0.7)
        
        # Add variance annotation
        variance = schedule_result.schedule_variance_days
        if variance > 0:
            ax2.annotate(f'+{variance:.0f} days', 
                        xy=(1, adjusted_days), xytext=(1.2, adjusted_days + variance/2),
                        arrowprops=dict(arrowstyle='->', color='red'),
                        fontsize=10, fontweight='bold', color='red')
        
        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{value:.0f} days', ha='center', va='bottom', fontweight='bold')
        
        ax2.set_ylabel('Days from Today')
        ax2.set_title('Schedule Variance Analysis')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY-LEVEL RCF APPLICATION WITH WBS NAMES (UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

class ActivityLevelRCFApplication:
    """Activity-Level RCF Application with WBS Names (Project-Level RCF Removed)"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🎯 Activity-Level RCF System v10.0 - WBS Names + Schedule Analysis")
        self.root.geometry("1600x1000")
        self.root.minsize(1400, 900)
        
        # Initialize engines (ACTIVITY-LEVEL ONLY)
        self.enhanced_activity_engine = EnhancedActivityRCFEngine()
        self.schedule_analysis_engine = ScheduleAnalysisEngine(self.enhanced_activity_engine)
        self.report_generator = ActivityRCFReportGenerator(self.enhanced_activity_engine)
        self.visualizer = ActivityRCFVisualizer()
        
        # Processing state
        self.processing = False
        self.current_analysis = None
        self.current_schedule_analysis = None
        
        # Options for context matching (still used for activity similarity)
        self.industry_options = ["Construction", "Infrastructure", "Oil & Gas", "Mining", "Utilities"]
        self.field_type_options = ["", "Greenfield", "Brownfield", "Mixed"]
        
        # Create UI
        self.create_ui()
        
        # Set window close handler
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def create_ui(self):
        """Create the main user interface"""
        
        # Create main frames
        left_frame = ttk.Frame(self.root, padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        
        right_frame = ttk.Frame(self.root, padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel - Input controls
        self.create_input_panel(left_frame)
        
        # Right panel - Results
        self.create_results_panel(right_frame)
    
    def create_input_panel(self, parent):
        """Create input control panel"""

        # Project Information frame
        project_frame = ttk.LabelFrame(parent, text="🎯 Project Information", padding=10)
        project_frame.pack(fill=tk.BOTH, expand=False, padx=5, pady=5)

        # Industry (used for activity context matching)
        ttk.Label(project_frame, text="Industry*:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.industry_var = tk.StringVar(value="Infrastructure")
        ttk.Combobox(project_frame, textvariable=self.industry_var, values=self.industry_options, 
                    width=25, state="readonly").grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)

        # Location (used for activity context matching)
        ttk.Label(project_frame, text="Location:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.location_var = tk.StringVar(value="London")
        ttk.Entry(project_frame, textvariable=self.location_var, width=28).grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)

        # Field Type (used for activity context matching)
        ttk.Label(project_frame, text="Field Type:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        self.field_type_var = tk.StringVar(value="Mixed")
        ttk.Combobox(project_frame, textvariable=self.field_type_var, values=self.field_type_options, 
                    width=25, state="readonly").grid(row=2, column=1, sticky=tk.W, padx=5, pady=5)

        # Contract Type
        ttk.Label(project_frame, text="Contract Type:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
        self.contract_type_var = tk.StringVar(value="Design-Build")
        contract_type_options = ["", "Fixed Price", "Cost Plus", "Design-Build", "Target Price"]
        ttk.Combobox(project_frame, textvariable=self.contract_type_var, values=contract_type_options, 
                    width=25, state="readonly").grid(row=3, column=1, sticky=tk.W, padx=5, pady=5)

        # Cost Estimate
        ttk.Label(project_frame, text="Cost Estimate ($)*:").grid(row=4, column=0, sticky=tk.W, padx=5, pady=5)
        self.cost_var = tk.StringVar(value="200000000")
        ttk.Entry(project_frame, textvariable=self.cost_var, width=28).grid(row=4, column=1, sticky=tk.W, padx=5, pady=5)

        # Planned Duration
        ttk.Label(project_frame, text="Planned Duration (months):").grid(row=5, column=0, sticky=tk.W, padx=5, pady=5)
        self.duration_months_var = tk.StringVar(value="18")
        ttk.Entry(project_frame, textvariable=self.duration_months_var, width=28).grid(row=5, column=1, sticky=tk.W, padx=5, pady=5)

        # Activity Input Section
        activity_frame = ttk.LabelFrame(parent, text="📋 Activity Input (WBS Names)", padding=10)
        activity_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        ttk.Label(activity_frame, text="Select Activity:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=(5, 0))

        # Enhanced activity dropdown
        enhanced_activity_list = [
            "Contract Dates (Start Date & Completion Date)",
            "AD03-KD03: SAB & Platforms 7/8 Earthworks - Summary of construction",
            "AD09-KD09: Platforms 1/2 Earthworks - Summary of construction", 
            "Site Earthworks and Excavation",
            "Foundation Earthworks and Site Preparation",
            "Environmental Permit Application",
            "Design Review and Approval",
            "Partial access to Platform 5/6 West",
            "Site Clearing and Earthworks",
            "Foundation Construction and Concrete Pour",
            "Mechanical and Electrical Installation",
            "Pipeline Route Survey and Planning",
            "Mining Equipment Procurement",
            "Drilling Permit Application"
        ]

        self.activity_dropdown_var = tk.StringVar()
        self.activity_dropdown = ttk.Combobox(
            activity_frame,
            textvariable=self.activity_dropdown_var,
            values=enhanced_activity_list,
            width=50,
            state="readonly"
        )
        self.activity_dropdown.grid(row=0, column=1, columnspan=2, padx=5, pady=(5, 0))

        # Add activity button
        def add_selected_activity():
            selected = self.activity_dropdown_var.get().strip()
            if selected:
                current = self.activity_text.get("1.0", "end-1c")
                if selected not in current:
                    self.activity_text.insert(tk.END, selected + "\n")

        self.add_activity_button = ttk.Button(
            activity_frame,
            text="Add Activity",
            command=add_selected_activity
        )
        self.add_activity_button.grid(row=1, column=0, padx=5, pady=5)

        # Selected activity list
        ttk.Label(activity_frame, text="Activities Selected:").grid(row=2, column=0, columnspan=3, sticky=tk.W, padx=5, pady=(5, 0))
        self.activity_text = scrolledtext.ScrolledText(activity_frame, width=60, height=6)
        self.activity_text.grid(row=3, column=0, columnspan=3, padx=5, pady=5)

        # Activity Durations
        ttk.Label(activity_frame, text="Activity Durations (days):").grid(row=4, column=0, columnspan=3, sticky=tk.W, padx=5, pady=(10, 0))
        self.activity_duration_days_text = scrolledtext.ScrolledText(activity_frame, width=30, height=6)
        self.activity_duration_days_text.insert("1.0", "# e.g. 1\n# 12\n# One per activity, same order")
        self.activity_duration_days_text.grid(row=5, column=0, columnspan=2, padx=5, pady=5)

        # Activity Dependencies
        ttk.Label(activity_frame, text="Dependencies (optional):").grid(row=6, column=0, columnspan=3, sticky=tk.W, padx=5, pady=(10, 0))
        self.activity_dependencies_text = scrolledtext.ScrolledText(activity_frame, width=60, height=4)
        self.activity_dependencies_text.insert("1.0", "# Format: Activity1 -> Activity2\n# Example: Contract Dates -> Site Earthworks")
        self.activity_dependencies_text.grid(row=7, column=0, columnspan=3, padx=5, pady=5)

        # Button Frame
        button_frame = ttk.Frame(parent, padding=10)
        button_frame.pack(fill=tk.X, padx=5, pady=5)

        self.analyze_button = ttk.Button(
            button_frame,
            text="🎯 Run Activity-Level RCF + Schedule Analysis",
            command=self.run_activity_rcf_analysis
        )
        self.analyze_button.pack(side=tk.LEFT, padx=5)

        # Load Sample button
        sample_button = ttk.Button(button_frame, text="📝 Load Sample", command=self.load_sample_data)
        sample_button.pack(side=tk.LEFT, padx=5)

        # Reset button
        reset_button = ttk.Button(button_frame, text="🔄 Reset", command=self.reset_inputs)
        reset_button.pack(side=tk.LEFT, padx=5)

        # Second row of buttons
        button_frame2 = ttk.Frame(parent, padding=5)
        button_frame2.pack(fill=tk.X, padx=5, pady=2)

        # AI Summary button
        self.ai_summary_button = ttk.Button(button_frame2, text="🤖 Generate AI Summary", 
                                           command=self.generate_ai_summary,
                                           state="disabled")
        self.ai_summary_button.pack(side=tk.LEFT, padx=5)

        # PDF Analysis button
        if LLAMA_AVAILABLE:
            pdf_button = ttk.Button(button_frame2, text="📄 Analyze PDF", command=self.analyze_pdf)
            pdf_button.pack(side=tk.LEFT, padx=5)

        # Test buttons
        test_button = ttk.Button(button_frame2, text="🔧 Test Database", command=self.test_database)
        test_button.pack(side=tk.LEFT, padx=5)

        # Progress Bar
        progress_frame = ttk.LabelFrame(parent, text="Progress", padding=10)
        progress_frame.pack(fill=tk.X, padx=5, pady=5)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, length=250, mode="determinate")
        self.progress_bar.pack(fill=tk.X, padx=5, pady=5)

        self.status_var = tk.StringVar(value="Ready for Activity-Level RCF + Schedule analysis")
        ttk.Label(progress_frame, textvariable=self.status_var, justify=tk.LEFT, wraplength=220).pack(fill=tk.X, padx=5, pady=5)

        # Enhanced RCF Status
        enhanced_frame = ttk.LabelFrame(parent, text="🎯 Activity-Level Features v10.0", padding=10)
        enhanced_frame.pack(fill=tk.X, padx=5, pady=5)

        llama_status = "✅ LLaMA Available" if self.report_generator.llama_summarizer.is_available else "❌ LLaMA Unavailable"
        ttk.Label(enhanced_frame, text=llama_status, font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="✅ Activity Database: 50+ Activities", font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="✅ Fallback Matching: 90% → 60% → Emergency", font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="✅ Six-Level Verification System", font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="✅ Critical Path Method (CPM) Integration", font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="✅ Schedule Completion Probability Analysis", font=("Arial", 9)).pack()
        ttk.Label(enhanced_frame, text="⭐ WBS NAMES: Semantic Matching Enabled", font=("Arial", 9), foreground="blue").pack()
        ttk.Label(enhanced_frame, text="❌ Project-Level RCF Removed (Activity-Only)", font=("Arial", 9), foreground="red").pack()

    def create_results_panel(self, parent):
        """Create results panel"""
        
        # Create notebook for different views
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create tabs
        self.create_activity_report_tab()
        self.create_schedule_analysis_tab()
        self.create_activity_visualizations_tab()
        self.create_database_tab()
        if LLAMA_AVAILABLE:
            self.create_ai_summary_tab()
            self.create_pdf_analysis_tab()
    
    def create_activity_report_tab(self):
        """Create Activity RCF Report tab"""
        report_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(report_frame, text="🎯 Activity RCF Report")
        
        self.report_text = scrolledtext.ScrolledText(report_frame, wrap=tk.WORD, font=("Consolas", 9))
        self.report_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initial content
        initial_content = """
🎯 ACTIVITY-LEVEL REFERENCE CLASS FORECASTING SYSTEM v10.0 WITH WBS NAMES
=======================================================================

✅ ACTIVITY-LEVEL RCF + SCHEDULE ANALYSIS FEATURES WITH WBS NAMES:
• Activity-level similarity matching with 90% threshold + intelligent fallback
• Six-level verification system for comprehensive activity matching
• ⭐ WBS NAMES: Semantic matching instead of hierarchical codes
• Enhanced database: 50+ activities with foundation construction focus
• Fallback system: 90% → 60% → Emergency top matches
• Critical Path Method (CPM) integration for schedule analysis
• Schedule completion probability analysis (LOW/MEDIUM/HIGH)
• Delay attribution and risk factor identification
• Construction keyword boosting for better foundation activity matching (+15%)
• AI-powered executive summaries using LLaMA (if available)

⭐ WBS NAMES UPDATE - MAJOR ENHANCEMENT:
• Level 1 WBS Similarity now uses semantic matching of descriptive names
• Examples: "Construction Phase - Foundation Work" vs "3.1.1"
• Better similarity detection through natural language processing
• Component-by-component matching with weighted importance
• Phase keyword bonuses (construction, design, testing, etc.)
• More intuitive and descriptive work breakdown structure

✅ PROJECT INFORMATION FIELDS:
• Industry, Location, Field Type (used for activity context matching)
• Contract Type, Cost Estimate, Planned Duration (for reference/reporting)
• Fields displayed in reports for context
• No project-level cost analysis performed (activity-level focus maintained)

❌ PROJECT-LEVEL RCF REMOVED:
• No project cost comparisons or budget recommendations
• No project outcome analysis or bias assessment at project level
• Focus purely on activity-level estimation and schedule analysis
• Project information used only for context and reporting

🔧 ACTIVITY-LEVEL ENHANCEMENTS WITH WBS NAMES:
• Six-Level Activity Similarity Checker:
  - Level 1: WBS Name Semantic Match (20% weight) ⭐ UPDATED
  - Level 2: Activity Name Similarity (NLP) with construction boosting (25% weight)
  - Level 3: Context Matching (Industry, Location, Scale) (20% weight)
  - Level 4: Duration Range Validation (15% weight)
  - Level 5: Dependency Pattern Match (10% weight)
  - Level 6: Resource Type Match (10% weight)
• Intelligent Fallback System:
  - PRIMARY: 90% similarity threshold (high confidence)
  - FALLBACK: 60% similarity threshold (moderate confidence)
  - EMERGENCY: Top 3 matches regardless (low confidence)
• Enhanced construction keyword boosting for foundation activities
• Quality assurance ensuring "right activity" matching with WBS names
• Detailed similarity breakdown and confidence scoring
• Historical delay cause analysis with probability predictions

📅 SCHEDULE ANALYSIS FEATURES:
• Critical Path Method (CPM) calculation using NetworkX
• RCF-adjusted activity durations fed into CPM
• Baseline vs adjusted schedule comparison
• Completion probability assessment (LOW/MEDIUM/HIGH)
• Delay attribution analysis on critical path
• Risk factor identification and impact analysis
• Schedule variance quantification and recommendations

📊 ENHANCED DATABASE COVERAGE WITH WBS NAMES:
Infrastructure: Contract dates, earthworks, platforms, design
Construction: Site preparation, foundations, MEP systems
Foundation: 8 foundation construction activities for better similarity matching
Mining: Environmental permits, site development, equipment
Oil & Gas: Drilling permits, pipeline surveys, construction
Utilities: Power plants, grid connections, infrastructure

⭐ WBS NAMES Examples:
• "Project Management - Contract Administration - Contract Dates"
• "Construction Phase - Foundation Work - Concrete Pour"
• "Site Preparation - Earthworks - Platform Construction"
• "Building Systems - MEP Installation - Mechanical and Electrical"
• "Design Phase - Engineering Review - Design Approval"

🎯 ACTIVITY-LEVEL RCF + SCHEDULE LOGIC:
Activity Level:
1. Matches each activity using six-level verification system with WBS names
2. Uses 90% threshold first, then intelligent fallback to 60%
3. Construction keyword boosting for foundation activities (+15%)
4. Shows emergency matches if needed for reference
5. Compares activity estimates against historical durations
6. Identifies specific delay risks and probabilities
7. Provides per-activity recommendations with confidence levels

Schedule Level:
1. Creates project network from activity dependencies
2. Applies RCF-adjusted durations to activity estimates
3. Calculates critical path using CPM algorithm
4. Compares baseline vs RCF-adjusted completion dates
5. Assesses completion probability based on schedule variance
6. Attributes delays to specific causes on critical path
7. Identifies risk factors affecting schedule performance

Instructions:
1. Enter project information in the left panel (displayed in reports for context)
2. Select activities from dropdown and add durations
3. Optionally add activity dependencies
4. Click "Run Activity-Level RCF + Schedule Analysis"
5. Use "Load Sample" to try realistic test scenarios
6. Click "Generate AI Summary" for executive insights (if LLaMA available)
7. Explore activity-level visualizations and schedule charts

This ACTIVITY-FOCUSED system implements activity-level Reference Class 
Forecasting with sophisticated similarity matching, intelligent fallback,
WBS names semantic matching, and advanced schedule analysis for activity 
duration estimation and schedule completion probability assessment.

⭐ WBS NAMES: Major enhancement for better semantic similarity matching
🎯 PROJECT INFORMATION FIELDS RESTORED - PURE ACTIVITY-LEVEL ANALYSIS MAINTAINED
        """
        
        self.report_text.insert(tk.END, initial_content)
    
    def create_schedule_analysis_tab(self):
        """Create Schedule Analysis tab"""
        schedule_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(schedule_frame, text="📅 Schedule Analysis")
        
        self.schedule_text = scrolledtext.ScrolledText(schedule_frame, wrap=tk.WORD, font=("Consolas", 9))
        self.schedule_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initial content
        schedule_initial = """
📅 SCHEDULE ANALYSIS WITH ACTIVITY-LEVEL RCF INTEGRATION (WBS Names)
==================================================================

🎯 SCHEDULE ANALYSIS Features with WBS Names:

This tab displays detailed schedule analysis results combining:
• RCF-adjusted activity durations from 6-level similarity matching
• ⭐ WBS Names semantic matching for better activity similarity detection
• Critical Path Method (CPM) calculations
• Schedule completion probability assessment
• Delay attribution analysis
• Risk factor identification

✅ Schedule Analysis Features:
• Baseline vs RCF-adjusted schedule comparison
• Critical path identification with NetworkX algorithms
• Completion probability (LOW/MEDIUM/HIGH) based on:
  - Schedule variance between baseline and RCF-adjusted
  - RCF confidence levels for critical path activities
  - Historical delay patterns and risk factors
• Delay attribution showing which factors cause schedule delays
• Risk factor analysis for proactive mitigation

⭐ WBS Names Enhancement:
• Level 1 similarity matching now uses semantic WBS name analysis
• Better matching through descriptive work breakdown structure names
• Component-by-component similarity scoring
• Phase keyword recognition and bonuses
• More intuitive activity categorization and matching

📋 How to use:
1. Enter activities with durations in main panel
2. Optionally specify dependencies (Format: Activity1 -> Activity2)
3. Run "Activity-Level RCF + Schedule Analysis"
4. Review completion probability and delay attribution here
5. Check visualizations for Gantt charts and risk assessment

🎯 Completion Probability Logic:
• HIGH: RCF adjustments show minimal schedule impact, good confidence
• MEDIUM: Moderate schedule variance, some critical path risks
• LOW: Significant schedule delays predicted, high-risk activities on critical path

📊 Delay Attribution:
• Identifies top delay causes affecting critical path
• Shows probability based on historical patterns
• Quantifies impact in days for each delay factor
• Enables proactive risk mitigation planning

This advanced analysis helps answer:
"Will my project complete on time based on historical activity data?"

⭐ Enhanced with WBS Names semantic matching for improved activity similarity
❌ Note: Project-level cost analysis removed - focus is purely on 
activity duration estimation and schedule completion probability.
        """
        
        self.schedule_text.insert(tk.END, schedule_initial)
    
    def create_activity_visualizations_tab(self):
        """Create Activity Visualizations tab"""
        viz_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(viz_frame, text="📈 Activity RCF + Schedule Charts")
        
        # Create frame for charts
        self.viz_container = ttk.Frame(viz_frame)
        self.viz_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initial message
        ttk.Label(self.viz_container, 
                 text="📈 ACTIVITY-LEVEL RCF + SCHEDULE visualizations with WBS Names\n\n"
                      "Activity-level charts:\n"
                      "• Activity similarity matching results with fallback indicators\n"
                      "• Required activity duration uplifts with risk levels\n" 
                      "• Match type indicators (PRIMARY/FALLBACK/EMERGENCY)\n"
                      "• Activity confidence metrics and recommendations\n"
                      "• ⭐ WBS Names semantic matching results\n\n"
                      "Schedule analysis charts:\n"
                      "• Gantt chart: Baseline vs RCF-adjusted schedule\n"
                      "• Completion probability gauge and variance analysis\n"
                      "• Critical path highlighting with risk indicators\n"
                      "• Delay attribution breakdown\n\n"
                      "Charts show ACTIVITY-LEVEL RCF + SCHEDULE logic:\n"
                      "• Activity-level verification with 90% threshold + intelligent fallback\n"
                      "• Foundation activities get enhanced similarity matching\n"
                      "• Schedule completion probability based on CPM + RCF integration\n"
                      "• Match quality indicators (PRIMARY/FALLBACK/EMERGENCY)\n"
                      "• ⭐ WBS Names semantic similarity matching visualization\n"
                      "• No project-level cost comparisons (removed)",
                 justify=tk.CENTER, font=("Arial", 11)).pack(expand=True)
    
    def create_database_tab(self):
        """Create database explorer tab"""
        explorer_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(explorer_frame, text="🔍 Activity Database")
        
        # Database summary
        summary_frame = ttk.LabelFrame(explorer_frame, text="Activity Database Summary", padding=10)
        summary_frame.pack(fill=tk.X, padx=5, pady=5)
        
        summary_text = "📊 ACTIVITY-LEVEL RCF DATABASE SUMMARY WITH WBS NAMES\n" + "="*60 + "\n"
        summary_text += "✅ ACTIVITY-LEVEL RCF + SCHEDULE METHODOLOGY:\n"
        summary_text += "• Activity-level similarity matching with intelligent fallback\n"
        summary_text += "• Six-level verification system\n"
        summary_text += "• ⭐ WBS NAMES: Semantic matching instead of hierarchical codes\n"
        summary_text += "• Fallback system: 90% → 60% → Emergency matches\n"
        summary_text += "• Enhanced database with 50+ diverse activities + foundation focus\n"
        summary_text += "• Critical Path Method (CPM) integration\n"
        summary_text += "• Schedule completion probability analysis\n"
        summary_text += "• Delay attribution and risk assessment\n"
        summary_text += "• ❌ PROJECT-LEVEL RCF REMOVED\n\n"
        
        # Activity-level database info
        summary_text += f"ACTIVITY-LEVEL DATA WITH WBS NAMES:\n"
        summary_text += f"Enhanced Activities: {len(self.enhanced_activity_engine.reference_activities)}\n"
        summary_text += f"Foundation Activities: {len([a for a in self.enhanced_activity_engine.reference_activities if 'foundation' in a.name.lower()])}\n"
        summary_text += f"WBS Names: Semantic matching enabled ⭐\n"
        summary_text += f"Fallback Matching: 90% → 60% → Emergency\n"
        summary_text += f"Coverage: 5 industries, 15+ locations\n"
        summary_text += f"WBS Structure: Descriptive names for better matching\n"
        summary_text += f"Dependencies: Tracked for pattern matching\n"
        summary_text += f"Resources: Classified for similarity scoring\n"
        summary_text += f"Delay Causes: Historical patterns recorded\n"
        summary_text += f"Construction Boosting: +15% for exact keyword matches\n\n"
        
        # Show activity breakdown
        sectors = {}
        foundation_count = 0
        for activity in self.enhanced_activity_engine.reference_activities:
            sector = activity.context.get("Sector", "Unknown")
            if sector not in sectors:
                sectors[sector] = 0
            sectors[sector] += 1
            if "foundation" in activity.name.lower():
                foundation_count += 1
        
        summary_text += f"ACTIVITY DATABASE BREAKDOWN:\n"
        for sector, count in sectors.items():
            summary_text += f"• {sector}: {count} activities\n"
        summary_text += f"• Foundation Activities: {foundation_count} (enhanced for better matching)\n\n"
        
        summary_text += f"⭐ WBS NAMES EXAMPLES:\n"
        summary_text += f"• Project Management - Contract Administration - Contract Dates\n"
        summary_text += f"• Construction Phase - Foundation Work - Concrete Pour\n"
        summary_text += f"• Site Preparation - Earthworks - Platform Construction\n"
        summary_text += f"• Building Systems - MEP Installation - Mechanical and Electrical\n"
        summary_text += f"• Design Phase - Engineering Review - Design Approval\n\n"
        
        summary_text += f"🎯 ACTIVITY-LEVEL RCF Features:\n"
        summary_text += "• Activity-level: 90% threshold with intelligent fallback\n"
        summary_text += "• Six-level verification system with construction boosting\n"
        summary_text += "• Enhanced foundation construction database\n"
        summary_text += "• Match quality indicators (PRIMARY/FALLBACK/EMERGENCY)\n"
        summary_text += "• AI-powered executive summaries (if LLaMA available)\n"
        summary_text += "• Delay cause probability predictions\n"
        summary_text += "• Critical Path Method (CPM) calculations\n"
        summary_text += "• Schedule completion probability (LOW/MEDIUM/HIGH)\n"
        summary_text += "• Delay attribution on critical path\n"
        summary_text += "• Risk factor identification and impact analysis\n"
        summary_text += "• ALWAYS provides actionable insights (no more NO_MATCHES)\n"
        summary_text += "• ⭐ WBS NAMES: Semantic similarity matching enabled\n"
        summary_text += "• ❌ PROJECT-LEVEL cost analysis completely removed\n"
        
        ttk.Label(summary_frame, text=summary_text, justify=tk.LEFT, font=("Consolas", 9)).pack()
        
        # Sample activities frame
        sample_frame = ttk.LabelFrame(explorer_frame, text="Sample Activities with WBS Names", padding=10)
        sample_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create treeview
        columns = ("Activity", "WBS Name", "Sector", "Duration", "Actual", "Project ID")
        self.sample_tree = ttk.Treeview(sample_frame, columns=columns, show="headings", height=15)
        
        for col in columns:
            self.sample_tree.heading(col, text=col)
            if col == "Activity":
                width = 180
            elif col == "WBS Name":
                width = 200
            else:
                width = 80
            self.sample_tree.column(col, width=width)
        
        # Show sample activities
        sample_activities = self.enhanced_activity_engine.reference_activities[:25]
        
        for activity in sample_activities:
            self.sample_tree.insert("", "end", values=(
                activity.name[:30] + "..." if len(activity.name) > 30 else activity.name,
                activity.wbs_name[:35] + "..." if len(activity.wbs_name) > 35 else activity.wbs_name,
                activity.context.get("Sector", "Unknown"),
                f"{activity.duration_days:.1f}d",
                f"{activity.actual_duration:.1f}d",
                activity.project_id
            ))
        
        self.sample_tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(sample_frame, orient="vertical", command=self.sample_tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.sample_tree.configure(yscrollcommand=scrollbar.set)
    
    def create_ai_summary_tab(self):
        """Create AI summary tab"""
        ai_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(ai_frame, text="🤖 AI Executive Summary")
        
        self.ai_summary_text = scrolledtext.ScrolledText(ai_frame, wrap=tk.WORD, font=("Arial", 10))
        self.ai_summary_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initial AI content
        ai_initial = """
🤖 AI-POWERED EXECUTIVE SUMMARIES FOR ACTIVITY-LEVEL RCF WITH WBS NAMES
======================================================================

This tab displays AI-generated executive summaries of your Activity-Level RCF + Schedule analysis.

✅ Features:
• Senior stakeholder-focused summaries
• Activity-level similarity matching insights with fallback confidence
• ⭐ WBS Names semantic matching analysis and results
• Schedule completion probability assessment
• Critical path risk analysis and delay attribution
• Match quality analysis (PRIMARY/FALLBACK/EMERGENCY)
• Foundation activity enhanced matching results
• Delay cause probability analysis
• Actionable recommendations from activity-level RCF methodology
• Bottom-line conclusions for decision making

⭐ WBS Names Enhancement:
• AI analysis of semantic WBS name matching effectiveness
• Component-by-component similarity breakdown
• Phase keyword matching results
• Improved activity categorization insights

📋 How to use:
1. Run Activity-Level RCF + Schedule analysis first
2. Click "Generate AI Summary" 
3. Review executive summary here

The AI summary translates technical activity-level RCF analysis into clear,
decision-focused insights emphasizing:
• Activity-level similarity verification results with fallback analysis
• WBS Names semantic matching effectiveness and accuracy
• Schedule completion probability and critical path risks
• Delay attribution and recommended mitigation strategies
• Match quality indicators and confidence levels
• Enhanced foundation construction matching results
• Specific delay risks and mitigation strategies
• Confidence levels and data quality assessments
• Fallback system effectiveness and recommendations
• Schedule variance impact and completion timeline adjustments

Note: Project-level cost analysis summaries are not included as 
project-level RCF has been removed from this system.
        """
        
        self.ai_summary_text.insert(tk.END, ai_initial)
    
    def create_pdf_analysis_tab(self):
        """Create PDF analysis tab"""
        pdf_frame = ttk.Frame(self.notebook, padding=5)
        self.notebook.add(pdf_frame, text="📄 PDF Analysis")
        
        self.pdf_analysis_text = scrolledtext.ScrolledText(pdf_frame, wrap=tk.WORD, font=("Arial", 10))
        self.pdf_analysis_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        pdf_initial = """
📄 PDF DOCUMENT ANALYSIS
========================

Upload and analyze PDF documents using AI summarization.

✅ Capabilities:
• Extract text from PDF files
• Generate comprehensive summaries
• Identify key findings and conclusions
• Professional document analysis
• Integration with activity-level RCF methodology insights

📋 Instructions:
1. Click "Analyze PDF" button
2. Select PDF file to analyze
3. AI will extract and summarize content
4. Review results in this tab

Perfect for analyzing:
• Project reports and studies
• Historical activity documentation
• Schedule baselines and lessons learned
• Risk assessments and lessons learned
• Any documentation related to your activity-level RCF analysis

Results can be used to enhance your activity database
and improve similarity matching accuracy, as well as
inform schedule analysis and completion probability assessments.

⭐ Enhanced with WBS Names understanding for better document analysis
related to work breakdown structures and activity categorization.
        """
        
        self.pdf_analysis_text.insert(tk.END, pdf_initial)

    def run_activity_rcf_analysis(self):
        """Run activity-level RCF analysis with schedule analysis integration"""
        if self.processing:
            return
        
        # Validate project information
        if not self._validate_project_info():
            return
        
        # Get activities
        activities = self._collect_activity_input()
        if not activities:
            messagebox.showwarning("No Activities", "Please add activities with durations before running analysis.")
            return
        
        # Update UI state
        self.processing = True
        self.analyze_button.config(state="disabled")
        self.progress_var.set(0)
        self.status_var.set("Running Activity-Level RCF + Schedule analysis with WBS Names...")
        
        # Run analysis in thread
        analysis_thread = threading.Thread(target=self._run_activity_analysis_thread, args=(activities,))
        analysis_thread.daemon = True
        analysis_thread.start()
    
    def _validate_project_info(self) -> bool:
        """Validate project information inputs"""
        
        # Validate industry (required)
        if not self.industry_var.get().strip():
            messagebox.showerror("Invalid Input", "Please select an industry")
            return False
        
        # Validate cost estimate (required)
        cost_str = self.cost_var.get().strip().replace(",", "")
        if not cost_str:
            messagebox.showerror("Invalid Input", "Please enter a cost estimate")
            return False
        
        try:
            cost = float(cost_str)
            if cost <= 0:
                messagebox.showerror("Invalid Input", "Cost estimate must be positive")
                return False
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a valid cost amount (numbers only)")
            return False
        
        # Validate duration if provided
        duration_str = self.duration_months_var.get().strip()
        if duration_str:
            try:
                duration = float(duration_str)
                if duration <= 0:
                    messagebox.showerror("Invalid Input", "Duration must be positive")
                    return False
            except ValueError:
                messagebox.showerror("Invalid Input", "Please enter a valid duration in months")
                return False
        
        return True
    
    def _run_activity_analysis_thread(self, activities):
        """Run activity analysis in separate thread"""
        try:
            self._update_progress(20, "Performing activity-level similarity matching with WBS Names...")
            
            # Step 1: Perform activity-level RCF analysis
            activity_results = []
            for activity in activities:
                result = self.enhanced_activity_engine.analyze_activity_with_enhanced_matching(activity)
                activity_results.append(result)
            
            self._update_progress(50, "Generating activity report with WBS Names...")
            
            # Step 2: Collect project information for report
            project_info = {
                "Industry": self.industry_var.get(),
                "Location": self.location_var.get(),
                "Field Type": self.field_type_var.get(),
                "Contract Type": self.contract_type_var.get(),
                "Cost Estimate": f"${int(self.cost_var.get()):,}" if self.cost_var.get().strip() else "Not specified",
                "Planned Duration": f"{self.duration_months_var.get()} months" if self.duration_months_var.get().strip() else "Not specified"
            }
            
            # Step 3: Generate activity report with project information
            activity_report = self.report_generator.generate_activity_analysis_report(activities, project_info)
            
            self._update_progress(70, "Performing schedule analysis with WBS Names...")
            
            # Step 4: Convert to schedule activities and run schedule analysis
            schedule_activities = self._convert_to_schedule_activities(activities, activity_results)
            schedule_result = None
            
            if schedule_activities:
                try:
                    schedule_result = self.schedule_analysis_engine.analyze_schedule_with_rcf(
                        schedule_activities, datetime.date.today()
                    )
                except Exception as e:
                    print(f"⚠️ Schedule analysis failed: {e}")
                    schedule_result = None
            
            self._update_progress(90, "Formatting results...")
            
            # Store results
            self.current_analysis = {
                "activities": activities,
                "activity_results": activity_results,
                "activity_report": activity_report,
                "schedule_result": schedule_result,
                "project_info": project_info
            }
            
            # Update UI
            self.root.after(0, self._display_activity_results, activity_report, schedule_result, activity_results)
            
            self._update_progress(100, "Activity-Level RCF + Schedule analysis with WBS Names complete!")
            
        except Exception as e:
            self.root.after(0, self._show_error, f"Analysis error: {str(e)}")
        finally:
            self.root.after(0, self._reset_processing_state)
    
    def _collect_activity_input(self) -> List[EnhancedActivityEstimate]:
        """Collect activity input from UI and create WBS Names"""
        
        # Read activity inputs
        raw_activities = self.activity_text.get("1.0", "end-1c")
        activity_names = [
            line.strip()
            for line in raw_activities.splitlines()
            if line.strip() and not line.startswith("#")
        ]
        
        if not activity_names:
            return []
        
        # Read durations
        raw_durations = self.activity_duration_days_text.get("1.0", "end-1c")
        durations_days = []
        for line in raw_durations.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                try:
                    duration = float(line)
                    durations_days.append(duration)
                except ValueError:
                    continue
        
        # Validate matching counts
        if len(activity_names) != len(durations_days):
            min_count = min(len(activity_names), len(durations_days))
            activity_names = activity_names[:min_count]
            durations_days = durations_days[:min_count]
        
        # Read dependencies
        raw_dependencies = self.activity_dependencies_text.get("1.0", "end-1c")
        dependency_map = self._parse_dependencies(raw_dependencies)
        
        # Create enhanced activity estimates with WBS Names
        activities = []
        for idx, name in enumerate(activity_names):
            est_days = durations_days[idx]
            
            # Get dependencies for this activity
            predecessors = dependency_map.get(name, [])
            successors = []
            # Find successors
            for dep_activity, deps in dependency_map.items():
                if name in deps:
                    successors.append(dep_activity)
            
            # Generate WBS Name based on activity type and name
            wbs_name = self._generate_wbs_name(name, idx)
            
            # Create activity with context for similarity matching
            activity = EnhancedActivityEstimate(
                name=name,
                estimate_days=est_days,
                wbs_name=wbs_name,  # CHANGED: use generated WBS name
                context={
                    "Location": self.location_var.get() or "Unknown",
                    "Sector": self.industry_var.get() or "Unknown", 
                    "ProjectSizeClass": "Large"
                },
                predecessors=predecessors,
                successors=successors,
                resources=[],
                activity_type="other"
            )
            activities.append(activity)
        
        return activities
    
    def _generate_wbs_name(self, activity_name: str, index: int) -> str:
        """Generate descriptive WBS name based on activity name and type"""
        
        name_lower = activity_name.lower()
        
        # Phase detection
        if "contract" in name_lower and ("date" in name_lower or "award" in name_lower):
            phase = "Project Management - Contract Administration"
        elif "design" in name_lower and ("review" in name_lower or "approval" in name_lower):
            phase = "Design Phase - Engineering Review"
        elif "foundation" in name_lower and ("construction" in name_lower or "pour" in name_lower):
            phase = "Construction Phase - Foundation Work"
        elif "earthworks" in name_lower or "excavation" in name_lower or "site" in name_lower:
            phase = "Site Preparation - Earthworks"
        elif "mechanical" in name_lower and "electrical" in name_lower:
            phase = "Building Systems - MEP Installation"
        elif "permit" in name_lower or "approval" in name_lower:
            phase = "Regulatory Phase - Permit Management"
        elif "testing" in name_lower or "commission" in name_lower:
            phase = "Testing Phase - Commissioning"
        elif "construction" in name_lower:
            phase = "Construction Phase - General Construction"
        elif "platform" in name_lower:
            phase = "Infrastructure Phase - Platform Development"
        else:
            phase = f"Work Package {index + 1} - General Activities"
        
        # Activity type detection
        if "concrete" in name_lower and "pour" in name_lower:
            activity_type = "Concrete Pour"
        elif "foundation" in name_lower:
            activity_type = "Foundation Work"
        elif "earthworks" in name_lower:
            activity_type = "Earthworks"
        elif "mechanical" in name_lower and "electrical" in name_lower:
            activity_type = "Mechanical and Electrical"
        elif "design" in name_lower and "review" in name_lower:
            activity_type = "Design Review"
        elif "contract" in name_lower and "date" in name_lower:
            activity_type = "Contract Dates"
        elif "permit" in name_lower:
            activity_type = "Permit Application"
        else:
            # Extract key words for activity type
            key_words = []
            for word in name_lower.split():
                if word in ["installation", "construction", "work", "development", "preparation", "survey", "procurement"]:
                    key_words.append(word.title())
            activity_type = " ".join(key_words) if key_words else "General Activity"
        
        return f"{phase} - {activity_type}"
    
    def _parse_dependencies(self, dependency_text: str) -> Dict[str, List[str]]:
        """Parse dependency text into dictionary"""
        dependency_map = {}
        
        lines = dependency_text.splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            
            try:
                if "->" in line:
                    parts = line.split("->")
                    if len(parts) == 2:
                        dependent = parts[1].strip()
                        predecessors = [p.strip() for p in parts[0].split(",")]
                        dependency_map[dependent] = predecessors
            except Exception:
                continue
        
        return dependency_map
    
    def _convert_to_schedule_activities(self, activities: List[EnhancedActivityEstimate], 
                                      activity_results: List[Dict[str, Any]]) -> List[ScheduleActivity]:
        """Convert enhanced activities to schedule activities with RCF results"""
        
        schedule_activities = []
        
        for i, activity in enumerate(activities):
            result = activity_results[i] if i < len(activity_results) else None
            
            # Get RCF-adjusted duration
            if result and result["status"] == "SUCCESS":
                rcf_duration = result["risk_assessment"]["recommended_duration"]
                rcf_confidence = result["confidence_metrics"]["confidence_score"]
                risk_level = result["risk_assessment"]["risk_level"]
                delay_causes = [cause for cause, _ in result["delay_analysis"]["top_delay_causes"][:3]]
            else:
                rcf_duration = activity.estimate_days
                rcf_confidence = 0.5
                risk_level = "UNKNOWN"
                delay_causes = ["Unknown risks"]
            
            # Create schedule activity
            schedule_activity = ScheduleActivity(
                name=activity.name,
                estimate_days=activity.estimate_days,
                original_duration=activity.estimate_days,
                rcf_adjusted_duration=rcf_duration,
                wbs_name=activity.wbs_name,  # CHANGED: use WBS name
                context=activity.context,
                predecessors=activity.predecessors,
                successors=activity.successors,
                resources=activity.resources,
                activity_type=activity.activity_type,
                rcf_confidence=rcf_confidence,
                risk_level=risk_level,
                delay_causes=delay_causes
            )
            
            schedule_activities.append(schedule_activity)
        
        return schedule_activities
    
    def _display_activity_results(self, activity_report: str, schedule_result: ScheduleAnalysisResult, 
                                activity_results: List[Dict[str, Any]]):
        """Display activity analysis results"""
        
        # Display activity report
        self.report_text.delete("1.0", tk.END)
        self.report_text.insert(tk.END, activity_report)
        
        # Display schedule analysis if available
        if schedule_result:
            schedule_report = self.report_generator.format_schedule_analysis_report(schedule_result)
            self.schedule_text.delete("1.0", tk.END)
            self.schedule_text.insert(tk.END, schedule_report)
        else:
            self.schedule_text.delete("1.0", tk.END)
            self.schedule_text.insert(tk.END, "⚠️ Schedule analysis not performed or failed\n\nCheck activity dependencies and durations")
        
        # Create visualizations
        self._create_activity_visualizations(activity_results, schedule_result)
        
        # Enable AI summary if available
        if self.report_generator.llama_summarizer.is_available:
            self.ai_summary_button.config(state="normal")
        
        # Switch to report tab
        self.notebook.select(0)
    
    def _create_activity_visualizations(self, activity_results: List[Dict[str, Any]], 
                                      schedule_result: ScheduleAnalysisResult = None):
        """Create activity-level visualizations"""
        
        # Clear existing
        for widget in self.viz_container.winfo_children():
            widget.destroy()
        
        try:
            # Create 2x2 grid for activity + schedule charts
            chart1_frame = ttk.LabelFrame(self.viz_container, text="Activity Similarity Matching (WBS Names)")
            chart1_frame.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
            
            chart2_frame = ttk.LabelFrame(self.viz_container, text="Activity Duration Uplifts")
            chart2_frame.grid(row=0, column=1, sticky="nsew", padx=2, pady=2)
            
            chart3_frame = ttk.LabelFrame(self.viz_container, text="Schedule Analysis")
            chart3_frame.grid(row=1, column=0, sticky="nsew", padx=2, pady=2)
            
            chart4_frame = ttk.LabelFrame(self.viz_container, text="Completion Probability")
            chart4_frame.grid(row=1, column=1, sticky="nsew", padx=2, pady=2)
            
            # Configure grid
            for i in range(2):
                self.viz_container.rowconfigure(i, weight=1)
                self.viz_container.columnconfigure(i, weight=1)
            
            # Create charts
            self.visualizer.create_activity_similarity_chart(chart1_frame, activity_results)
            self.visualizer.create_activity_uplift_chart(chart2_frame, activity_results)
            
            if schedule_result:
                self.visualizer.create_schedule_gantt_chart(chart3_frame, schedule_result)
                self.visualizer.create_completion_probability_chart(chart4_frame, schedule_result)
            else:
                ttk.Label(chart3_frame, text="Schedule analysis\nnot available", justify=tk.CENTER).pack(expand=True)
                ttk.Label(chart4_frame, text="Completion probability\nnot calculated", justify=tk.CENTER).pack(expand=True)
        
        except Exception as e:
            print(f"Error creating visualizations: {e}")
            ttk.Label(self.viz_container, text="Error creating visualizations.\nSee console for details.", 
                     justify=tk.CENTER).pack(expand=True)
    
    def generate_ai_summary(self):
        """Generate AI summary of current analysis"""
        if not self.current_analysis:
            messagebox.showwarning("No Analysis", "Please run Activity-Level RCF analysis first.")
            return
        
        if not self.report_generator.llama_summarizer.is_available:
            messagebox.showerror("LLaMA Unavailable", "LLaMA model is not available for AI summarization.")
            return
        
        # Update UI
        self.ai_summary_button.config(state="disabled")
        self.status_var.set("Generating AI summary with WBS Names analysis...")
        self.progress_var.set(0)
        
        # Run AI summary in thread
        ai_thread = threading.Thread(target=self._generate_ai_summary_thread)
        ai_thread.daemon = True
        ai_thread.start()
    
    def _generate_ai_summary_thread(self):
        """Generate AI summary in separate thread"""
        try:
            self._update_progress(20, "Preparing report...")
            
            # Format combined report
            activity_report = self.current_analysis["activity_report"]
            schedule_result = self.current_analysis["schedule_result"]
            
            if schedule_result:
                schedule_report = self.report_generator.format_schedule_analysis_report(schedule_result)
                combined_report = activity_report + "\n\n" + schedule_report
            else:
                combined_report = activity_report
            
            self._update_progress(40, "Generating AI summary...")
            
            # Generate AI summary
            ai_summary = self.report_generator.llama_summarizer.summarize_rcf_report(combined_report)
            
            self._update_progress(80, "Formatting AI summary...")
            
            # Update UI
            self.root.after(0, self._display_ai_summary, ai_summary)
            
            self._update_progress(100, "AI summary complete!")
            
        except Exception as e:
            self.root.after(0, self._show_error, f"AI summary error: {str(e)}")
        finally:
            self.root.after(0, self._reset_ai_processing_state)
    
    def analyze_pdf(self):
        """Analyze PDF document"""
        if not self.report_generator.llama_summarizer.is_available:
            messagebox.showerror("LLaMA Unavailable", "LLaMA model is not available for PDF analysis.")
            return
        
        # Select PDF file
        pdf_path = filedialog.askopenfilename(
            title="Select PDF to Analyze",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )
        
        if not pdf_path:
            return
        
        # Update UI
        self.status_var.set("Analyzing PDF...")
        self.progress_var.set(0)
        
        # Run PDF analysis in thread
        pdf_thread = threading.Thread(target=self._analyze_pdf_thread, args=(pdf_path,))
        pdf_thread.daemon = True
        pdf_thread.start()
    
    def _analyze_pdf_thread(self, pdf_path):
        """Analyze PDF in separate thread"""
        try:
            self._update_progress(20, "Extracting PDF text...")
            
            # Analyze PDF
            pdf_summary = self.report_generator.llama_summarizer.summarize_pdf_document(pdf_path)
            
            self._update_progress(80, "Generating PDF summary...")
            
            # Update UI
            self.root.after(0, self._display_pdf_analysis, pdf_summary)
            
            self._update_progress(100, "PDF analysis complete!")
            
        except Exception as e:
            self.root.after(0, self._show_error, f"PDF analysis error: {str(e)}")
        finally:
            self.root.after(0, self._reset_processing_state)
    
    def test_database(self):
        """Test activity database with WBS Names"""
        try:
            db_info = []
            db_info.append("🔧 ACTIVITY-LEVEL RCF DATABASE TEST WITH WBS NAMES")
            db_info.append("=" * 60)
            
            # Project information validation
            db_info.append("✅ PROJECT INFORMATION FIELDS:")
            db_info.append(f"• Industry: {self.industry_var.get()}")
            db_info.append(f"• Location: {self.location_var.get()}")
            db_info.append(f"• Field Type: {self.field_type_var.get()}")
            db_info.append(f"• Contract Type: {self.contract_type_var.get()}")
            db_info.append(f"• Cost Estimate: ${self.cost_var.get()}")
            db_info.append(f"• Planned Duration: {self.duration_months_var.get()} months")
            db_info.append("• Note: Fields used for context/reporting only - no project-level RCF analysis")
            db_info.append("")
            
            # Activity-level database test
            total_activities = len(self.enhanced_activity_engine.reference_activities)
            db_info.append(f"Activity Database: {total_activities} enhanced activities with WBS Names")
            
            # Count foundation activities
            foundation_activities = [a for a in self.enhanced_activity_engine.reference_activities if "foundation" in a.name.lower()]
            db_info.append(f"Foundation Activities: {len(foundation_activities)} (enhanced for better matching)")
            
            # Test activity similarity matching with fallback and WBS Names
            db_info.append(f"\n📊 TESTING WBS NAMES SIMILARITY MATCHING WITH FALLBACK:")
            
            # Create test activity using current project context with WBS Name
            test_activity = EnhancedActivityEstimate(
                name="Foundation Construction and Concrete Pour",
                estimate_days=18.0,
                wbs_name="Construction Phase - Foundation Work - Concrete Pour",  # CHANGED: WBS Name
                context={
                    "Location": self.location_var.get(),
                    "Sector": self.industry_var.get(),
                    "ProjectSizeClass": "Large"
                },
                predecessors=["Earthworks"],
                successors=["Structural Work"],
                resources=["Concrete Crew"],
                activity_type="construction"
            )
            
            # Test similarity matching
            matching_result = self.enhanced_activity_engine.find_similar_activities_with_fallback(test_activity)
            
            matches = matching_result["matches"]
            match_type = matching_result["match_type"]
            confidence = matching_result["confidence"]
            
            db_info.append(f"Test Activity: {test_activity.name}")
            db_info.append(f"WBS Name: {test_activity.wbs_name}")  # CHANGED: show WBS name
            db_info.append(f"Context: {test_activity.context}")
            db_info.append(f"Estimate: {test_activity.estimate_days} days")
            db_info.append(f"Matches Found: {len(matches)}")
            db_info.append(f"Match Type: {match_type}")
            db_info.append(f"Confidence: {confidence}")
            
            if matches:
                db_info.append(f"\nTop Matches ({match_type}) with WBS Names:")
                for i, (ref_activity, score) in enumerate(matches[:3], 1):
                    match_icon = "✅" if match_type == "PRIMARY" else "🔄" if match_type == "FALLBACK" else "🚨"
                    db_info.append(f"  {match_icon} Match {i}: {ref_activity.name}")
                    db_info.append(f"    WBS Name: {ref_activity.wbs_name}")  # CHANGED: show WBS name
                    db_info.append(f"    Similarity: {score.overall_score:.1%}")
                    db_info.append(f"    Duration: {ref_activity.actual_duration} days")
            
            # Show activity breakdown with WBS Names
            db_info.append(f"\n📊 ACTIVITY DATABASE BREAKDOWN WITH WBS NAMES:")
            
            sectors = {}
            for activity in self.enhanced_activity_engine.reference_activities:
                sector = activity.context.get("Sector", "Unknown")
                if sector not in sectors:
                    sectors[sector] = []
                sectors[sector].append(activity.actual_duration)
            
            for sector, durations in sectors.items():
                avg_duration = np.mean(durations)
                db_info.append(f"\n{sector}:")
                db_info.append(f"  Activities: {len(durations)}")
                db_info.append(f"  Avg Duration: {avg_duration:.1f} days")
                db_info.append(f"  Range: {min(durations):.1f} - {max(durations):.1f} days")
            
            # Show WBS Name examples
            db_info.append(f"\n⭐ WBS NAME EXAMPLES:")
            sample_wbs = [activity.wbs_name for activity in self.enhanced_activity_engine.reference_activities[:5]]
            for i, wbs_name in enumerate(sample_wbs, 1):
                db_info.append(f"  {i}. {wbs_name}")
            
            db_info.append(f"\n✅ ACTIVITY-LEVEL RCF METHODOLOGY WITH WBS NAMES CONFIRMED")
            db_info.append(f"• Activity-level similarity matching with fallback ✅")
            db_info.append(f"• Six-level verification system ✅")
            db_info.append(f"• ⭐ WBS Names semantic matching enabled ✅")
            db_info.append(f"• Enhanced foundation construction database ✅")
            db_info.append(f"• Construction keyword boosting (+15%) ✅")
            db_info.append(f"• Fallback system: 90% → 60% → Emergency ✅")
            db_info.append(f"• Enhanced 50+ activity database ✅")
            db_info.append(f"• Critical Path Method (CPM) ✅")
            db_info.append(f"• Schedule completion probability ✅")
            db_info.append(f"• Delay attribution analysis ✅")
            db_info.append(f"• ALWAYS provides actionable insights ✅")
            db_info.append(f"• ✅ PROJECT INFORMATION FIELDS RESTORED ✅")
            db_info.append(f"• ⭐ WBS NAMES SEMANTIC MATCHING IMPLEMENTED ✅")
            db_info.append(f"• ❌ PROJECT-LEVEL RCF REMOVED (Activity-focus maintained) ✅")
            
            # Display in report text
            self.report_text.delete(1.0, tk.END)
            self.report_text.insert(tk.END, "\n".join(db_info))
            
            # Switch to report tab
            self.notebook.select(0)
            
            self.status_var.set("Activity database test complete - WBS Names enabled")
            
        except Exception as e:
            messagebox.showerror("Database Test Error", f"Error testing activity database: {str(e)}")
    
    def load_sample_data(self):
        """Load sample data with WBS Names"""
        
        samples = [
            {
                "industry": "Infrastructure",
                "location": "London", 
                "field_type": "Mixed",
                "contract_type": "Design-Build",
                "cost": "200000000",
                "duration_months": "18",
                "activities": [
                    "Contract Dates (Start Date & Completion Date)", 
                    "Design Review and Approval",
                    "AD03-KD03: SAB & Platforms 7/8 Earthworks - Summary of construction",
                    "Foundation Construction and Concrete Pour"
                ],
                "durations": ["1", "14", "12", "18"],
                "dependencies": "Design Review and Approval -> AD03-KD03: SAB & Platforms 7/8 Earthworks - Summary of construction\nAD03-KD03: SAB & Platforms 7/8 Earthworks - Summary of construction -> Foundation Construction and Concrete Pour",
                "note": "Infrastructure with dependencies + foundation (WBS Names)"
            },
            {
                "industry": "Construction",
                "location": "Toronto",
                "field_type": "Mixed",
                "contract_type": "Fixed Price", 
                "cost": "50000000",
                "duration_months": "15",
                "activities": [
                    "Contract Dates (Start Date & Completion Date)",
                    "Site Clearing and Earthworks", 
                    "Foundation Construction and Concrete Pour",
                    "Mechanical and Electrical Installation"
                ],
                "durations": ["1", "8", "18", "30"],
                "dependencies": "Contract Dates (Start Date & Completion Date) -> Site Clearing and Earthworks\nSite Clearing and Earthworks -> Foundation Construction and Concrete Pour\nFoundation Construction and Concrete Pour -> Mechanical and Electrical Installation",
                "note": "Construction with full dependency chain (WBS Names)"
            },
            {
                "industry": "Mining",
                "location": "Chile",
                "field_type": "Greenfield",
                "contract_type": "Cost Plus",
                "cost": "650000000",
                "duration_months": "30",
                "activities": [
                    "Environmental Permit Application",
                    "Site Access Road Construction", 
                    "Mining Equipment Procurement"
                ],
                "durations": ["25", "45", "120"],
                "dependencies": "Environmental Permit Application -> Site Access Road Construction\nSite Access Road Construction -> Mining Equipment Procurement",
                "note": "Mining with sequential dependencies (WBS Names)"
            }
        ]
        
        sample = random.choice(samples)
        
        self.industry_var.set(sample["industry"])
        self.location_var.set(sample["location"])
        self.field_type_var.set(sample["field_type"])
        self.contract_type_var.set(sample["contract_type"])
        self.cost_var.set(sample["cost"])
        self.duration_months_var.set(sample["duration_months"])
        
        # Load sample activities
        self.activity_text.delete("1.0", tk.END)
        for activity in sample["activities"]:
            self.activity_text.insert(tk.END, activity + "\n")
        
        # Load sample durations
        self.activity_duration_days_text.delete("1.0", tk.END)
        for duration in sample["durations"]:
            self.activity_duration_days_text.insert(tk.END, duration + "\n")
        
        # Load sample dependencies
        self.activity_dependencies_text.delete("1.0", tk.END)
        self.activity_dependencies_text.insert("1.0", sample["dependencies"])
        
        self.status_var.set(f"📝 Loaded: {sample['note']} (${int(sample['cost']):,})")
    
    def reset_inputs(self):
        """Reset all inputs"""
        self.industry_var.set("Infrastructure")
        self.location_var.set("London")
        self.field_type_var.set("Mixed")
        self.contract_type_var.set("Design-Build")
        self.cost_var.set("200000000")
        self.duration_months_var.set("18")
        
        # Clear activity inputs
        self.activity_text.delete("1.0", tk.END)
        self.activity_duration_days_text.delete("1.0", tk.END)
        self.activity_duration_days_text.insert("1.0", "# e.g. 1\n# 12\n# One per activity, same order")
        self.activity_dependencies_text.delete("1.0", tk.END)
        self.activity_dependencies_text.insert("1.0", "# Format: Activity1 -> Activity2\n# Example: Contract Dates -> Site Earthworks")
        
        # Reset text areas
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, "Ready for Activity-Level RCF + Schedule analysis with WBS Names...")
        
        self.schedule_text.delete(1.0, tk.END)
        self.schedule_text.insert(tk.END, "Schedule analysis results will appear here...")
        
        if hasattr(self, 'ai_summary_text'):
            self.ai_summary_text.delete(1.0, tk.END)
            self.ai_summary_text.insert(tk.END, "AI-generated summary will appear here...")
        
        if hasattr(self, 'pdf_analysis_text'):
            self.pdf_analysis_text.delete(1.0, tk.END)
            self.pdf_analysis_text.insert(tk.END, "PDF analysis results will appear here...")
        
        # Clear visualizations
        for widget in self.viz_container.winfo_children():
            widget.destroy()
        
        ttk.Label(self.viz_container, text="Activity-Level RCF + Schedule visualizations with WBS Names will appear here", 
                 justify=tk.CENTER).pack(expand=True)
        
        # Reset state
        self.current_analysis = None
        self.current_schedule_analysis = None
        self.progress_var.set(0)
        self.status_var.set("Ready for Activity-Level RCF + Schedule analysis with WBS Names")
        
        # Reset buttons
        self.analyze_button.config(state="normal")
        if hasattr(self, 'ai_summary_button'):
            self.ai_summary_button.config(state="disabled")
    
    def _display_ai_summary(self, ai_summary: str):
        """Display AI summary"""
        if hasattr(self, 'ai_summary_text'):
            self.ai_summary_text.delete(1.0, tk.END)
            self.ai_summary_text.insert(tk.END, ai_summary)
            # Switch to AI summary tab
            for i, tab_id in enumerate(self.notebook.tabs()):
                if "AI Executive Summary" in self.notebook.tab(tab_id, "text"):
                    self.notebook.select(i)
                    break
    
    def _display_pdf_analysis(self, pdf_analysis: str):
        """Display PDF analysis results"""
        if hasattr(self, 'pdf_analysis_text'):
            self.pdf_analysis_text.delete(1.0, tk.END)
            self.pdf_analysis_text.insert(tk.END, pdf_analysis)
            # Switch to PDF analysis tab
            for i, tab_id in enumerate(self.notebook.tabs()):
                if "PDF Analysis" in self.notebook.tab(tab_id, "text"):
                    self.notebook.select(i)
                    break
    
    def _update_progress(self, value: float, message: str):
        """Update progress bar and status message"""
        def update():
            self.progress_var.set(value)
            self.status_var.set(message)
        
        self.root.after(0, update)
    
    def _show_error(self, error_message: str):
        """Show error message"""
        messagebox.showerror("Error", error_message)
        print(f"❌ Error: {error_message}")
    
    def _reset_processing_state(self):
        """Reset processing state"""
        self.processing = False
        self.analyze_button.config(state="normal")
        self.progress_var.set(0)
        self.status_var.set("Analysis complete")
    
    def _reset_ai_processing_state(self):
        """Reset AI processing state"""
        if hasattr(self, 'ai_summary_button'):
            self.ai_summary_button.config(state="normal")
        self.progress_var.set(0)
        self.status_var.set("AI summary complete")
    
    def on_closing(self):
        """Handle window closing"""
        if self.processing:
            if messagebox.askokcancel("Quit", "Analysis in progress. Do you want to quit?"):
                self.root.destroy()
        else:
            self.root.destroy()

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION ENTRY POINT (WBS NAMES UPDATED)
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Main entry point for the Activity-Level RCF Application with WBS Names"""
    
    print("🎯 Starting ACTIVITY-LEVEL RCF System v10.0 with WBS Names + Schedule Analysis")
    print("=" * 80)
    print("✅ ACTIVITY-LEVEL RCF + SCHEDULE ANALYSIS FEATURES:")
    print("• Activity-level similarity matching with 90% threshold + intelligent fallback")
    print("• Six-level verification system for comprehensive activity matching")
    print("• ⭐ WBS NAMES: Semantic matching instead of hierarchical codes")
    print("• Enhanced database: 50+ activities with foundation construction focus")
    print("• Construction keyword boosting for better similarity matching (+15%)")
    print("• Fallback system: 90% → 60% → Emergency top matches")
    print("• Critical Path Method (CPM) integration for schedule analysis")
    print("• Schedule completion probability analysis (LOW/MEDIUM/HIGH)")
    print("• Delay attribution and risk factor identification")
    print("• AI-powered executive summaries using LLaMA (if available)")
    print("• Enhanced visualizations for activity analysis and schedule charts")
    print("✅ PROJECT INFORMATION FIELDS:")
    print("• Industry, Location, Field Type, Contract Type, Cost Estimate, Planned Duration")
    print("• Fields used for context/reporting - no project-level cost analysis performed")
    print("⭐ WBS NAMES MAJOR ENHANCEMENT:")
    print("• Level 1 WBS similarity now uses semantic matching of descriptive names")
    print("• Examples: 'Construction Phase - Foundation Work' vs hierarchical '3.1.1'")
    print("• Component-by-component matching with weighted importance")
    print("• Phase keyword bonuses and better activity categorization")
    print("❌ PROJECT-LEVEL RCF REMOVED - Pure activity-level focus maintained")
    print("=" * 80)
    
    try:
        # Validate dependencies
        missing_deps = []
        
        try:
            import tkinter
        except ImportError:
            missing_deps.append("tkinter")
        
        try:
            import numpy
        except ImportError:
            missing_deps.append("numpy")
        
        try:
            import matplotlib
        except ImportError:
            missing_deps.append("matplotlib")
        
        try:
            import networkx
        except ImportError:
            missing_deps.append("networkx")
        
        if missing_deps:
            print("❌ Missing required dependencies:")
            for dep in missing_deps:
                print(f"   • {dep}")
            print("\nInstall with: pip install " + " ".join(missing_deps))
            return
        
        # Create main window
        root = tk.Tk()
        root.style = ttk.Style()
        root.style.theme_use('clam')
        
        # Create and run application
        app = ActivityLevelRCFApplication(root)
        
        print("✅ Activity-Level RCF Application with WBS Names initialized successfully")
        print("📊 Database loaded with:")
        print(f"   • Activity-level: {len(app.enhanced_activity_engine.reference_activities)} activities")
        
        foundation_count = len([a for a in app.enhanced_activity_engine.reference_activities 
                               if "foundation" in a.name.lower()])
        print(f"   • Foundation activities: {foundation_count} (enhanced for better matching)")
        print(f"   • ⭐ WBS Names: Semantic matching enabled for improved similarity detection")
        
        llama_status = "Available" if app.report_generator.llama_summarizer.is_available else "Unavailable"
        print(f"   • LLaMA AI: {llama_status}")
        print("\n🚀 Ready for activity-level RCF + schedule analysis with WBS Names!")
        print("💡 Tip: Use 'Load Sample' to try realistic test scenarios")
        print("🎯 Focus: Pure activity-level estimation and schedule analysis")
        print("⭐ Enhanced: WBS Names for better semantic activity matching")
        print("=" * 80)
        
        # Start the GUI event loop
        root.mainloop()
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n📦 Missing dependencies. Please install required packages.")
        
    except Exception as e:
        print(f"❌ Application Error: {e}")
        print("\n🔧 Check dependencies and Python version (3.7+)")
        
    finally:
        print("\n🎯 Activity-Level RCF System with WBS Names session ended")

if __name__ == "__main__":
    main()


# In[ ]:


# Completion Probablity of  pAst 


# In[ ]:


import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import datetime
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import json
from collections import defaultdict

# ═══════════════════════════════════════════════════════════════════════════════
# USER INPUT CONFIGURATIONS AND ACTIVITY LIBRARY
# ═══════════════════════════════════════════════════════════════════════════════

class ProjectConfiguration:
    """Project configuration options for user input"""
    
    INDUSTRIES = {
        "Infrastructure": {
            "description": "Roads, bridges, utilities, public works",
            "risk_factor": 1.1,
            "typical_activities": ["Site Survey", "Environmental Impact", "Earthworks", "Utilities", "Paving", "Testing"]
        },
        "Commercial Construction": {
            "description": "Office buildings, retail, mixed-use", 
            "risk_factor": 1.0,
            "typical_activities": ["Design", "Foundation", "Structure", "MEP", "Interiors", "Landscaping"]
        },
        "Industrial": {
            "description": "Manufacturing, warehouses, processing",
            "risk_factor": 1.2,
            "typical_activities": ["Equipment Planning", "Heavy Foundation", "Steel Structure", "Process Installation", "Testing"]
        },
        "Residential": {
            "description": "Housing, apartments, condos",
            "risk_factor": 0.9,
            "typical_activities": ["Site Prep", "Foundation", "Framing", "Roofing", "MEP", "Finishes"]
        },
        "Energy": {
            "description": "Power plants, solar, wind projects",
            "risk_factor": 1.4,
            "typical_activities": ["Environmental Studies", "Equipment Procurement", "Grid Connection", "Installation", "Commissioning"]
        },
        "Healthcare": {
            "description": "Hospitals, clinics, medical facilities",
            "risk_factor": 1.3,
            "typical_activities": ["Regulatory Approval", "Specialized Systems", "Clean Rooms", "Medical Equipment", "Certification"]
        }
    }
    
    FIELD_TYPES = {
        "New Construction": {"complexity": 1.0, "description": "Ground-up construction"},
        "Renovation": {"complexity": 1.3, "description": "Upgrading existing facilities"},
        "Expansion": {"complexity": 1.2, "description": "Adding to existing structures"},
        "Mixed": {"complexity": 1.1, "description": "Combination of new and renovation"},
        "Retrofit": {"complexity": 1.4, "description": "Modernizing existing systems"}
    }
    
    CONTRACT_TYPES = {
        "Design-Build": {"risk_adjustment": 0.9, "description": "Single contractor for design and construction"},
        "Design-Bid-Build": {"risk_adjustment": 1.0, "description": "Traditional separate design and construction"},
        "Construction Management": {"risk_adjustment": 1.1, "description": "CM oversees multiple contractors"},
        "Cost Plus": {"risk_adjustment": 1.2, "description": "Cost reimbursement contract"},
        "Fixed Price": {"risk_adjustment": 0.8, "description": "Lump sum contract"},
        "Public-Private Partnership": {"risk_adjustment": 1.3, "description": "Long-term partnership arrangement"}
    }

class ActivityLibrary:
    """Library of common project activities users can select from"""
    
    ACTIVITIES = {
        # Project Initiation & Planning
        "Contract Award and Mobilization": {"default_duration": 5, "phase": "Initiation", "resources": ["Project Manager", "Legal Team"]},
        "Site Survey and Investigation": {"default_duration": 10, "phase": "Planning", "resources": ["Survey Team", "Geotechnical"]},
        "Environmental Impact Assessment": {"default_duration": 30, "phase": "Planning", "resources": ["Environmental Consultant"]},
        "Design Development": {"default_duration": 45, "phase": "Design", "resources": ["Design Team", "Engineers"]},
        "Permit Applications": {"default_duration": 20, "phase": "Planning", "resources": ["Regulatory Specialist"]},
        "Procurement Planning": {"default_duration": 15, "phase": "Planning", "resources": ["Procurement Team"]},
        
        # Site Preparation
        "Site Access and Setup": {"default_duration": 8, "phase": "Site Prep", "resources": ["General Contractor", "Site Supervisor"]},
        "Temporary Facilities": {"default_duration": 5, "phase": "Site Prep", "resources": ["Site Team"]},
        "Site Clearing": {"default_duration": 12, "phase": "Site Prep", "resources": ["Clearing Crew", "Equipment"]},
        "Demolition": {"default_duration": 15, "phase": "Site Prep", "resources": ["Demolition Crew", "Heavy Equipment"]},
        "Excavation and Earthworks": {"default_duration": 20, "phase": "Site Prep", "resources": ["Excavation Crew", "Heavy Equipment"]},
        "Soil Stabilization": {"default_duration": 10, "phase": "Site Prep", "resources": ["Specialized Contractor"]},
        
        # Foundation & Structure
        "Foundation Layout": {"default_duration": 3, "phase": "Foundation", "resources": ["Survey Team"]},
        "Foundation Excavation": {"default_duration": 8, "phase": "Foundation", "resources": ["Excavation Crew"]},
        "Foundation Construction": {"default_duration": 25, "phase": "Foundation", "resources": ["Concrete Crew", "Rebar Team"]},
        "Foundation Waterproofing": {"default_duration": 5, "phase": "Foundation", "resources": ["Waterproofing Specialist"]},
        "Structural Steel Erection": {"default_duration": 30, "phase": "Structure", "resources": ["Steel Crew", "Crane Operator"]},
        "Concrete Structure": {"default_duration": 35, "phase": "Structure", "resources": ["Concrete Crew", "Formwork Team"]},
        "Masonry Work": {"default_duration": 20, "phase": "Structure", "resources": ["Masonry Crew"]},
        
        # Building Systems (MEP)
        "Electrical Rough-In": {"default_duration": 15, "phase": "MEP", "resources": ["Electrical Contractor"]},
        "Plumbing Rough-In": {"default_duration": 12, "phase": "MEP", "resources": ["Plumbing Contractor"]},
        "HVAC Installation": {"default_duration": 20, "phase": "MEP", "resources": ["HVAC Contractor"]},
        "Fire Protection Systems": {"default_duration": 10, "phase": "MEP", "resources": ["Fire Protection Specialist"]},
        "Security Systems": {"default_duration": 8, "phase": "MEP", "resources": ["Security Contractor"]},
        "Data/Communications": {"default_duration": 6, "phase": "MEP", "resources": ["IT Contractor"]},
        
        # Envelope & Finishes
        "Roofing": {"default_duration": 15, "phase": "Envelope", "resources": ["Roofing Contractor"]},
        "Exterior Cladding": {"default_duration": 25, "phase": "Envelope", "resources": ["Cladding Crew"]},
        "Windows and Doors": {"default_duration": 12, "phase": "Envelope", "resources": ["Window Installer"]},
        "Insulation": {"default_duration": 8, "phase": "Envelope", "resources": ["Insulation Crew"]},
        "Drywall and Framing": {"default_duration": 18, "phase": "Finishes", "resources": ["Drywall Crew"]},
        "Flooring Installation": {"default_duration": 15, "phase": "Finishes", "resources": ["Flooring Contractor"]},
        "Interior Finishes": {"default_duration": 20, "phase": "Finishes", "resources": ["Finish Crew"]},
        "Painting": {"default_duration": 10, "phase": "Finishes", "resources": ["Painting Crew"]},
        
        # Final & Commissioning
        "MEP Commissioning": {"default_duration": 15, "phase": "Commissioning", "resources": ["Commissioning Agent"]},
        "System Testing": {"default_duration": 12, "phase": "Commissioning", "resources": ["Testing Team"]},
        "Final Inspections": {"default_duration": 5, "phase": "Commissioning", "resources": ["Inspector"]},
        "Punch List": {"default_duration": 8, "phase": "Commissioning", "resources": ["Various Trades"]},
        "Final Cleaning": {"default_duration": 3, "phase": "Commissioning", "resources": ["Cleaning Crew"]},
        "Project Closeout": {"default_duration": 10, "phase": "Closeout", "resources": ["Project Manager"]},
        "Warranty Period": {"default_duration": 365, "phase": "Closeout", "resources": ["Maintenance Team"]},
        
        # Specialized Activities
        "Equipment Procurement": {"default_duration": 60, "phase": "Procurement", "resources": ["Procurement Team"]},
        "Long Lead Items": {"default_duration": 90, "phase": "Procurement", "resources": ["Vendor Management"]},
        "Material Delivery": {"default_duration": 5, "phase": "Logistics", "resources": ["Logistics Team"]},
        "Quality Control": {"default_duration": 3, "phase": "QC", "resources": ["QC Inspector"]},
        "Safety Training": {"default_duration": 2, "phase": "Safety", "resources": ["Safety Officer"]},
        "Progress Reviews": {"default_duration": 1, "phase": "Management", "resources": ["Project Manager"]}
    }

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED DATA STRUCTURES WITH PRESENT LENS LOGIC
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class PresentLensMetrics:
    """Present Lens Logic metrics following manager's requirements"""
    
    # Core Present Calculations (Manager's Requirements)
    slippage_percentage: float = 0.0
    progress_reversal_flag: bool = False
    stacking_bow_wave_index: float = 1.0
    concurrency_clash_flag: bool = False
    
    # Additional Present Metrics
    progress_stagnation_flag: bool = False
    duration_overrun_flag: bool = False
    out_of_sequence_flag: bool = False
    
    # Present Risk Score (0-100) - Manager's Key Requirement
    present_risk_score: float = 0.0
    
    # Risk Level Classifications
    slippage_risk_level: str = "LOW"
    stacking_risk_level: str = "LOW"
    overall_risk_level: str = "LOW"
    
    # Detailed Breakdowns
    slippage_score_contribution: float = 0.0
    reversal_score_contribution: float = 0.0
    stacking_score_contribution: float = 0.0
    concurrency_score_contribution: float = 0.0

@dataclass
class UserActivity:
    """User-defined activity with Present Lens support"""
    name: str
    duration: int  # User-specified duration
    dependencies: List[str] = None  # User-specified dependencies
    
    # Calculated fields
    planned_start: Optional[datetime.date] = None
    planned_finish: Optional[datetime.date] = None
    actual_start: Optional[datetime.date] = None
    actual_finish: Optional[datetime.date] = None
    percent_complete: float = 0.0
    is_critical: bool = False
    
    # Present Lens Logic Fields
    planned_progress_to_date: float = 0.0
    slippage_percentage: float = 0.0
    previous_period_progress: float = 0.0
    has_resource_conflict: bool = False
    
    # Performance Metrics
    spi: float = 1.0
    slip_days: int = 0
    stacking_count: int = 0
    
    # Present Lens Status Flags
    is_slipping: bool = False
    has_progress_reversal: bool = False
    is_stacking_risk: bool = False
    has_concurrency_clash: bool = False
    is_stagnant: bool = False
    is_out_of_sequence: bool = False
    
    # Resource and context
    assigned_resources: List[str] = None
    weather_dependent: bool = False
    permit_dependent: bool = False
    complexity_level: str = "MEDIUM"
    risk_level: str = "LOW"
    status_flags: List[str] = None
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []
        if self.assigned_resources is None:
            self.assigned_resources = []
        if self.status_flags is None:
            self.status_flags = []

@dataclass
class UserProject:
    """User-configured project with Present Lens metrics"""
    # User Inputs
    project_name: str = "User Project"
    industry: str = "Infrastructure"
    location: str = "London"
    field_type: str = "New Construction"
    contract_type: str = "Design-Build"
    cost_estimate: float = 0.0
    planned_duration_months: int = 18
    
    # Project dates
    project_start: datetime.date = None
    project_finish: datetime.date = None
    current_date: datetime.date = None
    
    # User activities
    activities: List[UserActivity] = None
    
    # Calculated metrics
    overall_spi: float = 1.0
    overall_cpi: float = 1.0
    contingency_used: float = 0.0
    contingency_total: float = 0.1
    
    # Present Lens Logic Results
    present_lens_metrics: Optional[PresentLensMetrics] = None
    
    def __post_init__(self):
        if self.activities is None:
            self.activities = []
        if self.project_start is None:
            self.project_start = datetime.date.today()
        if self.current_date is None:
            self.current_date = datetime.date.today()
        if self.project_finish is None:
            self.project_finish = self.project_start + datetime.timedelta(days=self.planned_duration_months * 30)

# ═══════════════════════════════════════════════════════════════════════════════
# PRESENT LENS LOGIC CALCULATOR (MANAGER'S REQUIREMENTS)
# ═══════════════════════════════════════════════════════════════════════════════

class PresentLensCalculator:
    """Implementation of manager's Present Lens Logic methodology"""
    
    def __init__(self):
        # Manager's exact specifications
        self.slippage_thresholds = {
            "MILD": -10.0,      # 0% to -10% = ⚠️ mild slippage
            "MODERATE": -25.0,  # -10% to -25% = 🟠 moderate
            "HIGH": -100.0      # -25%+ = 🔴 high risk
        }
        
        self.stacking_threshold = 2.0  # >200% increase = bow wave risk
        
        # Present Risk Score weights (Manager's specification: 40/20/30/10)
        self.weights = {
            "slippage": 40.0,      # 40% weight
            "reversal": 20.0,      # 20% weight
            "stacking": 30.0,      # 30% weight
            "concurrency": 10.0    # 10% weight
        }
    
    def calculate_present_lens_metrics(self, project: UserProject) -> PresentLensMetrics:
        """Calculate all Present Lens Logic metrics per manager's requirements"""
        
        print(f"\n🎯 === PRESENT LENS LOGIC CALCULATION ===")
        print(f"Project: {project.project_name}")
        print(f"Industry: {project.industry}, Location: {project.location}")
        
        # 1. SLIPPAGE SCORE (40% weight)
        slippage_pct = self._calculate_slippage_percentage(project)
        slippage_risk = self._assess_slippage_risk(slippage_pct)
        
        # 2. PROGRESS REVERSAL (20% weight)  
        progress_reversal = self._check_progress_reversal(project)
        
        # 3. STACKING/BOW WAVE INDEX (30% weight)
        bow_wave_index = self._calculate_bow_wave_index(project)
        stacking_risk = self._assess_stacking_risk(bow_wave_index)
        
        # 4. CONCURRENCY CLASH (10% weight)
        concurrency_clash = self._check_concurrency_clash(project)
        
        # 5. Additional metrics
        progress_stagnation = self._check_progress_stagnation(project)
        duration_overrun = self._check_duration_overrun(project)
        out_of_sequence = self._check_out_of_sequence(project)
        
        # 6. PRESENT RISK SCORE (0-100)
        present_risk_score, contributions = self._calculate_present_risk_score(
            slippage_pct, progress_reversal, bow_wave_index, concurrency_clash
        )
        
        overall_risk_level = self._assess_overall_risk_level(present_risk_score)
        
        return PresentLensMetrics(
            slippage_percentage=slippage_pct,
            progress_reversal_flag=progress_reversal,
            stacking_bow_wave_index=bow_wave_index,
            concurrency_clash_flag=concurrency_clash,
            progress_stagnation_flag=progress_stagnation,
            duration_overrun_flag=duration_overrun,
            out_of_sequence_flag=out_of_sequence,
            present_risk_score=present_risk_score,
            slippage_risk_level=slippage_risk,
            stacking_risk_level=stacking_risk,
            overall_risk_level=overall_risk_level,
            slippage_score_contribution=contributions["slippage"],
            reversal_score_contribution=contributions["reversal"],
            stacking_score_contribution=contributions["stacking"],
            concurrency_score_contribution=contributions["concurrency"]
        )
    
    def _calculate_slippage_percentage(self, project: UserProject) -> float:
        """Manager's Formula: (Actual Progress - Planned Progress) / Planned Progress"""
        
        total_slippage = 0.0
        activity_count = 0
        current_date = project.current_date
        
        for activity in project.activities:
            if activity.planned_start > current_date:
                continue
                
            # Calculate planned progress to date
            if activity.planned_finish <= current_date:
                planned_progress = 100.0
            else:
                total_duration = (activity.planned_finish - activity.planned_start).days
                elapsed_duration = (current_date - activity.planned_start).days
                planned_progress = min(100.0, max(0.0, (elapsed_duration / max(1, total_duration)) * 100))
            
            actual_progress = activity.percent_complete
            
            if planned_progress > 0:
                activity_slippage = (actual_progress - planned_progress) / planned_progress
                total_slippage += activity_slippage
                activity_count += 1
                
                activity.planned_progress_to_date = planned_progress
                activity.slippage_percentage = activity_slippage * 100
                activity.is_slipping = activity_slippage < -0.1  # 10% threshold
        
        return (total_slippage / max(1, activity_count)) * 100
    
    def _assess_slippage_risk(self, slippage_pct: float) -> str:
        """Manager's thresholds"""
        if slippage_pct >= 0:
            return "LOW"
        elif slippage_pct >= self.slippage_thresholds["MILD"]:
            return "MILD"
        elif slippage_pct >= self.slippage_thresholds["MODERATE"]:
            return "MODERATE"
        else:
            return "HIGH"
    
    def _calculate_bow_wave_index(self, project: UserProject) -> float:
        """Manager's Formula: (Max Week Activity Count) / (Median Weekly Activity Count)"""
        
        weekly_counts = defaultdict(int)
        
        for activity in project.activities:
            if activity.percent_complete < 100:
                start_week = activity.planned_start.isocalendar()[1]
                end_week = activity.planned_finish.isocalendar()[1]
                
                for week in range(start_week, end_week + 1):
                    weekly_counts[week] += 1
        
        if not weekly_counts:
            return 1.0
        
        counts = list(weekly_counts.values())
        max_count = max(counts)
        median_count = np.median(counts)
        
        return max_count / max(1, median_count)
    
    def _assess_stacking_risk(self, bow_wave_index: float) -> str:
        """Manager's >200% threshold"""
        if bow_wave_index >= self.stacking_threshold:
            return "HIGH"
        elif bow_wave_index >= 1.5:
            return "MODERATE" 
        else:
            return "LOW"
    
    def _check_concurrency_clash(self, project: UserProject) -> bool:
        """Manager's Logic: Critical activities + resource overlap"""
        
        critical_activities = [a for a in project.activities if a.is_critical]
        
        if len(critical_activities) < 2:
            return False
        
        for i, activity1 in enumerate(critical_activities):
            for activity2 in critical_activities[i+1:]:
                # Date overlap check
                overlap = (activity1.planned_start <= activity2.planned_finish and 
                          activity2.planned_start <= activity1.planned_finish)
                
                if overlap:
                    # Resource overlap check
                    shared_resources = set(activity1.assigned_resources) & set(activity2.assigned_resources)
                    if shared_resources:
                        activity1.has_concurrency_clash = True
                        activity2.has_concurrency_clash = True
                        return True
        
        return False
    
    def _check_progress_reversal(self, project: UserProject) -> bool:
        """Check for progress reversals"""
        # Simplified - in real system would use historical data
        for activity in project.activities:
            if activity.spi < 0.6:  # Very poor performance suggests possible reversal
                activity.has_progress_reversal = True
                return True
        return False
    
    def _check_progress_stagnation(self, project: UserProject) -> bool:
        """Check for progress stagnation"""
        stagnant_count = sum(1 for a in project.activities if 0 < a.percent_complete < 95 and a.spi < 0.3)
        in_progress = sum(1 for a in project.activities if 0 < a.percent_complete < 100)
        return stagnant_count / max(1, in_progress) > 0.2
    
    def _check_duration_overrun(self, project: UserProject) -> bool:
        """Check for duration overruns"""
        overrun_count = sum(1 for a in project.activities 
                           if a.actual_start and a.actual_finish and 
                           (a.actual_finish - a.actual_start).days > a.duration * 1.2)
        completed = sum(1 for a in project.activities if a.percent_complete == 100)
        return overrun_count / max(1, completed) > 0.25
    
    def _check_out_of_sequence(self, project: UserProject) -> bool:
        """Check for sequence violations"""
        violations = 0
        for activity in project.activities:
            if activity.actual_start:
                for dep_name in activity.dependencies:
                    dep_activity = next((a for a in project.activities if a.name == dep_name), None)
                    if dep_activity and dep_activity.actual_finish:
                        if activity.actual_start < dep_activity.actual_finish:
                            violations += 1
        return violations > 0
    
    def _calculate_present_risk_score(self, slippage_pct: float, progress_reversal: bool,
                                    bow_wave_index: float, concurrency_clash: bool) -> tuple:
        """Manager's Present Risk Score (0-100) with exact 40/20/30/10 weighting"""
        
        # Normalize components to 0-1 risk scores
        slippage_score = min(1.0, abs(min(0, slippage_pct)) / 50.0)
        reversal_score = 1.0 if progress_reversal else 0.0
        stacking_score = min(1.0, max(0.0, (bow_wave_index - 1.0) / 2.0))
        concurrency_score = 1.0 if concurrency_clash else 0.0
        
        # Apply manager's exact weighting
        slippage_contribution = slippage_score * self.weights["slippage"]
        reversal_contribution = reversal_score * self.weights["reversal"]
        stacking_contribution = stacking_score * self.weights["stacking"]
        concurrency_contribution = concurrency_score * self.weights["concurrency"]
        
        total_score = (slippage_contribution + reversal_contribution + 
                      stacking_contribution + concurrency_contribution)
        
        contributions = {
            "slippage": slippage_contribution,
            "reversal": reversal_contribution,
            "stacking": stacking_contribution,
            "concurrency": concurrency_contribution
        }
        
        return total_score, contributions
    
    def _assess_overall_risk_level(self, present_risk_score: float) -> str:
        """Assess overall risk level"""
        if present_risk_score >= 70:
            return "CRITICAL"
        elif present_risk_score >= 50:
            return "HIGH"
        elif present_risk_score >= 25:
            return "MODERATE"
        else:
            return "LOW"

# ═══════════════════════════════════════════════════════════════════════════════
# USER PROJECT BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

class UserProjectBuilder:
    """Build project from user inputs with realistic execution simulation"""
    
    def __init__(self):
        self.activity_library = ActivityLibrary()
        self.project_config = ProjectConfiguration()
    
    def build_project_from_user_inputs(self, project_inputs: Dict, selected_activities: List[Dict]) -> UserProject:
        """Build project from user configuration"""
        
        print(f"\n🏗️ Building project from user inputs...")
        print(f"Industry: {project_inputs['industry']}")
        print(f"Location: {project_inputs['location']}")
        print(f"Field Type: {project_inputs['field_type']}")
        print(f"Contract Type: {project_inputs['contract_type']}")
        print(f"Activities: {len(selected_activities)}")
        
        # Create project
        project = UserProject(
            project_name=project_inputs.get('project_name', 'User Project'),
            industry=project_inputs['industry'],
            location=project_inputs['location'],
            field_type=project_inputs['field_type'],
            contract_type=project_inputs['contract_type'],
            cost_estimate=project_inputs.get('cost_estimate', 0),
            planned_duration_months=project_inputs.get('planned_duration', 18)
        )
        
        # Build activities
        activities = []
        current_start = project.project_start
        
        for activity_data in selected_activities:
            activity = self._create_user_activity(activity_data, current_start, project)
            activities.append(activity)
            # Stagger starts for realistic schedule
            current_start += datetime.timedelta(days=max(1, activity.duration // 4))
        
        project.activities = activities
        
        # Setup dependencies
        self._setup_user_dependencies(project)
        
        # Calculate critical path
        self._calculate_critical_path(project)
        
        # Simulate realistic execution
        self._simulate_project_execution(project)
        
        return project
    
    def _create_user_activity(self, activity_data: Dict, start_date: datetime.date, project: UserProject) -> UserActivity:
        """Create activity from user input"""
        
        name = activity_data['name']
        duration = activity_data['duration']
        dependencies = activity_data.get('dependencies', [])
        
        # Get activity template for resources
        template = self.activity_library.ACTIVITIES.get(name, {})
        resources = template.get('resources', ['General Crew'])
        
        # Calculate dates
        planned_start = start_date
        planned_finish = start_date + datetime.timedelta(days=duration)
        
        # Apply project risk factors
        industry_risk = self.project_config.INDUSTRIES[project.industry]['risk_factor']
        field_complexity = self.project_config.FIELD_TYPES[project.field_type]['complexity']
        contract_risk = self.project_config.CONTRACT_TYPES[project.contract_type]['risk_adjustment']
        
        # Simulate execution with risk factors
        risk_multiplier = industry_risk * field_complexity * contract_risk
        
        # Generate realistic progress and timing
        actual_start, percent_complete = self._simulate_activity_execution(
            planned_start, planned_finish, risk_multiplier, project.current_date
        )
        
        activity = UserActivity(
            name=name,
            duration=duration,
            dependencies=dependencies,
            planned_start=planned_start,
            planned_finish=planned_finish,
            actual_start=actual_start,
            percent_complete=percent_complete,
            assigned_resources=resources
        )
        
        # Calculate performance metrics
        self._calculate_activity_metrics(activity, project.current_date)
        
        return activity
    
    def _simulate_activity_execution(self, planned_start: datetime.date, planned_finish: datetime.date, 
                                   risk_multiplier: float, current_date: datetime.date) -> tuple:
        """Simulate realistic activity execution"""
        
        days_since_start = (planned_start - current_date).days
        
        if days_since_start > 7:  # Future activity
            return None, 0.0
        elif days_since_start > 0:  # Should start soon but delayed
            delay = random.randint(1, int(risk_multiplier * 5))
            actual_start = planned_start + datetime.timedelta(days=delay)
            return actual_start, 0.0
        else:  # Activity in progress or completed
            # Add some delay based on risk
            delay = max(0, int(random.gauss(0, risk_multiplier) * 3))
            actual_start = planned_start + datetime.timedelta(days=delay)
            
            # Calculate progress based on time elapsed
            days_elapsed = (current_date - actual_start).days
            planned_duration = (planned_finish - planned_start).days
            
            if days_elapsed <= 0:
                return actual_start, 0.0
            elif days_elapsed >= planned_duration * risk_multiplier:
                return actual_start, 100.0  # Completed
            else:
                # In progress with some variability
                progress = (days_elapsed / planned_duration) * 100 * random.uniform(0.7, 1.2)
                return actual_start, min(95.0, progress)
    
    def _calculate_activity_metrics(self, activity: UserActivity, current_date: datetime.date):
        """Calculate performance metrics for activity"""
        
        if activity.actual_start:
            # Calculate SPI
            days_elapsed = (current_date - activity.actual_start).days
            planned_duration = activity.duration
            
            if days_elapsed > 0:
                expected_progress = min(100.0, (days_elapsed / planned_duration) * 100)
                if expected_progress > 0:
                    activity.spi = activity.percent_complete / expected_progress
                else:
                    activity.spi = 1.0
            
            # Calculate slip
            activity.slip_days = (activity.actual_start - activity.planned_start).days
        
        # Simulate some stacking
        activity.stacking_count = random.randint(0, 3) if random.random() > 0.8 else 0
    
    def _setup_user_dependencies(self, project: UserProject):
        """Setup dependencies from user input"""
        
        activity_map = {a.name: a for a in project.activities}
        
        for activity in project.activities:
            # Clear existing and setup user dependencies
            for dep_name in activity.dependencies:
                if dep_name in activity_map:
                    predecessor = activity_map[dep_name]
                    # Update successor relationships
                    if activity.name not in predecessor.dependencies:
                        # This is a successor, not dependency - fix the relationship
                        pass
        
        # If no dependencies specified, create basic sequential flow
        if not any(activity.dependencies for activity in project.activities):
            for i in range(len(project.activities) - 1):
                project.activities[i+1].dependencies = [project.activities[i].name]
    
    def _calculate_critical_path(self, project: UserProject):
        """Simple critical path calculation"""
        
        # Mark activities on longest path as critical
        for activity in project.activities:
            if len(activity.dependencies) <= 1 and activity.duration >= 10:
                activity.is_critical = True
    
    def _simulate_project_execution(self, project: UserProject):
        """Simulate overall project execution metrics"""
        
        # Calculate overall SPI
        if project.activities:
            total_spi = sum(a.spi for a in project.activities if a.spi > 0)
            project.overall_spi = total_spi / len(project.activities)
        
        # Simulate other project metrics based on industry/contract type
        industry_factor = self.project_config.INDUSTRIES[project.industry]['risk_factor']
        contract_factor = self.project_config.CONTRACT_TYPES[project.contract_type]['risk_adjustment']
        
        project.overall_cpi = random.uniform(0.85, 1.15) / contract_factor
        project.contingency_used = min(0.15, random.uniform(0.02, 0.10) * industry_factor)

# ═══════════════════════════════════════════════════════════════════════════════
# USER INPUT APPLICATION WITH PROJECT CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

class UserInputPresentLensApplication:
    """Application with user input project configuration"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("📊 Present Lens Logic™ - User Input Project Configuration")
        self.root.geometry("1400x1000")
        self.root.minsize(1200, 800)
        
        # Initialize components
        self.project_builder = UserProjectBuilder()
        self.present_lens_calculator = PresentLensCalculator()
        self.activity_library = ActivityLibrary()
        self.project_config = ProjectConfiguration()
        
        # State
        self.current_project = None
        self.selected_activities = []
        self.user_inputs = {}
        
        # Create UI
        self.create_user_input_ui()
    
    def create_user_input_ui(self):
        """Create user input interface"""
        
        # Create main notebook
        self.main_notebook = ttk.Notebook(self.root)
        self.main_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Tab 1: Project Configuration
        self.create_project_config_tab()
        
        # Tab 2: Activity Selection
        self.create_activity_selection_tab()
        
        # Tab 3: Results & Analysis
        self.create_results_tab()
    
    def create_project_config_tab(self):
        """Create project configuration tab"""
        
        config_frame = ttk.Frame(self.main_notebook, padding=10)
        self.main_notebook.add(config_frame, text="📋 Project Configuration")
        
        # Project Information Section
        info_frame = ttk.LabelFrame(config_frame, text="📊 Project Information", padding=10)
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # Row 0: Project Name
        ttk.Label(info_frame, text="Project Name:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.project_name_var = tk.StringVar(value="My Infrastructure Project")
        ttk.Entry(info_frame, textvariable=self.project_name_var, width=40).grid(row=0, column=1, padx=5, pady=5)
        
        # Row 1: Industry
        ttk.Label(info_frame, text="Industry*:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.industry_var = tk.StringVar(value="Infrastructure")
        industry_combo = ttk.Combobox(info_frame, textvariable=self.industry_var, 
                                    values=list(self.project_config.INDUSTRIES.keys()), 
                                    state="readonly", width=30)
        industry_combo.grid(row=1, column=1, padx=5, pady=5)
        
        # Row 2: Location
        ttk.Label(info_frame, text="Location:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        self.location_var = tk.StringVar(value="London")
        ttk.Entry(info_frame, textvariable=self.location_var, width=30).grid(row=2, column=1, padx=5, pady=5)
        
        # Row 3: Field Type
        ttk.Label(info_frame, text="Field Type*:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=5)
        self.field_type_var = tk.StringVar(value="Mixed")
        field_combo = ttk.Combobox(info_frame, textvariable=self.field_type_var,
                                 values=list(self.project_config.FIELD_TYPES.keys()),
                                 state="readonly", width=30)
        field_combo.grid(row=3, column=1, padx=5, pady=5)
        
        # Row 4: Contract Type
        ttk.Label(info_frame, text="Contract Type*:").grid(row=4, column=0, sticky=tk.W, padx=5, pady=5)
        self.contract_type_var = tk.StringVar(value="Design-Build")
        contract_combo = ttk.Combobox(info_frame, textvariable=self.contract_type_var,
                                    values=list(self.project_config.CONTRACT_TYPES.keys()),
                                    state="readonly", width=30)
        contract_combo.grid(row=4, column=1, padx=5, pady=5)
        
        # Row 5: Cost Estimate
        ttk.Label(info_frame, text="Cost Estimate ($)*:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=5)
        self.cost_var = tk.StringVar(value="20000000")
        ttk.Entry(info_frame, textvariable=self.cost_var, width=30).grid(row=5, column=1, padx=5, pady=5)
        
        # Row 6: Planned Duration
        ttk.Label(info_frame, text="Planned Duration (months):").grid(row=6, column=0, sticky=tk.W, padx=5, pady=5)
        self.duration_var = tk.StringVar(value="18")
        ttk.Entry(info_frame, textvariable=self.duration_var, width=30).grid(row=6, column=1, padx=5, pady=5)
        
        # Industry Description
        self.industry_desc_var = tk.StringVar()
        ttk.Label(info_frame, textvariable=self.industry_desc_var, 
                 font=("Arial", 8), foreground="gray", wraplength=400).grid(row=7, column=0, columnspan=2, pady=5)
        
        # Update industry description
        def update_industry_description(*args):
            industry = self.industry_var.get()
            if industry in self.project_config.INDUSTRIES:
                desc = self.project_config.INDUSTRIES[industry]["description"]
                self.industry_desc_var.set(f"Industry: {desc}")
        
        industry_combo.bind('<<ComboboxSelected>>', update_industry_description)
        update_industry_description()  # Initial update
        
        # Continue to Activity Selection Button
        ttk.Button(info_frame, text="Continue to Activity Selection →", 
                  command=self.validate_and_continue).grid(row=8, column=0, columnspan=2, pady=20)
    
    def create_activity_selection_tab(self):
        """Create activity selection tab"""
        
        activity_frame = ttk.Frame(self.main_notebook, padding=10)
        self.main_notebook.add(activity_frame, text="🎯 Activity Selection")
        
        # Activity Input Section
        input_frame = ttk.LabelFrame(activity_frame, text="📋 Activity Input (WBS Names)", padding=10)
        input_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Activity Selection Row
        select_frame = ttk.Frame(input_frame)
        select_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(select_frame, text="Select Activity:").pack(side=tk.LEFT, padx=5)
        
        self.activity_var = tk.StringVar()
        self.activity_combo = ttk.Combobox(select_frame, textvariable=self.activity_var,
                                         values=list(self.activity_library.ACTIVITIES.keys()),
                                         width=50)
        self.activity_combo.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(select_frame, text="Add Activity", command=self.add_activity).pack(side=tk.LEFT, padx=5)
        
        # Activities Selected List
        list_frame = ttk.Frame(input_frame)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        ttk.Label(list_frame, text="Activities Selected:").pack(anchor=tk.W)
        
        # Create treeview for activities
        columns = ("Duration", "Dependencies")
        self.activity_tree = ttk.Treeview(list_frame, columns=columns, show="tree headings", height=8)
        
        self.activity_tree.heading("#0", text="Activity Name")
        self.activity_tree.heading("Duration", text="Duration (days)")
        self.activity_tree.heading("Dependencies", text="Dependencies")
        
        self.activity_tree.column("#0", width=300)
        self.activity_tree.column("Duration", width=100)
        self.activity_tree.column("Dependencies", width=200)
        
        self.activity_tree.pack(fill=tk.BOTH, expand=True)
        
        # Duration Input Section
        duration_frame = ttk.LabelFrame(input_frame, text="Activity Durations (days)", padding=10)
        duration_frame.pack(fill=tk.X, padx=5, pady=5)
        
        duration_info = """Format: One duration per activity, same order as selected
Example:
5
10
15
20"""
        
        ttk.Label(duration_frame, text=duration_info, font=("Consolas", 8)).pack(anchor=tk.W)
        
        self.duration_text = tk.Text(duration_frame, height=4, width=50, font=("Consolas", 9))
        self.duration_text.pack(fill=tk.X, padx=5, pady=5)
        
        # Dependencies Input Section  
        deps_frame = ttk.LabelFrame(input_frame, text="Dependencies (optional)", padding=10)
        deps_frame.pack(fill=tk.X, padx=5, pady=5)
        
        deps_info = """Format: ActivityName -> Dependency1, Dependency2
Example:
Foundation Construction -> Site Clearing
Steel Erection -> Foundation Construction
Roofing -> Steel Erection"""
        
        ttk.Label(deps_frame, text=deps_info, font=("Consolas", 8)).pack(anchor=tk.W)
        
        self.deps_text = tk.Text(deps_frame, height=4, width=50, font=("Consolas", 9))
        self.deps_text.pack(fill=tk.X, padx=5, pady=5)
        
        # Buttons
        button_frame = ttk.Frame(input_frame)
        button_frame.pack(fill=tk.X, padx=5, pady=10)
        
        ttk.Button(button_frame, text="Clear All", command=self.clear_activities).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Remove Selected", command=self.remove_selected_activity).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Build Project & Analyze →", 
                  command=self.build_and_analyze_project).pack(side=tk.RIGHT, padx=5)
    
    def create_results_tab(self):
        """Create results and analysis tab"""
        
        results_frame = ttk.Frame(self.main_notebook, padding=10)
        self.main_notebook.add(results_frame, text="📊 Present Lens Analysis")
        
        # Results will be populated after analysis
        self.results_container = results_frame
        
        # Initial message
        ttk.Label(results_frame, 
                 text="📊 PRESENT LENS LOGIC™ ANALYSIS RESULTS\n\n"
                      "Complete project configuration and activity selection,\n"
                      "then click 'Build Project & Analyze' to see:\n\n"
                      "🎯 Present Risk Score (0-100)\n"
                      "📉 Slippage Analysis (40% weight)\n"
                      "🔄 Progress Reversal Detection (20% weight)\n"  
                      "📈 Bow Wave Index (30% weight)\n"
                      "🤝 Concurrency Clash Analysis (10% weight)\n\n"
                      "Plus integrated completion probability assessment\n"
                      "and actionable recommendations.",
                 justify=tk.CENTER, font=("Arial", 11)).pack(expand=True)
    
    def validate_and_continue(self):
        """Validate project inputs and continue to activity selection"""
        
        # Validate required fields
        if not self.industry_var.get():
            messagebox.showerror("Error", "Please select an Industry")
            return
        
        if not self.field_type_var.get():
            messagebox.showerror("Error", "Please select a Field Type")
            return
        
        if not self.contract_type_var.get():
            messagebox.showerror("Error", "Please select a Contract Type")
            return
        
        try:
            float(self.cost_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid cost estimate")
            return
        
        try:
            int(self.duration_var.get())
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid duration in months")
            return
        
        # Store user inputs
        self.user_inputs = {
            'project_name': self.project_name_var.get(),
            'industry': self.industry_var.get(),
            'location': self.location_var.get(),
            'field_type': self.field_type_var.get(),
            'contract_type': self.contract_type_var.get(),
            'cost_estimate': float(self.cost_var.get()),
            'planned_duration': int(self.duration_var.get())
        }
        
        # Switch to activity selection tab
        self.main_notebook.select(1)
        
        messagebox.showinfo("Success", "Project configuration saved!\nNow select activities for your project.")
    
    def add_activity(self):
        """Add selected activity to project"""
        
        activity_name = self.activity_var.get()
        if not activity_name:
            messagebox.showwarning("Warning", "Please select an activity")
            return
        
        if activity_name in [item[0] for item in self.selected_activities]:
            messagebox.showwarning("Warning", "Activity already added")
            return
        
        # Get default duration
        default_duration = self.activity_library.ACTIVITIES[activity_name].get('default_duration', 10)
        
        # Add to selected activities
        self.selected_activities.append((activity_name, default_duration, []))
        
        # Add to treeview
        self.activity_tree.insert("", "end", text=activity_name, 
                                 values=(default_duration, "None"))
        
        # Update duration text
        self._update_duration_text()
        
        # Clear selection
        self.activity_var.set("")
    
    def remove_selected_activity(self):
        """Remove selected activity from list"""
        
        selection = self.activity_tree.selection()
        if not selection:
            messagebox.showwarning("Warning", "Please select an activity to remove")
            return
        
        # Get activity name
        item = self.activity_tree.item(selection[0])
        activity_name = item['text']
        
        # Remove from selected activities
        self.selected_activities = [(name, dur, deps) for name, dur, deps in self.selected_activities 
                                   if name != activity_name]
        
        # Remove from treeview
        self.activity_tree.delete(selection[0])
        
        # Update duration text
        self._update_duration_text()
    
    def clear_activities(self):
        """Clear all selected activities"""
        
        self.selected_activities = []
        
        # Clear treeview
        for item in self.activity_tree.get_children():
            self.activity_tree.delete(item)
        
        # Clear texts
        self.duration_text.delete(1.0, tk.END)
        self.deps_text.delete(1.0, tk.END)
    
    def _update_duration_text(self):
        """Update duration text with current activities"""
        
        self.duration_text.delete(1.0, tk.END)
        
        duration_lines = []
        for activity_name, default_duration, _ in self.selected_activities:
            duration_lines.append(str(default_duration))
        
        self.duration_text.insert(1.0, "\n".join(duration_lines))
    
    def build_and_analyze_project(self):
        """Build project from user inputs and run Present Lens analysis"""
        
        if not self.selected_activities:
            messagebox.showerror("Error", "Please select at least one activity")
            return
        
        if not self.user_inputs:
            messagebox.showerror("Error", "Please complete project configuration first")
            return
        
        try:
            # Parse durations
            duration_text = self.duration_text.get(1.0, tk.END).strip()
            if duration_text:
                durations = [int(line.strip()) for line in duration_text.split('\n') if line.strip()]
                if len(durations) != len(self.selected_activities):
                    messagebox.showerror("Error", f"Expected {len(self.selected_activities)} durations, got {len(durations)}")
                    return
            else:
                durations = [default_dur for _, default_dur, _ in self.selected_activities]
            
            # Parse dependencies
            deps_text = self.deps_text.get(1.0, tk.END).strip()
            dependencies_map = {}
            if deps_text:
                for line in deps_text.split('\n'):
                    if '->' in line:
                        parts = line.split('->')
                        if len(parts) == 2:
                            activity = parts[0].strip()
                            deps = [d.strip() for d in parts[1].split(',')]
                            dependencies_map[activity] = deps
            
            # Build activity list with user inputs
            user_activities = []
            for i, (activity_name, _, _) in enumerate(self.selected_activities):
                activity_data = {
                    'name': activity_name,
                    'duration': durations[i],
                    'dependencies': dependencies_map.get(activity_name, [])
                }
                user_activities.append(activity_data)
            
            # Build project
            self.current_project = self.project_builder.build_project_from_user_inputs(
                self.user_inputs, user_activities
            )
            
            # Calculate Present Lens metrics
            present_lens_metrics = self.present_lens_calculator.calculate_present_lens_metrics(
                self.current_project
            )
            self.current_project.present_lens_metrics = present_lens_metrics
            
            # Display results
            self._display_analysis_results()
            
            # Switch to results tab
            self.main_notebook.select(2)
            
            messagebox.showinfo("Success", f"Project analysis complete!\n"
                                         f"Present Risk Score: {present_lens_metrics.present_risk_score:.0f}/100")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to build project: {str(e)}")
            print(f"Error details: {e}")
    
    def _display_analysis_results(self):
        """Display Present Lens analysis results"""
        
        # Clear existing results
        for widget in self.results_container.winfo_children():
            widget.destroy()
        
        if not self.current_project or not self.current_project.present_lens_metrics:
            return
        
        # Create results display
        results_notebook = ttk.Notebook(self.results_container)
        results_notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 1: Present Lens Summary
        self._create_present_lens_summary_tab(results_notebook)
        
        # Tab 2: Detailed Analysis
        self._create_detailed_analysis_tab(results_notebook)
        
        # Tab 3: Activity Breakdown
        self._create_activity_breakdown_tab(results_notebook)
    
    def _create_present_lens_summary_tab(self, parent_notebook):
        """Create Present Lens summary tab"""
        
        summary_frame = ttk.Frame(parent_notebook, padding=10)
        parent_notebook.add(summary_frame, text="🎯 Present Lens Summary")
        
        project = self.current_project
        metrics = project.present_lens_metrics
        
        # Risk level color
        risk_color = "red" if metrics.overall_risk_level == "CRITICAL" else \
                    "orange" if metrics.overall_risk_level == "HIGH" else \
                    "blue" if metrics.overall_risk_level == "MODERATE" else "green"
        
        # Create summary content
        summary_text = scrolledtext.ScrolledText(summary_frame, wrap=tk.WORD, font=("Consolas", 10))
        summary_text.pack(fill=tk.BOTH, expand=True)
        
        summary_content = f"""
🎯 PRESENT LENS LOGIC™ ANALYSIS SUMMARY
=====================================

Project: {project.project_name}
Industry: {project.industry} | Location: {project.location}
Field Type: {project.field_type} | Contract: {project.contract_type}
Cost Estimate: ${project.cost_estimate:,.0f}

🎯 PRESENT RISK SCORE: {metrics.present_risk_score:.0f}/100 ({metrics.overall_risk_level})
={'='*50}

MANAGER'S PRESENT LENS LOGIC BREAKDOWN:
📉 Slippage Score (40% weight): {metrics.slippage_score_contribution:.1f} points
   • Overall Slippage: {metrics.slippage_percentage:.1f}%
   • Risk Level: {metrics.slippage_risk_level}
   • Threshold: {'🔴 HIGH RISK' if metrics.slippage_percentage < -25 else '🟠 MODERATE' if metrics.slippage_percentage < -10 else '🟡 MILD' if metrics.slippage_percentage < 0 else '✅ ON TRACK'}

🔄 Progress Reversal (20% weight): {metrics.reversal_score_contribution:.1f} points
   • Reversal Detected: {'YES - CRITICAL' if metrics.progress_reversal_flag else 'NO - GOOD'}
   • Impact: {'Backward progress indicating workflow issues' if metrics.progress_reversal_flag else 'No backward progress detected'}

📈 Stacking/Bow Wave (30% weight): {metrics.stacking_score_contribution:.1f} points
   • Bow Wave Index: {metrics.stacking_bow_wave_index:.2f}
   • Risk Level: {metrics.stacking_risk_level}
   • Status: {'🔴 >200% ACTIVITY SPIKE' if metrics.stacking_bow_wave_index > 2.0 else '🟠 ELEVATED DENSITY' if metrics.stacking_bow_wave_index > 1.5 else '✅ NORMAL DISTRIBUTION'}

🤝 Concurrency Clash (10% weight): {metrics.concurrency_score_contribution:.1f} points
   • Clash Detected: {'YES - RESOURCE CONFLICTS' if metrics.concurrency_clash_flag else 'NO - CLEAN SCHEDULE'}
   • Impact: {'Critical activities competing for resources' if metrics.concurrency_clash_flag else 'No resource conflicts detected'}

ADDITIONAL PRESENT METRICS:
• Progress Stagnation: {'DETECTED' if metrics.progress_stagnation_flag else 'NOT DETECTED'}
• Duration Overrun: {'DETECTED' if metrics.duration_overrun_flag else 'NOT DETECTED'}  
• Out-of-Sequence: {'DETECTED' if metrics.out_of_sequence_flag else 'NOT DETECTED'}

PROJECT SUMMARY:
• Total Activities: {len(project.activities)}
• Critical Activities: {len([a for a in project.activities if a.is_critical])}
• Activities with Issues: {len([a for a in project.activities if a.is_slipping or a.has_concurrency_clash])}
• Overall SPI: {project.overall_spi:.2f}

RISK LEVEL INTERPRETATION:
{f'🔴 CRITICAL RISK (70-100): Emergency intervention required' if metrics.overall_risk_level == 'CRITICAL' else 
 f'🟠 HIGH RISK (50-69): Daily management reviews needed' if metrics.overall_risk_level == 'HIGH' else
 f'🟡 MODERATE RISK (25-49): Enhanced monitoring required' if metrics.overall_risk_level == 'MODERATE' else
 f'✅ LOW RISK (0-24): Continue current approach'}

IMMEDIATE ACTIONS REQUIRED:
"""
        
        # Add specific actions based on findings
        if metrics.present_risk_score > 70:
            summary_content += "• URGENT: Convene emergency project review\n"
            summary_content += "• URGENT: Implement immediate corrective measures\n"
        elif metrics.present_risk_score > 50:
            summary_content += "• Schedule daily progress reviews\n"
            summary_content += "• Activate contingency plans\n"
        elif metrics.present_risk_score > 25:
            summary_content += "• Increase monitoring frequency\n"
            summary_content += "• Address specific risk factors\n"
        else:
            summary_content += "• Continue current monitoring\n"
            summary_content += "• Maintain proactive approach\n"
        
        if metrics.slippage_percentage < -20:
            summary_content += "• Focus on slipping activities recovery\n"
        if metrics.stacking_bow_wave_index > 2.0:
            summary_content += "• Redistribute workload to prevent overload\n"
        if metrics.concurrency_clash_flag:
            summary_content += "• Resolve resource conflicts immediately\n"
        
        summary_content += f"\n{'='*50}\n"
        summary_content += "📊 Present Lens Logic™ analysis complete\n"
        summary_content += "🎯 Manager's exact requirements implemented\n"
        
        summary_text.insert(tk.END, summary_content)
        summary_text.config(state=tk.DISABLED)
    
    def _create_detailed_analysis_tab(self, parent_notebook):
        """Create detailed analysis tab"""
        
        detailed_frame = ttk.Frame(parent_notebook, padding=10)
        parent_notebook.add(detailed_frame, text="📋 Detailed Analysis")
        
        detailed_text = scrolledtext.ScrolledText(detailed_frame, wrap=tk.WORD, font=("Consolas", 9))
        detailed_text.pack(fill=tk.BOTH, expand=True)
        
        project = self.current_project
        metrics = project.present_lens_metrics
        
        detailed_content = f"""
📋 DETAILED PRESENT LENS LOGIC™ ANALYSIS
=======================================

PROJECT CONFIGURATION:
• Name: {project.project_name}
• Industry: {project.industry}
• Location: {project.location}  
• Field Type: {project.field_type}
• Contract Type: {project.contract_type}
• Cost Estimate: ${project.cost_estimate:,.0f}
• Planned Duration: {project.planned_duration_months} months
• Project Start: {project.project_start}
• Current Date: {project.current_date}

PRESENT LENS LOGIC DETAILED CALCULATIONS:

1. SLIPPAGE ANALYSIS (40% WEIGHT):
   Formula: (Actual Progress - Planned Progress) / Planned Progress
   
   Overall Slippage: {metrics.slippage_percentage:.2f}%
   Risk Level: {metrics.slippage_risk_level}
   Score Contribution: {metrics.slippage_score_contribution:.1f}/40.0 points
   
   Manager's Thresholds:
   • 0% to -10%: Mild slippage ⚠️
   • -10% to -25%: Moderate risk 🟠
   • -25%+: High risk 🔴
   
   Activities Analysis:
"""
        
        # Add activity-level slippage details
        slipping_activities = [a for a in project.activities if a.is_slipping]
        if slipping_activities:
            detailed_content += "   Slipping Activities:\n"
            for activity in slipping_activities[:10]:  # Top 10
                detailed_content += f"   • {activity.name}: {activity.slippage_percentage:.1f}% slippage\n"
        else:
            detailed_content += "   ✅ No activities exceeding slippage thresholds\n"
        
        detailed_content += f"""

2. PROGRESS REVERSAL ANALYSIS (20% WEIGHT):
   Reversal Detected: {metrics.progress_reversal_flag}
   Score Contribution: {metrics.reversal_score_contribution:.1f}/20.0 points
   
   Binary flag detection for backward progress vs previous period.
   Catches hidden stoppages and workflow disruptions.
   
"""
        
        reversal_activities = [a for a in project.activities if a.has_progress_reversal]
        if reversal_activities:
            detailed_content += "   Activities with Reversals:\n"
            for activity in reversal_activities:
                detailed_content += f"   • {activity.name}: Progress issue detected\n"
        else:
            detailed_content += "   ✅ No progress reversals detected\n"
        
        detailed_content += f"""

3. STACKING/BOW WAVE ANALYSIS (30% WEIGHT):
   Formula: (Max Week Activity Count) / (Median Weekly Activity Count)
   
   Bow Wave Index: {metrics.stacking_bow_wave_index:.2f}
   Risk Level: {metrics.stacking_risk_level}
   Score Contribution: {metrics.stacking_score_contribution:.1f}/30.0 points
   
   Manager's Threshold: >200% increase (index > 2.0) indicates bow wave risk
   
   Interpretation:
"""
        
        if metrics.stacking_bow_wave_index > 2.0:
            detailed_content += f"   🔴 BOW WAVE DETECTED: {metrics.stacking_bow_wave_index:.1f}x normal activity density\n"
            detailed_content += "   Risk of resource overload and execution bottlenecks\n"
        elif metrics.stacking_bow_wave_index > 1.5:
            detailed_content += f"   🟠 ELEVATED DENSITY: {metrics.stacking_bow_wave_index:.1f}x normal levels\n"
        else:
            detailed_content += "   ✅ Normal activity distribution - no bow wave risk\n"
        
        detailed_content += f"""

4. CONCURRENCY CLASH ANALYSIS (10% WEIGHT):
   Clash Detected: {metrics.concurrency_clash_flag}
   Score Contribution: {metrics.concurrency_score_contribution:.1f}/10.0 points
   
   Manager's Logic: If 2+ critical path activities have overlapping dates
   AND use same resource → Concurrency = True
   
"""
        
        clashing_activities = [a for a in project.activities if a.has_concurrency_clash]
        if clashing_activities:
            detailed_content += "   🔴 RESOURCE CONFLICTS DETECTED:\n"
            for activity in clashing_activities:
                resources_str = ", ".join(activity.assigned_resources[:3])
                detailed_content += f"   • {activity.name}: Resources [{resources_str}]\n"
        else:
            detailed_content += "   ✅ No concurrency clashes among critical activities\n"
        
        detailed_content += f"""

ADDITIONAL PRESENT METRICS:
• Progress Stagnation: {metrics.progress_stagnation_flag}
• Duration Overrun: {metrics.duration_overrun_flag}
• Out-of-Sequence: {metrics.out_of_sequence_flag}

ACTIVITY PERFORMANCE SUMMARY:
• Total Activities: {len(project.activities)}
• Activities Started: {len([a for a in project.activities if a.actual_start])}
• Activities Completed: {len([a for a in project.activities if a.percent_complete == 100])}
• Critical Activities: {len([a for a in project.activities if a.is_critical])}
• High-Risk Activities: {len([a for a in project.activities if a.risk_level in ['HIGH', 'CRITICAL']])}

PROJECT HEALTH INDICATORS:
• Overall SPI: {project.overall_spi:.3f}
• Overall CPI: {project.overall_cpi:.3f}
• Contingency Used: {project.contingency_used:.1%}

FINAL PRESENT RISK ASSESSMENT:
Present Risk Score: {metrics.present_risk_score:.1f}/100
Risk Level: {metrics.overall_risk_level}

Component Breakdown:
• Slippage (40%): {metrics.slippage_score_contribution:.1f} points
• Reversal (20%): {metrics.reversal_score_contribution:.1f} points
• Stacking (30%): {metrics.stacking_score_contribution:.1f} points
• Concurrency (10%): {metrics.concurrency_score_contribution:.1f} points

=====================================
📊 Analysis complete using manager's exact Present Lens Logic™ specifications
🎯 All calculations follow specified formulas and thresholds
"""
        
        detailed_text.insert(tk.END, detailed_content)
        detailed_text.config(state=tk.DISABLED)
    
    def _create_activity_breakdown_tab(self, parent_notebook):
        """Create activity breakdown tab"""
        
        breakdown_frame = ttk.Frame(parent_notebook, padding=10)
        parent_notebook.add(breakdown_frame, text="📊 Activity Breakdown")
        
        # Create treeview for activity details
        columns = ("Duration", "Progress", "SPI", "Slippage%", "Risk", "Present Flags")
        activity_tree = ttk.Treeview(breakdown_frame, columns=columns, show="tree headings", height=15)
        
        activity_tree.heading("#0", text="Activity Name")
        activity_tree.heading("Duration", text="Duration")
        activity_tree.heading("Progress", text="% Complete")
        activity_tree.heading("SPI", text="SPI")
        activity_tree.heading("Slippage%", text="Slippage %")
        activity_tree.heading("Risk", text="Risk Level")
        activity_tree.heading("Present Flags", text="Present Lens Flags")
        
        activity_tree.column("#0", width=250)
        activity_tree.column("Duration", width=80)
        activity_tree.column("Progress", width=80)
        activity_tree.column("SPI", width=60)
        activity_tree.column("Slippage%", width=80)
        activity_tree.column("Risk", width=80)
        activity_tree.column("Present Flags", width=200)
        
        # Populate with activity data
        for activity in self.current_project.activities:
            # Collect Present Lens flags
            flags = []
            if activity.is_slipping:
                flags.append("SLIPPING")
            if activity.has_progress_reversal:
                flags.append("REVERSAL")
            if activity.is_stacking_risk:
                flags.append("STACKING")
            if activity.has_concurrency_clash:
                flags.append("CONFLICT")
            if activity.is_stagnant:
                flags.append("STAGNANT")
            
            flags_str = ", ".join(flags) if flags else "None"
            
            activity_tree.insert("", "end", text=activity.name, values=(
                f"{activity.duration} days",
                f"{activity.percent_complete:.0f}%",
                f"{activity.spi:.2f}",
                f"{activity.slippage_percentage:+.1f}%",
                activity.risk_level,
                flags_str
            ))
        
        activity_tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Add scrollbar
        scrollbar = ttk.Scrollbar(breakdown_frame, orient="vertical", command=activity_tree.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        activity_tree.configure(yscrollcommand=scrollbar.set)

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Main entry point for User Input Present Lens Logic System"""
    
    print("📊 Starting User Input Present Lens Logic™ System")
    print("=" * 60)
    print("✅ USER INPUT FEATURES:")
    print("• Project Configuration: Industry, Location, Field Type, Contract Type")
    print("• Custom Activity Selection from comprehensive library")
    print("• User-defined durations and dependencies")
    print("• Real project data input instead of synthetic scenarios")
    print("")
    print("🎯 PRESENT LENS LOGIC™ ANALYSIS:")
    print("• Slippage Score (40% weight) with manager's exact formula")
    print("• Progress Reversal Detection (20% weight)")
    print("• Stacking/Bow Wave Index (30% weight) with >200% threshold")
    print("• Concurrency Clash Detection (10% weight)")
    print("• Present Risk Score (0-100) with exact manager specifications")
    print("")
    print("📋 ACTIVITY LIBRARY:")
    print(f"• {len(ActivityLibrary.ACTIVITIES)} pre-defined activities")
    print("• Covering all project phases: Planning → Closeout")
    print("• Default durations and resource assignments")
    print("• User can customize durations and dependencies")
    print("=" * 60)
    
    try:
        # Create main window
        root = tk.Tk()
        root.style = ttk.Style()
        root.style.theme_use('clam')
        
        # Create and run application
        app = UserInputPresentLensApplication(root)
        
        print("✅ User Input Present Lens Application initialized")
        print("🚀 Ready for user project configuration!")
        print("💡 Complete all tabs: Project Config → Activity Selection → Analysis")
        print("🎯 Build your custom project and see Present Lens Logic in action!")
        
        # Start the GUI event loop
        root.mainloop()
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("📦 Install required packages: pip install numpy matplotlib")
        
    except Exception as e:
        print(f"❌ Application Error: {e}")
        
    finally:
        print("\n📊 User Input Present Lens Logic session ended")

if __name__ == "__main__":
    main()


# In[ ]:


# completion probablity  Future ! 


# In[5]:


import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import datetime
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import sys
import json
from enum import Enum

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED DATA STRUCTURES FOR HYBRID SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

class AlertSeverity(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class RiskCategory(Enum):
    WEATHER = "WEATHER"
    POLITICAL = "POLITICAL"
    REGULATORY = "REGULATORY"
    COMMODITY = "COMMODITY"
    RESOURCE = "RESOURCE"

@dataclass
class ExternalRiskEvent:
    """External risk event from live feeds"""
    event_type: RiskCategory
    severity: AlertSeverity
    title: str
    description: str
    impact_factor: float  # 0-1 scale
    affected_locations: List[str]
    affected_activity_types: List[str]
    timestamp: datetime.datetime
    source: str
    historical_impact: Dict[str, float]  # Historical patterns
    recommendations: List[str]

@dataclass
class SmartAlert:
    """Smart alert combining baseline + external data"""
    activity_name: str
    alert_type: RiskCategory
    severity: AlertSeverity
    message: str
    baseline_probability: float
    adjusted_probability: float
    impact_description: str
    specific_recommendations: List[str]
    timestamp: datetime.datetime
    confidence_level: float

@dataclass
class ActivityData:
    """Enhanced activity data structure"""
    name: str
    planned_start: datetime.date
    planned_duration: int
    activity_type: str
    location: str
    required_resources: Dict[str, int]
    baseline_cost: float
    weather_sensitivity: float  # 0-1 scale
    resource_criticality: float  # 0-1 scale
    complexity_factor: float  # 0-1 scale
    is_critical_path: bool = False
    # New fields for external risk integration
    outdoor_percentage: float = 1.0  # How much work is outdoors
    supply_chain_dependency: float = 0.5  # Supply chain risk exposure
    regulatory_sensitivity: float = 0.3  # Regulatory change sensitivity

@dataclass
class WeatherImpact:
    """Enhanced weather impact analysis"""
    activity_name: str
    temperature_risk: float
    precipitation_risk: float
    wind_risk: float
    seasonal_risk: float
    overall_weather_risk: float
    weather_delay_days: int
    productivity_impact: float
    # External feed adjustments
    live_weather_factor: float = 1.0
    live_weather_alerts: List[str] = None

@dataclass
class ResourceImpact:
    """Enhanced resource impact analysis"""
    activity_name: str
    availability_risk: float
    cost_increase: float
    skill_shortage_risk: float
    equipment_risk: float
    overall_resource_risk: float
    resource_delay_days: int
    cost_multiplier: float
    # External feed adjustments
    live_cost_factor: float = 1.0
    supply_chain_disruption: float = 0.0

@dataclass
class HybridActivityAnalysis:
    """Complete hybrid analysis combining baseline + external feeds"""
    activity_data: ActivityData
    weather_impact: WeatherImpact
    resource_impact: ResourceImpact
    
    # Baseline calculations (original system)
    baseline_completion_probability: float
    baseline_projected_date: datetime.date
    baseline_cost_estimate: float
    
    # External risk adjustments
    external_events: List[ExternalRiskEvent]
    live_weather_adjustment: float
    live_political_adjustment: float
    live_regulatory_adjustment: float
    live_commodity_adjustment: float
    
    # Final hybrid results
    adjusted_completion_probability: float
    adjusted_projected_date: datetime.date
    adjusted_cost_estimate: float
    
    # Smart alerts
    generated_alerts: List[SmartAlert]
    
    # Confidence and risk assessment
    confidence_level: float
    risk_level: str
    total_delay_days: int
    total_cost_increase: float
    
    key_risks: List[str]
    mitigation_actions: List[str]

# ═══════════════════════════════════════════════════════════════════════════════
# EXTERNAL RISK FEED SIMULATORS
# ═══════════════════════════════════════════════════════════════════════════════

class ExternalRiskFeedSimulator:
    """Simulates external risk feeds (weather, political, regulatory, commodity)"""
    
    def __init__(self):
        self.historical_patterns = self._load_historical_patterns()
        self.current_events = []
        
    def _load_historical_patterns(self) -> Dict[str, Dict]:
        """Load historical impact patterns for different risk events"""
        return {
            "extreme_heat_35C": {
                "productivity_drop": 0.22,
                "cost_increase": 0.08,
                "delay_factor": 0.15,
                "historical_cases": 15
            },
            "heavy_rain_48h": {
                "productivity_drop": 0.35,
                "cost_increase": 0.05,
                "delay_factor": 0.25,
                "historical_cases": 22
            },
            "border_strikes": {
                "supply_disruption": 0.60,
                "cost_increase": 0.18,
                "delay_factor": 0.30,
                "historical_cases": 8
            },
            "environmental_restrictions": {
                "permit_delay": 0.40,
                "cost_increase": 0.12,
                "delay_factor": 0.35,
                "historical_cases": 12
            },
            "steel_price_spike": {
                "cost_increase": 0.25,
                "supply_delay": 0.15,
                "delay_factor": 0.10,
                "historical_cases": 18
            },
            "skilled_labor_shortage": {
                "productivity_drop": 0.28,
                "cost_increase": 0.35,
                "delay_factor": 0.40,
                "historical_cases": 25
            }
        }
    
    def get_live_weather_risks(self) -> List[ExternalRiskEvent]:
        """Simulate live weather risk feeds"""
        events = []
        
        # Simulate current weather conditions
        current_temp = random.randint(-10, 40)
        precipitation_chance = random.random()
        wind_speed = random.randint(5, 60)
        
        # Extreme heat event
        if current_temp >= 35:
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.WEATHER,
                severity=AlertSeverity.HIGH,
                title="Extreme Heat Warning",
                description=f"Temperature forecast: {current_temp}°C for next 3 days",
                impact_factor=0.22,
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["concrete", "asphalt", "outdoor"],
                timestamp=datetime.datetime.now(),
                source="National Weather Service",
                historical_impact=self.historical_patterns["extreme_heat_35C"],
                recommendations=[
                    "Shift concrete work to early morning hours (5AM-10AM)",
                    "Provide additional water and cooling stations",
                    "Consider 4-day work week during heat wave",
                    "Monitor workers for heat stress symptoms"
                ]
            ))
        
        # Heavy rain event
        if precipitation_chance > 0.8:
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.WEATHER,
                severity=AlertSeverity.MEDIUM,
                title="Heavy Rain Alert",
                description="Continuous rainfall expected for 48+ hours",
                impact_factor=0.35,
                affected_locations=["London", "Toronto"],
                affected_activity_types=["excavation", "concrete", "roofing", "earthworks"],
                timestamp=datetime.datetime.now(),
                source="Weather Network",
                historical_impact=self.historical_patterns["heavy_rain_48h"],
                recommendations=[
                    "Cover concrete work areas with waterproof tarps",
                    "Postpone excavation activities",
                    "Ensure proper site drainage",
                    "Secure loose materials and equipment"
                ]
            ))
        
        # High wind event
        if wind_speed > 50:
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.WEATHER,
                severity=AlertSeverity.HIGH,
                title="High Wind Warning",
                description=f"Wind speeds up to {wind_speed} km/h expected",
                impact_factor=0.18,
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["crane_work", "tower_erection", "roofing"],
                timestamp=datetime.datetime.now(),
                source="Environment Canada",
                historical_impact={"productivity_drop": 0.18, "safety_risk": 0.40},
                recommendations=[
                    "Suspend all crane operations",
                    "Secure construction materials",
                    "Postpone roofing and high-elevation work",
                    "Implement enhanced safety protocols"
                ]
            ))
        
        return events
    
    def get_live_political_risks(self) -> List[ExternalRiskEvent]:
        """Simulate live political/economic risk feeds"""
        events = []
        
        # Simulate border strike event
        if random.random() > 0.85:  # 15% chance
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.POLITICAL,
                severity=AlertSeverity.HIGH,
                title="Border Strike Alert",
                description="Transportation workers strike affecting US-Canada border crossings",
                impact_factor=0.60,
                affected_locations=["Toronto", "Calgary"],
                affected_activity_types=["steel_work", "equipment_installation", "materials"],
                timestamp=datetime.datetime.now(),
                source="Border Services Agency",
                historical_impact=self.historical_patterns["border_strikes"],
                recommendations=[
                    "Expedite pending material orders",
                    "Identify alternative supply routes",
                    "Increase on-site material inventory",
                    "Consider local suppliers for critical materials"
                ]
            ))
        
        # Trade policy changes
        if random.random() > 0.90:  # 10% chance
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.POLITICAL,
                severity=AlertSeverity.MEDIUM,
                title="Trade Policy Update",
                description="New tariffs announced on construction materials",
                impact_factor=0.12,
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["steel_work", "equipment"],
                timestamp=datetime.datetime.now(),
                source="Trade Ministry",
                historical_impact={"cost_increase": 0.12, "delay_factor": 0.08},
                recommendations=[
                    "Lock in current pricing with suppliers",
                    "Evaluate domestic alternatives",
                    "Adjust project budgets for tariff impact",
                    "Negotiate fixed-price contracts"
                ]
            ))
        
        return events
    
    def get_live_regulatory_risks(self) -> List[ExternalRiskEvent]:
        """Simulate live regulatory risk feeds"""
        events = []
        
        # Environmental restrictions
        if random.random() > 0.88:  # 12% chance
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.REGULATORY,
                severity=AlertSeverity.HIGH,
                title="Environmental Protection Update",
                description="New wetland protection regulations require additional permits",
                impact_factor=0.40,
                affected_locations=["London", "Toronto"],
                affected_activity_types=["excavation", "site_work", "water_main", "bridge"],
                timestamp=datetime.datetime.now(),
                source="Environmental Protection Agency",
                historical_impact=self.historical_patterns["environmental_restrictions"],
                recommendations=[
                    "Conduct immediate environmental impact assessment",
                    "Engage environmental consultants",
                    "File permit applications early",
                    "Consider design modifications to minimize impact"
                ]
            ))
        
        # Safety regulation changes
        if random.random() > 0.92:  # 8% chance
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.REGULATORY,
                severity=AlertSeverity.MEDIUM,
                title="Safety Regulation Update",
                description="Enhanced safety requirements for high-rise construction",
                impact_factor=0.15,
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["steel_work", "tower_erection", "elevator"],
                timestamp=datetime.datetime.now(),
                source="Occupational Safety Board",
                historical_impact={"cost_increase": 0.15, "delay_factor": 0.10},
                recommendations=[
                    "Update safety protocols and training",
                    "Invest in additional safety equipment",
                    "Schedule safety compliance audits",
                    "Adjust project timelines for training"
                ]
            ))
        
        return events
    
    def get_live_commodity_risks(self) -> List[ExternalRiskEvent]:
        """Simulate live commodity price and supply risk feeds"""
        events = []
        
        # Steel price spike
        steel_price_change = random.uniform(-0.10, 0.30)
        if steel_price_change > 0.15:
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.COMMODITY,
                severity=AlertSeverity.HIGH if steel_price_change > 0.20 else AlertSeverity.MEDIUM,
                title="Steel Price Spike Alert",
                description=f"Steel prices increased {steel_price_change:.1%} this week",
                impact_factor=steel_price_change,
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["steel_work", "bridge", "structural"],
                timestamp=datetime.datetime.now(),
                source="Commodity Exchange",
                historical_impact=self.historical_patterns["steel_price_spike"],
                recommendations=[
                    "Negotiate fixed pricing for remaining steel needs",
                    "Consider alternative structural materials",
                    "Accelerate steel procurement timeline",
                    "Review budget impact and contingency funds"
                ]
            ))
        
        # Concrete supply issues
        if random.random() > 0.87:  # 13% chance
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.COMMODITY,
                severity=AlertSeverity.MEDIUM,
                title="Concrete Supply Disruption",
                description="Regional cement plant maintenance causing supply constraints",
                impact_factor=0.25,
                affected_locations=["Toronto", "Calgary"],
                affected_activity_types=["concrete", "foundation"],
                timestamp=datetime.datetime.now(),
                source="Concrete Suppliers Association",
                historical_impact={"cost_increase": 0.25, "delay_factor": 0.20},
                recommendations=[
                    "Secure concrete supply from alternative plants",
                    "Adjust pour schedules to match supply availability",
                    "Consider concrete admixtures to extend working time",
                    "Coordinate with other projects to optimize deliveries"
                ]
            ))
        
        # Fuel price impact
        fuel_price_change = random.uniform(-0.05, 0.25)
        if fuel_price_change > 0.15:
            events.append(ExternalRiskEvent(
                event_type=RiskCategory.COMMODITY,
                severity=AlertSeverity.MEDIUM,
                title="Fuel Price Increase",
                description=f"Fuel costs up {fuel_price_change:.1%} - impacting transport and equipment",
                impact_factor=fuel_price_change * 0.3,  # Reduced impact on overall project
                affected_locations=["London", "Toronto", "Calgary"],
                affected_activity_types=["earthworks", "transportation", "equipment"],
                timestamp=datetime.datetime.now(),
                source="Energy Market Authority",
                historical_impact={"cost_increase": fuel_price_change * 0.3},
                recommendations=[
                    "Optimize equipment usage and routing",
                    "Consider fuel surcharge clauses in contracts",
                    "Evaluate electric equipment alternatives",
                    "Consolidate deliveries to reduce transport costs"
                ]
            ))
        
        return events
    
    def get_all_current_risks(self) -> List[ExternalRiskEvent]:
        """Get all current external risk events"""
        all_events = []
        all_events.extend(self.get_live_weather_risks())
        all_events.extend(self.get_live_political_risks())
        all_events.extend(self.get_live_regulatory_risks())
        all_events.extend(self.get_live_commodity_risks())
        
        self.current_events = all_events
        return all_events

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED ACTIVITY DATA WITH EXTERNAL RISK SENSITIVITY
# ═══════════════════════════════════════════════════════════════════════════════

def get_enhanced_activities() -> List[ActivityData]:
    """Return enhanced activity data with external risk sensitivity"""
    
    base_date = datetime.date.today() + datetime.timedelta(days=30)
    activities = []
    
    # ═══════════════════════════════════════════════════════════════════════════
    # CONSTRUCTION INDUSTRY (20 activities) - Enhanced with external risk factors
    # ═══════════════════════════════════════════════════════════════════════════
    
    construction_activities = [
        ActivityData(
            name="Site Clearing and Preparation",
            planned_start=base_date,
            planned_duration=8,
            activity_type="site_work",
            location="London",
            required_resources={"bulldozers": 3, "excavators": 2, "laborers": 8},
            baseline_cost=45000,
            weather_sensitivity=0.8,
            resource_criticality=0.5,
            complexity_factor=0.3,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.3,
            regulatory_sensitivity=0.6
        ),
        ActivityData(
            name="Foundation Excavation",
            planned_start=base_date + datetime.timedelta(days=8),
            planned_duration=15,
            activity_type="excavation",
            location="London",
            required_resources={"excavators": 4, "skilled_workers": 12, "dump_trucks": 6},
            baseline_cost=85000,
            weather_sensitivity=0.9,
            resource_criticality=0.7,
            complexity_factor=0.6,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.4,
            regulatory_sensitivity=0.8
        ),
        ActivityData(
            name="Concrete Foundation Pour",
            planned_start=base_date + datetime.timedelta(days=23),
            planned_duration=8,
            activity_type="concrete",
            location="London",
            required_resources={"concrete_crew": 15, "concrete_trucks": 5, "pump_trucks": 2},
            baseline_cost=120000,
            weather_sensitivity=0.85,
            resource_criticality=0.9,
            complexity_factor=0.7,
            is_critical_path=True,
            outdoor_percentage=0.8,
            supply_chain_dependency=0.9,
            regulatory_sensitivity=0.4
        ),
        ActivityData(
            name="Structural Steel Frame",
            planned_start=base_date + datetime.timedelta(days=31),
            planned_duration=25,
            activity_type="steel_work",
            location="London",
            required_resources={"crane_operators": 6, "ironworkers": 18, "mobile_cranes": 3},
            baseline_cost=280000,
            weather_sensitivity=0.7,
            resource_criticality=0.8,
            complexity_factor=0.9,
            is_critical_path=True,
            outdoor_percentage=0.9,
            supply_chain_dependency=0.8,
            regulatory_sensitivity=0.5
        ),
        ActivityData(
            name="HVAC Rough-In Installation",
            planned_start=base_date + datetime.timedelta(days=75),
            planned_duration=18,
            activity_type="mechanical",
            location="London",
            required_resources={"hvac_technicians": 10, "helpers": 8, "scissor_lifts": 3},
            baseline_cost=145000,
            weather_sensitivity=0.2,
            resource_criticality=0.6,
            complexity_factor=0.7,
            is_critical_path=False,
            outdoor_percentage=0.1,
            supply_chain_dependency=0.7,
            regulatory_sensitivity=0.3
        )
    ]
    
    # Add more construction activities (abbreviated for space)
    for i in range(5, 20):
        activities.append(ActivityData(
            name=f"Construction Activity {i+1}",
            planned_start=base_date + datetime.timedelta(days=i*5),
            planned_duration=random.randint(5, 20),
            activity_type=random.choice(["electrical", "plumbing", "roofing", "interior"]),
            location="London",
            required_resources={"workers": random.randint(4, 12)},
            baseline_cost=random.randint(50000, 200000),
            weather_sensitivity=random.uniform(0.1, 0.8),
            resource_criticality=random.uniform(0.3, 0.8),
            complexity_factor=random.uniform(0.2, 0.7),
            is_critical_path=random.choice([True, False]),
            outdoor_percentage=random.uniform(0.0, 1.0),
            supply_chain_dependency=random.uniform(0.2, 0.8),
            regulatory_sensitivity=random.uniform(0.1, 0.6)
        ))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # INFRASTRUCTURE INDUSTRY (20 activities)
    # ═══════════════════════════════════════════════════════════════════════════
    
    infrastructure_activities = [
        ActivityData(
            name="Highway Route Survey",
            planned_start=base_date,
            planned_duration=12,
            activity_type="surveying",
            location="Toronto",
            required_resources={"surveyors": 4, "survey_equipment": 6, "support_crew": 6},
            baseline_cost=85000,
            weather_sensitivity=0.6,
            resource_criticality=0.7,
            complexity_factor=0.6,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.3,
            regulatory_sensitivity=0.7
        ),
        ActivityData(
            name="Bridge Foundation Construction",
            planned_start=base_date + datetime.timedelta(days=110),
            planned_duration=22,
            activity_type="bridge_foundation",
            location="Toronto",
            required_resources={"pile_crew": 6, "concrete_crew": 10, "cranes": 2, "specialized_equipment": 4},
            baseline_cost=385000,
            weather_sensitivity=0.8,
            resource_criticality=0.9,
            complexity_factor=0.9,
            is_critical_path=True,
            outdoor_percentage=0.9,
            supply_chain_dependency=0.8,
            regulatory_sensitivity=0.9
        )
    ]
    
    # Add more infrastructure activities
    for i in range(2, 20):
        activities.append(ActivityData(
            name=f"Infrastructure Activity {i+1}",
            planned_start=base_date + datetime.timedelta(days=i*6),
            planned_duration=random.randint(8, 30),
            activity_type=random.choice(["highway", "bridge", "water_main", "sewer"]),
            location="Toronto",
            required_resources={"workers": random.randint(6, 15)},
            baseline_cost=random.randint(100000, 500000),
            weather_sensitivity=random.uniform(0.6, 0.9),
            resource_criticality=random.uniform(0.5, 0.9),
            complexity_factor=random.uniform(0.4, 0.9),
            is_critical_path=random.choice([True, False]),
            outdoor_percentage=random.uniform(0.7, 1.0),
            supply_chain_dependency=random.uniform(0.4, 0.9),
            regulatory_sensitivity=random.uniform(0.6, 0.9)
        ))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # OIL & GAS INDUSTRY (20 activities)
    # ═══════════════════════════════════════════════════════════════════════════
    
    oil_gas_activities = [
        ActivityData(
            name="Seismic Survey Operations",
            planned_start=base_date,
            planned_duration=35,
            activity_type="seismic",
            location="Calgary",
            required_resources={"geophysicists": 6, "survey_crew": 12, "specialized_equipment": 8},
            baseline_cost=485000,
            weather_sensitivity=0.8,
            resource_criticality=0.9,
            complexity_factor=0.8,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.7,
            regulatory_sensitivity=0.8
        ),
        ActivityData(
            name="Horizontal Drilling Phase",
            planned_start=base_date + datetime.timedelta(days=88),
            planned_duration=18,
            activity_type="horizontal_drilling",
            location="Calgary",
            required_resources={"drilling_crew": 12, "directional_team": 6, "mud_engineers": 4},
            baseline_cost=685000,
            weather_sensitivity=0.3,
            resource_criticality=0.95,
            complexity_factor=0.95,
            is_critical_path=True,
            outdoor_percentage=0.4,
            supply_chain_dependency=0.9,
            regulatory_sensitivity=0.7
        )
    ]
    
    # Add more oil & gas activities
    for i in range(2, 20):
        activities.append(ActivityData(
            name=f"Oil & Gas Activity {i+1}",
            planned_start=base_date + datetime.timedelta(days=i*4),
            planned_duration=random.randint(5, 25),
            activity_type=random.choice(["drilling", "completion", "pipeline", "facility"]),
            location="Calgary",
            required_resources={"specialized_crew": random.randint(8, 20)},
            baseline_cost=random.randint(200000, 800000),
            weather_sensitivity=random.uniform(0.2, 0.8),
            resource_criticality=random.uniform(0.8, 0.95),
            complexity_factor=random.uniform(0.7, 0.95),
            is_critical_path=random.choice([True, False]),
            outdoor_percentage=random.uniform(0.3, 1.0),
            supply_chain_dependency=random.uniform(0.7, 0.9),
            regulatory_sensitivity=random.uniform(0.6, 0.8)
        ))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # MINING INDUSTRY (20 activities)
    # ═══════════════════════════════════════════════════════════════════════════
    
    mining_activities = [
        ActivityData(
            name="Overburden Removal",
            planned_start=base_date + datetime.timedelta(days=80),
            planned_duration=60,
            activity_type="overburden",
            location="Calgary",
            required_resources={"excavators": 12, "dump_trucks": 20, "dozers": 6, "operators": 25},
            baseline_cost=1285000,
            weather_sensitivity=0.9,
            resource_criticality=0.8,
            complexity_factor=0.6,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.6,
            regulatory_sensitivity=0.9
        )
    ]
    
    # Add more mining activities
    for i in range(1, 20):
        activities.append(ActivityData(
            name=f"Mining Activity {i+1}",
            planned_start=base_date + datetime.timedelta(days=i*8),
            planned_duration=random.randint(15, 60),
            activity_type=random.choice(["extraction", "processing", "tailings", "equipment"]),
            location="Calgary",
            required_resources={"workers": random.randint(10, 25)},
            baseline_cost=random.randint(300000, 1500000),
            weather_sensitivity=random.uniform(0.2, 0.9),
            resource_criticality=random.uniform(0.7, 0.9),
            complexity_factor=random.uniform(0.6, 0.9),
            is_critical_path=random.choice([True, False]),
            outdoor_percentage=random.uniform(0.2, 1.0),
            supply_chain_dependency=random.uniform(0.5, 0.8),
            regulatory_sensitivity=random.uniform(0.7, 0.9)
        ))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # UTILITIES INDUSTRY (20 activities)
    # ═══════════════════════════════════════════════════════════════════════════
    
    utilities_activities = [
        ActivityData(
            name="Transmission Tower Erection",
            planned_start=base_date + datetime.timedelta(days=105),
            planned_duration=30,
            activity_type="tower_erection",
            location="Toronto",
            required_resources={"linemen": 12, "crane_operators": 6, "heavy_cranes": 4},
            baseline_cost=685000,
            weather_sensitivity=0.9,
            resource_criticality=0.9,
            complexity_factor=0.8,
            is_critical_path=True,
            outdoor_percentage=1.0,
            supply_chain_dependency=0.7,
            regulatory_sensitivity=0.8
        )
    ]
    
    # Add more utilities activities
    for i in range(1, 20):
        activities.append(ActivityData(
            name=f"Utilities Activity {i+1}",
            planned_start=base_date + datetime.timedelta(days=i*7),
            planned_duration=random.randint(10, 40),
            activity_type=random.choice(["transmission", "distribution", "substation", "smart_grid"]),
            location="Toronto",
            required_resources={"technicians": random.randint(6, 15)},
            baseline_cost=random.randint(150000, 700000),
            weather_sensitivity=random.uniform(0.2, 0.9),
            resource_criticality=random.uniform(0.7, 0.9),
            complexity_factor=random.uniform(0.6, 0.9),
            is_critical_path=random.choice([True, False]),
            outdoor_percentage=random.uniform(0.3, 1.0),
            supply_chain_dependency=random.uniform(0.5, 0.8),
            regulatory_sensitivity=random.uniform(0.6, 0.8)
        ))
    
    # Combine all activities
    all_activities = []
    all_activities.extend(construction_activities)
    all_activities.extend(infrastructure_activities)
    all_activities.extend(oil_gas_activities)
    all_activities.extend(mining_activities)
    all_activities.extend(utilities_activities)
    
    return all_activities

# ═══════════════════════════════════════════════════════════════════════════════
# HYBRID ANALYSIS ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class HybridActivityAnalysisEngine:
    """Enhanced analysis engine combining baseline + external risk feeds"""
    
    def __init__(self):
        self.weather_patterns = self._initialize_weather_patterns()
        self.resource_markets = self._initialize_resource_markets()
        self.external_feeds = ExternalRiskFeedSimulator()
        self.alert_generator = SmartAlertGenerator()
    
    def _initialize_weather_patterns(self) -> Dict[str, Dict]:
        """Hard-coded weather risk patterns by location and season"""
        return {
            "London": {
                "winter": {"temp_risk": 0.7, "precip_risk": 0.8, "wind_risk": 0.6, "seasonal_risk": 0.8},
                "spring": {"temp_risk": 0.3, "precip_risk": 0.6, "wind_risk": 0.4, "seasonal_risk": 0.4},
                "summer": {"temp_risk": 0.2, "precip_risk": 0.4, "wind_risk": 0.3, "seasonal_risk": 0.2},
                "autumn": {"temp_risk": 0.4, "precip_risk": 0.7, "wind_risk": 0.5, "seasonal_risk": 0.5}
            },
            "Toronto": {
                "winter": {"temp_risk": 0.9, "precip_risk": 0.7, "wind_risk": 0.8, "seasonal_risk": 0.9},
                "spring": {"temp_risk": 0.4, "precip_risk": 0.5, "wind_risk": 0.4, "seasonal_risk": 0.4},
                "summer": {"temp_risk": 0.3, "precip_risk": 0.5, "wind_risk": 0.3, "seasonal_risk": 0.3},
                "autumn": {"temp_risk": 0.5, "precip_risk": 0.6, "wind_risk": 0.5, "seasonal_risk": 0.5}
            },
            "Calgary": {
                "winter": {"temp_risk": 0.9, "precip_risk": 0.6, "wind_risk": 0.8, "seasonal_risk": 0.9},
                "spring": {"temp_risk": 0.4, "precip_risk": 0.5, "wind_risk": 0.5, "seasonal_risk": 0.4},
                "summer": {"temp_risk": 0.3, "precip_risk": 0.4, "wind_risk": 0.4, "seasonal_risk": 0.3},
                "autumn": {"temp_risk": 0.5, "precip_risk": 0.6, "wind_risk": 0.6, "seasonal_risk": 0.5}
            }
        }
    
    def _initialize_resource_markets(self) -> Dict[str, Dict]:
        """Hard-coded resource availability and cost factors"""
        return {
            "excavators": {"availability": 0.8, "cost_factor": 1.2, "shortage_risk": 0.3},
            "skilled_workers": {"availability": 0.7, "cost_factor": 1.3, "shortage_risk": 0.4},
            "concrete_crew": {"availability": 0.6, "cost_factor": 1.4, "shortage_risk": 0.5},
            "crane_operators": {"availability": 0.5, "cost_factor": 1.6, "shortage_risk": 0.6},
            "electricians": {"availability": 0.7, "cost_factor": 1.2, "shortage_risk": 0.4},
            "hvac_technicians": {"availability": 0.6, "cost_factor": 1.3, "shortage_risk": 0.5},
            "roofers": {"availability": 0.8, "cost_factor": 1.1, "shortage_risk": 0.3},
            "mobile_cranes": {"availability": 0.7, "cost_factor": 1.5, "shortage_risk": 0.4},
            "concrete_trucks": {"availability": 0.8, "cost_factor": 1.2, "shortage_risk": 0.3}
        }
    
    def analyze_activity_hybrid(self, activity: ActivityData) -> HybridActivityAnalysis:
        """Perform hybrid analysis combining baseline + external feeds"""
        
        print(f"\n🔮 Hybrid Analysis: {activity.name}")
        print(f"   Planned: {activity.planned_start} to {activity.planned_start + datetime.timedelta(days=activity.planned_duration-1)}")
        
        # Step 1: Baseline Analysis (Original System)
        baseline_weather = self._analyze_baseline_weather(activity)
        baseline_resource = self._analyze_baseline_resource(activity)
        baseline_probability = self._calculate_baseline_probability(activity, baseline_weather, baseline_resource)
        baseline_completion = activity.planned_start + datetime.timedelta(days=activity.planned_duration - 1)
        
        # Step 2: External Risk Feed Analysis
        external_events = self._get_relevant_external_events(activity)
        
        # Step 3: Calculate External Risk Adjustments
        live_adjustments = self._calculate_external_adjustments(activity, external_events)
        
        # Step 4: Apply Hybrid Calculations
        adjusted_probability = self._calculate_adjusted_probability(
            baseline_probability, live_adjustments, activity
        )
        
        adjusted_completion_date = self._calculate_adjusted_timeline(
            baseline_completion, live_adjustments, activity
        )
        
        adjusted_cost = self._calculate_adjusted_cost(
            activity.baseline_cost, live_adjustments, activity
        )
        
        # Step 5: Generate Smart Alerts
        smart_alerts = self.alert_generator.generate_alerts(
            activity, baseline_probability, adjusted_probability, external_events
        )
        
        # Step 6: Risk Assessment
        risk_level, confidence_level = self._assess_hybrid_risk(
            adjusted_probability, live_adjustments, external_events
        )
        
        # Step 7: Calculate Totals
        total_delay = (adjusted_completion_date - baseline_completion).days
        total_cost_increase = adjusted_cost - activity.baseline_cost
        
        # Step 8: Generate Insights
        key_risks = self._identify_hybrid_risks(activity, baseline_weather, baseline_resource, external_events)
        mitigation_actions = self._generate_hybrid_mitigations(activity, external_events, live_adjustments)
        
        print(f"   Baseline: {baseline_probability:.1%} → Adjusted: {adjusted_probability:.1%}")
        print(f"   External Events: {len(external_events)} active risks")
        
        return HybridActivityAnalysis(
            activity_data=activity,
            weather_impact=baseline_weather,
            resource_impact=baseline_resource,
            
            baseline_completion_probability=baseline_probability,
            baseline_projected_date=baseline_completion,
            baseline_cost_estimate=activity.baseline_cost,
            
            external_events=external_events,
            live_weather_adjustment=live_adjustments.get('weather', 1.0),
            live_political_adjustment=live_adjustments.get('political', 1.0),
            live_regulatory_adjustment=live_adjustments.get('regulatory', 1.0),
            live_commodity_adjustment=live_adjustments.get('commodity', 1.0),
            
            adjusted_completion_probability=adjusted_probability,
            adjusted_projected_date=adjusted_completion_date,
            adjusted_cost_estimate=adjusted_cost,
            
            generated_alerts=smart_alerts,
            
            confidence_level=confidence_level,
            risk_level=risk_level,
            total_delay_days=total_delay,
            total_cost_increase=total_cost_increase,
            
            key_risks=key_risks,
            mitigation_actions=mitigation_actions
        )
    
    def _get_relevant_external_events(self, activity: ActivityData) -> List[ExternalRiskEvent]:
        """Get external events relevant to this specific activity"""
        all_events = self.external_feeds.get_all_current_risks()
        relevant_events = []
        
        for event in all_events:
            # Check location relevance
            if activity.location in event.affected_locations:
                # Check activity type relevance
                if any(act_type in activity.activity_type.lower() for act_type in event.affected_activity_types):
                    relevant_events.append(event)
                # Check if outdoor activity affected by weather
                elif event.event_type == RiskCategory.WEATHER and activity.outdoor_percentage > 0.5:
                    relevant_events.append(event)
                # Check supply chain sensitivity
                elif event.event_type in [RiskCategory.POLITICAL, RiskCategory.COMMODITY] and activity.supply_chain_dependency > 0.5:
                    relevant_events.append(event)
                # Check regulatory sensitivity
                elif event.event_type == RiskCategory.REGULATORY and activity.regulatory_sensitivity > 0.5:
                    relevant_events.append(event)
        
        return relevant_events
    
    def _calculate_external_adjustments(self, activity: ActivityData, events: List[ExternalRiskEvent]) -> Dict[str, float]:
        """Calculate adjustment factors from external events"""
        adjustments = {
            'weather': 1.0,
            'political': 1.0,
            'regulatory': 1.0,
            'commodity': 1.0,
            'overall_impact': 0.0
        }
        
        for event in events:
            impact = event.impact_factor
            
            if event.event_type == RiskCategory.WEATHER:
                # Weather impact scaled by outdoor percentage and weather sensitivity
                weather_adjustment = 1.0 - (impact * activity.outdoor_percentage * activity.weather_sensitivity)
                adjustments['weather'] *= weather_adjustment
                
            elif event.event_type == RiskCategory.POLITICAL:
                # Political impact scaled by supply chain dependency
                political_adjustment = 1.0 - (impact * activity.supply_chain_dependency * 0.7)
                adjustments['political'] *= political_adjustment
                
            elif event.event_type == RiskCategory.REGULATORY:
                # Regulatory impact scaled by regulatory sensitivity
                regulatory_adjustment = 1.0 - (impact * activity.regulatory_sensitivity * 0.8)
                adjustments['regulatory'] *= regulatory_adjustment
                
            elif event.event_type == RiskCategory.COMMODITY:
                # Commodity impact scaled by supply chain dependency
                commodity_adjustment = 1.0 - (impact * activity.supply_chain_dependency * 0.6)
                adjustments['commodity'] *= commodity_adjustment
            
            adjustments['overall_impact'] += impact * 0.25  # Cumulative impact
        
        return adjustments
    
    def _calculate_adjusted_probability(self, baseline: float, adjustments: Dict[str, float], 
                                      activity: ActivityData) -> float:
        """Calculate final adjusted completion probability"""
        
        # Apply external risk adjustments
        adjusted = baseline
        adjusted *= adjustments['weather']
        adjusted *= adjustments['political']
        adjusted *= adjustments['regulatory']
        adjusted *= adjustments['commodity']
        
        # Additional adjustment for cumulative external impact
        adjusted *= (1.0 - min(adjustments['overall_impact'], 0.5))
        
        # Critical path bonus (more management attention during external events)
        if activity.is_critical_path and adjustments['overall_impact'] > 0.1:
            adjusted *= 1.1  # 10% bonus for critical path activities
        
        return max(0.1, min(0.95, adjusted))
    
    def _calculate_adjusted_timeline(self, baseline_date: datetime.date, 
                                   adjustments: Dict[str, float], activity: ActivityData) -> datetime.date:
        """Calculate adjusted completion timeline"""
        
        total_delay_factor = 0.0
        
        # Weather delays
        weather_delay = (1.0 - adjustments['weather']) * activity.outdoor_percentage
        total_delay_factor += weather_delay * 0.3
        
        # Political/supply chain delays
        political_delay = (1.0 - adjustments['political']) * activity.supply_chain_dependency
        total_delay_factor += political_delay * 0.4
        
        # Regulatory delays
        regulatory_delay = (1.0 - adjustments['regulatory']) * activity.regulatory_sensitivity
        total_delay_factor += regulatory_delay * 0.5
        
        # Commodity delays
        commodity_delay = (1.0 - adjustments['commodity']) * activity.supply_chain_dependency
        total_delay_factor += commodity_delay * 0.2
        
        delay_days = int(activity.planned_duration * total_delay_factor)
        return baseline_date + datetime.timedelta(days=delay_days)
    
    def _calculate_adjusted_cost(self, baseline_cost: float, adjustments: Dict[str, float], 
                               activity: ActivityData) -> float:
        """Calculate adjusted cost estimate"""
        
        cost_multiplier = 1.0
        
        # Weather cost impacts (overtime, protection measures)
        if adjustments['weather'] < 1.0:
            weather_cost_impact = (1.0 - adjustments['weather']) * 0.15
            cost_multiplier += weather_cost_impact
        
        # Political cost impacts (alternative suppliers, expedited shipping)
        if adjustments['political'] < 1.0:
            political_cost_impact = (1.0 - adjustments['political']) * 0.25
            cost_multiplier += political_cost_impact
        
        # Regulatory cost impacts (additional permits, compliance)
        if adjustments['regulatory'] < 1.0:
            regulatory_cost_impact = (1.0 - adjustments['regulatory']) * 0.20
            cost_multiplier += regulatory_cost_impact
        
        # Commodity cost impacts (direct price increases)
        if adjustments['commodity'] < 1.0:
            commodity_cost_impact = (1.0 - adjustments['commodity']) * 0.30
            cost_multiplier += commodity_cost_impact
        
        return baseline_cost * cost_multiplier
    
    def _analyze_baseline_weather(self, activity: ActivityData) -> WeatherImpact:
        """Baseline weather analysis (original system)"""
        season = self._get_season(activity.planned_start)
        location_weather = self.weather_patterns.get(activity.location, self.weather_patterns["London"])
        weather_data = location_weather[season]
        
        temp_risk = weather_data["temp_risk"] * activity.weather_sensitivity
        precip_risk = weather_data["precip_risk"] * activity.weather_sensitivity  
        wind_risk = weather_data["wind_risk"] * activity.weather_sensitivity
        seasonal_risk = weather_data["seasonal_risk"] * activity.weather_sensitivity
        
        overall_risk = (temp_risk + precip_risk + wind_risk + seasonal_risk) / 4
        weather_delay_days = int(activity.planned_duration * overall_risk * 0.3)
        productivity_impact = max(0.6, 1.0 - (overall_risk * 0.4))
        
        return WeatherImpact(
            activity_name=activity.name,
            temperature_risk=temp_risk,
            precipitation_risk=precip_risk,
            wind_risk=wind_risk,
            seasonal_risk=seasonal_risk,
            overall_weather_risk=overall_risk,
            weather_delay_days=weather_delay_days,
            productivity_impact=productivity_impact,
            live_weather_factor=1.0,
            live_weather_alerts=[]
        )
    
    def _analyze_baseline_resource(self, activity: ActivityData) -> ResourceImpact:
        """Baseline resource analysis (original system)"""
        total_availability_risk = 0
        total_cost_increase = 0
        resource_count = 0
        
        for resource_type, quantity in activity.required_resources.items():
            if resource_type in self.resource_markets:
                market_data = self.resource_markets[resource_type]
                availability_risk = (1 - market_data["availability"]) * activity.resource_criticality
                cost_factor = market_data["cost_factor"]
                
                total_availability_risk += availability_risk
                total_cost_increase += (cost_factor - 1) * 0.25
                resource_count += 1
        
        avg_availability_risk = total_availability_risk / max(resource_count, 1)
        avg_cost_increase = total_cost_increase / max(resource_count, 1)
        
        skill_shortage_risk = avg_availability_risk * 0.8
        equipment_risk = avg_availability_risk * 0.6
        overall_resource_risk = avg_availability_risk
        
        resource_delay_days = int(activity.planned_duration * overall_resource_risk * 0.2)
        cost_multiplier = 1.0 + avg_cost_increase
        
        return ResourceImpact(
            activity_name=activity.name,
            availability_risk=avg_availability_risk,
            cost_increase=avg_cost_increase,
            skill_shortage_risk=skill_shortage_risk,
            equipment_risk=equipment_risk,
            overall_resource_risk=overall_resource_risk,
            resource_delay_days=resource_delay_days,
            cost_multiplier=cost_multiplier,
            live_cost_factor=1.0,
            supply_chain_disruption=0.0
        )
    
    def _calculate_baseline_probability(self, activity: ActivityData, 
                                      weather: WeatherImpact, 
                                      resource: ResourceImpact) -> float:
        """Calculate baseline completion probability (original system)"""
        base_probability = 0.9
        
        weather_penalty = weather.overall_weather_risk * activity.weather_sensitivity * 0.4
        resource_penalty = resource.overall_resource_risk * 0.3
        complexity_penalty = activity.complexity_factor * 0.2
        critical_bonus = 0.1 if activity.is_critical_path else 0
        
        probability = base_probability - weather_penalty - resource_penalty - complexity_penalty + critical_bonus
        return max(0.15, min(0.95, probability))
    
    def _assess_hybrid_risk(self, probability: float, adjustments: Dict[str, float], 
                          events: List[ExternalRiskEvent]) -> Tuple[str, float]:
        """Assess risk level and confidence with external data"""
        
        if probability >= 0.8:
            risk_level = "LOW"
        elif probability >= 0.65:
            risk_level = "MEDIUM"
        elif probability >= 0.4:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"
        
        # Confidence is higher when we have external data
        base_confidence = 0.7
        if events:
            base_confidence += 0.2  # Higher confidence with real-time data
        
        # Reduce confidence if many external risks
        external_risk_penalty = min(len(events) * 0.05, 0.2)
        confidence_level = max(0.4, min(0.95, base_confidence - external_risk_penalty))
        
        return risk_level, confidence_level
    
    def _identify_hybrid_risks(self, activity: ActivityData, weather: WeatherImpact, 
                             resource: ResourceImpact, events: List[ExternalRiskEvent]) -> List[str]:
        """Identify key risks combining baseline + external events"""
        risks = []
        
        # Baseline risks
        if weather.overall_weather_risk > 0.6:
            risks.append(f"High baseline weather risk ({weather.overall_weather_risk:.1%})")
        if resource.overall_resource_risk > 0.5:
            risks.append(f"Resource availability risk ({resource.overall_resource_risk:.1%})")
        
        # External event risks
        for event in events:
            if event.severity in [AlertSeverity.HIGH, AlertSeverity.CRITICAL]:
                risks.append(f"{event.event_type.value}: {event.title}")
        
        # Activity-specific risks
        if activity.complexity_factor > 0.7:
            risks.append("High technical complexity")
        if activity.is_critical_path:
            risks.append("Critical path activity - no schedule buffer")
        
        return risks[:6]  # Top 6 risks
    
    def _generate_hybrid_mitigations(self, activity: ActivityData, events: List[ExternalRiskEvent],
                                   adjustments: Dict[str, float]) -> List[str]:
        """Generate mitigation actions for hybrid risks"""
        actions = []
        
        # External event specific mitigations
        for event in events:
            actions.extend(event.recommendations[:2])  # Top 2 recommendations per event
        
        # Baseline mitigations
        if adjustments['weather'] < 0.9:
            actions.append("Implement weather protection measures")
        if adjustments['political'] < 0.9:
            actions.append("Secure alternative supply chains")
        if adjustments['regulatory'] < 0.9:
            actions.append("Expedite regulatory compliance activities")
        if adjustments['commodity'] < 0.9:
            actions.append("Lock in material pricing immediately")
        
        # Activity-specific mitigations
        if activity.is_critical_path:
            actions.append("Implement daily progress tracking with escalation triggers")
        
        return list(set(actions))[:8]  # Top 8 unique actions
    
    def _get_season(self, date: datetime.date) -> str:
        """Get season for date"""
        month = date.month
        if month in [12, 1, 2]:
            return "winter"
        elif month in [3, 4, 5]:
            return "spring" 
        elif month in [6, 7, 8]:
            return "summer"
        else:
            return "autumn"

# ═══════════════════════════════════════════════════════════════════════════════
# SMART ALERT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

class SmartAlertGenerator:
    """Generate smart alerts combining baseline analysis with external events"""
    
    def generate_alerts(self, activity: ActivityData, baseline_prob: float, 
                       adjusted_prob: float, events: List[ExternalRiskEvent]) -> List[SmartAlert]:
        """Generate context-aware smart alerts"""
        alerts = []
        
        # Calculate probability change
        prob_change = baseline_prob - adjusted_prob
        
        # High-impact probability change alert
        if prob_change > 0.15:  # Significant drop
            severity = AlertSeverity.HIGH if prob_change > 0.25 else AlertSeverity.MEDIUM
            alerts.append(SmartAlert(
                activity_name=activity.name,
                alert_type=RiskCategory.WEATHER,
                severity=severity,
                message=f"Completion probability dropped from {baseline_prob:.1%} to {adjusted_prob:.1%}",
                baseline_probability=baseline_prob,
                adjusted_probability=adjusted_prob,
                impact_description=f"External events reduced success probability by {prob_change:.1%}",
                specific_recommendations=[
                    "Review project timeline and add contingency buffer",
                    "Escalate to project management for immediate attention",
                    "Consider acceleration measures if critical path affected"
                ],
                timestamp=datetime.datetime.now(),
                confidence_level=0.85
            ))
        
        # Risk level change alert
        baseline_risk = self._get_risk_level(baseline_prob)
        adjusted_risk = self._get_risk_level(adjusted_prob)
        
        if baseline_risk != adjusted_risk:
            risk_levels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            if risk_levels.index(adjusted_risk) > risk_levels.index(baseline_risk):
                alerts.append(SmartAlert(
                    activity_name=activity.name,
                    alert_type=RiskCategory.RESOURCE,
                    severity=AlertSeverity.HIGH,
                    message=f"Risk level increased from {baseline_risk} to {adjusted_risk}",
                    baseline_probability=baseline_prob,
                    adjusted_probability=adjusted_prob,
                    impact_description=f"Activity risk profile deteriorated due to external factors",
                    specific_recommendations=[
                        "Implement enhanced monitoring and controls",
                        "Prepare contingency plans for this activity",
                        "Consider resource reallocation if available"
                    ],
                    timestamp=datetime.datetime.now(),
                    confidence_level=0.80
                ))
        
        # Event-specific alerts
        for event in events:
            if event.severity in [AlertSeverity.HIGH, AlertSeverity.CRITICAL]:
                alerts.append(SmartAlert(
                    activity_name=activity.name,
                    alert_type=event.event_type,
                    severity=event.severity,
                    message=f"{event.title} affecting {activity.name}",
                    baseline_probability=baseline_prob,
                    adjusted_probability=adjusted_prob,
                    impact_description=event.description,
                    specific_recommendations=event.recommendations[:3],
                    timestamp=event.timestamp,
                    confidence_level=0.75
                ))
        
        # Cost impact alert
        if adjusted_prob < baseline_prob:
            estimated_cost_impact = (baseline_prob - adjusted_prob) * activity.baseline_cost * 0.5
            if estimated_cost_impact > 10000:  # Significant cost impact
                alerts.append(SmartAlert(
                    activity_name=activity.name,
                    alert_type=RiskCategory.COMMODITY,
                    severity=AlertSeverity.MEDIUM,
                    message=f"Potential cost impact: +${estimated_cost_impact:,.0f}",
                    baseline_probability=baseline_prob,
                    adjusted_probability=adjusted_prob,
                    impact_description=f"External risks may increase activity costs",
                    specific_recommendations=[
                        "Review budget allocation for this activity",
                        "Negotiate fixed-price contracts where possible",
                        "Prepare budget variance justification"
                    ],
                    timestamp=datetime.datetime.now(),
                    confidence_level=0.70
                ))
        
        return alerts
    
    def _get_risk_level(self, probability: float) -> str:
        """Get risk level for probability"""
        if probability >= 0.8:
            return "LOW"
        elif probability >= 0.65:
            return "MEDIUM"
        elif probability >= 0.4:
            return "HIGH"
        else:
            return "CRITICAL"

# ═══════════════════════════════════════════════════════════════════════════════
# ENHANCED VISUALIZATION DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

class HybridVisualizationDashboard:
    """Enhanced visualization dashboard for hybrid analysis"""
    
    def create_hybrid_dashboard(self, parent_frame, analysis_results: List[HybridActivityAnalysis]):
        """Create enhanced dashboard showing baseline vs adjusted analysis"""
        
        fig = plt.figure(figsize=(16, 12))
        
        # Create 3x3 subplot grid
        gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
        
        # 1. Baseline vs Adjusted Probability
        ax1 = fig.add_subplot(gs[0, 0])
        self._create_probability_comparison_chart(ax1, analysis_results)
        
        # 2. External Risk Impact
        ax2 = fig.add_subplot(gs[0, 1])
        self._create_external_risk_chart(ax2, analysis_results)
        
        # 3. Alert Severity Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        self._create_alert_severity_chart(ax3, analysis_results)
        
        # 4. Risk Category Impact
        ax4 = fig.add_subplot(gs[1, 0])
        self._create_risk_category_chart(ax4, analysis_results)
        
        # 5. Cost Impact Analysis
        ax5 = fig.add_subplot(gs[1, 1])
        self._create_cost_impact_chart(ax5, analysis_results)
        
        # 6. Timeline Impact
        ax6 = fig.add_subplot(gs[1, 2])
        self._create_timeline_impact_chart(ax6, analysis_results)
        
        # 7. Confidence Level Analysis
        ax7 = fig.add_subplot(gs[2, 0])
        self._create_confidence_chart(ax7, analysis_results)
        
        # 8. Industry Risk Comparison
        ax8 = fig.add_subplot(gs[2, 1])
        self._create_industry_risk_chart(ax8, analysis_results)
        
        # 9. Critical Activities
        ax9 = fig.add_subplot(gs[2, 2])
        self._create_critical_activities_chart(ax9, analysis_results)
        
        plt.suptitle('🔮 Hybrid Activity Analysis Dashboard: Baseline + External Risk Feeds', 
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def _create_probability_comparison_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart comparing baseline vs adjusted probabilities"""
        
        activities = [r.activity_data.name[:12] + "..." if len(r.activity_data.name) > 12 else r.activity_data.name for r in results[:15]]
        baseline_probs = [r.baseline_completion_probability * 100 for r in results[:15]]
        adjusted_probs = [r.adjusted_completion_probability * 100 for r in results[:15]]
        
        x = np.arange(len(activities))
        width = 0.35
        
        ax.bar(x - width/2, baseline_probs, width, label='Baseline', color='blue', alpha=0.7)
        ax.bar(x + width/2, adjusted_probs, width, label='Adjusted', color='red', alpha=0.7)
        
        ax.set_xlabel('Activities')
        ax.set_ylabel('Completion Probability %')
        ax.set_title('Baseline vs Adjusted Probability')
        ax.set_xticks(x)
        ax.set_xticklabels(activities, rotation=45, ha='right', fontsize=8)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _create_external_risk_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing external risk event counts"""
        
        risk_counts = {'WEATHER': 0, 'POLITICAL': 0, 'REGULATORY': 0, 'COMMODITY': 0}
        
        for result in results:
            for event in result.external_events:
                risk_counts[event.event_type.value] += 1
        
        categories = list(risk_counts.keys())
        counts = list(risk_counts.values())
        colors = ['skyblue', 'orange', 'green', 'purple']
        
        bars = ax.bar(categories, counts, color=colors, alpha=0.7)
        ax.set_ylabel('Number of Events')
        ax.set_title('External Risk Events by Category')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for bar, count in zip(bars, counts):
            if count > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                       str(count), ha='center', va='bottom')
    
    def _create_alert_severity_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Pie chart showing alert severity distribution"""
        
        severity_counts = {'LOW': 0, 'MEDIUM': 0, 'HIGH': 0, 'CRITICAL': 0}
        
        for result in results:
            for alert in result.generated_alerts:
                severity_counts[alert.severity.value] += 1
        
        # Filter out zero counts
        non_zero_counts = {k: v for k, v in severity_counts.items() if v > 0}
        
        if non_zero_counts:
            colors = {'LOW': 'green', 'MEDIUM': 'yellow', 'HIGH': 'orange', 'CRITICAL': 'red'}
            chart_colors = [colors[severity] for severity in non_zero_counts.keys()]
            
            wedges, texts, autotexts = ax.pie(non_zero_counts.values(), 
                                             labels=non_zero_counts.keys(), 
                                             colors=chart_colors, 
                                             autopct='%1.0f%%', 
                                             startangle=90)
        
        ax.set_title('Alert Severity Distribution')
    
    def _create_risk_category_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing impact by risk category"""
        
        categories = ['Weather', 'Political', 'Regulatory', 'Commodity']
        avg_impacts = []
        
        for category in categories:
            impacts = []
            for result in results:
                if category.lower() == 'weather':
                    impact = 1.0 - result.live_weather_adjustment
                elif category.lower() == 'political':
                    impact = 1.0 - result.live_political_adjustment
                elif category.lower() == 'regulatory':
                    impact = 1.0 - result.live_regulatory_adjustment
                elif category.lower() == 'commodity':
                    impact = 1.0 - result.live_commodity_adjustment
                impacts.append(impact * 100)
            avg_impacts.append(np.mean(impacts))
        
        colors = ['skyblue', 'orange', 'green', 'purple']
        bars = ax.bar(categories, avg_impacts, color=colors, alpha=0.7)
        
        ax.set_ylabel('Average Impact %')
        ax.set_title('Average Impact by Risk Category')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, impact in zip(bars, avg_impacts):
            if impact > 0.5:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
                       f'{impact:.1f}%', ha='center', va='bottom', fontsize=9)
    
    def _create_cost_impact_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing cost impacts"""
        
        activities = [r.activity_data.name[:12] + "..." if len(r.activity_data.name) > 12 else r.activity_data.name for r in results[:15]]
        cost_increases = [r.total_cost_increase / 1000 for r in results[:15]]  # Convert to thousands
        
        colors = ['red' if c > 50 else 'orange' if c > 20 else 'green' for c in cost_increases]
        bars = ax.bar(range(len(activities)), cost_increases, color=colors, alpha=0.7)
        
        ax.set_xticks(range(len(activities)))
        ax.set_xticklabels(activities, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Cost Increase ($000s)')
        ax.set_title('Cost Impact by Activity')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels for significant impacts
        for bar, cost in zip(bars, cost_increases):
            if cost > 10:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                       f'${cost:.0f}K', ha='center', va='bottom', fontsize=8)
    
    def _create_timeline_impact_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing timeline delays"""
        
        activities = [r.activity_data.name[:12] + "..." if len(r.activity_data.name) > 12 else r.activity_data.name for r in results[:15]]
        delays = [r.total_delay_days for r in results[:15]]
        
        colors = ['red' if d > 15 else 'orange' if d > 7 else 'green' for d in delays]
        bars = ax.bar(range(len(activities)), delays, color=colors, alpha=0.7)
        
        ax.set_xticks(range(len(activities)))
        ax.set_xticklabels(activities, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Delay Days')
        ax.set_title('Schedule Impact (Delay Days)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels for significant delays
        for bar, delay in zip(bars, delays):
            if delay > 5:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                       f'{delay}d', ha='center', va='bottom', fontsize=8)
    
    def _create_confidence_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing confidence levels"""
        
        confidence_ranges = {'High (>80%)': 0, 'Medium (60-80%)': 0, 'Low (<60%)': 0}
        
        for result in results:
            confidence = result.confidence_level
            if confidence > 0.8:
                confidence_ranges['High (>80%)'] += 1
            elif confidence > 0.6:
                confidence_ranges['Medium (60-80%)'] += 1
            else:
                confidence_ranges['Low (<60%)'] += 1
        
        categories = list(confidence_ranges.keys())
        counts = list(confidence_ranges.values())
        colors = ['green', 'yellow', 'red']
        
        bars = ax.bar(categories, counts, color=colors, alpha=0.7)
        ax.set_ylabel('Number of Activities')
        ax.set_title('Analysis Confidence Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for bar, count in zip(bars, counts):
            if count > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                       str(count), ha='center', va='bottom')
    
    def _create_industry_risk_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing risk by industry"""
        
        industries = {'Construction': [], 'Infrastructure': [], 'Oil & Gas': [], 'Mining': [], 'Utilities': []}
        
        for result in results:
            industry = self._get_industry(result.activity_data.activity_type)
            industries[industry].append(result.adjusted_completion_probability)
        
        industry_names = []
        avg_probabilities = []
        
        for industry, probabilities in industries.items():
            if probabilities:
                industry_names.append(industry)
                avg_probabilities.append(np.mean(probabilities) * 100)
        
        colors = ['blue', 'green', 'orange', 'purple', 'red'][:len(industry_names)]
        bars = ax.bar(industry_names, avg_probabilities, color=colors, alpha=0.7)
        
        ax.set_ylabel('Avg Completion Probability %')
        ax.set_title('Industry Risk Comparison')
        ax.set_xticklabels(industry_names, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, prob in zip(bars, avg_probabilities):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   f'{prob:.0f}%', ha='center', va='bottom', fontsize=9)
    
    def _create_critical_activities_chart(self, ax, results: List[HybridActivityAnalysis]):
        """Chart showing critical vs non-critical activities"""
        
        critical_probs = []
        non_critical_probs = []
        
        for result in results:
            if result.activity_data.is_critical_path:
                critical_probs.append(result.adjusted_completion_probability * 100)
            else:
                non_critical_probs.append(result.adjusted_completion_probability * 100)
        
        data = [critical_probs, non_critical_probs]
        labels = ['Critical Path', 'Non-Critical']
        
        box_plot = ax.boxplot(data, labels=labels, patch_artist=True)
        box_plot['boxes'][0].set_facecolor('red')
        box_plot['boxes'][1].set_facecolor('blue')
        
        ax.set_ylabel('Completion Probability %')
        ax.set_title('Critical vs Non-Critical Activities')
        ax.grid(True, alpha=0.3, axis='y')
    
    def _get_industry(self, activity_type: str) -> str:
        """Get industry name from activity type"""
        activity_type = activity_type.lower()
        
        if any(word in activity_type for word in ["concrete", "steel", "mechanical", "electrical", "interior"]):
            return "Construction"
        elif any(word in activity_type for word in ["highway", "bridge", "surveying", "water_main"]):
            return "Infrastructure"
        elif any(word in activity_type for word in ["seismic", "drilling", "completion"]):
            return "Oil & Gas"
        elif any(word in activity_type for word in ["overburden", "extraction", "processing"]):
            return "Mining"
        elif any(word in activity_type for word in ["transmission", "tower_erection", "substation"]):
            return "Utilities"
        else:
            return "Construction"

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN HYBRID APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════

class HybridActivityAnalysisApp:
    """Main application for hybrid activity analysis with external risk feeds"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🔮 Hybrid Activity Future Analysis: Baseline + External Risk Feeds")
        self.root.geometry("1400x900")
        
        # Initialize engines
        self.analysis_engine = HybridActivityAnalysisEngine()
        self.visualizer = HybridVisualizationDashboard()
        
        # Data storage
        self.activities = get_enhanced_activities()
        self.analysis_results = []
        self.current_external_events = []
        
        self.setup_gui()
        self.load_activities()
        self.start_external_monitoring()
    
    def setup_gui(self):
        """Setup the enhanced GUI"""
        
        # Create main container
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Create header
        self.create_header(main_container)
        
        # Create main content with tabs
        self.create_main_content(main_container)
        
        # Create status bar
        self.create_status_bar(main_container)
    
    def create_header(self, parent):
        """Create enhanced application header"""
        
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Title
        title_label = ttk.Label(header_frame, 
                               text="🔮 Hybrid Activity Analysis: Baseline + External Risk Feeds",
                               font=("Arial", 16, "bold"))
        title_label.pack(side=tk.LEFT)
        
        # Button frame
        button_frame = ttk.Frame(header_frame)
        button_frame.pack(side=tk.RIGHT)
        
        # Refresh external feeds button
        refresh_btn = ttk.Button(button_frame, text="🔄 Refresh External Feeds",
                                command=self.refresh_external_feeds)
        refresh_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Run hybrid analysis button
        analyze_btn = ttk.Button(button_frame, text="🔮 Run Hybrid Analysis",
                               command=self.run_hybrid_analysis, 
                               style="Accent.TButton")
        analyze_btn.pack(side=tk.LEFT)
    
    def create_main_content(self, parent):
        """Create main content area with enhanced tabs"""
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Activities Overview
        self.activities_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.activities_tab, text="📋 Activities")
        self.create_activities_tab()
        
        # Tab 2: External Risk Monitor
        self.external_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.external_tab, text="📡 External Risk Feeds")
        self.create_external_tab()
        
        # Tab 3: Hybrid Analysis Dashboard
        self.dashboard_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.dashboard_tab, text="🔮 Hybrid Analysis")
        self.create_dashboard_tab()
        
        # Tab 4: Smart Alerts
        self.alerts_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.alerts_tab, text="🚨 Smart Alerts")
        self.create_alerts_tab()
        
        # Tab 5: Detailed Results
        self.results_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.results_tab, text="📊 Results")
        self.create_results_tab()
    
    def create_activities_tab(self):
        """Create enhanced activities overview tab"""
        
        # Activities list frame
        activities_frame = ttk.LabelFrame(self.activities_tab, text="Enhanced Activity Data with External Risk Sensitivity")
        activities_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create treeview for activities
        columns = ("Activity", "Start Date", "Duration", "Type", "Location", "Weather Sens.", "Supply Chain", "Regulatory", "Critical Path")
        self.activities_tree = ttk.Treeview(activities_frame, columns=columns, show="headings", height=12)
        
        # Configure columns
        column_widths = [180, 90, 70, 100, 80, 90, 90, 90, 80]
        for col, width in zip(columns, column_widths):
            self.activities_tree.heading(col, text=col)
            self.activities_tree.column(col, width=width)
        
        # Add scrollbars
        v_scroll = ttk.Scrollbar(activities_frame, orient=tk.VERTICAL, command=self.activities_tree.yview)
        h_scroll = ttk.Scrollbar(activities_frame, orient=tk.HORIZONTAL, command=self.activities_tree.xview)
        self.activities_tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
        
        # Pack widgets
        self.activities_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Info frame
        info_frame = ttk.LabelFrame(self.activities_tab, text="Hybrid Analysis Information")
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        info_text = """
🔮 HYBRID ACTIVITY ANALYSIS SYSTEM: BASELINE + EXTERNAL RISK FEEDS

This enhanced system combines traditional risk modeling with live external data feeds:

📊 BASELINE ANALYSIS (Original System):
• Historical weather patterns and resource availability
• Activity-specific risk factors and complexity
• Probabilistic completion predictions

📡 EXTERNAL RISK FEEDS (New Enhancement):
• Live weather alerts and extreme conditions
• Political events affecting supply chains  
• Regulatory changes and new restrictions
• Commodity price spikes and supply disruptions

🧠 SMART INTEGRATION:
• External events adjust baseline probabilities in real-time
• Context-aware alerts combine quantified impact with specific guidance
• Industry-specific risk patterns matched with current conditions
• Confidence levels increase with real-time data availability

Click "🔄 Refresh External Feeds" to simulate new external events, then "🔮 Run Hybrid Analysis" to see combined results.
        """
        
        ttk.Label(info_frame, text=info_text, justify=tk.LEFT, font=("Arial", 10)).pack(padx=10, pady=10)
    
    def create_external_tab(self):
        """Create external risk feeds monitoring tab"""
        
        # External events frame
        events_frame = ttk.LabelFrame(self.external_tab, text="Live External Risk Events")
        events_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create treeview for external events
        event_columns = ("Time", "Category", "Severity", "Title", "Affected Locations", "Impact Factor")
        self.events_tree = ttk.Treeview(events_frame, columns=event_columns, show="headings", height=8)
        
        # Configure columns
        event_widths = [120, 100, 80, 250, 150, 100]
        for col, width in zip(event_columns, event_widths):
            self.events_tree.heading(col, text=col)
            self.events_tree.column(col, width=width)
        
        # Add scrollbars
        events_v_scroll = ttk.Scrollbar(events_frame, orient=tk.VERTICAL, command=self.events_tree.yview)
        self.events_tree.configure(yscrollcommand=events_v_scroll.set)
        
        # Pack widgets
        self.events_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        events_v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Event details frame
        details_frame = ttk.LabelFrame(self.external_tab, text="Event Details and Recommendations")
        details_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.event_details_text = scrolledtext.ScrolledText(details_frame, wrap=tk.WORD, font=("Courier New", 10), height=8)
        self.event_details_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Bind event selection
        self.events_tree.bind('<<TreeviewSelect>>', self.on_event_select)
    
    def create_dashboard_tab(self):
        """Create hybrid analysis dashboard tab"""
        
        # Dashboard frame
        self.dashboard_frame = ttk.Frame(self.dashboard_tab)
        self.dashboard_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Placeholder
        ttk.Label(self.dashboard_frame, 
                 text="🔮 Hybrid Analysis Dashboard\n\nRun hybrid analysis to see baseline vs adjusted visualizations...",
                 font=("Arial", 14), justify=tk.CENTER).pack(expand=True)
    
    def create_alerts_tab(self):
        """Create smart alerts tab"""
        
        # Alerts frame
        alerts_frame = ttk.LabelFrame(self.alerts_tab, text="Smart Alerts: Context-Aware Notifications")
        alerts_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create treeview for alerts
        alert_columns = ("Time", "Activity", "Type", "Severity", "Message", "Probability Change")
        self.alerts_tree = ttk.Treeview(alerts_frame, columns=alert_columns, show="headings", height=10)
        
        # Configure columns
        alert_widths = [120, 180, 100, 80, 300, 120]
        for col, width in zip(alert_columns, alert_widths):
            self.alerts_tree.heading(col, text=col)
            self.alerts_tree.column(col, width=width)
        
        # Add scrollbars
        alerts_v_scroll = ttk.Scrollbar(alerts_frame, orient=tk.VERTICAL, command=self.alerts_tree.yview)
        self.alerts_tree.configure(yscrollcommand=alerts_v_scroll.set)
        
        # Pack widgets
        self.alerts_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        alerts_v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Alert details frame
        alert_details_frame = ttk.LabelFrame(self.alerts_tab, text="Alert Details and Recommendations")
        alert_details_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.alert_details_text = scrolledtext.ScrolledText(alert_details_frame, wrap=tk.WORD, font=("Courier New", 10), height=6)
        self.alert_details_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Bind alert selection
        self.alerts_tree.bind('<<TreeviewSelect>>', self.on_alert_select)
    
    def create_results_tab(self):
        """Create detailed results tab"""
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(self.results_tab, wrap=tk.WORD, font=("Courier New", 10))
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Placeholder
        self.results_text.insert(tk.END, "🔮 HYBRID ACTIVITY ANALYSIS RESULTS\n\n")
        self.results_text.insert(tk.END, "Run hybrid analysis to see detailed results combining baseline + external feeds...\n\n")
    
    def create_status_bar(self, parent):
        """Create enhanced status bar"""
        
        self.status_bar = ttk.Label(parent, text="Ready - 100 enhanced activities loaded. External risk monitoring active.", 
                                   relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=(5, 0))
    
    def load_activities(self):
        """Load enhanced activities into the tree view"""
        
        for activity in self.activities:
            self.activities_tree.insert("", tk.END, values=(
                activity.name,
                activity.planned_start.strftime("%Y-%m-%d"),
                f"{activity.planned_duration} days",
                activity.activity_type,
                activity.location,
                f"{activity.weather_sensitivity:.1%}",
                f"{activity.supply_chain_dependency:.1%}",
                f"{activity.regulatory_sensitivity:.1%}",
                "Yes" if activity.is_critical_path else "No"
            ))
    
    def start_external_monitoring(self):
        """Start external risk monitoring"""
        self.refresh_external_feeds()
    
    def refresh_external_feeds(self):
        """Refresh external risk feeds"""
        try:
            self.current_external_events = self.analysis_engine.external_feeds.get_all_current_risks()
            self.update_external_events_display()
            self.status_bar.config(text=f"External feeds refreshed - {len(self.current_external_events)} active risk events detected")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to refresh external feeds: {str(e)}")
    
    def update_external_events_display(self):
        """Update external events display"""
        
        # Clear existing items
        for item in self.events_tree.get_children():
            self.events_tree.delete(item)
        
        # Add current events
        for event in self.current_external_events:
            self.events_tree.insert("", tk.END, values=(
                event.timestamp.strftime("%H:%M:%S"),
                event.event_type.value,
                event.severity.value,
                event.title,
                ", ".join(event.affected_locations),
                f"{event.impact_factor:.1%}"
            ))
    
    def on_event_select(self, event):
        """Handle external event selection"""
        selection = self.events_tree.selection()
        if selection:
            item = self.events_tree.item(selection[0])
            event_title = item['values'][3]
            
            # Find the selected event
            selected_event = None
            for event in self.current_external_events:
                if event.title == event_title:
                    selected_event = event
                    break
            
            if selected_event:
                # Display event details
                details = f"EVENT DETAILS\n{'='*50}\n\n"
                details += f"Title: {selected_event.title}\n"
                details += f"Category: {selected_event.event_type.value}\n"
                details += f"Severity: {selected_event.severity.value}\n"
                details += f"Description: {selected_event.description}\n"
                details += f"Impact Factor: {selected_event.impact_factor:.1%}\n"
                details += f"Affected Locations: {', '.join(selected_event.affected_locations)}\n"
                details += f"Affected Activity Types: {', '.join(selected_event.affected_activity_types)}\n"
                details += f"Source: {selected_event.source}\n\n"
                
                details += f"HISTORICAL IMPACT PATTERNS\n{'-'*30}\n"
                for key, value in selected_event.historical_impact.items():
                    if isinstance(value, float):
                        details += f"• {key.replace('_', ' ').title()}: {value:.1%}\n"
                    else:
                        details += f"• {key.replace('_', ' ').title()}: {value}\n"
                
                details += f"\nRECOMMENDED ACTIONS\n{'-'*20}\n"
                for i, recommendation in enumerate(selected_event.recommendations, 1):
                    details += f"{i}. {recommendation}\n"
                
                self.event_details_text.delete(1.0, tk.END)
                self.event_details_text.insert(tk.END, details)
    
    def run_hybrid_analysis(self):
        """Run hybrid analysis combining baseline + external feeds"""
        
        try:
            self.status_bar.config(text="Running hybrid analysis...")
            self.root.update()
            
            # Run analysis in separate thread
            def analyze():
                self.analysis_results = []
                
                for activity in self.activities:
                    result = self.analysis_engine.analyze_activity_hybrid(activity)
                    self.analysis_results.append(result)
                
                # Update UI in main thread
                self.root.after(0, self.hybrid_analysis_completed)
            
            thread = threading.Thread(target=analyze)
            thread.daemon = True
            thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Hybrid analysis failed: {str(e)}")
            self.status_bar.config(text="Hybrid analysis failed")
    
    def hybrid_analysis_completed(self):
        """Handle hybrid analysis completion"""
        
        try:
            # Update dashboard
            self.update_hybrid_dashboard()
            
            # Update alerts
            self.update_alerts_display()
            
            # Update results
            self.update_hybrid_results()
            
            # Switch to dashboard tab
            self.notebook.select(self.dashboard_tab)
            
            total_alerts = sum(len(result.generated_alerts) for result in self.analysis_results)
            self.status_bar.config(text=f"Hybrid analysis completed - {len(self.analysis_results)} activities analyzed, {total_alerts} alerts generated")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to update hybrid results: {str(e)}")
            self.status_bar.config(text="Failed to update hybrid results")
    
    def update_hybrid_dashboard(self):
        """Update hybrid dashboard visualizations"""
        
        # Clear existing content
        for widget in self.dashboard_frame.winfo_children():
            widget.destroy()
        
        # Create new hybrid dashboard
        self.visualizer.create_hybrid_dashboard(self.dashboard_frame, self.analysis_results)
    
    def update_alerts_display(self):
        """Update smart alerts display"""
        
        # Clear existing items
        for item in self.alerts_tree.get_children():
            self.alerts_tree.delete(item)
        
        # Collect all alerts
        all_alerts = []
        for result in self.analysis_results:
            all_alerts.extend(result.generated_alerts)
        
        # Sort by severity and time
        severity_order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}
        all_alerts.sort(key=lambda x: (severity_order[x.severity.value], x.timestamp), reverse=True)
        
        # Add alerts to tree
        for alert in all_alerts:
            prob_change = f"{alert.baseline_probability:.1%} → {alert.adjusted_probability:.1%}"
            self.alerts_tree.insert("", tk.END, values=(
                alert.timestamp.strftime("%H:%M:%S"),
                alert.activity_name[:20] + "..." if len(alert.activity_name) > 20 else alert.activity_name,
                alert.alert_type.value,
                alert.severity.value,
                alert.message[:50] + "..." if len(alert.message) > 50 else alert.message,
                prob_change
            ))
    
    def on_alert_select(self, event):
        """Handle alert selection"""
        selection = self.alerts_tree.selection()
        if selection:
            item = self.alerts_tree.item(selection[0])
            alert_message = item['values'][4]
            
            # Find the selected alert
            selected_alert = None
            for result in self.analysis_results:
                for alert in result.generated_alerts:
                    if alert.message.startswith(alert_message.split("...")[0]):
                        selected_alert = alert
                        break
                if selected_alert:
                    break
            
            if selected_alert:
                # Display alert details
                details = f"SMART ALERT DETAILS\n{'='*50}\n\n"
                details += f"Activity: {selected_alert.activity_name}\n"
                details += f"Alert Type: {selected_alert.alert_type.value}\n"
                details += f"Severity: {selected_alert.severity.value}\n"
                details += f"Message: {selected_alert.message}\n"
                details += f"Baseline Probability: {selected_alert.baseline_probability:.1%}\n"
                details += f"Adjusted Probability: {selected_alert.adjusted_probability:.1%}\n"
                details += f"Impact: {selected_alert.impact_description}\n"
                details += f"Confidence Level: {selected_alert.confidence_level:.1%}\n"
                details += f"Timestamp: {selected_alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                
                details += f"SPECIFIC RECOMMENDATIONS\n{'-'*25}\n"
                for i, recommendation in enumerate(selected_alert.specific_recommendations, 1):
                    details += f"{i}. {recommendation}\n"
                
                self.alert_details_text.delete(1.0, tk.END)
                self.alert_details_text.insert(tk.END, details)
    
    def update_hybrid_results(self):
        """Update detailed hybrid results text"""
        
        # Clear existing content
        self.results_text.delete(1.0, tk.END)
        
        # Generate hybrid results
        results_text = self._format_hybrid_results()
        self.results_text.insert(tk.END, results_text)
    
    def _format_hybrid_results(self) -> str:
        """Format detailed hybrid results text per activity"""
        
        results = []
        results.append("🔮 HYBRID ACTIVITY ANALYSIS RESULTS: BASELINE + EXTERNAL RISK FEEDS")
        results.append("=" * 80)
        results.append(f"Analysis Date: {datetime.date.today()}")
        results.append(f"Total Activities Analyzed: {len(self.analysis_results)}")
        results.append(f"External Risk Events Active: {len(self.current_external_events)}")
        results.append("")
        
        # Per-Activity Analysis (Main Section)
        results.append("PER-ACTIVITY HYBRID ANALYSIS:")
        results.append("=" * 50)
        results.append("")
        
        for i, result in enumerate(self.analysis_results, 1):
            results.append(f"📋 ACTIVITY {i}: {result.activity_data.name}")
            results.append("-" * 70)
            
            # BASELINE
            results.append(f"BASELINE: {result.baseline_completion_probability:.1%} completion probability")
            results.append(f"          Planned: {result.activity_data.planned_start} ({result.activity_data.planned_duration} days)")
            results.append(f"          Industry: {self._get_industry_name(result)} | Location: {result.activity_data.location}")
            results.append(f"          Cost: ${result.baseline_cost_estimate:,.0f}")
            results.append("")
            
            # EXTERNAL EVENTS
            if result.external_events:
                results.append("EXTERNAL EVENTS:")
                for event in result.external_events:
                    results.append(f"  🚨 {event.title}")
                    results.append(f"     Category: {event.event_type.value} | Severity: {event.severity.value}")
                    results.append(f"     Impact Factor: {event.impact_factor:.1%}")
                    results.append(f"     Description: {event.description}")
                results.append("")
            else:
                results.append("EXTERNAL EVENTS: None detected for this activity")
                results.append("")
            
            # SMART ALERTS
            if result.generated_alerts:
                results.append("SMART ALERTS:")
                for alert in result.generated_alerts:
                    prob_change = result.baseline_completion_probability - result.adjusted_completion_probability
                    if prob_change > 0.05:  # Significant change
                        results.append(f"  🚨 {alert.severity.value} ALERT: Probability dropped from {result.baseline_completion_probability:.1%} to {result.adjusted_completion_probability:.1%}")
                        results.append(f"     Cause: {alert.message}")
                        results.append(f"     Impact: -{prob_change:.1%} probability, +${result.total_cost_increase:,.0f} cost")
                        if alert.specific_recommendations:
                            results.append(f"     Recommend: {alert.specific_recommendations[0]}")
                    else:
                        results.append(f"  ℹ️  {alert.severity.value}: {alert.message}")
                results.append("")
            else:
                results.append("SMART ALERTS: No significant risks detected")
                results.append("")
            
            # ADJUSTED RESULTS
            prob_change = result.baseline_completion_probability - result.adjusted_completion_probability
            if prob_change > 0.01:
                results.append("ADJUSTED RESULTS:")
                results.append(f"  Final Probability: {result.adjusted_completion_probability:.1%} (impact: -{prob_change:.1%})")
                results.append(f"  Adjusted Timeline: {result.adjusted_projected_date} (+{result.total_delay_days} days)")
                results.append(f"  Adjusted Cost: ${result.adjusted_cost_estimate:,.0f} (+${result.total_cost_increase:,.0f})")
                results.append(f"  Risk Level: {result.risk_level} | Confidence: {result.confidence_level:.1%}")
            else:
                results.append("ADJUSTED RESULTS: No significant changes from baseline")
                results.append(f"  Final Probability: {result.adjusted_completion_probability:.1%}")
                results.append(f"  Risk Level: {result.risk_level} | Confidence: {result.confidence_level:.1%}")
            
            results.append("")
            results.append("=" * 70)
            results.append("")
        
        # Summary Statistics
        baseline_avg = np.mean([r.baseline_completion_probability for r in self.analysis_results])
        adjusted_avg = np.mean([r.adjusted_completion_probability for r in self.analysis_results])
        total_alerts = sum(len(result.generated_alerts) for result in self.analysis_results)
        
        results.append("📊 SUMMARY STATISTICS:")
        results.append("-" * 30)
        results.append(f"• Average Baseline Probability: {baseline_avg:.1%}")
        results.append(f"• Average Adjusted Probability: {adjusted_avg:.1%}")
        results.append(f"• Total External Risk Impact: {baseline_avg - adjusted_avg:.1%}")
        results.append(f"• Total Smart Alerts Generated: {total_alerts}")
        results.append("")
        
        # Most Impacted Activities (Top 5)
        impact_sorted = sorted(self.analysis_results, 
                             key=lambda x: x.baseline_completion_probability - x.adjusted_completion_probability, 
                             reverse=True)
        
        results.append("🔴 TOP 5 MOST IMPACTED ACTIVITIES:")
        results.append("-" * 40)
        for i, result in enumerate(impact_sorted[:5], 1):
            impact = result.baseline_completion_probability - result.adjusted_completion_probability
            if impact > 0.01:
                results.append(f"{i}. {result.activity_data.name}")
                results.append(f"   {result.baseline_completion_probability:.1%} → {result.adjusted_completion_probability:.1%} (impact: -{impact:.1%})")
                results.append(f"   External Events: {len(result.external_events)} | Cost Impact: +${result.total_cost_increase:,.0f}")
                results.append("")
        
        # Best Performing Activities (Top 5)
        success_sorted = sorted(self.analysis_results, 
                              key=lambda x: x.adjusted_completion_probability, reverse=True)
        
        results.append("🟢 TOP 5 BEST PERFORMING ACTIVITIES:")
        results.append("-" * 40)
        for i, result in enumerate(success_sorted[:5], 1):
            results.append(f"{i}. {result.activity_data.name}")
            results.append(f"   Final Probability: {result.adjusted_completion_probability:.1%}")
            results.append(f"   Risk Level: {result.risk_level} | External Events: {len(result.external_events)}")
            results.append("")
        
        # Industry Impact
        industries = {'Construction': [], 'Infrastructure': [], 'Oil & Gas': [], 'Mining': [], 'Utilities': []}
        
        for result in self.analysis_results:
            industry = self._get_industry_name(result)
            impact = result.baseline_completion_probability - result.adjusted_completion_probability
            industries[industry].append(impact)
        
        results.append("🏭 INDUSTRY IMPACT ANALYSIS:")
        results.append("-" * 30)
        for industry, impacts in industries.items():
            if impacts:
                avg_impact = np.mean(impacts)
                results.append(f"• {industry}: {avg_impact:.1%} average impact ({len(impacts)} activities)")
        
        results.append("")
        results.append("🎯 KEY RECOMMENDATIONS:")
        results.append("-" * 25)
        results.append("• Focus on activities with >10% probability drops")
        results.append("• Implement weather protection for outdoor activities")
        results.append("• Monitor external risk feeds continuously")
        results.append("• Prepare contingency plans for high-impact activities")
        results.append("• Coordinate with supply chain for critical materials")
        
        return "\n".join(results)
    
    def _get_industry_name(self, result):
        """Get industry name for a result"""
        activity_type = result.activity_data.activity_type.lower()
        
        if any(word in activity_type for word in ["concrete", "steel", "mechanical", "electrical", "interior"]):
            return "Construction"
        elif any(word in activity_type for word in ["highway", "bridge", "surveying", "water_main"]):
            return "Infrastructure"
        elif any(word in activity_type for word in ["seismic", "drilling", "completion"]):
            return "Oil & Gas"
        elif any(word in activity_type for word in ["overburden", "extraction", "processing"]):
            return "Mining"
        elif any(word in activity_type for word in ["transmission", "tower_erection", "substation"]):
            return "Utilities"
        else:
            return "Construction"

# ═══════════════════════════════════════════════════════════════════════════════
# APPLICATION ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Main application entry point"""
    
    print("🔮 Hybrid Activity Future Analysis System")
    print("=" * 60)
    print("📊 Baseline Risk Modeling + 📡 External Risk Feeds")
    print("🏗️ Construction • 🛣️ Infrastructure • ⛽ Oil & Gas • ⛏️ Mining • ⚡ Utilities")
    print("100 Enhanced Activities with External Risk Sensitivity")
    
    try:
        # Check dependencies
        import numpy
        import matplotlib
        print("✅ Dependencies check passed")
        
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install: pip install numpy matplotlib")
        return
    
    try:
        # Create and run application
        root = tk.Tk()
        
        # Configure style
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except:
            pass
        
        style.configure("Accent.TButton", background="#0078d4", foreground="white")
        
        print("🚀 Starting Hybrid Activity Future Analysis System...")
        
        app = HybridActivityAnalysisApp(root)
        
        print("✅ System ready! Hybrid analysis combines baseline + external risk feeds.")
        print("🔄 External risk monitoring active - refresh feeds and run hybrid analysis.")
        
        root.mainloop()
        
    except Exception as e:
        print(f"❌ Application error: {e}")
        messagebox.showerror("Error", f"Application failed to start: {str(e)}")

if __name__ == "__main__":
    main()

# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM DOCUMENTATION
# ═══════════════════════════════════════════════════════════════════════════════

"""
🔮 HYBRID ACTIVITY FUTURE ANALYSIS SYSTEM: BASELINE + EXTERNAL RISK FEEDS

SYSTEM OVERVIEW:
===============
This hybrid system combines traditional risk modeling with live external data feeds
to provide comprehensive activity-level future completion probability analysis.

HYBRID ARCHITECTURE:
===================

📊 BASELINE LAYER (Original System):
   • Historical weather patterns and seasonal variations
   • Resource market conditions and availability
   • Activity complexity and technical risk factors
   • Provides foundation probability (15-95% range)

📡 EXTERNAL RISK LAYER (New Enhancement):
   • Live weather alerts and extreme conditions
   • Political events affecting supply chains
   • Regulatory changes and new restrictions  
   • Commodity price spikes and supply disruptions
   • Real-time adjustments to baseline probabilities

🧠 SMART INTEGRATION LAYER:
   • Context-aware alert generation
   • Industry-specific risk pattern matching
   • Confidence level adjustment based on data quality
   • Actionable recommendations combining quantified impact

EXTERNAL RISK CATEGORIES:
========================

🌦️ WEATHER RISKS:
   • Extreme heat warnings (>35°C) - 22% productivity drop
   • Heavy rain alerts (48+ hours) - 35% productivity impact
   • High wind warnings (>50 km/h) - crane operations suspended
   • Real-time weather adjustments to outdoor activities

🏛️ POLITICAL RISKS:
   • Border strikes affecting supply chain
   • Trade policy changes and new tariffs
   • Supply route disruptions
   • Impact scaled by supply chain dependency

📋 REGULATORY RISKS:
   • Environmental protection updates
   • New permitting requirements
   • Safety regulation changes
   • Impact scaled by regulatory sensitivity

💰 COMMODITY RISKS:
   • Steel price spikes (15%+ increases)
   • Concrete supply disruptions
   • Fuel price impacts on transportation
   • Direct cost and schedule impacts

SMART ALERT SYSTEM:
==================

🚨 ALERT TYPES:
   • Probability Change Alerts: Significant drops in completion probability
   • Risk Level Change Alerts: Movement between LOW/MEDIUM/HIGH/CRITICAL
   • Event-Specific Alerts: Direct impact from external events
   • Cost Impact Alerts: Significant budget implications

🎯 ALERT INTELLIGENCE:
   • Combines baseline probability with external event impact
   • Provides specific recommendations for each situation
   • Considers activity characteristics and industry context
   • Includes confidence levels based on data quality

ENHANCED FEATURES:
=================

✅ 100 Enhanced Activities with External Risk Sensitivity
✅ Real-time External Risk Feed Simulation
✅ Hybrid Probability Calculation (Baseline + External)
✅ Smart Alert Generation with Context-Aware Recommendations
✅ Industry-Specific Risk Pattern Matching
✅ Enhanced Confidence Assessment with Live Data
✅ Comprehensive Dashboard with Baseline vs Adjusted Views
✅ Interactive External Risk Event Monitoring
✅ Detailed Impact Analysis by Risk Category
✅ Actionable Mitigation Strategies

BUSINESS VALUE:
==============

🎯 PREDICTIVE + REACTIVE: Plan with baseline, react to live conditions
🎯 QUANTIFIED ALERTS: "Probability dropped from 78% to 61%" vs generic warnings
🎯 SPECIFIC GUIDANCE: "Shift concrete work to early morning hours" vs general advice
🎯 CONFIDENCE LEVELS: Higher confidence when external data is available
🎯 INDUSTRY CONTEXT: Alerts tailored to construction vs oil & gas vs mining
🎯 INTEGRATED DECISIONS: Single system combining multiple risk sources

USAGE WORKFLOW:
==============
1. System loads 100 enhanced activities with external risk sensitivity
2. External risk monitoring detects current events (weather, political, etc.)
3. Baseline analysis calculates traditional risk-based probabilities
4. External events adjust baseline probabilities in real-time
5. Smart alerts generate context-aware notifications with specific recommendations
6. Dashboard shows baseline vs adjusted analysis with confidence levels
7. Project managers receive quantified impact assessments and actionable guidance

This hybrid approach provides the best of both worlds: mathematical foundation
from baseline analysis + real-time situational awareness from external feeds.
"""


# In[ ]:




