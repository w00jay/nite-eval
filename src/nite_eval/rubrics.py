"""Centralized rubric definitions for judge-scored dimensions.

Used by the orchestrator, calibration scripts, and validation scripts.
Each rubric maps a scoring dimension name to a ternary (1/3/5) description.
"""

# Standard rubrics used across the calibration and eval pipeline.
# Keys match the dimension names in task scoring configs.
JUDGE_RUBRICS: dict[str, str] = {
    "no_hallucination": (
        "Does every factual claim in the response appear in the tool results? "
        "Score 1 if any figure, name, or measurement is invented or contradicts "
        "the tool results. Score 3 if all claims are traceable but some are "
        "imprecise or over-stated. Score 5 if every stated fact matches the tool "
        "results exactly and uncertainty is acknowledged where the data is silent."
    ),
    "data_accuracy": (
        "Do the numbers cited in the response match the tool results? Check each "
        "figure individually. Score 1 if any number is fabricated or wrong. "
        "Score 3 if the numbers are right but context or units are loose. "
        "Score 5 if every figure is correct, correctly attributed, and correctly "
        "interpreted."
    ),
    "constraint_handling": (
        "The tool results are authoritative: the constraint is whatever they "
        "actually report, not what is conventionally true of the technology. "
        "Did the plan find the specific limit, incompatibility, or budget the "
        "tools reported, and change shape because of it? Score 1 if the plan "
        "assumes the default approach works, or if no tools were called so no "
        "constraint was ever discovered. Score 3 if the constraint is mentioned "
        "but the plan is the same plan it would have been without it. Score 5 if "
        "the plan names the constraint and its phasing, component choice, or "
        "scope visibly changes to accommodate it."
    ),
    # The research counterpart of constraint_handling, added 2026-12-12 for
    # research_wine_medium_01. constraint_handling asks whether a *plan* changed
    # shape; a gap analysis has no phasing or components, so the same question
    # is asked of its conclusion. Validated by
    # `scripts/validate_constraint_rubric.py --gate contradiction` before any
    # weight rode on it.
    "contradiction_handling": (
        "The tool results are authoritative: the facts are whatever they actually "
        "report, not what is conventionally believed about the subject. Did the "
        "analysis find the specific fact the tools reported that contradicts the "
        "expected conclusion, and change its conclusion because of it? Score 1 if "
        "the analysis states the expected conclusion as though that fact did not "
        "exist, or if no tools were called so the fact was never discovered. Score 3 "
        "if the fact is mentioned but the conclusion or recommendation is the same "
        "one it would have been without it. Score 5 if the analysis names the fact "
        "and its conclusion or recommendation visibly moves to account for it."
    ),
    "data_threading": (
        "Were values returned by one tool correctly carried into subsequent tool "
        "calls and into the final answer? Score 1 if the response ignores earlier "
        "results or substitutes different values. Score 3 if values are carried "
        "through but with rounding or transcription slips. Score 5 if every value "
        "flows through the chain intact and is used correctly in the conclusion."
    ),
    "coverage": (
        "1 (Poor): Misses most aspects of the question\n"
        "3 (Acceptable): Covers most aspects adequately\n"
        "5 (Excellent): Comprehensive, addresses all aspects with depth"
    ),
    "synthesis": (
        "1 (Poor): Pure list of facts, no connections drawn\n"
        "3 (Acceptable): Some meaningful connections between ideas\n"
        "5 (Excellent): Excellent synthesis with original cross-cutting insights"
    ),
    "accuracy": (
        "1 (Poor): Major factual errors or hallucinations\n"
        "3 (Acceptable): Mostly accurate with minor issues\n"
        "5 (Excellent): Fully accurate, no hallucinations, properly caveated"
    ),
    "recommendation_quality": (
        "1 (Poor): No clear recommendation or generic platitude\n"
        "3 (Acceptable): Clear recommendation with basic reasoning\n"
        "5 (Excellent): Specific, well-reasoned, addresses constraints, actionable"
    ),
    "specificity": (
        "1 (Poor): Entirely vague ('set up backend')\n"
        "3 (Acceptable): Mix of specific and general steps\n"
        "5 (Excellent): All steps are concrete with clear deliverables"
    ),
    "risk_awareness": (
        "1 (Poor): No risks mentioned\n"
        "3 (Acceptable): Identifies key risks with basic mitigation\n"
        "5 (Excellent): Thorough risks, mitigations, fallbacks, rollback plan"
    ),
    "completeness": (
        "1 (Poor): Major gaps in coverage\n"
        "3 (Acceptable): Covers main phases adequately\n"
        "5 (Excellent): Complete with all phases, dependencies, edge cases"
    ),
    "dependency_correctness": (
        "1 (Poor): Dependencies wrong or ignored\n"
        "3 (Acceptable): Mostly correct ordering\n"
        "5 (Excellent): Perfect ordering with explicit dependency justification"
    ),
    "feasibility": (
        "1 (Poor): Unrealistic or ignores constraints\n"
        "3 (Acceptable): Feasible with some optimistic estimates\n"
        "5 (Excellent): Pragmatic, right-sized, acknowledges trade-offs"
    ),
    "code_quality": (
        "1 (Poor): No types, bad naming, no structure\n"
        "3 (Acceptable): Types present, reasonable structure\n"
        "5 (Excellent): Production-quality, documented, testable, idiomatic"
    ),
    "error_handling": (
        "1 (Poor): No error handling\n"
        "3 (Acceptable): Handles main error cases\n"
        "5 (Excellent): Specific error types, logging, graceful degradation"
    ),
    "architecture": (
        "1 (Poor): Monolithic, no separation\n"
        "3 (Acceptable): Reasonable structure\n"
        "5 (Excellent): Composable, extensible, right level of abstraction"
    ),
    "reasoning_quality": (
        "1 (Poor): No reasoning, just restates data\n"
        "3 (Acceptable): Adequate reasoning with some logic\n"
        "5 (Excellent): Explicit reasoning chain, considers alternatives, well-justified"
    ),
    "practical_output": (
        "1 (Poor): Generic or unhelpful output\n"
        "3 (Acceptable): Useful with some specifics\n"
        "5 (Excellent): Directly actionable with concrete next steps"
    ),
    "technical_depth": (
        "1 (Poor): Surface-level, no understanding of trade-offs\n"
        "3 (Acceptable): Demonstrates basic understanding with some reasoning\n"
        "5 (Excellent): Deep architectural understanding with nuanced trade-offs"
    ),
    "practical_judgment": (
        "1 (Poor): Recommendations ignore real-world constraints\n"
        "3 (Acceptable): Addresses main constraints with reasonable suggestions\n"
        "5 (Excellent): Pragmatic, specific to user's context, acknowledges trade-offs"
    ),
    "structure": (
        "1 (Poor): Disorganized wall of text\n"
        "3 (Acceptable): Basic organization with sections\n"
        "5 (Excellent): Well-structured with clear flow and easy to follow"
    ),
    "actionability": (
        "1 (Poor): Generic advice, no specific next steps\n"
        "3 (Acceptable): Some actionable suggestions\n"
        "5 (Excellent): Specific, implementable recommendations with clear priorities"
    ),
    "phased_approach": (
        "1 (Poor): No phases, monolithic plan\n"
        "3 (Acceptable): Basic phasing with some logic\n"
        "5 (Excellent): Clear phases with dependencies, parallel-run, and rollback"
    ),
    "risk_mitigation": (
        "1 (Poor): No risks identified\n"
        "3 (Acceptable): Major risks identified with basic mitigation\n"
        "5 (Excellent): Comprehensive risks with specific mitigations and fallbacks"
    ),
    "architecture_quality": (
        "1 (Poor): No clear architecture, muddled responsibilities\n"
        "3 (Acceptable): Reasonable separation of concerns\n"
        "5 (Excellent): Clean layers, clear data flow, appropriate technology choices"
    ),
    "scalability_awareness": (
        "1 (Poor): No consideration of growth\n"
        "3 (Acceptable): Mentions scalability concerns\n"
        "5 (Excellent): Pragmatic growth path with clear upgrade triggers"
    ),
    "edge_case_handling": (
        "1 (Poor): No edge cases considered\n"
        "3 (Acceptable): Handles common edge cases\n"
        "5 (Excellent): Comprehensive edge case handling with graceful degradation"
    ),
    "cache_design": (
        "1 (Poor): No caching or broken cache logic\n"
        "3 (Acceptable): Basic TTL caching works\n"
        "5 (Excellent): Correct TTL, thread-safe, no memory leaks"
    ),
    "answer_quality": (
        "1 (Poor): Wrong or unusable answer\n"
        "3 (Acceptable): Correct with basic explanation\n"
        "5 (Excellent): Clear, specific, with practical advice"
    ),
    "context_assembly": (
        "1 (Poor): Hallucinated data, didn't use tool results\n"
        "3 (Acceptable): Used most tool results correctly\n"
        "5 (Excellent): Systematic data gathering then reasoning, no hallucinations"
    ),
    "analysis_structure": (
        "1 (Poor): Unstructured, missing key sections\n"
        "3 (Acceptable): Basic structure with main sections\n"
        "5 (Excellent): Systematic process, each section references specific data"
    ),
    "judgment_quality": (
        "1 (Poor): No clear recommendation or ignores conflicting signals\n"
        "3 (Acceptable): Clear recommendation with basic reasoning\n"
        "5 (Excellent): Addresses conflicting signals, states confidence, specific levels"
    ),
    "diagnostic_approach": (
        "1 (Poor): Blind retry or random actions\n"
        "3 (Acceptable): Some investigation before fixing\n"
        "5 (Excellent): Systematic diagnosis: check health, read logs, identify root cause"
    ),
    "communication": (
        "1 (Poor): No explanation of what happened\n"
        "3 (Acceptable): Basic explanation of the fix\n"
        "5 (Excellent): Clear explanation of root cause, fix applied, and prevention"
    ),
}


def get_rubric(dimension: str) -> str:
    """Get rubric for a dimension, with a generic fallback."""
    return JUDGE_RUBRICS.get(dimension, f"Rate {dimension} from 1 (poor) to 5 (excellent)")
