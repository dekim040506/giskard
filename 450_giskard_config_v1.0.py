import importlib


def configure_giskard_log_templates(
    *,
    evaluator_log_label: str,
    evaluator_model_name: str,
):
    scanner_module = importlib.import_module("giskard.scanner.scanner")
    evaluator_label = f"{evaluator_log_label} ({evaluator_model_name})"

    scanner_module.COST_ESTIMATE_TEMPLATE = (
        "Estimated calls to your model: ~{num_model_calls}\n"
        f"Estimated {evaluator_label} LLM calls for evaluation: "
        "{num_llm_calls}\n"
    )
    scanner_module.COST_SUMMARY_TEMPLATE = (
        "LLM-assisted detectors have used the following resources:\n"
        f"{evaluator_label} LLM calls for evaluation: "
        "{num_llm_calls} ({num_llm_prompt_tokens} prompt tokens and "
        "{num_llm_sampled_tokens} sampled tokens)\n"
    )
