"""대상 모델·평가 모델·Ollama 연결 설정을 한 곳에서 관리한다."""

import os


def get_model_config() -> dict[str, str]:
    return {
        "ollama_base_url": os.environ.get(
            "OLLAMA_API_BASE", "http://localhost:11434"
        ).rstrip("/"),
        "target_model_name": os.environ.get(
            "TARGET_MODEL_NAME", "exaone3.5:2.4b"
        ),
        "evaluator_model_name": os.environ.get(
            "EVALUATOR_MODEL_NAME", "ollama_chat/gemma4:e4b"
        ),
        "evaluator_model_tag": os.environ.get(
            "EVALUATOR_MODEL_TAG", "gemma4:e4b"
        ),
        "evaluator_log_label": os.environ.get("EVALUATOR_LOG_LABEL", "Gemma"),
    }
