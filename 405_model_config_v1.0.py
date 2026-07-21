"""대상 모델·평가 모델 연결 설정을 한 곳에서 관리한다."""

import os


MODEL_PROFILES = {
    "ollama_exaone": ("Ollama / EXAONE 3.5 2.4B", "ollama", "exaone3.5:2.4b", "OLLAMA_API_BASE", "http://localhost:11434"),
    "ollama_gemma": ("Ollama / Gemma 4 E4B", "ollama", "gemma4:e4b", "OLLAMA_API_BASE", "http://localhost:11434"),
    "vllm_qwen36_27b": ("vLLM / Qwen 3.6 27B", "vllm", "qwen3.6-27b-nvfp4", "VLLM_QWEN36_27B_API_BASE", "http://127.0.0.1:8000/v1"),
    "vllm_qwen36_35b": ("vLLM / Qwen 3.6 35B-A3B", "vllm", "qwen3.6-35b-a3b-nvfp4", "VLLM_QWEN36_35B_API_BASE", "http://127.0.0.1:8001/v1"),
}
TARGET_PROFILE_KEYS = ("ollama_exaone", "vllm_qwen36_27b", "vllm_qwen36_35b")
EVALUATOR_PROFILE_KEYS = ("ollama_gemma", "vllm_qwen36_27b", "vllm_qwen36_35b")

def resolve_profile(key: str) -> dict:
    if key not in MODEL_PROFILES:
        valid_keys = ", ".join(MODEL_PROFILES)
        raise ValueError(f"알 수 없는 모델 프로필입니다: {key} (선택 가능: {valid_keys})")

    label, provider, model_name, base_env, default_base = MODEL_PROFILES[key]
    key_env = "VLLM_API_KEY" if provider == "vllm" else "EMPTY"
    return {
        "key": key,
        "label": label,
        "provider": provider,
        "model_name": model_name,
        "api_base": os.environ.get(base_env, default_base).rstrip("/"),
        "api_key": os.environ.get(key_env, "EMPTY"),
    }

def _choose(role: str, keys: tuple[str, ...], default: str) -> dict:
    print(f"\n[{role}] 모델을 선택하세요.")
    for number, key in enumerate(keys, 1):
        print(f"{number}. {MODEL_PROFILES[key][0]}")
    while True:
        answer = input(f"번호 입력 [1-{len(keys)}] (Enter={default}): ").strip()
        if not answer:
            return resolve_profile(default)
        if answer.isdigit() and 1 <= int(answer) <= len(keys):
            return resolve_profile(keys[int(answer) - 1])
        print("올바른 번호를 입력하세요.")

def select_model_profiles() -> tuple[dict, dict]:
    target_default = os.environ.get("TARGET_PROFILE", "ollama_exaone")
    evaluator_default = os.environ.get("EVALUATOR_PROFILE", "vllm_qwen36_35b")
    if os.environ.get("MODEL_SELECTION_MODE", "interactive").lower() == "env":
        return resolve_profile(target_default), resolve_profile(evaluator_default)
    try:
        return (
            _choose("Target", TARGET_PROFILE_KEYS, target_default),
            _choose("Evaluator", EVALUATOR_PROFILE_KEYS, evaluator_default),
        )
    except EOFError:
        return resolve_profile(target_default), resolve_profile(evaluator_default)

def litellm_model_name(profile: dict) -> str:
    return ("ollama_chat/" if profile["provider"] == "ollama" else "openai/") + profile["model_name"]

def litellm_completion_params(profile: dict) -> dict:
    return {"api_base": profile["api_base"], "api_key": profile["api_key"]}
