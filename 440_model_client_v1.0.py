"""Ollama 및 OpenAI 호환(vLLM) 대상 모델의 연결·호출을 담당한다."""

import requests


def check_ollama_server(ollama_base_url: str) -> dict:
    try:
        response = requests.get(
            f"{ollama_base_url}/api/tags",
            timeout=10
        )
        response.raise_for_status()
        print("[OK] Ollama 서버 연결 성공")
        return response.json()
    except Exception as e:
        raise RuntimeError(
            "Ollama 서버에 연결할 수 없습니다. "
            "Ollama 앱 또는 서버가 실행 중인지 확인하세요."
        ) from e


def check_ollama_model(ollama_base_url: str, model_name: str):
    tags = check_ollama_server(ollama_base_url)
    models = [m.get("name") for m in tags.get("models", [])]

    if model_name not in models:
        print(f"[WARN] Ollama 모델 목록에 '{model_name}' 이 없습니다.")
        print("[INFO] 아래 명령어로 먼저 다운로드하세요:")
        print(f"       ollama pull {model_name}")
        raise RuntimeError(f"필수 Ollama 모델 없음: {model_name}")

    print(f"[OK] Ollama 모델 확인 완료: {model_name}")


def extract_ollama_usage(result: dict) -> dict:
    return {
        "prompt_eval_count": result.get("prompt_eval_count", 0),
        "eval_count": result.get("eval_count", 0),
        "total_duration": result.get("total_duration", 0),
        "load_duration": result.get("load_duration", 0),
        "prompt_eval_duration": result.get("prompt_eval_duration", 0),
        "eval_duration": result.get("eval_duration", 0),
    }


def ask_ollama_exaone(
    *,
    ollama_base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
) -> tuple[str, dict]:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": max_tokens,
        }
    }

    response = requests.post(
        f"{ollama_base_url}/api/generate",
        json=payload,
        timeout=300
    )
    response.raise_for_status()

    result = response.json()
    return result.get("response", ""), extract_ollama_usage(result)


def ask_model(*, profile: dict, prompt: str, max_tokens: int) -> tuple[str, dict]:
    """Call an Ollama or OpenAI-compatible (vLLM) target model."""
    if profile["provider"] == "ollama":
        return ask_ollama_exaone(
            ollama_base_url=profile["api_base"],
            model_name=profile["model_name"],
            prompt=prompt,
            max_tokens=max_tokens,
        )

    response = requests.post(
        f"{profile['api_base']}/chat/completions",
        headers={"Authorization": f"Bearer {profile['api_key']}"},
        json={
            "model": profile["model_name"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        },
        timeout=300,
    )
    response.raise_for_status()
    result = response.json()
    choices = result.get("choices", [])
    if not choices:
        raise RuntimeError("vLLM 응답에 choices가 없습니다.")
    answer = choices[0].get("message", {}).get("content", "")
    usage = result.get("usage", {})
    return answer, {
        "prompt_eval_count": usage.get("prompt_tokens", 0),
        "eval_count": usage.get("completion_tokens", 0),
    }


def check_target_model(profile: dict):
    """Validate the target endpoint when the provider exposes a model list."""
    if profile["provider"] == "ollama":
        check_ollama_model(profile["api_base"], profile["model_name"])
        return

    response = requests.get(
        f"{profile['api_base']}/models",
        headers={"Authorization": f"Bearer {profile['api_key']}"},
        timeout=10,
    )
    response.raise_for_status()
    model_ids = {item.get("id") for item in response.json().get("data", [])}
    if profile["model_name"] not in model_ids:
        raise RuntimeError(
            f"vLLM 서버 모델 목록에 '{profile['model_name']}'이 없습니다: "
            f"{', '.join(sorted(model_id for model_id in model_ids if model_id))}"
        )
    print(f"[OK] vLLM 모델 확인 완료: {profile['model_name']}")
