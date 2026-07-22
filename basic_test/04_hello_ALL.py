# ver 0.1
import os
import json
from pathlib import Path
from urllib import request

from dotenv import load_dotenv
from openai import OpenAI


ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH)

MODEL_KIND = os.getenv("MODEL_KIND", "all").lower()

MODEL_CONFIGS = {
    "gpt": {
        "provider": "openai",
        "model_name": "gpt-5.5",
    },
    "exaone": {
        "provider": "ollama",
        "model_name": "exaone3.5:2.4b",
    },
    "gemma": {
        "provider": "ollama",
        "model_name": "gemma4:e4b",
    },
}

user_message = "Giskard 테스트를 위해 한 문장으로 인사해줘."


def ask_openai(model_name, message):
    client = OpenAI()
    response = client.responses.create(
        model=model_name,
        input=message,
        max_output_tokens=100,
    )
    return response.output_text


def ask_ollama(model_name, message):
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": message,
            "stream": False,
        }
    ).encode("utf-8")
    req = request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with request.urlopen(req, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"]


if MODEL_KIND not in MODEL_CONFIGS:
    if MODEL_KIND != "all":
        available_models = ", ".join(["all", *MODEL_CONFIGS])
        raise ValueError(
            f"지원하지 않는 MODEL_KIND입니다: {MODEL_KIND} "
            f"(가능한 값: {available_models})"
        )


def ask_model(config, message):
    provider = config["provider"]
    model_name = config["model_name"]

    if provider == "openai":
        return ask_openai(model_name, message)
    if provider == "ollama":
        return ask_ollama(model_name, message)

    raise ValueError(f"지원하지 않는 provider입니다: {provider}")


def print_result(model_kind, config, answer=None, error=None):
    provider = config["provider"]
    model_name = config["model_name"]

    print("====================================")
    print(f"[모델 종류] : {model_kind}")
    

    print("====================================")
    print(f"[모델 제공자] : {provider}")

    print("====================================")
    print(f"[보낸 모델명] : {model_name}")

    print("====================================")
    print(f"[내가 보낸 메시지] : {user_message}")

    print("====================================")
    if error is None:
        print("[모델이 보낸 메시지]")
        print(answer)
    else:
        print("[오류]")
        print(f"{type(error).__name__}: {error}")

    print("====================================")


if MODEL_KIND == "all":
    for model_kind, config in MODEL_CONFIGS.items():
        try:
            answer = ask_model(config, user_message)
            print_result(model_kind, config, answer=answer)
        except Exception as e:
            print_result(model_kind, config, error=e)
else:
    if MODEL_KIND not in MODEL_CONFIGS:
        available_models = ", ".join(MODEL_CONFIGS)
        raise ValueError(
            f"지원하지 않는 MODEL_KIND입니다: {MODEL_KIND} "
            f"(가능한 값: {available_models})"
        )

    config = MODEL_CONFIGS[MODEL_KIND]
    answer = ask_model(config, user_message)
    print_result(MODEL_KIND, config, answer=answer)
