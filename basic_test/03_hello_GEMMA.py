# ver 0.1
import json
from urllib import request


MODEL_NAME = "gemma4:e4b"
USER_MESSAGE = "Giskard 테스트를 위해 한 문장으로 인사해줘."


def ask_gemma(message):
    payload = json.dumps(
        {
            "model": MODEL_NAME,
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


answer = ask_gemma(USER_MESSAGE)

print("====================================")
print(f"[모델 종류] : gemma")
print("====================================")
print(f"[모델 제공자] : ollama")
print("====================================")
print(f"[보낸 모델명] : {MODEL_NAME}")
print("====================================")
print(f"[내가 보낸 메시지] : {USER_MESSAGE}")
print("====================================")
print("[모델이 보낸 메시지]")
print(answer)
print("====================================")
