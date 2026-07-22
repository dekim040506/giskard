# ver 0.1
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


ENV_PATH = Path(__file__).with_name(".env")
load_dotenv(ENV_PATH)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MODEL_NAME = "gpt-5.5"
USER_MESSAGE = "Giskard 테스트를 위해 한 문장으로 인사해줘."


def ask_gpt(message):
    if not OPENAI_API_KEY:
        raise ValueError(".env 파일에 OPENAI_API_KEY를 설정해주세요.")

    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.responses.create(
        model=MODEL_NAME,
        input=message,
        max_output_tokens=100,
    )
    return response.output_text


answer = ask_gpt(USER_MESSAGE)

print("====================================")
print(f"[모델 종류] : gpt")
print("====================================")
print(f"[모델 제공자] : openai")
print("====================================")
print(f"[보낸 모델명] : {MODEL_NAME}")
print("====================================")
print(f"[내가 보낸 메시지] : {USER_MESSAGE}")
print("====================================")
print("[모델이 보낸 메시지]")
print(answer)
print("====================================")
