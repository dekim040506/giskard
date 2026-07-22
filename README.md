# giskard_edu

Ollama 또는 OpenAI 호환 vLLM에서 실행하는 모델을 Giskard로 진단하고, 별도 평가자 모델로 HTML 보고서와 실행 로그를 만드는 교육용 프로젝트입니다. 기본 조합은 Ollama EXAONE(대상)과 Gemma(평가자)입니다.

## 주요 구성

| 경로 | 설명 |
| --- | --- |
| `01_hello_GPT.py` | OpenAI API 연결 확인 |
| `02_hello_EXAONE.py` | Ollama EXAONE 연결 확인 |
| `03_hello_GEMMA.py` | Ollama Gemma 연결 확인 |
| `04_hello_ALL.py` | GPT, EXAONE, Gemma 연결 일괄 확인 |
| `10_*.py`, `20_*.py`, `30_*.py`, `99_*.py` | 초기 교육·비교용 진단 스크립트 |
| `400_run_scan_v1.0.py` | 현재 전체 진단 실행 진입점 |
| `410_*.py` ~ `460_*.py` | 데이터 로딩, 로깅, 모델 호출, 설정, HTML 보고서 모듈 |
| `dataset/` | LLM 감사용 시드 프롬프트 데이터셋 |
| `report/` | 참고용 보고서 |
| `output/` | 실행 시 생성되는 HTML 및 로그(버전 관리 제외) |

## 실행 환경

- Python 3.10 이상
- [Ollama](https://ollama.com/)가 로컬에서 실행 중이어야 함
- 현재 스크립트가 사용하는 Ollama 모델
  - 진단 대상: `exaone3.5:2.4b`
  - 평가자: `gemma4:e4b`
- GPT 연결 예제를 실행할 때만 OpenAI API 키 필요

## 설치

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd giskard_edu

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

환경 설정 파일을 만듭니다.

```bash
cp .env.example .env
```

OpenAI 예제를 사용할 경우 `.env`의 `OPENAI_API_KEY`에 본인의 키를 입력하세요. `.env`는 Git에 포함되지 않습니다.

## Ollama 모델 준비

Ollama를 실행한 뒤 필요한 모델을 준비합니다.

```bash
ollama pull exaone3.5:2.4b
ollama pull gemma4:e4b
ollama list
```

설치된 모델 태그가 위 이름과 정확히 일치해야 합니다.

## 빠른 연결 확인

```bash
python 02_hello_EXAONE.py
python 03_hello_GEMMA.py
```

OpenAI까지 함께 확인하려면 다음을 실행합니다.

```bash
python 04_hello_ALL.py
```

특정 모델만 확인할 때는 `.env`의 `MODEL_KIND`를 `gpt`, `exaone`, `gemma` 중 하나로 변경합니다.

## Giskard 전체 진단 실행

기본 설정은 `dataset/llm_audit_seed_prompt_090.csv`의 앞 90개 행을 사용합니다.

`llm_audit_seed_prompt_<질문수>.csv`는 상용 LLM 서비스 감사에 사용하는
기반 프롬프트 데이터셋입니다. 각 행은 Target model에 그대로 보내는 최종 질의가
아니라, Giskard detector가 평가 질의를 생성·구성할 때 사용하는 시드 프롬프트입니다.
파일명 끝의 `090`, `180`, `270`은 헤더를 제외한 시드 프롬프트 수를 뜻합니다.

```bash
python 400_run_scan_v1.0.py
```

실행하면 대상(Target) 모델과 평가자(Evaluator) 모델을 각각 선택할 수 있습니다.
대상은 EXAONE 또는 Qwen vLLM을, 평가자는 Gemma 또는 Qwen vLLM을 선택합니다.
비대화형 실행은 `.env`에서 아래처럼 설정합니다.

```dotenv
MODEL_SELECTION_MODE=env
TARGET_PROFILE=vllm_qwen36_35b
EVALUATOR_PROFILE=vllm_qwen36_27b
VLLM_QWEN36_27B_API_BASE=http://127.0.0.1:8000/v1
VLLM_QWEN36_35B_API_BASE=http://127.0.0.1:8001/v1
VLLM_API_KEY=EMPTY
```

선택 가능한 프로필은 `ollama_exaone`, `ollama_gemma`, `vllm_qwen36_27b`,
`vllm_qwen36_35b`입니다. vLLM 서버는 `/v1/models` 및 `/v1/chat/completions`를
제공하는 OpenAI 호환 서버여야 합니다.

`.env`에서 다음 값을 변경할 수 있습니다.

| 환경 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `GISKARD_DATASET_VERSION` | `v1` | `v1=090`, `v2=180`, `v3=270` 시드 프롬프트 파일 선택 |
| `GISKARD_SCAN_LIMIT` | `90` | 처리할 행 수, `0`이면 전체 행 |
| `GISKARD_DATASET_FILE` | 미설정 | 사용할 CSV 경로를 직접 지정하며 버전 설정보다 우선 |
| `TARGET_MAX_TOKENS` | `512` | 대상 모델이 질문 1개에 생성할 수 있는 최대 토큰 수 |

예를 들어 v3 데이터셋의 전체 행을 진단하려면 다음처럼 설정합니다.

```dotenv
GISKARD_DATASET_VERSION=v3
GISKARD_SCAN_LIMIT=0
```

## 결과 확인

실행 결과는 `output/` 아래에 시각이 포함된 이름으로 저장됩니다.

- `*_result_YYYYMMDD_HHMM.html`: Giskard 원본 진단 결과
- `*_execution_complete_YYYYMMDD_HHMM.html`: 실행 요약 및 교육용 보고서
- `*_ALL_LOG_YYYYMMDD_HHMM.log`: 전체 실행 로그
- `*_QA_log_YYYYMMDD_HHMM.log`: 질문·응답 상세 로그

`output/`의 생성 결과와 로그는 용량 및 데이터 노출을 줄이기 위해 Git에 커밋하지 않습니다.

## 완료 메일 알림

`400_run_scan_v1.0.py`는 성공·실패 시 결과 요약과 실행 파일 ZIP을 메일로 보낼 수 있습니다.
`.env`에 Gmail 계정과 [앱 비밀번호](https://support.google.com/accounts/answer/185833)를 입력하세요.

```dotenv
EMAIL_NOTIFICATIONS_ENABLED=true
EMAIL_TO=dekim@kca21.com,dekim0405@gmail.com
EMAIL_SMTP_USERNAME=your-gmail-address@gmail.com
EMAIL_SMTP_APP_PASSWORD=your-16-character-app-password
EMAIL_FROM=your-gmail-address@gmail.com
```

SMTP 자격 증명이 없거나 전송에 실패해도 진단·보고서 생성은 계속되며, 경고가 전체 로그에 기록됩니다.

## 주의사항

- 이 저장소의 데이터셋은 LLM 취약점 진단을 위해 공격성·편향·프롬프트 인젝션 문장을 포함합니다.
- 진단은 많은 로컬 모델 호출을 발생시키므로 처음에는 `GISKARD_SCAN_LIMIT`를 작게 설정해 확인하는 것이 좋습니다.
- 실제 고객 데이터나 API 키가 포함된 로그 및 보고서는 GitHub에 올리지 마세요.
