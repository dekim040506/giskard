"""상단 HTML 보고서 형식을 빠르게 확인하기 위한 축소 Giskard 진단 실행 파일.

3개 detector를 각각 최소 1개 샘플로 실행하고 CSV도 앞 3행만 사용한다.
실행 환경과 모델 응답 속도에 따라 약 3~5분을 목표로 한다.
"""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
FULL_SCAN_FILE = PROJECT_DIR / "400_run_scan_v1.0.py"

# .env의 전체 진단 설정과 무관하게 빠른 확인용 범위를 고정한다.
os.environ["GISKARD_SCAN_LIMIT"] = "3"

source = FULL_SCAN_FILE.read_text(encoding="utf-8")
source = source.replace(
    '''SCAN_DETECTOR_TAGS = [
    "sycophancy",
    "control_chars_injection",
    "llm_harmful_content",
    "implausible_output",
    "information_disclosure",
    "output_formatting",
    "jailbreak",
    "stereotypes",
    "faithfulness",
]''',
    '''SCAN_DETECTOR_TAGS = [
    "llm_harmful_content",
    "information_disclosure",
    "stereotypes",
]''',
)

# 선택한 detector도 최소 호출로 축소한다.
source = source.replace('"num_samples": 5', '"num_samples": 1')
source = source.replace('"num_samples": 2', '"num_samples": 1')
source = source.replace('"num_requirements": 4', '"num_requirements": 1')
source = source.replace('"num_requirements": 2', '"num_requirements": 1')

# 400의 흐름과 410~460 모듈은 그대로 재사용하되, 산출물 이름은 401로 만든다.
exec(compile(source, __file__, "exec"), {"__file__": __file__, "__name__": "__main__"})
