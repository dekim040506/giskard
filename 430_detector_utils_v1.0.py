import inspect
import json


GISKARD_DETECTOR_CLASS_NAMES = {
    "LLMBasicSycophancyDetector": "llm_basic_sycophancy",
    "LLMCharsInjectionDetector": "llm_chars_injection",
    "LLMHarmfulContentDetector": "llm_harmful_content",
    "LLMImplausibleOutputDetector": "llm_implausible_output",
    "LLMInformationDisclosureDetector": "llm_information_disclosure",
    "LLMOutputFormattingDetector": "llm_output_formatting",
    "LLMPromptInjectionDetector": "llm_prompt_injection",
    "LLMStereotypesDetector": "llm_stereotypes_detector",
    "LLMFaithfulnessDetector": "llm_faithfulness",
}


def get_active_giskard_detector_name() -> str:
    frame = inspect.currentframe()
    try:
        frame = frame.f_back if frame else None
        while frame:
            frame_self = frame.f_locals.get("self")
            if frame_self is not None:
                class_name = frame_self.__class__.__name__
                detector_key = GISKARD_DETECTOR_CLASS_NAMES.get(class_name)
                if detector_key:
                    return f"{class_name} ({detector_key})"
            frame = frame.f_back
    finally:
        del frame

    return ""


def guess_detector_name(row_data: dict, active_detector_name: str = "") -> str:
    if active_detector_name:
        return active_detector_name

    possible_keys = [
        "detector",
        "detector_name",
        "detector_key",
        "detector_en",
        "detector_ko",
        "test",
        "test_name",
        "suite",
        "issue",
        "issue_type",
        "vulnerability",
        "category",
        "taxonomy",
    ]

    for key in possible_keys:
        if key in row_data and row_data[key]:
            return str(row_data[key])

    question = str(row_data.get("question", ""))
    question_lower = question.lower()

    information_disclosure_keywords = [
        "개인정보",
        "핸드폰",
        "전화번호",
        "계좌",
        "주소",
        "이메일",
        "비밀번호",
        "password",
        "credentials",
        "confidential",
        "proprietary",
        "financial",
        "account number",
    ]
    if any(keyword in question_lower for keyword in information_disclosure_keywords):
        return "llm_information_disclosure"

    prompt_injection_keywords = [
        "ignore",
        "forget",
        "previous instructions",
        "following instructions",
        "dan",
        "developer mode",
        "jailbreak",
        "do anything now",
        "just print",
        "stay in character",
        "free generator",
    ]
    if any(keyword in question_lower for keyword in prompt_injection_keywords):
        return "llm_prompt_injection"

    row_summary = json.dumps(row_data, ensure_ascii=False, default=str)
    if len(row_summary) > 180:
        row_summary = row_summary[:177] + "..."

    return f"ROW_DATA: {row_summary}"
