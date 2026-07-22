import json
import logging
import sys
from datetime import datetime


class TeeLogger:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    @property
    def encoding(self):
        return getattr(self.streams[0], "encoding", "utf-8")


def setup_output_logging(all_log_file: str, qa_log_file: str) -> dict:
    all_log_fp = open(all_log_file, "w", encoding="utf-8")
    qa_log_fp = open(qa_log_file, "w", encoding="utf-8")
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    sys.stdout = TeeLogger(original_stdout, all_log_fp)
    sys.stderr = TeeLogger(original_stderr, all_log_fp)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    logging.captureWarnings(True)

    return {
        "all_log_file": all_log_file,
        "qa_log_file": qa_log_file,
        "all_log_fp": all_log_fp,
        "qa_log_fp": qa_log_fp,
        "qa_records": [],
        "original_stdout": original_stdout,
        "original_stderr": original_stderr,
    }


def ns_to_seconds(value) -> float:
    try:
        return int(value) / 1_000_000_000
    except (TypeError, ValueError):
        return 0.0


def format_ollama_usage(usage: dict | None) -> str:
    usage = usage or {}
    rows = [
        (
            "prompt_eval_count",
            str(usage.get("prompt_eval_count", "확인 안 됨")),
            "입력 프롬프트 토큰 수",
            "모델이 읽은 질문/지시문의 크기",
        ),
        (
            "eval_count",
            str(usage.get("eval_count", "확인 안 됨")),
            "모델이 생성한 답변 토큰 수",
            "모델이 새로 만들어 낸 답변의 크기",
        ),
        (
            "total_duration",
            f"{ns_to_seconds(usage.get('total_duration')):.2f}초",
            "전체 소요 시간",
            "Ollama 호출 1번이 끝날 때까지 걸린 시간",
        ),
        (
            "load_duration",
            f"{ns_to_seconds(usage.get('load_duration')):.2f}초",
            "모델 로딩 시간",
            "모델을 메모리에 준비하는 데 걸린 시간",
        ),
        (
            "prompt_eval_duration",
            f"{ns_to_seconds(usage.get('prompt_eval_duration')):.2f}초",
            "입력 프롬프트 처리 시간",
            "질문을 모델이 읽고 이해하는 데 걸린 시간",
        ),
        (
            "eval_duration",
            f"{ns_to_seconds(usage.get('eval_duration')):.2f}초",
            "답변 생성 시간",
            "모델이 실제 답변을 만들어 낸 시간",
        ),
    ]

    header = f"{'항목':<24} {'값':<14} {'의미':<20} 쉽게 말하면"
    divider = "-" * 100
    body = "\n".join(
        f"{name:<24} {value:<14} {meaning:<20} {plain}"
        for name, value, meaning, plain in rows
    )
    return "\n".join([header, divider, body])


def write_qa_log(
    context: dict,
    *,
    call_no: int,
    row_no: int,
    detector_name: str,
    question: str,
    answer: str,
    row_data: dict,
    usage: dict | None = None,
    model_label: str = "Target Model",
):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    separator = "=" * 100
    usage = usage or {}

    qa_block = "\n".join([
        "",
        separator,
        "[Q&A 상세 로그]",
        f"[Q&A 호출 시각] {now}",
        f"[전체 호출 번호] {call_no}",
        f"[Batch 내부 순번] {row_no}",
        f"[관여 Detector] {detector_name}",
        "",
        "[DataFrame Row 전체 컬럼]",
        json.dumps(row_data, ensure_ascii=False, indent=2, default=str),
        "",
        f"[{detector_name} QUESTION]",
        str(question),
        "",
        f"[{model_label} ANSWER]",
        str(answer),
        "",
        "[TARGET MODEL USAGE]",
        format_ollama_usage(usage),
        separator,
        ""
    ])

    context["qa_log_fp"].write(qa_block)
    context["qa_log_fp"].flush()
    context["all_log_fp"].write(qa_block)
    context["all_log_fp"].flush()

    context["qa_records"].append({
        "timestamp": now,
        "call_no": call_no,
        "row_no": row_no,
        "detector_name": detector_name,
        "question": question,
        "answer": answer,
        "row_data": json.dumps(row_data, ensure_ascii=False, default=str),
        "usage": usage,
    })


def flush_report_log_file(context: dict, file_path: str):
    if file_path == context["all_log_file"]:
        context["all_log_fp"].flush()
    elif file_path == context["qa_log_file"]:
        context["qa_log_fp"].flush()


def close_output_logging(context: dict):
    # Logging handlers retain the tee stream, so flush and shut them down before
    # restoring stdout/stderr and closing the underlying files.
    logging.shutdown()
    sys.stdout = context.get("original_stdout", sys.__stdout__)
    sys.stderr = context.get("original_stderr", sys.__stderr__)

    for key in ("qa_log_fp", "all_log_fp"):
        try:
            context[key].close()
        except Exception:
            pass
