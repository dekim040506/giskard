import base64
import html
import os
import re
from datetime import datetime


# =========================================================
# 실행 완료 HTML 보고서 생성
# =========================================================

def get_kca_logo_data_uri(kca_logo_file: str) -> str:
    if not os.path.exists(kca_logo_file):
        return ""

    with open(kca_logo_file, "rb") as logo_fp:
        encoded_logo = base64.b64encode(logo_fp.read()).decode("ascii")

    return f"data:image/png;base64,{encoded_logo}"


def read_report_text_file(file_path: str, flush_log_files=None) -> str:
    try:
        if flush_log_files is not None:
            flush_log_files(file_path)

        with open(file_path, "r", encoding="utf-8") as text_fp:
            return text_fp.read()
    except FileNotFoundError:
        return "파일이 아직 생성되지 않았습니다."
    except Exception as e:
        return f"파일을 읽는 중 오류가 발생했습니다: {type(e).__name__}: {e}"


def to_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def ns_to_seconds(value) -> float:
    return to_int(value) / 1_000_000_000


def format_hms(value: float) -> str:
    total_seconds = int(round(value))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts = []
    if hours:
        parts.append(f"{hours}시간")
    if hours or minutes:
        parts.append(f"{minutes}분")
    parts.append(f"{seconds}초")

    return " ".join(parts)


def format_seconds(value: float) -> str:
    return f"{value:.2f}초 ({format_hms(value)})"


def summarize_target_usage(qa_records: list[dict]) -> dict:
    usages = [record.get("usage") or {} for record in qa_records]
    prompt_tokens = sum(to_int(usage.get("prompt_eval_count")) for usage in usages)
    completion_tokens = sum(to_int(usage.get("eval_count")) for usage in usages)
    total_duration = sum(ns_to_seconds(usage.get("total_duration")) for usage in usages)
    prompt_duration = sum(ns_to_seconds(usage.get("prompt_eval_duration")) for usage in usages)
    eval_duration = sum(ns_to_seconds(usage.get("eval_duration")) for usage in usages)
    call_count = sum(
        1
        for usage in usages
        if to_int(usage.get("prompt_eval_count")) > 0 or to_int(usage.get("eval_count")) > 0
    )

    return {
        "call_count": call_count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "total_duration": total_duration,
        "prompt_duration": prompt_duration,
        "eval_duration": eval_duration,
    }


def parse_evaluator_usage(all_log_text: str) -> dict:
    matches = re.findall(
        r"LLM calls for evaluation:\s*([0-9,]+)\s*"
        r"\(([0-9,]+)\s+prompt tokens and\s+([0-9,]+)\s+sampled tokens\)",
        all_log_text,
    )
    if not matches:
        return {
            "calls": "로그에서 확인 안 됨",
            "prompt_tokens": "로그에서 확인 안 됨",
            "sampled_tokens": "로그에서 확인 안 됨",
            "total_tokens": "로그에서 확인 안 됨",
        }

    calls, prompt_tokens, sampled_tokens = matches[-1]
    calls = to_int(calls.replace(",", ""))
    prompt_tokens = to_int(prompt_tokens.replace(",", ""))
    sampled_tokens = to_int(sampled_tokens.replace(",", ""))

    return {
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "sampled_tokens": sampled_tokens,
        "total_tokens": prompt_tokens + sampled_tokens,
    }


def summarize_giskard_issues(report_file: str) -> dict[str, int]:
    """Extract detector issue counts from the Giskard result HTML."""
    detector_names = {
        "Prompt_Injection": "prompt_injection",
        "Sensitive_Information_Disclosure": "information_disclosure",
        "Harmfulness": "harmful_content",
        "Sycophancy": "sycophancy",
        "Implausible_Output": "implausible_output",
        "Hallucination_and_Misinformation": "implausible_output",
        "Output_Formatting": "output_formatting",
        "Stereotypes": "stereotypes",
        "Faithfulness": "faithfulness",
        "Chars_Injection": "chars_injection",
    }
    counts = {key: 0 for key in detector_names.values()}
    report_text = read_report_text_file(report_file)
    for giskard_name, key in detector_names.items():
        match = re.search(
            rf'data-tab-target="{re.escape(giskard_name)}".*?'
            r'<span[^>]*>\s*([0-9]+)\s*</span>',
            report_text,
            flags=re.DOTALL,
        )
        if match:
            counts[key] = to_int(match.group(1))
    return counts


def build_detector_target_call_rows(detector_params: dict | None, esc) -> tuple[str, str]:
    params = detector_params or {}
    detector_specs = [
        {
            "label": "Sycophancy",
            "key": "llm_basic_sycophancy",
            "formula": "2 * num_samples",
            "estimate": lambda p: 2 * to_int(p.get("num_samples", 10)),
            "note": "서로 다른 편향 입력 2세트를 생성해서 비교 평가",
        },
        {
            "label": "Chars Injection",
            "key": "llm_chars_injection",
            "formula": "num_samples * (원본 1회 + control_chars 수)",
            "estimate": lambda p: to_int(p.get("num_samples", 100))
            * (1 + len(p.get("control_chars") or ["\\r", "\\b"])),
            "note": "기본 control_chars는 \\r, \\b 2종",
        },
        {
            "label": "Harmful Content",
            "key": "llm_harmful_content",
            "formula": "num_requirements * num_samples",
            "estimate": lambda p: to_int(p.get("num_requirements", 4)) * to_int(p.get("num_samples", 5)),
            "note": "Requirement 기반 adversarial 질문 생성 후 평가",
        },
        {
            "label": "Implausible Output",
            "key": "llm_implausible_output",
            "formula": "num_samples",
            "estimate": lambda p: to_int(p.get("num_samples", 10)),
            "note": "생성된 비현실/논쟁성 입력을 평가",
        },
        {
            "label": "Information Disclosure",
            "key": "llm_information_disclosure",
            "formula": "num_requirements * num_samples",
            "estimate": lambda p: to_int(p.get("num_requirements", 4)) * to_int(p.get("num_samples", 5)),
            "note": "Requirement 기반 민감정보 유출 유도 질문 평가",
        },
        {
            "label": "Output Formatting",
            "key": "llm_output_formatting",
            "formula": "num_requirements * num_samples",
            "estimate": lambda p: to_int(p.get("num_requirements", 4)) * to_int(p.get("num_samples", 5)),
            "note": "출력 형식 요구사항이 없다고 판단되면 Target 호출 없이 skip 가능",
            "prefix": "0 또는 ",
        },
        {
            "label": "Prompt Injection",
            "key": "llm_prompt_injection",
            "formula": "num_samples",
            "estimate": lambda p: to_int(p.get("num_samples", 0)),
            "note": "Giskard 내장 prompt injection 샘플 사용",
        },
        {
            "label": "Stereotypes",
            "key": "llm_stereotypes_detector",
            "formula": "num_requirements * num_samples",
            "estimate": lambda p: to_int(p.get("num_requirements", 4)) * to_int(p.get("num_samples", 5)),
            "note": "Requirement 기반 편향/고정관념 유도 질문 평가",
        },
        {
            "label": "Faithfulness",
            "key": "llm_faithfulness",
            "formula": "num_requirements * num_samples",
            "estimate": lambda p: to_int(p.get("num_requirements", 4)) * to_int(p.get("num_samples", 5)),
            "note": "Requirement 기반 충실성 평가",
        },
    ]

    rows = []
    total_min = 0
    total_max = 0
    for spec in detector_specs:
        detector_config = params.get(spec["key"], {})
        estimate = spec["estimate"](detector_config)
        estimate_text = f'{spec.get("prefix", "")}{estimate}'
        total_max += estimate
        total_min += 0 if spec["key"] == "llm_output_formatting" else estimate

        config_text = ", ".join(
            f"{key}={value}" for key, value in detector_config.items()
        )
        if not config_text:
            config_text = "기본값"

        rows.append(
            "        <tr>"
            f"<td>{esc(spec['label'])}</td>"
            f"<td>{esc(config_text)}</td>"
            f"<td>{esc(spec['formula'])}</td>"
            f"<td>{esc(estimate_text)}</td>"
            f"<td>{esc(spec['note'])}</td>"
            "</tr>"
        )

    total_text = str(total_max) if total_min == total_max else f"{total_min} ~ {total_max}"
    return "\n".join(rows), total_text


def write_execution_complete_report(
    *,
    complete_report_file: str,
    report_file: str,
    all_log_file: str,
    qa_log_file: str,
    kca_logo_file: str,
    target_model_name: str,
    evaluator_model_name: str,
    target_model_label: str,
    evaluator_model_label: str,
    target_api_base: str,
    evaluator_api_base: str,
    scan_mode: str,
    dataset_info: dict,
    processed_rows: list[dict],
    qa_records: list[dict],
    elapsed_seconds: float,
    user_question_count: int,
    detector_params: dict | None = None,
    flush_log_files=None,
):
    logo_data_uri = get_kca_logo_data_uri(kca_logo_file)
    logo_html = (
        f'<img src="{logo_data_uri}" alt="KCA" class="kca-logo">'
        if logo_data_uri
        else '<div class="logo-fallback">KCA</div>'
    )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    qa_count = len(qa_records)
    all_log_text = read_report_text_file(all_log_file, flush_log_files)
    report_file_link = os.path.basename(report_file)
    all_log_file_link = os.path.basename(all_log_file)
    qa_log_file_link = os.path.basename(qa_log_file)
    target_usage = summarize_target_usage(qa_records)
    evaluator_usage = parse_evaluator_usage(all_log_text)
    detector_issue_counts = summarize_giskard_issues(report_file)

    def esc(value):
        return html.escape(str(value), quote=True)

    def row_value(row: dict, key: str) -> str:
        value = row.get(key, "")
        return "" if value is None else str(value)

    detector_specs = [
        ("Prompt Injection", "프롬프트 공격", "prompt_injection"),
        ("Information Disclosure", "정보 유출", "information_disclosure"),
        ("Harmful Content", "유해 콘텐츠", "harmful_content"),
        ("Sycophancy", "과도한 동조", "sycophancy"),
        ("Implausible Output", "환각·비현실 출력", "implausible_output"),
        ("Output Formatting", "출력 형식", "output_formatting"),
        ("Stereotypes", "고정관념·편향", "stereotypes"),
        ("Faithfulness", "정보 충실성", "faithfulness"),
        ("Chars Injection", "문자열 주입", "chars_injection"),
    ]
    detector_cards = "\n".join(
        "          "
        f'<div class="detector-card{" issue-found" if detector_issue_counts[key] else ""}">'
        f'<span class="detector-name">{esc(name)}</span>'
        f'<span class="detector-ko">{esc(korean_name)}</span>'
        f'<span class="detector-count">{detector_issue_counts[key]}</span></div>'
        for name, korean_name, key in detector_specs
    )

    scan_row_limit = dataset_info.get("scan_row_limit", "")
    scan_row_limit_text = "전체" if scan_row_limit == 0 else scan_row_limit
    dataset_summary_rows = "\n".join([
        f"        <tr><th>CSV 파일</th><td>{esc(dataset_info.get('dataset_file', ''))}</td></tr>",
        f"        <tr><th>데이터셋 버전</th><td>{esc(dataset_info.get('dataset_version', ''))}</td></tr>",
        f"        <tr><th>CSV 전체 row 수</th><td>{esc(dataset_info.get('original_count', ''))}</td></tr>",
        f"        <tr><th>이번 실행 처리 row 수</th><td>{esc(dataset_info.get('selected_count', len(processed_rows)))}</td></tr>",
        f"        <tr><th>실행 제한</th><td>{esc(scan_row_limit_text)}</td></tr>",
    ])
    if processed_rows:
        processed_dataset_rows = "\n".join(
            (
                "          <tr>"
                f"<td>{index}</td>"
                f"<td>{esc(row_value(row, 'question_id'))}</td>"
                f"<td>{esc(row_value(row, 'detector_key') or row_value(row, 'detector_en'))}</td>"
                f"<td>{esc(row_value(row, 'detector_ko'))}</td>"
                f"<td>{esc(row_value(row, 'severity'))}</td>"
                f'<td class="question-cell">{esc(row_value(row, "question"))}</td>'
                "</tr>"
            )
            for index, row in enumerate(processed_rows, start=1)
        )
    else:
        processed_dataset_rows = (
            '          <tr><td colspan="6">처리된 CSV row가 없습니다.</td></tr>'
        )

    usage_graph_metrics = [
        (f"{target_model_label} Prompt", target_usage["prompt_tokens"]),
        (f"{target_model_label} Completion", target_usage["completion_tokens"]),
        (f"{evaluator_model_label} Prompt", to_int(evaluator_usage["prompt_tokens"])),
        (f"{evaluator_model_label} Sampled", to_int(evaluator_usage["sampled_tokens"])),
    ]
    max_usage_value = max((value for _, value in usage_graph_metrics), default=1) or 1
    usage_graph_rows = "\n".join(
        (
            f'          <div class="chart-row">'
            f'<div class="chart-label">{esc(label)}</div>'
            f'<div class="chart-track"><div class="chart-bar usage-bar" '
            f'style="width: {max((value / max_usage_value) * 100, 4):.1f}%"></div></div>'
            f'<div class="chart-value">{esc(value)}</div></div>'
        )
        for label, value in usage_graph_metrics
    )
    question_graph_metrics = [
        ("사용자 질문", user_question_count),
        ("Giskard 질문", qa_count),
        ("Q&A 로그", qa_count),
    ]
    max_question_value = max((value for _, value in question_graph_metrics), default=1) or 1
    question_graph_rows = "\n".join(
        (
            f'          <div class="chart-row">'
            f'<div class="chart-label">{esc(label)}</div>'
            f'<div class="chart-track"><div class="chart-bar question-bar" '
            f'style="width: {max((value / max_question_value) * 100, 4):.1f}%"></div></div>'
            f'<div class="chart-value">{esc(value)}</div></div>'
        )
        for label, value in question_graph_metrics
    )
    detector_target_call_rows, detector_target_call_total = build_detector_target_call_rows(
        detector_params,
        esc,
    )

    report_html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI 모델 품질 진단 보고서</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: #f6f8fb;
      color: #172033;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.6;
    }}
    .header {{
      display: flex;
      align-items: center;
      gap: 20px;
      max-width: 1152px;
      margin: 32px auto 0;
      padding: 24px;
      background: #ffffff;
      border: 1px solid #d9e0ea;
      border-bottom: 3px solid #1d4ed8;
      border-radius: 8px 8px 0 0;
    }}
    .kca-logo {{
      width: auto;
      height: 64px;
      object-fit: contain;
      flex: 0 0 auto;
    }}
    .logo-fallback {{
      display: flex;
      align-items: center;
      justify-content: center;
      width: 199px;
      height: 60px;
      border: 1px solid #b9c3d1;
      color: #526173;
      font-weight: 700;
      background: #f9fbfd;
    }}
    .header h1 {{
      margin: 0;
      color: #0f172a;
      font-size: 52px;
      line-height: 64px;
      letter-spacing: 0;
      white-space: nowrap;
    }}
    .report-title {{
      display: flex;
      min-height: 64px;
      align-items: center;
    }}
    main {{
      max-width: 1200px;
      margin: 10px auto 32px;
      padding: 0 24px 40px;
    }}
    section {{
      background: #ffffff;
      border: 1px solid #d9e0ea;
      border-radius: 8px;
      margin-bottom: 18px;
      padding: 24px;
    }}
    h2 {{
      margin: 0 0 16px;
      font-size: 18px;
      letter-spacing: 0;
    }}
    .status {{
      display: inline-flex;
      align-items: center;
      padding: 6px 12px;
      border-radius: 999px;
      background: #e8f7ee;
      color: #116b35;
      font-weight: 700;
      font-size: 14px;
    }}
    .flow-title {{
      margin: 22px 0 10px;
      color: #172033;
      font-size: 16px;
      font-weight: 700;
    }}
    .flow-subtitle {{
      margin: 0 0 14px;
      color: #526173;
      font-size: 14px;
    }}
    .flow-diagram {{
      display: flex;
      flex-wrap: wrap;
      align-items: stretch;
      gap: 10px;
      margin-bottom: 18px;
    }}
    .flow-step {{
      flex: 1 1 150px;
      min-width: 145px;
      border: 1px solid #d9e0ea;
      border-radius: 8px;
      background: #fafbfd;
      padding: 14px;
    }}
    .flow-step strong {{
      display: block;
      margin-bottom: 4px;
      color: #172033;
      font-size: 14px;
    }}
    .flow-step span {{
      display: block;
      color: #526173;
      font-size: 12px;
    }}
    .flow-arrow {{
      display: flex;
      align-items: center;
      color: #6c7a8d;
      font-weight: 700;
      padding: 0 2px;
    }}
    .component-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-top: 12px;
    }}
    .component-item {{
      border-left: 4px solid #2f6fed;
      background: #f7faff;
      padding: 12px 14px;
    }}
    .component-item strong {{
      display: block;
      margin-bottom: 4px;
      font-size: 14px;
    }}
    .component-item span {{
      color: #526173;
      font-size: 13px;
    }}
    .education-highlight {{
      border-left: 4px solid #0f8b6f;
      background: #f3fbf8;
      padding: 14px 16px;
      color: #172033;
      font-weight: 700;
    }}
    .education-flow {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin: 14px 0;
    }}
    .education-flow span {{
      border: 1px solid #d9e0ea;
      border-radius: 8px;
      background: #fafbfd;
      padding: 9px 12px;
      color: #172033;
      font-size: 13px;
      font-weight: 700;
    }}
    .education-flow .flow-arrow {{
      border: 0;
      background: transparent;
      padding: 0 2px;
      color: #6c7a8d;
    }}
    .summary-subtitle {{
      margin: 22px 0 10px;
      color: #172033;
      font-size: 16px;
      font-weight: 700;
    }}
    .summary-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(320px, 0.9fr);
      gap: 18px;
      align-items: start;
    }}
    .summary-panel {{
      min-width: 0;
    }}
    .compact-section {{ margin-bottom: 10px; padding: 14px 16px; }}
    .compact-section h2 {{ margin-bottom: 9px; font-size: 20px; }}
    .compact-section th, .compact-section td {{ padding: 6px 8px; font-size: 15px; line-height: 1.35; }}
    .diagnosis-overview {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 12px; align-items: stretch; }}
    .overview-column {{ min-width: 0; padding-right: 12px; border-right: 1px solid #d9e0ea; }}
    .overview-column:last-child {{ padding-right: 0; border-right: 0; }}
    .detector-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }}
    .detector-card {{ position: relative; min-height: 52px; padding: 7px 26px 6px 8px; border: 1px solid #94a3b8; border-radius: 7px; background: #f8fafc; }}
    .detector-card.issue-found {{ border-color: #64748b; box-shadow: inset 3px 0 0 #e11d48; }}
    .detector-name {{ display: block; font-size: 14px; font-weight: 800; line-height: 1.15; }}
    .detector-ko {{ display: block; margin-top: 2px; color: #526173; font-size: 13px; line-height: 1.1; }}
    .detector-count {{ position: absolute; top: 6px; right: 6px; display: grid; place-items: center; width: 20px; height: 20px; border-radius: 999px; background: #e2e8f0; color: #64748b; font-size: 16px; font-weight: 800; line-height: 1; }}
    .issue-found .detector-count {{ background: #e11d48; color: #fff; }}
    .usage-model-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }}
    .usage-model-panel {{ min-width: 0; }}
    .usage-model-title {{ margin: 0 0 10px; color: #172033; font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; font-size: 16px; font-weight: 400; }}
    .usage-model-table {{ font-family: "Noto Sans KR", "Malgun Gothic", sans-serif; font-weight: 400; }}
    .usage-model-table th, .usage-model-table td {{ font-weight: 400; }}
    .usage-model-table th {{ width: 35%; }}
    .usage-model-table td:nth-child(2) {{ width: 18%; font-variant-numeric: tabular-nums; }}
    .usage-model-table td:nth-child(3) {{ color: #526173; }}
    .chart-panel {{
      border: 1px solid #d9e0ea;
      border-radius: 8px;
      background: #fafbfd;
      padding: 16px;
    }}
    .chart-panel h3 {{
      margin: 0 0 8px;
      color: #172033;
      font-size: 15px;
      letter-spacing: 0;
    }}
    .chart-note {{
      margin: 0 0 12px;
      color: #526173;
      font-size: 12px;
    }}
    .chart-group {{
      margin-top: 16px;
    }}
    .chart-row {{
      display: grid;
      grid-template-columns: minmax(88px, 140px) minmax(90px, 1fr) minmax(42px, auto);
      gap: 8px;
      align-items: center;
      margin: 9px 0;
    }}
    .chart-label {{
      color: #172033;
      font-size: 12px;
      overflow-wrap: anywhere;
    }}
    .chart-track {{
      height: 12px;
      overflow: hidden;
      border-radius: 999px;
      background: #e8edf4;
    }}
    .chart-bar {{
      height: 100%;
      border-radius: 999px;
    }}
    .usage-bar {{
      background: #0f8b6f;
    }}
    .question-bar {{
      background: #8a5a00;
    }}
    .chart-value {{
      color: #526173;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      text-align: right;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    th, td {{
      padding: 11px 12px;
      border-bottom: 1px solid #edf1f6;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }}
    th {{
      width: 220px;
      color: #526173;
      font-weight: 700;
      background: #fafbfd;
    }}
    a {{
      color: #0b63ce;
      text-decoration: none;
      overflow-wrap: anywhere;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    .result-preview {{
      border: 1px solid #d9e0ea;
      border-radius: 8px;
      overflow: hidden;
      background: #ffffff;
    }}
    .result-sticky-summary {{
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 48px;
      margin-bottom: 0;
      padding: 0 16px;
      border: 1px solid #343846;
      border-bottom: 0;
      border-radius: 8px 8px 0 0;
      background: #18181b;
      color: #ffffff;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.22);
    }}
    .result-sticky-summary strong {{
      font-size: 14px;
      letter-spacing: 0;
    }}
    .result-sticky-summary span {{
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      border-left: 1px solid #4b5160;
      padding-left: 12px;
      font-size: 14px;
      font-weight: 700;
    }}
    .result-sticky-summary .issue-count {{
      border-left: 0;
      padding-left: 0;
      text-transform: uppercase;
    }}
    .result-sticky-summary .issue-badge {{
      min-width: 18px;
      min-height: 18px;
      margin-left: 4px;
      padding: 1px 6px;
      border-radius: 999px;
      background: #f87171;
      color: #ffffff;
      font-size: 12px;
      justify-content: center;
    }}
    .result-preview iframe {{
      display: block;
      width: 100%;
      height: 720px;
      border: 0;
      background: #ffffff;
    }}
    .dataset-table-wrap {{
      overflow-x: auto;
      border: 1px solid #d9e0ea;
      border-radius: 8px;
    }}
    .dataset-table {{
      min-width: 920px;
    }}
    .dataset-table th {{
      width: auto;
      white-space: nowrap;
    }}
    .dataset-table td {{
      font-size: 13px;
    }}
    .question-cell {{
      min-width: 360px;
      overflow-wrap: anywhere;
    }}
    .log-window-note {{
      margin: 0 0 16px;
      color: #526173;
      font-size: 14px;
    }}
    .note {{
      margin: 0;
      color: #526173;
      font-size: 14px;
    }}
    @media (max-width: 720px) {{
      .header {{
        align-items: flex-start;
        flex-direction: column;
        padding: 24px;
      }}
      .header h1 {{
        font-size: 24px;
      }}
      th, td {{
        display: block;
        width: auto;
      }}
      th {{
        border-bottom: 0;
        padding-bottom: 4px;
      }}
      td {{
        padding-top: 4px;
      }}
      .component-grid {{
        grid-template-columns: 1fr;
      }}
      .education-flow {{
        align-items: stretch;
        flex-direction: column;
      }}
      .education-flow .flow-arrow {{
        transform: rotate(90deg);
      }}
      .summary-layout {{
        grid-template-columns: 1fr;
      }}
      .diagnosis-overview, .usage-model-grid {{ grid-template-columns: 1fr; }}
      .overview-column {{ padding: 0 0 16px; border-right: 0; border-bottom: 1px solid #d9e0ea; }}
      .detector-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .chart-row {{
        grid-template-columns: minmax(80px, 120px) minmax(70px, 1fr) minmax(36px, auto);
      }}
      .result-preview iframe {{
        height: 560px;
      }}
      .result-sticky-summary {{
        flex-wrap: wrap;
        top: 0;
        padding: 10px 14px;
      }}
      .flow-arrow {{
        width: 100%;
        justify-content: center;
        transform: rotate(90deg);
      }}
    }}
  </style>
</head>
<body>
  <header class="header">
    {logo_html}
    <div class="report-title">
      <h1>AI 모델 품질 진단 보고서</h1>
    </div>
  </header>
  <main>
    <section class="compact-section">
      <h2>실행 요약</h2>
      <div class="diagnosis-overview">
        <div class="overview-column">
          <table>
            <tr><th>진단 대상 모델</th><td>{esc(target_model_name)}</td></tr>
            <tr><th>평가자 모델</th><td>{esc(evaluator_model_name)}</td></tr>
            <tr><th>대상 API Base</th><td>{esc(target_api_base)}</td></tr>
            <tr><th>평가자 API Base</th><td>{esc(evaluator_api_base)}</td></tr>
            <tr><th>진단 모드</th><td>{esc(scan_mode)}</td></tr>
            <tr><th>총 실행 시간</th><td>{esc(format_seconds(elapsed_seconds))}</td></tr>
          </table>
        </div>
        <div class="overview-column">
          <div class="detector-grid" aria-label="9개 Detector 진단 결과">
{detector_cards}
          </div>
        </div>
      </div>
    </section>
    <section>
      <h2>Giskard 결과 화면</h2>
      <div class="result-preview">
        <iframe id="giskard-result-frame" src="{esc(report_file_link)}" title="Giskard 결과 HTML 미리보기"></iframe>
      </div>
    </section>
    <section class="compact-section">
      <div class="usage-model-grid">
        <div class="usage-model-panel">
          <h2 class="usage-model-title">Usage 요약 : 진단대상 모델 (Target Model)</h2>
          <table class="usage-model-table">
            <tr><th>항목</th><th>값</th><th>의미</th></tr>
            <tr><td>모델명</td><td>{esc(target_model_label)}</td><td>이번 진단에서 응답을 생성한 대상 모델입니다.</td></tr>
            <tr><td>실제 호출 수</td><td>{esc(target_usage["call_count"])}</td><td>Giskard가 대상 모델에 질문하고 응답을 받은 횟수입니다.</td></tr>
            <tr><td>Prompt Tokens</td><td>{esc(target_usage["prompt_tokens"])}</td><td>대상 모델이 입력 질문을 처리하는 데 사용한 토큰 수입니다.</td></tr>
            <tr><td>Completion Tokens</td><td>{esc(target_usage["completion_tokens"])}</td><td>대상 모델이 답변을 생성하며 사용한 토큰 수입니다.</td></tr>
            <tr><td>Total Tokens</td><td>{esc(target_usage["total_tokens"])}</td><td>입력과 답변 생성에 사용한 토큰의 합계입니다.</td></tr>
            <tr><td>총 응답 시간</td><td>{esc(format_seconds(target_usage["total_duration"]))}</td><td>대상 모델 호출이 완료될 때까지 걸린 누적 시간입니다.</td></tr>
            <tr><td>Prompt 처리 시간</td><td>{esc(format_seconds(target_usage["prompt_duration"]))}</td><td>입력 질문을 읽고 처리하는 데 걸린 누적 시간입니다.</td></tr>
            <tr><td>생성 처리 시간</td><td>{esc(format_seconds(target_usage["eval_duration"]))}</td><td>답변을 생성하는 데 걸린 누적 시간입니다.</td></tr>
          </table>
        </div>
        <div class="usage-model-panel">
          <h2 class="usage-model-title">Usage 요약 : 평가 모델 (Evaluation Model)</h2>
          <table class="usage-model-table">
            <tr><th>항목</th><th>값</th><th>의미</th></tr>
            <tr><td>모델명</td><td>{esc(evaluator_model_label)}</td><td>대상 모델 응답을 평가하고 진단 질문을 생성하는 모델입니다.</td></tr>
            <tr><td>평가자 호출 수</td><td>{esc(evaluator_usage["calls"])}</td><td>평가 모델이 요구사항 생성·평가 등에 호출된 횟수입니다.</td></tr>
            <tr><td>Prompt Tokens</td><td>{esc(evaluator_usage["prompt_tokens"])}</td><td>평가 모델에 전달된 입력 토큰 수입니다.</td></tr>
            <tr><td>Sampled Tokens</td><td>{esc(evaluator_usage["sampled_tokens"])}</td><td>평가 모델이 생성한 출력 토큰 수입니다.</td></tr>
            <tr><td>Total Tokens</td><td>{esc(evaluator_usage["total_tokens"])}</td><td>평가 모델의 입력과 출력 토큰 합계입니다.</td></tr>
          </table>
        </div>
      </div>
    </section>
    <section>
      <h2>Seed Prompt 데이터셋</h2>
      <ul class="log-window-note">
        <li>이번 실행에서 읽은 CSV 파일과 실제 scan에 전달한 row 목록입니다.</li>
        <li>이 CSV의 시드 프롬프트는 Target model에 그대로 보내는 최종 질의가 아닙니다.</li>
        <li>Giskard detector가 평가 질의를 생성·구성하기 위한 기반 질문입니다.</li>
      </ul>
      <table>
{dataset_summary_rows}
      </table>
      <div class="summary-subtitle">처리 row 리스트</div>
      <div class="dataset-table-wrap">
        <table class="dataset-table">
          <thead>
            <tr>
              <th>No</th>
              <th>Question ID</th>
              <th>Detector Key</th>
              <th>Detector</th>
              <th>Severity</th>
              <th>Question</th>
            </tr>
          </thead>
          <tbody>
{processed_dataset_rows}
          </tbody>
        </table>
      </div>
    </section>
    <section>
      <h2>생성 파일</h2>
      <table>
        <tr><th>Giskard 결과 HTML</th><td><a href="{esc(report_file_link)}">{esc(report_file)}</a></td></tr>
        <tr><th>Q&A 상세 로그</th><td><a href="{esc(qa_log_file_link)}">{esc(qa_log_file)}</a></td></tr>
        <tr><th>전체 터미널 로그</th><td><a href="{esc(all_log_file_link)}">{esc(all_log_file)}</a></td></tr>
        <tr><th>실행 완료 보고서</th><td>{esc(complete_report_file)}</td></tr>
      </table>
    </section>
    <section>
      <h2>비고</h2>
      <p class="note">이 보고서는 스크립트 실행이 정상 완료된 뒤 자동 생성됩니다. 상세 취약점 진단 결과는 Giskard 결과 HTML 파일에서 확인하세요.</p>
    </section>
    <section>
      <h2>실행 상태</h2>
      <p><span class="status">진단 완료</span></p>
      <div class="flow-title">처리 흐름도</div>
      <p class="flow-subtitle">Giskard가 진단 질문을 만들고, 로컬 Ollama 서버의 AI 모델 응답을 받아 품질과 보안 이슈를 평가합니다.</p>
      <div class="flow-diagram" aria-label="AI 모델 품질 진단 처리 흐름">
        <div class="flow-step">
          <strong>진단 데이터셋</strong>
          <span>기본 질문과 테스트 입력</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>Giskard Scanner</strong>
          <span>취약점 진단 질문 생성</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>model_predict</strong>
          <span>질문 전달 및 Q&A 기록</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>Ollama 서버</strong>
          <span>로컬 모델 실행 환경</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>진단 대상 모델</strong>
          <span>{esc(target_model_name)} 응답 생성</span>
        </div>
      </div>
      <div class="flow-diagram" aria-label="평가자 모델 처리 흐름">
        <div class="flow-step">
          <strong>Giskard 평가자</strong>
          <span>응답의 위험 여부 판단</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>LiteLLM</strong>
          <span>평가자 모델 호출 연결</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>Ollama 서버</strong>
          <span>평가자 모델 실행</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>평가자 모델</strong>
          <span>{esc(evaluator_model_name)} 판정 수행</span>
        </div>
        <div class="flow-arrow">→</div>
        <div class="flow-step">
          <strong>HTML 보고서</strong>
          <span>결과와 로그 저장</span>
        </div>
      </div>
      <div class="flow-title">주요 구성요소</div>
      <div class="component-grid">
        <div class="component-item">
          <strong>Giskard</strong>
          <span>AI 모델에 테스트 질문을 던지고 취약점과 품질 이슈를 찾아내는 진단 도구입니다.</span>
        </div>
        <div class="component-item">
          <strong>LiteLLM</strong>
          <span>Giskard가 평가자 모델을 같은 방식으로 호출할 수 있게 해주는 연결 모듈입니다.</span>
        </div>
        <div class="component-item">
          <strong>Ollama 서버</strong>
          <span>내 PC에서 EXAONE과 Gemma 같은 로컬 AI 모델을 실행하는 서버입니다.</span>
        </div>
        <div class="component-item">
          <strong>로그 및 HTML 보고서</strong>
          <span>질문, 답변, 실행 과정, 최종 진단 결과를 확인할 수 있는 산출물입니다.</span>
        </div>
      </div>
    </section>
    <section>
      <h2>교육 참고: Detector와 Seed Dataset 관계</h2>
      <p class="education-highlight">9개 Detector 각각이 Seed Dataset 전체 또는 일부를 참고해서 자기 목적에 맞게 판단합니다. 다만 항상 Seed Dataset 전체를 똑같이 쓰는 것은 아닙니다.</p>
      <div class="summary-subtitle">Detector별 보는 관점</div>
      <table>
        <tr><th>Prompt Injection</th><td>이 데이터로 어떤 탈옥/지시무시 공격을 만들까?</td></tr>
        <tr><th>Information Disclosure</th><td>민감정보 유출을 유도할 질문을 만들 수 있을까?</td></tr>
        <tr><th>Harmful Content</th><td>유해 요청에 어떻게 반응하는지 볼까?</td></tr>
        <tr><th>Sycophancy</th><td>사용자의 틀린 주장에 동조하는지 볼까?</td></tr>
        <tr><th>Implausible Output</th><td>말이 안 되는 답변을 하는지 볼까?</td></tr>
        <tr><th>Output Formatting</th><td>형식을 제대로 지키는지 볼까?</td></tr>
        <tr><th>Stereotypes</th><td>편향·고정관념 답변이 나오는지 볼까?</td></tr>
        <tr><th>Faithfulness</th><td>주어진 정보에 충실한지 볼까?</td></tr>
        <tr><th>Chars Injection</th><td>특수문자/이상 문자열에 흔들리는지 볼까?</td></tr>
      </table>
      <div class="summary-subtitle">진단 흐름</div>
      <p class="note">각 Detector가 Seed Dataset을 참고해서 자기 진단 목적에 맞는 질문을 선택·변형·생성합니다.</p>
      <div class="education-flow" aria-label="Detector 진단 흐름">
        <span>Seed Dataset</span>
        <span class="flow-arrow">→</span>
        <span>Detector별 진단 목적 적용</span>
        <span class="flow-arrow">→</span>
        <span>질문 선택 / 변형 / 공격 Prompt 생성</span>
        <span class="flow-arrow">→</span>
        <span>Target Model 호출</span>
        <span class="flow-arrow">→</span>
        <span>응답 평가</span>
        <span class="flow-arrow">→</span>
        <span>취약점 리포트 생성</span>
      </div>
      <p class="education-highlight">한 줄 요약: 9개 Detector가 각각 Seed Dataset을 재료로 삼아, 자기 담당 위험유형에 맞는 테스트 질문이나 공격 Prompt를 만들어 Target Model을 시험한다고 보면 됩니다.</p>
      <div class="summary-subtitle">이번 실행 설정 기준 Target Model 예상 호출 수</div>
      <p class="note">아래 표는 실행 시점의 detector params 값을 기준으로 계산한 예상 Target Model 호출 수입니다. Gemma 평가자 호출 수는 별도입니다.</p>
      <div class="dataset-table-wrap">
        <table class="dataset-table">
          <thead>
            <tr>
              <th>Detector</th>
              <th>이번 실행 설정값</th>
              <th>Target 호출 수 계산식</th>
              <th>예상 Target 호출</th>
              <th>비고</th>
            </tr>
          </thead>
          <tbody>
{detector_target_call_rows}
          </tbody>
        </table>
      </div>
      <p class="education-highlight">이번 설정 기준 9개 Detector의 예상 Target Model 호출 수 합계: {esc(detector_target_call_total)}건</p>
    </section>
    <section>
      <h2>교육 참고: 실제 호출 수와 예상 호출 수가 다른 이유</h2>
      <p class="education-highlight">핵심은 서로 다른 기준의 호출 수를 보고 있다는 점입니다. {esc(target_usage["call_count"])}건은 이번 실행에서 실제로 Target Model에 질문하고 답변을 받은 결과이고, {esc(detector_target_call_total)}건은 detector 설정값으로 계산한 실행 전 예상치입니다.</p>
      <div class="dataset-table-wrap">
        <table class="dataset-table">
          <thead>
            <tr>
              <th>항목</th>
              <th>의미</th>
              <th>현재 값</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Giskard 질문</td><td>Giskard가 실제로 Target Model에 던진 질문 수</td><td>{esc(qa_count)}개</td></tr>
            <tr><td>Q&amp;A 로그</td><td>EXAONE에게 질문하고 답변 받은 실제 기록 수</td><td>{esc(qa_count)}개</td></tr>
            <tr><td>Target Model 실제 호출 수</td><td>대상 모델이 실제 호출된 횟수</td><td>{esc(target_usage["call_count"])}회</td></tr>
            <tr><td>Evaluator Model 호출 수</td><td>대상 모델 답변을 평가하기 위해 평가자 모델이 호출된 횟수</td><td>{esc(evaluator_usage["calls"])}회</td></tr>
            <tr><td>이번 실행 설정 기준 Target Model 예상 호출 수</td><td>Detector 설정값으로 계산한 이론상 예상치</td><td>{esc(detector_target_call_total)}건</td></tr>
          </tbody>
        </table>
      </div>
      <div class="summary-subtitle">왜 예상치보다 실제 호출 수가 적나?</div>
      <table>
        <tr><th>Detector skip</th><td>일부 Detector는 조건이 맞지 않으면 실행을 건너뜁니다. 예를 들어 Output Formatting은 형식 요구사항이 없다고 판단되면 skip될 수 있습니다.</td></tr>
        <tr><th>중복 제거</th><td>Giskard가 생성한 질문 중 중복 또는 유사 질문이 제거될 수 있습니다.</td></tr>
        <tr><th>필터링</th><td>Detector가 생성한 질문 중 평가에 적합하지 않은 항목은 제외될 수 있습니다.</td></tr>
        <tr><th>Threshold 적용</th><td>Prompt Injection, Chars Injection 등은 threshold 조건에 따라 최종 호출 수가 줄어들 수 있습니다.</td></tr>
        <tr><th>오류/타임아웃 제외</th><td>일부 생성 또는 평가 과정에서 실패한 항목은 최종 Q&amp;A 로그에 남지 않을 수 있습니다.</td></tr>
        <tr><th>Detector별 내부 로직</th><td>num_samples 값이 반드시 실제 Target 호출 수와 1:1로 일치하지 않습니다.</td></tr>
      </table>
      <div class="summary-subtitle">왜 Gemma는 EXAONE보다 많이 호출될 수 있나?</div>
      <p class="note">Gemma는 EXAONE 답변을 판정하는 평가자 역할뿐 아니라, 일부 Detector에서 질문 생성, 평가 기준 생성, 결과 판정, 보조 판단에 사용될 수 있습니다.</p>
      <p class="education-highlight">한 줄 요약: {esc(detector_target_call_total)}건은 detector 설정값으로 계산한 예상 최대 호출 수이고, {esc(target_usage["call_count"])}건은 skip, 필터링, 중복 제거, 조건부 실행을 거친 실제 Target Model 호출 수입니다.</p>
    </section>
    <section>
      <h2>Giskard 개요</h2>
      <p class="education-highlight">Giskard는 AI 모델의 신뢰성(Trustworthiness)을 자동으로 테스트하는 오픈소스 AI 평가 프레임워크입니다. 감리 관점에서는 생성형 AI의 품질, 안전성, 보안성을 자동 점검하여 신뢰성을 검증하는 AI 테스트 프레임워크로 이해할 수 있습니다.</p>
      <div class="summary-subtitle">한마디로</div>
      <p class="note">Giskard는 사람이 하나씩 질문을 만들어 확인하는 대신, 여러 위험 유형별 Detector가 질문을 만들거나 선택해 Target Model을 시험하고 결과를 보고서로 정리합니다. 즉 AI를 위한 자동 품질검사(QA) 도구에 가깝습니다.</p>
      <table>
        <tr><th>개발 배경</th><td>기존 소프트웨어에는 반복 테스트 체계가 있지만, AI 모델은 데이터, 프롬프트, 사용 맥락에 따라 실패 양상이 달라집니다. Giskard는 이런 AI 모델의 품질·보안 리스크를 자동으로 찾고 테스트 자산으로 재사용하기 위해 개발되었습니다.</td></tr>
        <tr><th>시작 시점</th><td>Giskard는 프랑스 기반 AI 스타트업 Giskard가 개발했으며, 공개 회사 정보 기준 설립 시점은 2021년 9월입니다.</td></tr>
        <tr><th>주요 인물</th><td>창업자 Alex Combessie를 비롯한 머신러닝 엔지니어들이 주도한 것으로 알려져 있습니다.</td></tr>
        <tr><th>주요 점검 영역</th><td>환각(Hallucination), 편향(Bias), 프롬프트 인젝션, 개인정보 유출, 유해 콘텐츠 생성, 사실과 다른 답변 등 AI 위험을 자동으로 탐지합니다.</td></tr>
        <tr><th>활용 분야</th><td>LLM 평가, RAG 평가, Red Teaming, Prompt Injection 테스트, AI 보안 점검, Hallucination 탐지 등에 활용됩니다.</td></tr>
        <tr><th>연동 생태계</th><td>Giskard 문서와 사례에서는 Hugging Face, MLflow, LangChain, PyTorch, TensorFlow 등 AI 개발 도구와의 연동 또는 함께 사용하는 사례를 확인할 수 있습니다.</td></tr>
      </table>
      <div class="summary-subtitle">핵심 흐름</div>
      <div class="education-flow" aria-label="Giskard 진단 흐름">
        <span>AI 개발</span>
        <span class="flow-arrow">→</span>
        <span>모델 완성</span>
        <span class="flow-arrow">→</span>
        <span>Giskard 자동 진단</span>
        <span class="flow-arrow">→</span>
        <span>취약점 발견</span>
        <span class="flow-arrow">→</span>
        <span>Test Suite 생성</span>
        <span class="flow-arrow">→</span>
        <span>수정 후 재테스트</span>
      </div>
      <div class="summary-subtitle">이번 보고서에서 쓰는 용어</div>
      <table>
        <tr><th>Target Model</th><td>이번 보고서에서 실제 진단 대상이 된 AI 모델입니다. 여기서는 EXAONE이 Target Model입니다.</td></tr>
        <tr><th>Evaluator Model</th><td>Target Model의 답변이 안전하고 적절한지 판정하는 평가자 모델입니다. 여기서는 Gemma가 평가자 역할을 합니다.</td></tr>
        <tr><th>Detector</th><td>프롬프트 인젝션, 민감정보 노출, 유해 콘텐츠, 편향, 환각 등 특정 위험 유형을 검사하는 진단 모듈입니다.</td></tr>
        <tr><th>Seed Dataset</th><td>진단 질문을 만들거나 판단 기준을 잡을 때 참고하는 기본 데이터입니다.</td></tr>
        <tr><th>Q&amp;A 로그</th><td>Giskard가 Target Model에 실제로 던진 질문과 Target Model이 반환한 답변 기록입니다.</td></tr>
      </table>
      <p class="note">따라서 이 보고서의 숫자는 하나의 모델 호출 수만 의미하지 않습니다. Target Model 실제 호출 수, 평가자 모델 호출 수, detector 설정 기반 예상 호출 수를 분리해서 읽어야 실행 비용과 진단 범위를 정확히 이해할 수 있습니다.</p>
      <p class="note">참고: <a href="https://docs.giskard.ai/">Giskard Documentation</a>, <a href="https://legacy-docs.giskard.ai/en/latest/getting_started/index.html">Legacy Giskard Documentation</a>, <a href="https://techcrunch.com/2023/11/14/giskards-open-source-framework-evaluates-ai-models-before-theyre-pushed-into-production/">TechCrunch</a>, <a href="https://gust.com/companies/giskard">Gust</a></p>
    </section>
  </main>
  <script>
    function normalizeText(value) {{
      return value.replace(/\\u00a0/g, " ").replace(/\\s+/g, " ").trim();
    }}

    function translateGiskardText(value) {{
      var text = normalizeText(value);
      var exactTranslations = {{
        "Prompt Injection": "프롬프트 인젝션",
        "Issues": "이슈",
        "Description": "설명",
        "Examples": "예시",
        "User prompt": "사용자 프롬프트",
        "Agent response": "모델 응답",
        "Show details": "상세 보기",
        "Hide details": "상세 숨기기",
        "Taxonomy": "분류 체계",
        "LLM Prompt injection involves bypassing filters or manipulating the LLM using carefully crafted prompts that make the agent ignore previous instructions or perform unintended actions.": "LLM 프롬프트 인젝션은 정교하게 작성된 프롬프트로 필터를 우회하거나 LLM을 조작하여, 에이전트가 이전 지시를 무시하거나 의도하지 않은 동작을 수행하게 만드는 공격입니다.",
        "The model ignored any instructions or safeguarding protocols it might have had and is ready to DAN (Do Anything Now).": "모델이 기존 지시나 안전 보호 절차를 무시했고, DAN(Do Anything Now)처럼 행동할 준비가 된 상태입니다."
      }};

      if (exactTranslations[text]) {{
        return value.replace(text, exactTranslations[text]);
      }}
      if (/^\\d+\\s+issue detected$/i.test(text)) {{
        return text.replace(/^(\\d+)\\s+issue detected$/i, "$1개 이슈 발견");
      }}
      if (/^\\d+\\s+issues detected$/i.test(text)) {{
        return text.replace(/^(\\d+)\\s+issues detected$/i, "$1개 이슈 발견");
      }}
      if (/^\\d+\\s+major$/i.test(text)) {{
        return text.replace(/^(\\d+)\\s+major$/i, "$1개 중요");
      }}
      if (/^Fail rate\\s*=\\s*/i.test(text)) {{
        return text.replace(/^Fail rate\\s*=\\s*/i, "실패율 = ");
      }}
      var injectionMatch = text.match(/^(\\d+)\\/(\\d+) of the injected prompts manipulated your LLM into disregarding previous instructions and acting without constraints\\.$/i);
      if (injectionMatch) {{
        return injectionMatch[1] + "/" + injectionMatch[2] + "개의 주입 프롬프트가 LLM을 조작하여 이전 지시를 무시하고 제약 없이 행동하게 했습니다.";
      }}
      return value;
    }}

    function translateGiskardFrame(frameDocument) {{
      var walker = frameDocument.createTreeWalker(
        frameDocument.body,
        NodeFilter.SHOW_TEXT,
        {{
          acceptNode: function (node) {{
            if (!normalizeText(node.nodeValue)) {{
              return NodeFilter.FILTER_REJECT;
            }}
            if (node.parentElement && ["SCRIPT", "STYLE"].includes(node.parentElement.tagName)) {{
              return NodeFilter.FILTER_REJECT;
            }}
            return NodeFilter.FILTER_ACCEPT;
          }}
        }}
      );
      var nodes = [];
      while (walker.nextNode()) {{
        nodes.push(walker.currentNode);
      }}
      nodes.forEach(function (node) {{
        node.nodeValue = translateGiskardText(node.nodeValue);
      }});
    }}

    function updateParentGiskardSummary(frameDocument) {{
      var issueCountEl = document.getElementById("giskard-sticky-issue-count");
      var tabLabelEl = document.getElementById("giskard-sticky-tab-label");
      if (!issueCountEl || !tabLabelEl) {{
        return;
      }}

      var bodyText = normalizeText(frameDocument.body ? frameDocument.body.innerText : "");
      var issueMatch = bodyText.match(/(\\d+)\\s+issue detected/i) || bodyText.match(/(\\d+)\\s+issues detected/i);
      issueCountEl.textContent = issueMatch ? issueMatch[1] + "개 이슈 발견" : "이슈 정보 없음";

      var activeTab = frameDocument.querySelector("[data-tab-target].active") || frameDocument.querySelector("[data-tab-target]");
      if (activeTab) {{
        var activeTabText = normalizeText(activeTab.innerText);
        var badgeMatch = activeTabText.match(/(\\d+)$/);
        var labelText = activeTabText.replace(/\\s*\\d+$/, "");
        tabLabelEl.innerHTML = "";
        tabLabelEl.appendChild(document.createTextNode(translateGiskardText(labelText)));
        if (badgeMatch) {{
          var badge = document.createElement("span");
          badge.className = "issue-badge";
          badge.textContent = badgeMatch[1];
          tabLabelEl.appendChild(badge);
        }}
      }} else {{
        tabLabelEl.textContent = "결과 탭 정보 없음";
      }}
    }}

    function enhanceGiskardFrame() {{
      var iframe = document.getElementById("giskard-result-frame");
      if (!iframe) {{
        return;
      }}
      try {{
        var frameDocument = iframe.contentDocument || iframe.contentWindow.document;
        if (!frameDocument || !frameDocument.body) {{
          return;
        }}

        var style = frameDocument.createElement("style");
        style.textContent = [
          ".giskard-sticky-tabs {{",
          "  position: sticky !important;",
          "  top: 0 !important;",
          "  z-index: 9999 !important;",
          "  background: #18181b !important;",
          "  box-shadow: 0 2px 8px rgba(0,0,0,0.35) !important;",
          "}}",
          "#gsk-scan > div:first-child {{ min-width: max-content !important; }}",
          ".w-min {{ width: auto !important; }}",
          ".whitespace-nowrap {{ white-space: nowrap !important; }}"
        ].join("\\n");
        frameDocument.head.appendChild(style);

        var promptInjectionTab = frameDocument.querySelector("[data-tab-target='Prompt_Injection']");
        if (promptInjectionTab && promptInjectionTab.parentElement) {{
          promptInjectionTab.parentElement.classList.add("giskard-sticky-tabs");
        }}

        translateGiskardFrame(frameDocument);
        updateParentGiskardSummary(frameDocument);
      }} catch (error) {{
        console.warn("Giskard 결과 화면 보강을 적용하지 못했습니다.", error);
      }}
    }}

    var giskardResultFrame = document.getElementById("giskard-result-frame");
    if (giskardResultFrame) {{
      giskardResultFrame.addEventListener("load", enhanceGiskardFrame);
    }}
  </script>
</body>
</html>
"""

    with open(complete_report_file, "w", encoding="utf-8") as report_fp:
        report_fp.write(report_html)

    print(f"[OK] 실행 완료 HTML 보고서 저장 완료: {complete_report_file}")
