"""Giskard scan completion notifications sent through SMTP."""

import os
import smtplib
import zipfile
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path


MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024


def _enabled() -> bool:
    return os.environ.get("EMAIL_NOTIFICATIONS_ENABLED", "false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _recipients() -> list[str]:
    return [address.strip() for address in os.environ.get("EMAIL_TO", "").split(",") if address.strip()]


def _required_settings() -> dict[str, str]:
    settings = {
        "host": os.environ.get("EMAIL_SMTP_HOST", "smtp.gmail.com"),
        "port": os.environ.get("EMAIL_SMTP_PORT", "587"),
        "username": os.environ.get("EMAIL_SMTP_USERNAME", ""),
        "password": os.environ.get("EMAIL_SMTP_APP_PASSWORD", ""),
        "from_address": os.environ.get("EMAIL_FROM", ""),
    }
    missing = [name for name in ("username", "password", "from_address") if not settings[name]]
    if not _recipients():
        missing.append("recipients")
    if missing:
        raise ValueError(f"메일 설정 누락: {', '.join(missing)}")
    return settings


def create_attachment_zip(*, output_dir: str, run_id: str, files: list[str], status: str) -> str | None:
    existing_files = [Path(file_path) for file_path in files if Path(file_path).is_file()]
    if not existing_files:
        return None

    archive_path = Path(output_dir) / f"400_run_scan_{status}_attachments_{run_id}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in existing_files:
            archive.write(file_path, arcname=file_path.name)
    return str(archive_path)


def send_notification(
    *,
    status: str,
    run_id: str,
    subject_detail: str,
    body_lines: list[str],
    output_dir: str,
    attachment_files: list[str],
) -> tuple[bool, str]:
    """Send an optional email; notification failures never raise into the scan."""
    if not _enabled():
        return False, "메일 알림이 비활성화되어 있습니다."

    try:
        settings = _required_settings()
        archive_path = create_attachment_zip(
            output_dir=output_dir,
            run_id=run_id,
            files=attachment_files,
            status=status,
        )
        if archive_path and os.path.getsize(archive_path) > MAX_ATTACHMENT_BYTES:
            raise ValueError("첨부 ZIP이 Gmail 25MB 한도를 초과했습니다.")

        message = EmailMessage()
        message["Subject"] = f"[Giskard] {status.upper()} - {subject_detail}"
        message["From"] = settings["from_address"]
        message["To"] = ", ".join(_recipients())
        message.set_content("\n".join(body_lines), charset="utf-8")

        if archive_path:
            with open(archive_path, "rb") as archive_file:
                message.add_attachment(
                    archive_file.read(),
                    maintype="application",
                    subtype="zip",
                    filename=os.path.basename(archive_path),
                )

        port = int(settings["port"])
        smtp_client = smtplib.SMTP_SSL if port == 465 else smtplib.SMTP
        with smtp_client(settings["host"], port, timeout=30) as smtp:
            smtp.ehlo()
            if port != 465:
                smtp.starttls()
                smtp.ehlo()
            smtp.login(settings["username"], settings["password"])
            smtp.send_message(message)
        return True, f"메일 전송 완료: {', '.join(_recipients())}"
    except Exception as error:
        return False, f"메일 전송 실패(진단 결과는 유지됨): {type(error).__name__}: {error}"


def success_body(*, target_model: str, evaluator_model: str, elapsed_seconds: float, issue_count: int, files: list[str]) -> list[str]:
    return [
        "Giskard 모델 진단이 정상 완료되었습니다.",
        f"완료 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"대상 모델: {target_model}",
        f"평가자 모델: {evaluator_model}",
        f"총 실행 시간: {elapsed_seconds:.1f}초",
        f"탐지 이슈 수: {issue_count}",
        "",
        "첨부 ZIP 포함 파일:",
        *[f"- {os.path.basename(file_path)}" for file_path in files],
    ]


def failure_body(*, error: Exception, files: list[str]) -> list[str]:
    return [
        "Giskard 모델 진단이 오류로 종료되었습니다.",
        f"오류 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"오류 타입: {type(error).__name__}",
        f"오류 내용: {error}",
        "",
        "첨부 ZIP에 포함된 생성 파일:",
        *[f"- {os.path.basename(file_path)}" for file_path in files if Path(file_path).is_file()],
    ]
