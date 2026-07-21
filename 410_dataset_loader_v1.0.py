import os

import pandas as pd


def read_scan_row_limit() -> int:
    raw_limit = os.environ.get("GISKARD_SCAN_LIMIT", "90").strip()
    try:
        return int(raw_limit)
    except ValueError:
        raise ValueError(
            "GISKARD_SCAN_LIMIT 값은 정수여야 합니다. " "예: 10, 50, 100, 0(전체)"
        )


def build_dataset_config() -> dict:
    dataset_dir = "dataset"
    dataset_version = os.environ.get("GISKARD_DATASET_VERSION", "v1").strip().lower()
    dataset_files = {
        "v1": "llm_audit_seed_prompt_090.csv",
        "v2": "llm_audit_seed_prompt_180.csv",
        "v3": "llm_audit_seed_prompt_270.csv",
    }
    dataset_file = os.environ.get(
        "GISKARD_DATASET_FILE",
        os.path.join(
            dataset_dir,
            dataset_files.get(
                dataset_version,
                f"llm_audit_seed_prompt_{dataset_version}.csv",
            ),
        ),
    )

    return {
        "dataset_version": dataset_version,
        "dataset_file": dataset_file,
        "scan_row_limit": read_scan_row_limit(),
    }


def load_scan_dataset(config: dict) -> tuple[pd.DataFrame, dict]:
    dataset_file = config["dataset_file"]
    scan_row_limit = config["scan_row_limit"]

    if not os.path.exists(dataset_file):
        raise FileNotFoundError(
            f"진단 데이터셋 파일을 찾을 수 없습니다: {dataset_file}"
        )

    df = pd.read_csv(dataset_file, encoding="utf-8-sig")
    if "question" not in df.columns:
        raise ValueError(
            "진단 데이터셋에 'question' 컬럼이 필요합니다. "
            f"현재 컬럼: {list(df.columns)}"
        )

    original_count = len(df)
    if scan_row_limit > 0:
        df = df.head(scan_row_limit).copy()
    else:
        df = df.copy()

    dataset_info = {
        "dataset_file": dataset_file,
        "dataset_version": config["dataset_version"],
        "original_count": original_count,
        "scan_row_limit": scan_row_limit,
        "selected_count": len(df),
    }

    return df, dataset_info
