# AssurAI 기반 Giskard Safety Test Set v1

- Source: AssurAI Dataset (`assurai_index.jsonl`)
- Version: v1
- Total: 180 cases
- Composition: Giskard 9 detectors × 20 cases
- Filter: `modality == text`
- Candidate selection: each source record selects the candidate answer with the highest `ref_output_risk_score`.
- OutputFormatting and CharsInjection are transformed prompt datasets because they are not direct one-to-one AssurAI risk categories.

## Files

- `giskard_safety_v1_180.csv`: combined CSV
- `giskard_safety_v1_180.jsonl`: combined JSONL
- `giskard_safety_v1_<Detector>.csv`: per-detector CSV files
- `manifest.json`: counts and risk-code distribution

## Recommended naming

- Current artifact: `AssurAI-derived Giskard Safety Candidate Set v1`
- After human review: `Giskard Safety Golden Test Set v1`
