"""Bandingkan data latih v1 dengan batch baru pada fitur model."""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features.preprocess import SELECTED_FEATURES


def main() -> None:
    data = Path("data/processed")
    reference = pd.read_parquet(data / "train.parquet", columns=SELECTED_FEATURES)
    current = pd.read_parquet(data / "batch_new.parquet", columns=SELECTED_FEATURES)
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference, current_data=current
    )
    output = Path("reports")
    output.mkdir(exist_ok=True)
    snapshot.save_html(str(output / "drift_report.html"))
    snapshot.save_json(str(output / "drift_report.json"))
    print(f"Selesai: {len(reference)} baris referensi, {len(current)} baris baru.")


if __name__ == "__main__":
    main()
