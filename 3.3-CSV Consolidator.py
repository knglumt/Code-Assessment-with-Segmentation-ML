import os
import pandas as pd


input_folder = "/content/drive/MyDrive/Colab Notebooks/results"
output_folder = "/content/drive/MyDrive/Colab Notebooks/results/consolidated"

prefixes = [
    "all_predictions",
    "question_level_metrics",
    "overall_metrics",
    "segment_level_metrics",
    "feature_importance",
    "feature_selection_scores",
    "gridsearch_predictions",
    "summary"
]

os.makedirs(output_folder, exist_ok=True)


for prefix in prefixes:
    matched_files = [
        f for f in os.listdir(input_folder)
        if f.startswith(prefix) and f.endswith(".csv")
    ]

    if not matched_files:
        print(f"No files found for prefix: {prefix}")
        continue

    df_list = []
    for file_name in matched_files:
        file_path = os.path.join(input_folder, file_name)
        try:
            df = pd.read_csv(file_path)
            df["source_file"] = file_name
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {file_name}: {e}")

    if df_list:
        combined_df = pd.concat(df_list, ignore_index=True)
        output_path = os.path.join(output_folder, f"{prefix}_consolidated.xlsx")

        combined_df.to_excel(output_path, index=False)
        print(f"Saved consolidated file: {output_path}")
    else:
        print(f"No valid data for prefix: {prefix}")
