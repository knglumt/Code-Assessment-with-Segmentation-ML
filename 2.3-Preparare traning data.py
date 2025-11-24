import sqlite3
import pandas as pd
from google.colab import drive
import numpy as np

DB_PATH = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_DATASET_20251001.db'
TABLE_NAME = 'dataset'
CSV_OUTPUT_PATH = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_TRAINING_SET_20251123.csv'

COLUMNS_TO_DISCARD = [
    'Ref_AST_Graph', 'Student_AST_Graph', 'Ref_CFG_Graph', 'Student_CFG_Graph',
    'Ref_DDG_Graph', 'Student_DDG_Graph', 'Ref_AST_Embedding', 'Ref_CFG_Embedding',
    'Ref_DDG_Embedding', 'Student_AST_Embedding', 'Student_CFG_Embedding',
    'Student_DDG_Embedding'
]

def calculate_relative_error(df, columns_to_discard):
    """
    Compute relative error safely:
      - If ref > 0 → |value - ref| / ref
      - If ref == 0 → ALWAYS return 0
      - If any math error → return 0
      - Remove constant calculated columns
    """

    ref_columns = [
        col for col in df.columns
        if col.startswith('Ref_') and col not in columns_to_discard
    ]

    final_calculated_data = {}

    print(f"Found {len(ref_columns)} reference columns to process.")

    for ref_col in ref_columns:
        original_col = ref_col.replace('Ref_', '')

        if original_col not in df.columns or original_col in columns_to_discard:
            continue

             df[original_col] = pd.to_numeric(df[original_col], errors='coerce')
        df[ref_col] = pd.to_numeric(df[ref_col], errors='coerce')

        value = df[original_col]
        ref = df[ref_col]

        raw_error = np.where(
            ref > 0,
            np.abs(value - ref) / ref,
            0.0
        )

        safe_error = np.where(~np.isfinite(raw_error), 0.0, raw_error)

        calculated_col_name = f'F_{original_col}'
        col_values = pd.Series(safe_error)

        if col_values.nunique(dropna=True) <= 1:
            print(f"Discarding constant column: {calculated_col_name}")
            continue

        final_calculated_data[calculated_col_name] = safe_error

    calculated_pairs = set(ref_columns + [c.replace("Ref_", "") for c in ref_columns])

    other_columns = [
        col for col in df.columns
        if col not in calculated_pairs and col not in columns_to_discard
    ] + ['Ref_File', 'Ref_Score']

    print(f"Adding {len(other_columns)} non-calculated columns.")

    df_calculated = pd.DataFrame(final_calculated_data)
    df_final = pd.concat([df[other_columns], df_calculated], axis=1)

    return df_final


# ========== MAIN PROCESS ==========
try:
    print("Mounting Google Drive…")
    drive.mount('/content/drive')

    print(f"\nConnecting to database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    sql_query = f"SELECT * FROM {TABLE_NAME}"
    df = pd.read_sql_query(sql_query, conn)
    print(f"Loaded {len(df)} rows from '{TABLE_NAME}'")

    df_result = calculate_relative_error(df, COLUMNS_TO_DISCARD)

    print(f"\nSaving final dataset to CSV: {CSV_OUTPUT_PATH}")
    df_result.to_csv(CSV_OUTPUT_PATH, index=False)

    print("\n--- Final Processed Dataset Saved ---")
    print(f"Rows saved: {len(df_result)}")
    print(f"Columns saved: {len(df_result.columns)}")

except sqlite3.OperationalError as e:
    print("\n--- ERROR: Database/Table Not Found ---")
    print(f"Details: {e}")

except Exception as e:
    print("\n--- Unexpected Error ---")
    print(f"Details: {e}")

finally:
    if 'conn' in locals() and conn:
        conn.close()
        print("\nDatabase connection closed.")
