import sqlite3
import pandas as pd
from google.colab import drive
import numpy as np

DB_PATH = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_DATASET_20251001.db'
TABLE_NAME = 'dataset'
CSV_OUTPUT_PATH = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_TRAINING_SET.csv'

COLUMNS_TO_DISCARD = [
    'Ref_AST_Graph', 'Student_AST_Graph', 'Ref_CFG_Graph', 'Student_CFG_Graph',
    'Ref_DDG_Graph', 'Student_DDG_Graph', 'Ref_AST_Embedding', 'Ref_CFG_Embedding',
    'Ref_DDG_Embedding', 'Student_AST_Embedding', 'Student_CFG_Embedding',
    'Student_DDG_Embedding'
]

def calculate_relative_error(df, columns_to_discard):
    """
    Applies the formula |Value - Ref_Value| / Ref_Value,
    handles division by zero, and discards constant calculated columns.
    """

    ref_columns = [col for col in df.columns if col.startswith('Ref_') and col not in columns_to_discard]
    final_calculated_data = {}

    print(f"Found {len(ref_columns)} relevant reference columns to process.")

    for ref_col in ref_columns:
        original_col = ref_col.replace('Ref_', '')

        if original_col in df.columns and original_col not in columns_to_discard:

            df[original_col] = pd.to_numeric(df[original_col], errors='coerce')
            df[ref_col] = pd.to_numeric(df[ref_col], errors='coerce')

            calculated_col_name = f'F_{original_col}'

            is_ref_zero = (df[ref_col] == 0)

            standard_error = df[original_col] - df[ref_col] / df[ref_col]

            calculated_values = np.where(
                is_ref_zero,
                0.0,
                standard_error
            )

            calculated_series = pd.Series(calculated_values)

            calculated_series = pd.Series(calculated_values)

            non_nan_values = pd.unique(calculated_series.dropna())
            if len(non_nan_values) <= 1 and (non_nan_values[0] == -1 if len(non_nan_values) else False):
                print(f"Discarding calculated column '{calculated_col_name}' because all values are identical or -1: {non_nan_values}")
            else:
                final_calculated_data[calculated_col_name] = calculated_values

    calculated_pairs = set(ref_columns) | set(r.replace('Ref_', '') for r in ref_columns)

    other_columns = [
        col for col in df.columns
        if col not in calculated_pairs and
          col not in columns_to_discard
    ] + ['Ref_File', 'Ref_Score']


    print(f"Adding {len(other_columns)} non-calculated, non-discarded columns.")

    df_calculated = pd.DataFrame(final_calculated_data)
    df_final = pd.concat([df[other_columns], df_calculated], axis=1)

    return df_final


try:
    print("Attempting to mount Google Drive...")
    drive.mount('/content/drive')

    print(f"\nConnecting to database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    sql_query = f"SELECT * FROM {TABLE_NAME}"
    df = pd.read_sql_query(sql_query, conn)
    print(f"\nSuccessfully read data from table '{TABLE_NAME}'. Rows: {len(df)}")

    df_result = calculate_relative_error(df, COLUMNS_TO_DISCARD)

    print(f"\nSaving final dataset to CSV at: {CSV_OUTPUT_PATH}")
    df_result.to_csv(CSV_OUTPUT_PATH, index=False)

    print("--- Final Processed Dataset Saved ---")
    print(f"Total rows saved: {len(df_result)}")
    print(f"Total columns saved: {len(df_result.columns)}")
    print(f"File successfully written to Google Drive.")

except sqlite3.OperationalError as e:
    print(f"\n--- ERROR: Database or Table Not Found ---")
    print(f"Error details: {e}")
    print(f"Ensure the path '{DB_PATH}' is correct and the TABLE_NAME is correct.")

except Exception as e:
    print(f"\n--- An unexpected error occurred ---")
    print(f"Error details: {e}")

finally:
    if 'conn' in locals() and conn:
        conn.close()
        print("\nDatabase connection closed.")
