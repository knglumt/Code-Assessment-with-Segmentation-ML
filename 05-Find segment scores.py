import pandas as pd
import sqlite3
import os

db_path = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_DATASET_20251000.db'
excel_path = '/content/drive/MyDrive/Colab Notebooks/exams/Segment_Scores.xlsx'
table_name = 'segment_scores'

if not os.path.exists(db_path):
    print(f"Database file not found at {db_path}")
elif not os.path.exists(excel_path):
    print(f"Excel file not found at {excel_path}")
else:
    try:
        # Read the Excel file into a pandas DataFrame
        df_scores = pd.read_excel(excel_path)

        # Connect to the SQLite database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Create the table in the database
        # Assuming the column names in the Excel file will be used as table column names
        # You might need to adjust this part based on the actual column names and data types
        columns = ", ".join([f'"{col}"' for col in df_scores.columns])
        create_table_query = f'CREATE TABLE IF NOT EXISTS {table_name} ({columns})'
        cursor.execute(create_table_query)

        # Insert data from the DataFrame into the table
        df_scores.to_sql(table_name, conn, if_exists='replace', index=False)

        conn.commit()
        conn.close()

        print(f"Successfully created table '{table_name}' and inserted data from '{excel_path}' into '{db_path}'.")

    except Exception as e:
        print(f"Error processing the request: {e}")
