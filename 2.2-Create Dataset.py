import pandas as pd
import sqlite3
import os

db_path = '/content/drive/MyDrive/Colab Notebooks/Programming-Datasets/Programming/CAGE_DATASET_20261012.db'
table_name = 'dataset'

if not os.path.exists(db_path):
    print(f"Database file not found at {db_path}")
else:
    try:
        # Connect to the SQLite database
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Drop the dataset table if it exists
        cursor.execute(f"DROP TABLE IF EXISTS {table_name}")

        # Construct the SQL query to join the tables and include all original columns plus Ref_Score
        query = """
        SELECT
            cm.*, -- Include all columns from code_metrics
            ss."Segment Score" AS Student_Score,
            COALESCE(v.violation_flag, 0) AS violation_flag,  -- 0 when no violation record exists
            COALESCE(v.skip_flag, 0) AS skip_flag,            -- 0 when no violation record exists
            ss_ref."Segment Score" AS Ref_Score
        FROM
            code_metrics cm
        LEFT JOIN                                             -- Changed: INNER → LEFT JOIN
            violations v ON
                cm.Exam_Name = v.parent_folder AND
                cm.Question_ID = v.folder AND
                cm.Ref_File = v.file_name AND
                REPLACE(cm.Segment_ID, 'segment_', '') = CAST(v.violation_segment_id AS TEXT)
        JOIN
            segment_scores ss ON
                cm.Exam_Name = ss."Exam Name" AND
                cm.Student_ID = ss."Student ID" AND
                cm.Question_ID = ss."Question ID" AND
                REPLACE(cm.Segment_ID, 'segment_', '') = CAST(ss."Segment ID" AS TEXT)
        LEFT JOIN
            segment_scores ss_ref ON
                cm.Exam_Name = ss_ref."Exam Name" AND
                SUBSTR(cm.Ref_File, 1, INSTR(cm.Ref_File, '_segment_') - 1) = ss_ref."Student ID" AND
                cm.Question_ID = ss_ref."Question ID" AND
                REPLACE(cm.Segment_ID, 'segment_', '') = CAST(ss_ref."Segment ID" AS TEXT)
        """

        # Read the data from the joined tables into a pandas DataFrame
        df_joined = pd.read_sql_query(query, conn)

        # Write the DataFrame to the new table in the database
        df_joined.to_sql(table_name, conn, if_exists='replace', index=False)

        # Close the database connection
        conn.commit()
        conn.close()

        print(f"Successfully dropped existing '{table_name}' table (if it existed), created the new table, and inserted data with Ref_Score from the join query into '{db_path}'.")
        display(df_joined.head()) # Display the head of the created table for verification

    except Exception as e:
        print(f"Error executing the join query and inserting data: {e}")
