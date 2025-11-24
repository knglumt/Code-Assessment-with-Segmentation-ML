import os
import sqlite3
from datetime import datetime

def scan_folder_structure(main_folder_path, db_path):
    data = []

    if not os.path.isdir(main_folder_path):
        print(f"Error: Main folder not found at {main_folder_path}")
        return

    for parent_folder in os.listdir(main_folder_path):
        parent_folder_path = os.path.join(main_folder_path, parent_folder)
        if os.path.isdir(parent_folder_path):
            for folder in os.listdir(parent_folder_path):
                folder_path = os.path.join(parent_folder_path, folder)
                if os.path.isdir(folder_path):
                    for file_name in os.listdir(folder_path):
                        if file_name.endswith('.txt'):
                            file_path = os.path.join(folder_path, file_name)
                            try:
                                with open(file_path, 'r', encoding='utf-8') as file:
                                    lines = file.readlines()
                                    content = ''.join(lines).lower()

                                    skip_flag = 1 if ('// skip' in content ) or ('//skip' in content)  else 0

                                    inside_assessment = False
                                    segment = ""
                                    segment_id = 0

                                    for line in lines:
                                        line = line.lower()
                                        if "assessment" in line :
                                            if inside_assessment:
                                                segment_id += 1
                                                violation_flag = 1 if "@violation" in segment else 0
                                                data.append([
                                                    parent_folder, folder, file_name, segment_id, violation_flag, skip_flag
                                                ])
                                                segment = ""
                                            inside_assessment = True

                                        if inside_assessment:
                                            segment += line

                                        if "*/" in line and inside_assessment:
                                            segment_id += 1
                                            violation_flag = 1 if "@violation" in segment else 0
                                            data.append([
                                                parent_folder, folder, file_name, segment_id, violation_flag, skip_flag
                                            ])
                                            inside_assessment = False
                                            segment = ""

                                    # Edge case: file ends while inside an assessment block
                                    if inside_assessment:
                                        segment_id += 1
                                        violation_flag = 1 if "@violation" in segment else 0
                                        data.append([
                                            parent_folder, folder, file_name, segment_id, violation_flag, skip_flag
                                        ])
                            except Exception as e:
                                print(f"Error reading file {file_path}: {e}")


    # Write to SQLite database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS violations (
            parent_folder TEXT,
            folder TEXT,
            file_name TEXT,
            violation_segment_id INTEGER,
            violation_flag INTEGER,
            skip_flag INTEGER
        )
    ''')

    # Delete existing data from the violations table
    cursor.execute("DELETE FROM violations")

    if data:
        cursor.executemany('''
            INSERT INTO violations (parent_folder, folder, file_name, violation_segment_id, violation_flag, skip_flag)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', data)
        conn.commit()
        print(f"Successfully inserted {len(data)} records into the database.")
    else:
        print("No data found to insert into the database.")

    conn.close()
    print(f"Database created/updated at: {db_path}")


# Example usage:
main_folder = input("Please enter the path to the main folder: ")
db_path = '/content/drive/MyDrive/Colab Notebooks/exams/CAGE_DATASET_20250706.db'
scan_folder_structure(main_folder, db_path)
