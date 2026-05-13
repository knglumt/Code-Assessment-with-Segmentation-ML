import os
import sqlite3
from datetime import datetime


def scan_folder_structure(main_folder_path, db_path):

    data = []

    # Check main folder
    if not os.path.isdir(main_folder_path):
        print(f"Error: Main folder not found at {main_folder_path}")
        return

    # Traverse folders
    for root, dirs, files in os.walk(main_folder_path):

        txt_files = [f for f in files if f.endswith(".txt")]

        for file_name in txt_files:

            file_path = os.path.join(root, file_name)

            try:
                with open(file_path, "r", encoding="utf-8") as file:

                    lines = file.readlines()
                    content = "".join(lines).lower()

                    # Skip flag
                    skip_flag = 1 if (
                        "// skip" in content or "//skip" in content
                    ) else 0

                    # Folder extraction
                    relative_path = os.path.relpath(root, main_folder_path)
                    path_parts = relative_path.split(os.sep)

                    parent_folder = (
                        path_parts[0]
                        if len(path_parts) > 0 else ""
                    )

                    folder = (
                        path_parts[1]
                        if len(path_parts) > 1 else ""
                    )

                    inside_assessment = False
                    segment = ""
                    segment_id = 0

                    found_any_assessment = False

                    # Process file line-by-line
                    for line in lines:

                        line_lower = line.lower()

                        # Start assessment block
                        if "assessment" in line_lower:

                            found_any_assessment = True

                            # Save unfinished previous block
                            if inside_assessment and segment.strip():

                                segment_id += 1

                                violation_flag = (
                                    1 if "@violation" in segment else 0
                                )

                                data.append([
                                    parent_folder,
                                    folder,
                                    file_name,
                                    segment_id,
                                    violation_flag,
                                    skip_flag
                                ])

                                segment = ""

                            inside_assessment = True

                        # Collect segment text
                        if inside_assessment:
                            segment += line_lower

                        # End assessment block
                        if inside_assessment and "*/" in line_lower:

                            segment_id += 1

                            violation_flag = (
                                1 if "@violation" in segment else 0
                            )

                            data.append([
                                parent_folder,
                                folder,
                                file_name,
                                segment_id,
                                violation_flag,
                                skip_flag
                            ])

                            inside_assessment = False
                            segment = ""

                    # Edge case:
                    # file ends while still inside assessment
                    if inside_assessment and segment.strip():

                        segment_id += 1

                        violation_flag = (
                            1 if "@violation" in segment else 0
                        )

                        data.append([
                            parent_folder,
                            folder,
                            file_name,
                            segment_id,
                            violation_flag,
                            skip_flag
                        ])

                    # IMPORTANT:
                    # If no assessment exists,
                    # still insert an empty record
                    if not found_any_assessment:

                        data.append([
                            parent_folder,
                            folder,
                            file_name,
                            0,
                            0,
                            skip_flag
                        ])

            except Exception as e:
                print(f"Error reading file {file_path}: {e}")

    # DATABASE SECTION
    with sqlite3.connect(db_path) as conn:

        cursor = conn.cursor()

        # Create table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS violations (
                parent_folder TEXT,
                folder TEXT,
                file_name TEXT,
                violation_segment_id INTEGER,
                violation_flag INTEGER,
                skip_flag INTEGER,
                created_at TEXT
            )
        """)

        # Check columns
        cursor.execute("PRAGMA table_info(violations)")
        existing_columns = [
            column[1]
            for column in cursor.fetchall()
        ]

        # Add created_at if missing
        if "created_at" not in existing_columns:

            cursor.execute("""
                ALTER TABLE violations
                ADD COLUMN created_at TEXT
            """)

        # Clear existing rows
        cursor.execute("DELETE FROM violations")

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        rows_to_insert = [
            row + [timestamp]
            for row in data
        ]

        # Insert data
        if rows_to_insert:

            cursor.executemany("""
                INSERT INTO violations (
                    parent_folder,
                    folder,
                    file_name,
                    violation_segment_id,
                    violation_flag,
                    skip_flag,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, rows_to_insert)

            conn.commit()

            print(
                f"Successfully inserted "
                f"{len(rows_to_insert)} records."
            )

        else:
            print(
                "No records found, "
                "but empty table created."
            )

    print(f"Database created/updated at: {db_path}")


# =========================
# Example Usage
# =========================

main_folder = input(
    "Please enter the path to the main folder: "
)

db_path = (
    "/content/drive/MyDrive/"
    "Colab Notebooks/"
    "Programming-Datasets/"
    "Programming/"
    "CAGE_DATASET_20261012.db"
)

scan_folder_structure(main_folder, db_path)
