import os
import pandas as pd
from datetime import datetime

# Consolidate reference grades in a file by reading them from the exam folders created by the instructors
def process_grade_files(input_folder):
    result_data = []

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.startswith("Grades") and file.endswith(".csv"):
                exam_name = os.path.basename(root)
                file_path = os.path.join(root, file)

                df = pd.read_csv(file_path)

                for index, row in df.iterrows():
                    student_id = row['Student ID']

                    for col in df.columns:
                        if col.startswith('Q') and 'Score' not in col:
                            question_id = col
                            question_score = row[question_id]
                            question_scores = (
                                row[question_id + ' Scores']
                                if question_id + ' Scores' in df.columns
                                else None
                            )

                            result_data.append({
                                'ExamName': exam_name,
                                'StudentID': student_id,
                                'QuestionID': question_id,
                                'QuestionScore': question_score,
                                'QuestionScores': question_scores
                            })

    result_df = pd.DataFrame(result_data)

    # Save output CSV inside the input folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(
        input_folder,
        f"Reference_Grades_{timestamp}.csv"
    )

    result_df.to_csv(output_file, index=False)

    return output_file


input_folder = input("The root folder: ")
saved_file = process_grade_files(input_folder)

print(f"Saved to: {saved_file}")
