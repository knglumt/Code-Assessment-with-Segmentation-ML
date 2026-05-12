import os
from datetime import datetime
import pandas as pd

# Get input CSV file path
input_csv = input("Enter input CSV file path: ").strip()

# Read the CSV file
df = pd.read_csv(input_csv)

# Clean column names
df.columns = df.columns.str.strip()

# Check the columns
print("Columns in the CSV:", df.columns.tolist())

flattened_data = []

# Process each row of the CSV
for idx, row in df.iterrows():
    exam_name = row['ExamName']
    student_id = row['StudentID']
    question_id = row['QuestionID']

    segments = str(row['QuestionScores']).split()

    for seg_index, score in enumerate(segments, start=1):
        flattened_data.append({
            'Exam Name': exam_name,
            'Student ID': student_id,
            'Question ID': question_id,
            'Segment ID': seg_index,
            'Segment Score': score
        })

# Create dataframe
flat_df = pd.DataFrame(flattened_data)

# Generate output file path in same folder as input CSV
input_folder = os.path.dirname(input_csv)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output_file = os.path.join(
    input_folder,
    f"Segment_Scores_{timestamp}.xlsx"
)

# Save Excel file
flat_df.to_excel(output_file, index=False)

print(f"Flattened data has been written to:\n{output_file}")
