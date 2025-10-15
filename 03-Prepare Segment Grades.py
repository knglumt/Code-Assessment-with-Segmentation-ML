import pandas as pd

# Read the CSV file (default delimiter is comma)
df = pd.read_csv('Reference_Grades_20250328_002500.csv')

df.columns = df.columns.str.strip()

# Check the columns to ensure they're correct
print("Columns in the CSV:", df.columns.tolist())

flattened_data = []

# Process each row of the CSV.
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

flat_df = pd.DataFrame(flattened_data)

flat_df.to_excel('Segment_Scores.xlsx', index=False)

print("Flattened data has been written to 'Segment_Scores.xlsx'")
