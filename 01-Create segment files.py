import os
import re

def split_and_clean_code_file(file_path, output_folder_path):
    with open(file_path, 'r', encoding="utf-8") as file:
        content = file.read()

    # Detect refcode file
    is_refcode_file = 'refcode' in os.path.basename(file_path).lower()

    # Find all assessment comments with their positions
    assessment_pattern = r'/\*\* ASSESSMENT.*?\*/'
    assessments = list(re.finditer(assessment_pattern, content, flags=re.DOTALL))

    segments = []
    current_pos = 0

    # Handle all assessments and the code around them
    for i, assessment in enumerate(assessments):
        segment_number = i + 1

        # Get any code before the first assessment
        if i == 0 and current_pos < assessment.start():
            code_before = content[current_pos:assessment.start()].strip()
            if code_before:
                # This becomes part of the first segment's code
                segments.append((segment_number, assessment.group(0), code_before))

        # Get code after this assessment
        start_pos = assessment.end()
        if i < len(assessments) - 1:
            end_pos = assessments[i+1].start()
        else:
            end_pos = len(content)

        student_code = content[start_pos:end_pos].strip()

        # For first segment, append to existing code if we had code before
        if i == 0 and segments and segments[0][0] == segment_number:
            if student_code:
                # Combine with any code before the assessment
                segments[0] = (segment_number, segments[0][1],
                              segments[0][2] + "\n" + student_code if segments[0][2] else student_code)
        elif student_code:
            segments.append((segment_number, assessment.group(0), student_code))

        current_pos = end_pos

    # Handle case where there are no assessments at all
    if not assessments and content.strip():
        segments.append((1, None, content.strip()))

    # Create output files for each segment
    for segment_number, assessment, code in segments:
        # Skip empty segments
        if not code.strip():
            continue

        segment_folder_path = os.path.join(output_folder_path, f'segment_{segment_number}')
        os.makedirs(segment_folder_path, exist_ok=True)

        base_filename = os.path.splitext(os.path.basename(file_path))[0]
        output_file_path = os.path.join(segment_folder_path, f'{base_filename}_segment_{segment_number}.txt')

        with open(output_file_path, 'w', encoding="utf-8") as output_file:
            if is_refcode_file and assessment:
                output_file.write(assessment + "\n" + code)
            else:
                output_file.write(code)

def process_code_files(question_folder_path):
    for filename in os.listdir(question_folder_path):
        if filename.endswith(('.txt', '.java', '.cpp')):
            file_path = os.path.join(question_folder_path, filename)
            split_and_clean_code_file(file_path, question_folder_path)

def process_exam_folder(exam_folder_path):
    if not os.path.exists(exam_folder_path):
        print("Exam folder does not exist!")
        return

    question_folders = [f for f in os.listdir(exam_folder_path) if os.path.isdir(os.path.join(exam_folder_path, f))]

    if not question_folders:
        print("No question folders found inside the exam folder.")
        return

    for question_folder in question_folders:
        question_folder_path = os.path.join(exam_folder_path, question_folder)
        print(f"Processing question folder: {question_folder}")
        process_code_files(question_folder_path)

if __name__ == "__main__":
    current_dir = os.getcwd()
    exam_folder_name = input("Enter the exam folder name: ")
    exam_folder_path = os.path.join(current_dir, exam_folder_name)

    process_exam_folder(exam_folder_path)
    print("Processing completed!")
