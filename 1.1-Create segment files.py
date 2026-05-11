import os
import re
from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".java", ".cpp"}


def clean_base_filename(file_path):
    base_filename = Path(file_path).stem
    base_filename = re.sub(r"_Q\d+$", "", base_filename, flags=re.IGNORECASE)
    return base_filename


def split_and_clean_code_file(file_path, output_folder_path):
    file_path = Path(file_path)
    output_folder_path = Path(output_folder_path)

    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()

    is_refcode_file = "refcode" in file_path.name.lower()

    assessment_pattern = r"/\*\*\s*ASSESSMENT\b.*?\*/"
    assessments = list(re.finditer(assessment_pattern, content, flags=re.DOTALL | re.IGNORECASE))

    segments = []

    if not assessments:
        if content.strip():
            segments.append((1, None, content.strip()))
    else:
        code_before_first_assessment = content[:assessments[0].start()].strip()

        for i, assessment in enumerate(assessments):
            segment_number = i + 1

            start_pos = assessment.end()

            if i < len(assessments) - 1:
                end_pos = assessments[i + 1].start()
            else:
                end_pos = len(content)

            code = content[start_pos:end_pos].strip()

            if i == 0 and code_before_first_assessment:
                code = code_before_first_assessment + "\n" + code if code else code_before_first_assessment

            if code.strip():
                segments.append((segment_number, assessment.group(0), code))

    clean_base_name = clean_base_filename(file_path)

    for segment_number, assessment, code in segments:
        segment_folder_path = output_folder_path / f"segment_{segment_number}"
        segment_folder_path.mkdir(parents=True, exist_ok=True)

        output_file_path = segment_folder_path / f"{clean_base_name}_segment_{segment_number}.txt"

        with open(output_file_path, "w", encoding="utf-8") as output_file:
            if is_refcode_file and assessment:
                output_file.write(assessment + "\n" + code)
            else:
                output_file.write(code)


def should_process_file(file_path):
    file_path = Path(file_path)

    if not file_path.is_file():
        return False

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return False

    # Avoid reprocessing generated segment files
    if re.search(r"_segment_\d+", file_path.stem, flags=re.IGNORECASE):
        return False

    return True


def process_code_files(question_folder_path):
    question_folder_path = Path(question_folder_path)

    for file_path in question_folder_path.iterdir():
        if should_process_file(file_path):
            split_and_clean_code_file(file_path, question_folder_path)


def process_exam_folder(exam_folder_path):
    exam_folder_path = Path(exam_folder_path)

    if not exam_folder_path.exists():
        print("Exam folder does not exist!")
        return

    question_folders = [
        folder for folder in exam_folder_path.iterdir()
        if folder.is_dir() and not folder.name.lower().startswith("segment_")
    ]

    if not question_folders:
        print("No question folders found inside the exam folder.")
        return

    for question_folder in question_folders:
        print(f"Processing question folder: {question_folder.name}")
        process_code_files(question_folder)


if __name__ == "__main__":
    current_dir = Path.cwd()
    exam_folder_name = input("Enter the exam folder name: ").strip()
    exam_folder_path = current_dir / exam_folder_name

    process_exam_folder(exam_folder_path)
    print("Processing completed!")
