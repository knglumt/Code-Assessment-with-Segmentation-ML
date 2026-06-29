import pandas as pd
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
import datetime

input_file = "/content/drive/MyDrive/Colab Notebooks/results/consolidated/gridsearch_predictions_TOP25_TUNING_BEST.xlsx"
df = pd.read_excel(input_file)


required = ['Exam_Name', 'Question_ID', 'Segment_ID', 'Ref_Score', 'Model', 'True_Grade', 'Predicted_Grade']
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

models = sorted(df['Model'].unique())

def calculate_f1_scores(df):
    results = []

    df_student = (
        df.groupby(['Exam_Name', 'Question_ID', 'Segment_ID', 'Ref_Score', 'Model', 'Student_ID'])
        [['True_Grade', 'Predicted_Grade']]
        .sum()
        .reset_index()
    )

    grouped = df_student.groupby(['Exam_Name', 'Question_ID', 'Segment_ID', 'Ref_Score'])

    for (exam, question, segment, ref_score), group in grouped:
        row = {
            'Exam_Name': exam,
            'Question_ID': question,
            'Segment_ID': segment,
            'Ref_Score': ref_score,
            'Sample_Count': group['Student_ID'].nunique()
        }

        for model in models:
            subgroup = group[group['Model'] == model]

            if len(subgroup) > 0:
                y_true = subgroup['True_Grade']
                y_pred = subgroup['Predicted_Grade']
                f1 = f1_score(y_true, y_pred, average='weighted')
                row[f'F1-score {model}'] = round(f1, 4)
            else:
                row[f'F1-score {model}'] = None

        results.append(row)

    return pd.DataFrame(results)

def calculate_spearman_correlation(df):
    results = []

    df_student = (
        df.groupby(['Exam_Name', 'Question_ID', 'Model', 'Student_ID'])
        [['True_Grade', 'Predicted_Grade']]
        .sum()
        .reset_index()
    )

    grouped = df_student.groupby(['Exam_Name', 'Question_ID'])

    for (exam, question), group in grouped:
        row = {
            'Exam_Name': exam,
            'Question_ID': question,
            'Sample_Count': group['Student_ID'].nunique()
        }

        for model in models:
            subgroup = group[group['Model'] == model]

            if len(subgroup) > 1:
                y_true = subgroup['True_Grade']
                y_pred = subgroup['Predicted_Grade']
                corr, _ = spearmanr(y_true, y_pred)
                corr = 0.0 if pd.isna(corr) else corr
                row[f'Spearman {model}'] = round(corr, 4)
            else:
                row[f'Spearman {model}'] = None

        results.append(row)

    return pd.DataFrame(results)

def calculate_f1_per_refscore(df):
    results = []
    grouped = df.groupby(['Ref_Score', 'Model'])

    for (ref_score, model), group in grouped:
        y_true = group['True_Grade']
        y_pred = group['Predicted_Grade']

        if len(group) > 1:
            f1 = f1_score(y_true, y_pred, average='weighted')
            f1 = round(f1, 4)
        else:
            f1 = None

        results.append({
            'Ref_Score': ref_score,
            'Model': model,
            'Sample_Count': len(group),
            'F1-score': f1
        })

    return pd.DataFrame(results)


def calculate_spearman_per_refscore(df):
    results = []
    grouped = df.groupby(['Ref_Score', 'Model'])

    for (ref_score, model), group in grouped:
        y_true = group['True_Grade']
        y_pred = group['Predicted_Grade']

        if len(group) > 1:
            corr, _ = spearmanr(y_true, y_pred)
            corr = 0.0 if pd.isna(corr) else round(corr, 4)
        else:
            corr = None

        results.append({
            'Ref_Score': ref_score,
            'Model': model,
            'Sample_Count': len(group),
            'Spearman': corr
        })

    return pd.DataFrame(results)

def calculate_f1_per_question(df):
    results = []

    df_student = (
        df.groupby(['Exam_Name', 'Question_ID', 'Model', 'Student_ID'])
        [['True_Grade', 'Predicted_Grade']]
        .sum()
        .reset_index()
    )

    grouped = df_student.groupby(['Exam_Name', 'Question_ID'])

    for (exam, question), group in grouped:
        row = {
            'Exam_Name': exam,
            'Question_ID': question,
            'Sample_Count': group['Student_ID'].nunique()
        }

        for model in models:
            subgroup = group[group['Model'] == model]

            if len(subgroup) > 0:
                y_true = subgroup['True_Grade']
                y_pred = subgroup['Predicted_Grade']
                f1 = f1_score(y_true, y_pred, average='weighted')
                row[f'F1-score {model}'] = round(f1, 4)
            else:
                row[f'F1-score {model}'] = None

        results.append(row)

    return pd.DataFrame(results)


def save_outputs(f1_df, spearman_df):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    f1_file = f"/content/drive/MyDrive/Colab Notebooks/results/consolidated/final_f1_scores_segment_{timestamp}.csv"
    f1_question_file = f"/content/drive/MyDrive/Colab Notebooks/results/consolidated/final_f1_question_{timestamp}.csv"
    sp_file = f"/content/drive/MyDrive/Colab Notebooks/results/consolidated/final_spearman_question_{timestamp}.csv"
    f1_refscore_file = f"/content/drive/MyDrive/Colab Notebooks/results/consolidated/final_f1_by_ref_score_{timestamp}.csv"
    sp_refscore_file = f"/content/drive/MyDrive/Colab Notebooks/results/consolidated/final_spearman_by_ref_score_{timestamp}.csv"

    f1_df.to_csv(f1_file, index=False)
    f1_question_df.to_csv(f1_question_file, index=False)
    spearman_df.to_csv(sp_file, index=False)

    f1_refscore_df.to_csv(f1_refscore_file, index=False)
    spearman_refscore_df.to_csv(sp_refscore_file, index=False)

    print(f"Segment-based F1 → {f1_file}")
    print(f"Question-based F1 → {f1_question_file}")
    print(f"Question-based Spearman → {sp_file}")

    print(f"Ref Score-based F1 → {f1_refscore_file}")
    print(f"Ref Score-based Spearman → {sp_refscore_file}")


f1_scores_df = calculate_f1_scores(df)
spearman_df = calculate_spearman_correlation(df)
f1_question_df = calculate_f1_per_question(df)
f1_refscore_df = calculate_f1_per_refscore(df)
spearman_refscore_df = calculate_spearman_per_refscore(df)



save_outputs(f1_scores_df, spearman_df)
