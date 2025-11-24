import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
from datetime import datetime
import warnings

from sklearn.feature_selection import SelectKBest, f_classif, chi2, mutual_info_classif

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

output_dir = "/content/drive/MyDrive/Colab Notebooks/results"
csv_path = "/content/drive/MyDrive/Colab Notebooks/exams/CAGE_TRAINING_SET.csv"
df = pd.read_csv(csv_path)

# --- Data Filtering ---
REFERENCE_SCORE = 18

df = df[df["Ref_Score"] == REFERENCE_SCORE].reset_index(drop=True)
df = df[df["Student_Score"] <= REFERENCE_SCORE].reset_index(drop=True)
df = df[df["Student_Score"] >= 0].reset_index(drop=True)
df = df[df["violation_flag"] == 0].reset_index(drop=True)
df = df[df["skip_flag"] == 0].reset_index(drop=True)

print(f"Filtered dataset size: {len(df)} rows")
'''
#ALL
feature_columns = [
     'AST_GED', 'AST_Embedding_Cosine_Distance', 'AST_Embedding_Euclidean_Distance', 'CFG_GED',
     'CFG_Embedding_Cosine_Distance', 'CFG_Embedding_Euclidean_Distance', 'DDG_GED',
     'DDG_Embedding_Cosine_Distance', 'DDG_Embedding_Euclidean_Distance', 'AST_VertexHistogram_Similarity',
     'AST_WeisfeilerLehmanOA_Similarity',
     'AST_NeighborhoodHash_Similarity', 'AST_Propagation_Similarity',
     'AST_GraphletSampling_Similarity', 'AST_PyramidMatch_Similarity', 'CFG_VertexHistogram_Similarity',
     'CFG_WeisfeilerLehmanOA_Similarity',
     'CFG_NeighborhoodHash_Similarity', 'CFG_Propagation_Similarity', 'CFG_ShortestPath_Similarity',
     'CFG_GraphletSampling_Similarity', 'CFG_PyramidMatch_Similarity', 'DDG_VertexHistogram_Similarity',
     'DDG_WeisfeilerLehmanOA_Similarity',
     'DDG_NeighborhoodHash_Similarity', 'DDG_Propagation_Similarity', 'DDG_ShortestPath_Similarity',
     'DDG_GraphletSampling_Similarity', 'DDG_PyramidMatch_Similarity', 'F_ELOC', 'F_CC', 'F_LLOC', 'F_Operands_Operators', 'F_AST_Tree_Depth',
     'F_AST_Tree_Width', 'F_AST_Node_Count', 'F_AST_Edge_Count', 'F_CFG_Tree_Depth', 'F_CFG_Tree_Width',
     'F_CFG_Node_Count', 'F_CFG_Edge_Count', 'F_DDG_Tree_Depth', 'F_DDG_Tree_Width', 'F_DDG_Node_Count',
     'F_DDG_Edge_Count', 'F_DDG_Var_Count'
]
'''
'''# BEST TOP 25
feature_columns = [
    'CFG_GraphletSampling_Similarity',
    'AST_GraphletSampling_Similarity',
    'CFG_NeighborhoodHash_Similarity',
    'CFG_Propagation_Similarity',
    'CFG_Embedding_Cosine_Distance',
    'AST_PyramidMatch_Similarity',
    'DDG_GraphletSampling_Similarity',
    'DDG_Propagation_Similarity',
    'DDG_Embedding_Cosine_Distance',
    'F_Operands_Operators',
    'CFG_Embedding_Euclidean_Distance',
    'DDG_PyramidMatch_Similarity',
    'AST_Embedding_Euclidean_Distance',
    'AST_Embedding_Cosine_Distance',
    'AST_NeighborhoodHash_Similarity',
    'DDG_NeighborhoodHash_Similarity',
    'DDG_Embedding_Euclidean_Distance',
    'CFG_GED',
    'CFG_ShortestPath_Similarity',
    'CFG_PyramidMatch_Similarity',
    'F_DDG_Var_Count',
    'AST_Propagation_Similarity',
    'CFG_WeisfeilerLehmanOA_Similarity',
    'AST_GED'
]'''

# BEST TOP 10 EACH
feature_columns = [
    'DDG_GraphletSampling_Similarity',
    'CFG_GraphletSampling_Similarity',
    'DDG_VertexHistogram_Similarity',
    'DDG_PyramidMatch_Similarity',
    'F_CFG_Tree_Width',
    'DDG_NeighborhoodHash_Similarity',
    'CFG_Embedding_Euclidean_Distance',
    'DDG_Propagation_Similarity',
    'AST_WeisfeilerLehmanOA_Similarity',
    'CFG_VertexHistogram_Similarity',
    'AST_Embedding_Euclidean_Distance',
    'AST_PyramidMatch_Similarity',
    'F_Operands_Operators',
    'AST_GraphletSampling_Similarity',
    'DDG_Embedding_Cosine_Distance',
    'F_DDG_Var_Count',
    'AST_NeighborhoodHash_Similarity',
    'AST_Embedding_Cosine_Distance',
    'CFG_Embedding_Cosine_Distance',
    'CFG_PyramidMatch_Similarity',
    'CFG_ShortestPath_Similarity',
    'CFG_NeighborhoodHash_Similarity',
    'CFG_Propagation_Similarity',
    'DDG_Embedding_Euclidean_Distance'
]




target_column = 'Student_Score'
id_columns = ['Exam_Name', 'Student_ID', 'Question_ID', 'Segment_ID', 'Ref_File', 'Ref_Score']


scaler = MinMaxScaler()
df[feature_columns] = scaler.fit_transform(df[feature_columns])

X = df[feature_columns]
y = df[target_column]
ids = df[id_columns]

feature_selection_methods = {
    'f_classif': f_classif,
    'chi2': chi2,
    'mutual_info_classif': mutual_info_classif
}
feature_selection_results = []

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'ExtraTrees': ExtraTreesClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'SVM': SVC(kernel='rbf', random_state=42, class_weight='balanced', probability=True),
    'kNN': KNeighborsClassifier(n_neighbors=5),
    'NaiveBayes': GaussianNB(),
    'DecisionTree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'GradientBoosting': GradientBoostingClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42),
    #'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss', objective='multi:softmax'),
    'LightGBM': LGBMClassifier(random_state=42, class_weight='balanced')
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_predictions = []
feature_importance_list = []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
    print(f"Starting fold {fold} for CV and Feature Selection...")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    test_ids = ids.iloc[test_idx].copy()

    for fs_name, fs_func in feature_selection_methods.items():
        if fs_name in ['f_classif', 'chi2']:
            scores, p_values = fs_func(X_train, y_train)
        else:
            scores = fs_func(X_train, y_train, random_state=42)
            p_values = [np.nan] * len(scores)

        fs_df = pd.DataFrame({
            'Feature': feature_columns,
            'Fold': fold,
            'FS_Method': fs_name,
            'Score': scores,
            'P_Value': p_values,
            'Ref_Score': REFERENCE_SCORE
        })
        feature_selection_results.append(fs_df)


    fold_pred = test_ids.copy()
    fold_pred['Grade'] = y_test.values
    fold_pred['Fold'] = fold

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fold_pred[model_name] = y_pred

        importance_df = pd.DataFrame({
            'Feature': feature_columns,
            'Fold': fold,
            'Model': model_name,
            'Ref_Score': REFERENCE_SCORE
        })

        if hasattr(model, 'feature_importances_'):
            importance_df['Importance'] = model.feature_importances_
            importance_df['Importance_Type'] = 'feature_importances_'
            feature_importance_list.append(importance_df)

        elif hasattr(model, 'coef_'):
            if len(model.classes_) > 2:
                importance_values = np.mean(np.abs(model.coef_), axis=0)
            else:
                importance_values = np.abs(model.coef_[0])

            importance_df['Importance'] = importance_values
            importance_df['Importance_Type'] = 'coef_'
            feature_importance_list.append(importance_df)

    fold_predictions.append(fold_pred)
    print(f"Completed fold {fold}.")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

if feature_selection_results:
    all_fs_results = pd.concat(feature_selection_results)
    all_fs_results = all_fs_results[['Ref_Score', 'Fold', 'FS_Method', 'Feature', 'Score', 'P_Value']]
    all_fs_results.to_csv(f"{output_dir}/feature_selection_scores_cv_{timestamp}.csv", index=False)
    print("\nFeature selection scores saved!")

all_predictions = pd.concat(fold_predictions)
all_predictions.to_csv(f"{output_dir}/all_predictions_cv_{timestamp}.csv", index=False)

if feature_importance_list:
    all_feature_importance = pd.concat(feature_importance_list)
    all_feature_importance = all_feature_importance[['Ref_Score', 'Fold', 'Model', 'Feature', 'Importance', 'Importance_Type']]
    all_feature_importance.to_csv(f"{output_dir}/feature_importance_cv_{timestamp}.csv", index=False)
    print("Feature importance saved with Ref_Score and Importance_Type!")

question_results = []
for (exam_name, question_id), group in all_predictions.groupby(['Exam_Name', 'Question_ID']):
    row = [exam_name, question_id]
    true_vals = group['Grade'].values

    for model_name in models.keys():
        pred_vals = group[model_name].values
        f1 = f1_score(true_vals, pred_vals, average='weighted')
        spearman_corr, _ = spearmanr(true_vals, pred_vals) if len(set(pred_vals)) > 1 else (np.nan, np.nan)
        row.extend([f1, spearman_corr])

    question_results.append(row)

question_results_df = pd.DataFrame(
    question_results,
    columns=['Exam_Name', 'Question_ID'] +
             [f'F1-score {model}' for model in models.keys()] +
             [f'Spearman Corr {model}' for model in models.keys()]
)
question_results_df.to_csv(f"{output_dir}/question_level_metrics_cv_{timestamp}.csv", index=False)

overall_results = []
true_vals = all_predictions['Grade'].values
for model_name in models.keys():
    pred_vals = all_predictions[model_name].values
    f1 = f1_score(true_vals, pred_vals, average='weighted')
    spearman_corr, _ = spearmanr(true_vals, pred_vals) if len(set(pred_vals)) > 1 else (np.nan, np.nan)
    overall_results.append([model_name, f1, spearman_corr])

overall_results_df = pd.DataFrame(
    overall_results,
    columns=['Model', 'Overall F1-score', 'Overall Spearman Corr']
)
overall_results_df.to_csv(f"{output_dir}/overall_metrics_cv_{timestamp}.csv", index=False)

segment_results = []
for (exam_name, question_id, segment_id, ref_score), group in all_predictions.groupby(['Exam_Name', 'Question_ID', 'Segment_ID', 'Ref_Score']):

    row = [exam_name, question_id, segment_id, ref_score]
    true_vals = group['Grade'].values

    for model_name in models.keys():
        pred_vals = group[model_name].values
        f1 = f1_score(true_vals, pred_vals, average='weighted')
        spearman_corr, _ = spearmanr(true_vals, pred_vals) if len(set(pred_vals)) > 1 else (np.nan, np.nan)
        row.extend([f1, spearman_corr])

    segment_results.append(row)

segment_results_df = pd.DataFrame(
    segment_results,
    columns=['Exam_Name', 'Question_ID', 'Segment_ID', 'Ref_Score'] +
             [f'F1-score {model}' for model in models.keys()] +
             [f'Spearman Corr {model}' for model in models.keys()]
)
segment_results_df.to_csv(f"{output_dir}/segment_level_metrics_cv_{timestamp}.csv", index=False)

print("\nAll results saved!")
