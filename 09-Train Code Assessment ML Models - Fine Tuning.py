import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, make_scorer
)
from scipy.stats import spearmanr
from datetime import datetime
import warnings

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

warnings.filterwarnings("ignore")


output_dir = "/content/drive/MyDrive/Colab Notebooks/results"
csv_path = "/content/drive/MyDrive/Colab Notebooks/exams/CAGE_TRAINING_SET.csv"

REFERENCE_SCORE = 18


df = pd.read_csv(csv_path)
df = df.query(
    "Ref_Score == @REFERENCE_SCORE and 0 <= Student_Score <= @REFERENCE_SCORE and violation_flag == 0 and skip_flag == 0"
)
print(f"Filtered dataset size: {len(df)} rows")

feature_columns = [
    'CFG_GraphletSampling_Similarity','AST_GraphletSampling_Similarity',
    'CFG_NeighborhoodHash_Similarity','CFG_Propagation_Similarity',
    'CFG_Embedding_Cosine_Distance','AST_PyramidMatch_Similarity',
    'DDG_GraphletSampling_Similarity','DDG_Propagation_Similarity',
    'DDG_Embedding_Cosine_Distance','F_Operands_Operators',
    'CFG_Embedding_Euclidean_Distance','DDG_PyramidMatch_Similarity',
    'AST_Embedding_Euclidean_Distance','AST_Embedding_Cosine_Distance',
    'AST_NeighborhoodHash_Similarity','DDG_NeighborhoodHash_Similarity',
    'DDG_Embedding_Euclidean_Distance','CFG_GED','CFG_ShortestPath_Similarity',
    'CFG_PyramidMatch_Similarity','F_DDG_Var_Count','AST_Propagation_Similarity',
    'CFG_WeisfeilerLehmanOA_Similarity','AST_GED'
]

id_columns = ['Exam_Name','Student_ID','Question_ID','Segment_ID','Ref_File','Ref_Score']
target_column = 'Student_Score'

X_raw, y, ids = df[feature_columns], df[target_column], df[id_columns]


models_param_grid = {
    "LogisticRegression": (
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "solver": ["liblinear","lbfgs"]}
    ),
    "DecisionTree": (
        DecisionTreeClassifier(class_weight='balanced', random_state=42),
        {"max_depth": [None, 5, 10, 20, 50], "min_samples_split": [1,2,5,10]}
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        {"n_estimators": [10, 30, 50, 100, 200, 300], "max_depth": [None, 5, 10, 20, 50]}
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        {"n_estimators": [50, 100, 200, 300], "max_depth": [None, 5, 10, 20, 50]}
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=42),
        {"n_estimators": [50, 100, 200, 300, 400, 500], "learning_rate": [0.1,0.3,0.5,1.0,1.5]}
    ),
    "kNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [3,5,7,9,11], "weights": ["uniform","distance"]}
    ),
    "XGBoost": (
        XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False, n_jobs=-1),
        {"n_estimators": [10, 30, 50, 100, 200, 300], "max_depth": [1,3,6,10], "learning_rate": [0.01,0.03,0.05,0.1,0.15]}
    )
}

'''
# ADDED PART OF GRIDSEARCH AFTER THE FIRST ITERATION
models_param_grid = {
    "DecisionTree": (
        DecisionTreeClassifier(class_weight='balanced', random_state=42),
        {"max_depth": [None], "min_samples_split": [1, 2]}
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        {"n_estimators": [50, 30, 10], "max_depth": [10]}
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=42),
        {"n_estimators": [300, 400, 500], "learning_rate": [0.5, 0.3, 0.1]}
    ),
    "kNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [7, 9, 11], "weights": ["uniform"]}
    ),
    "XGBoost": (
        XGBClassifier(random_state=42, eval_metric="logloss", use_label_encoder=False, n_jobs=-1),
        {"n_estimators": [50, 30, 10], "max_depth": [3,1], "learning_rate": [0.05,0.03,0.01]}
    )
}'''


outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

grid_results = []
final_predictions = []
feature_importances = []

for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_raw, y), 1):
    print(f"\n===== Fold {fold} =====")
    X_train_raw, X_test_raw = X_raw.iloc[train_idx], X_raw.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    for model_name, (model, param_grid) in models_param_grid.items():
        print(f"\n→ Tuning {model_name}...")

        if isinstance(model, (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, XGBClassifier, LGBMClassifier)):
            X_train, X_test = X_train_raw.copy(), X_test_raw.copy()
        else:
            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_train_raw)
            X_test = scaler.transform(X_test_raw)

        try:
            gs = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring=make_scorer(f1_score, average='weighted'),
                cv=3,
                n_jobs=-1,
                verbose=0
            )
            gs.fit(X_train, y_train)
            best_model = gs.best_estimator_

            y_pred = best_model.predict(X_test)

            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            accuracy = accuracy_score(y_test, y_pred)
            spearman_corr, _ = spearmanr(y_test, y_pred) if len(set(y_pred)) > 1 else (np.nan, np.nan)
            spearman_corr = np.nan_to_num(spearman_corr)


            for params, mean, std in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"], gs.cv_results_["std_test_score"]):
                grid_results.append({
                    "Fold": fold,
                    "Model": model_name,
                    "Params": str(params),
                    "Mean_F1": mean,
                    "Std_F1": std,
                    "Best": params == gs.best_params_,
                    "REFERENCE_SCORE": REFERENCE_SCORE
                })


            grid_results.append({
                "Fold": fold,
                "Model": model_name,
                "Params": str(gs.best_params_),
                "Mean_F1": f1,
                "Std_F1": 0.0,
                "Best": True,
                "Spearman": spearman_corr,
                "REFERENCE_SCORE": REFERENCE_SCORE,
                "Source": "TEST_BEST_MODEL"
            })


            if hasattr(best_model, "feature_importances_"):
                imp = pd.DataFrame({
                    "Feature": feature_columns,
                    "Importance": best_model.feature_importances_,
                    "Model": model_name,
                    "Fold": fold,
                    "REFERENCE_SCORE": REFERENCE_SCORE
                })
                feature_importances.append(imp)


            test_ids = ids.iloc[test_idx].copy()
            test_ids["Fold"] = fold
            test_ids["Model"] = model_name
            test_ids["True_Grade"] = y_test.values
            test_ids["Predicted_Grade"] = y_pred
            test_ids["F1"] = f1
            test_ids["Precision"] = precision
            test_ids["Recall"] = recall
            test_ids["Accuracy"] = accuracy
            test_ids["Spearman"] = spearman_corr
            final_predictions.append(test_ids)

            print(f"Best params: {gs.best_params_} | F1={f1:.3f}, Spearman={spearman_corr:.3f}")

        except Exception as e:
            print(f"{model_name} failed on fold {fold}: {e}")
            continue


grid_df = pd.DataFrame(grid_results)
grid_df.to_csv(f"{output_dir}/gridsearch_results_cv_{REFERENCE_SCORE}_{timestamp}.csv", index=False)

pred_df = pd.concat(final_predictions, ignore_index=True)
pred_df.to_csv(f"{output_dir}/gridsearch_predictions_cv_{REFERENCE_SCORE}_{timestamp}.csv", index=False)

if feature_importances:
    feature_imp_df = pd.concat(feature_importances, ignore_index=True)
    feature_imp_df.to_csv(f"{output_dir}/feature_importances_{REFERENCE_SCORE}_{timestamp}.csv", index=False)


summary_df = grid_df[grid_df.get("Source") == "TEST_BEST_MODEL"].copy()
if not summary_df.empty:
    summary = (
        summary_df.groupby("Model")[["Mean_F1", "Spearman"]]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(("Mean_F1", "mean"), ascending=False)
    )
    summary["REFERENCE_SCORE"] = REFERENCE_SCORE
    summary.to_csv(f"{output_dir}/summary_{REFERENCE_SCORE}_{timestamp}.csv", index=False)
    print("\n🏆 Average performance per model (F1 & Spearman):\n", summary)
else:
    print("\n No TEST_BEST_MODEL rows found — summary not created.")

print("\n Full grid search completed successfully with REFERENCE_SCORE tagging and corrected Spearman correlation handling!")
