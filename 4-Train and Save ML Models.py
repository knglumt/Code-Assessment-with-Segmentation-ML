import os
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import spearmanr

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, make_scorer
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
output_dir = "/content/drive/MyDrive/Colab Notebooks/FULL/results"
model_dir = os.path.join(output_dir, "models")
csv_path = "/content/drive/MyDrive/Colab Notebooks/FULL/TRAINING_FULL_20260514.csv"

# One full run (nested CV + final models) is done for each value in this list.
# Models are saved with the value in the file name, e.g. RandomForestClassifier_best_18.joblib
REFERENCE_SCORES = [2, 3, 4, 5, 6, 7, 8, 9]

feature_columns = [
    'CFG_GraphletSampling_Similarity', 'AST_GraphletSampling_Similarity',
    'CFG_NeighborhoodHash_Similarity', 'CFG_Propagation_Similarity',
    'CFG_Embedding_Cosine_Distance', 'AST_PyramidMatch_Similarity',
    'DDG_GraphletSampling_Similarity', 'DDG_Propagation_Similarity',
    'DDG_Embedding_Cosine_Distance', 'F_Operands_Operators',
    'CFG_Embedding_Euclidean_Distance', 'DDG_PyramidMatch_Similarity',
    'AST_Embedding_Euclidean_Distance', 'AST_Embedding_Cosine_Distance',
    'AST_NeighborhoodHash_Similarity', 'DDG_NeighborhoodHash_Similarity',
    'DDG_Embedding_Euclidean_Distance', 'CFG_GED', 'CFG_ShortestPath_Similarity',
    'CFG_PyramidMatch_Similarity', 'F_DDG_Var_Count', 'AST_Propagation_Similarity',
    'CFG_WeisfeilerLehmanOA_Similarity', 'AST_GED'
]

id_columns = ['Exam_Name', 'Student_ID', 'Question_ID', 'Segment_ID', 'Ref_File', 'Ref_Score']
target_column = 'Student_Score'


# ----------------------------------------------------------------------------
# XGBoost wrapper: handles score classes that are missing from a training fold
# (XGBoost requires labels 0..k-1). It encodes/decodes labels internally, so it
# can be used and saved like any other sklearn classifier.
#
# __getstate__/__setstate__ store the booster in XGBoost's JSON format, so the
# saved .joblib files can be loaded with a different xgboost version
# (avoids "XGBoostError: input stream corrupted").
# NOTE: this class must be defined (same name) wherever joblib.load is called.
# ----------------------------------------------------------------------------
class XGBClassifier_(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, random_state=42, n_jobs=-1
        )
        self.model_.fit(X, self.le_.transform(y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.model_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_

    # ---- version-proof pickling ----
    def __getstate__(self):
        state = self.__dict__.copy()
        if "model_" in state:
            m = state.pop("model_")
            state["_xgb_params"] = m.get_params()
            state["_xgb_json"] = bytes(m.get_booster().save_raw(raw_format="json"))
        return state

    def __setstate__(self, state):
        xgb_json = state.pop("_xgb_json", None)
        xgb_params = state.pop("_xgb_params", None)
        self.__dict__.update(state)
        if xgb_json is not None:
            m = XGBClassifier(**xgb_params)
            m.load_model(bytearray(xgb_json))
            self.model_ = m


# ----------------------------------------------------------------------------
# MODELS + GRIDS
# ----------------------------------------------------------------------------
# key -> (estimator, grid, file-name prefix, needs scaling)
models_param_grid = {
    "LogisticRegression": (
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "solver": ["liblinear", "lbfgs"]},
        "LogisticRegression", True
    ),
    "DecisionTree": (
        DecisionTreeClassifier(class_weight='balanced', random_state=42),
        {"max_depth": [None, 5, 10, 20, 50], "min_samples_split": [2, 5, 10]},  # 1 is invalid
        "DecisionTreeClassifier", False
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        {"n_estimators": [10, 30, 50, 100, 200, 300], "max_depth": [None, 5, 10, 20, 50]},
        "ExtraTreesClassifier", False
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        {"n_estimators": [50, 100, 200, 300], "max_depth": [None, 5, 10, 20, 50]},
        "RandomForestClassifier", False
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=42),
        {"n_estimators": [50, 100, 200, 300, 400, 500], "learning_rate": [0.1, 0.3, 0.5, 1.0, 1.5]},
        "AdaBoostClassifier", False
    ),
    "kNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]},
        "KNeighborsClassifier", True
    ),
    "XGBoost": (
        XGBClassifier_(),
        {"n_estimators": [10, 30, 50, 100, 200, 300], "max_depth": [1, 3, 6, 10],
         "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15]},
        "XGBClassifier", False
    ),
}


def build(estimator, grid, scaled):
    """Scaled models become Pipeline(scaler -> model) so the scaler is saved with the model
    and is fitted only on the training part of every CV split (no leakage)."""
    if scaled:
        return (
            Pipeline([("scaler", MinMaxScaler()), ("model", clone(estimator))]),
            {f"model__{k}": v for k, v in grid.items()},
        )
    return clone(estimator), grid


def final_step(est):
    return est.steps[-1][1] if isinstance(est, Pipeline) else est


# ----------------------------------------------------------------------------
# ONE FULL RUN FOR A SINGLE REF_SCORE
# ----------------------------------------------------------------------------
def run(reference_score):
    print(f"\n################ REFERENCE_SCORE = {reference_score} ################")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(model_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df = df.query(
        "Ref_Score == @reference_score and 0 <= Student_Score <= @reference_score "
        "and violation_flag == 0 and skip_flag == 0"
    )
    print(f"Filtered dataset size: {len(df)} rows")
    if df.empty:
        print("No rows for this REFERENCE_SCORE, skipping.")
        return

    X_raw, y, ids = df[feature_columns], df[target_column], df[id_columns]
    f1_scorer = make_scorer(f1_score, average='weighted')

    # ------------------------------------------------------------------
    # 1) NESTED CV  (performance estimate, unchanged logic)
    # ------------------------------------------------------------------
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_results, final_predictions, feature_importances = [], [], []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_raw, y), 1):
        print(f"\n===== Fold {fold} =====")
        X_train, X_test = X_raw.iloc[train_idx], X_raw.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for model_name, (model, param_grid, _, scaled) in models_param_grid.items():
            print(f"\n→ Tuning {model_name}...")
            try:
                est, grid = build(model, param_grid, scaled)
                gs = GridSearchCV(est, grid, scoring=f1_scorer, cv=3, n_jobs=-1, verbose=0)
                gs.fit(X_train, y_train)
                best_model = gs.best_estimator_
                y_pred = best_model.predict(X_test)

                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                accuracy = accuracy_score(y_test, y_pred)
                spearman_corr, _ = spearmanr(y_test, y_pred) if len(set(y_pred)) > 1 else (np.nan, np.nan)
                spearman_corr = np.nan_to_num(spearman_corr)

                for params, mean, std in zip(gs.cv_results_["params"],
                                             gs.cv_results_["mean_test_score"],
                                             gs.cv_results_["std_test_score"]):
                    grid_results.append({
                        "Fold": fold, "Model": model_name, "Params": str(params),
                        "Mean_F1": mean, "Std_F1": std, "Best": params == gs.best_params_,
                        "REFERENCE_SCORE": reference_score
                    })

                grid_results.append({
                    "Fold": fold, "Model": model_name, "Params": str(gs.best_params_),
                    "Mean_F1": f1, "Std_F1": 0.0, "Best": True, "Spearman": spearman_corr,
                    "REFERENCE_SCORE": reference_score, "Source": "TEST_BEST_MODEL"
                })

                fi_model = final_step(best_model)
                if hasattr(fi_model, "feature_importances_"):
                    feature_importances.append(pd.DataFrame({
                        "Feature": feature_columns,
                        "Importance": fi_model.feature_importances_,
                        "Model": model_name, "Fold": fold,
                        "REFERENCE_SCORE": reference_score
                    }))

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
    grid_df.to_csv(f"{output_dir}/gridsearch_results_cv_{reference_score}_{timestamp}.csv", index=False)

    if final_predictions:
        pd.concat(final_predictions, ignore_index=True).to_csv(
            f"{output_dir}/gridsearch_predictions_cv_{reference_score}_{timestamp}.csv", index=False)

    if feature_importances:
        pd.concat(feature_importances, ignore_index=True).to_csv(
            f"{output_dir}/feature_importances_{reference_score}_{timestamp}.csv", index=False)

    cv_mean_f1 = {}
    if "Source" in grid_df.columns:
        summary_df = grid_df[grid_df["Source"] == "TEST_BEST_MODEL"].copy()
    else:
        summary_df = pd.DataFrame()

    if not summary_df.empty:
        summary = (
            summary_df.groupby("Model")[["Mean_F1", "Spearman"]]
            .agg(["mean", "std"]).reset_index()
            .sort_values(("Mean_F1", "mean"), ascending=False)
        )
        summary["REFERENCE_SCORE"] = reference_score
        summary.to_csv(f"{output_dir}/summary_{reference_score}_{timestamp}.csv", index=False)
        print("\n🏆 Average performance per model (F1 & Spearman):\n", summary)
        cv_mean_f1 = summary_df.groupby("Model")["Mean_F1"].mean().to_dict()
    else:
        print("\nNo TEST_BEST_MODEL rows found — summary not created.")

    # ------------------------------------------------------------------
    # 2) FINAL MODELS: tune on ALL data for this REF_SCORE, refit, save
    # ------------------------------------------------------------------
    print(f"\n===== Fitting final models on all {len(df)} rows =====")
    finals = {}
    for model_name, (model, param_grid, file_prefix, scaled) in models_param_grid.items():
        try:
            est, grid = build(model, param_grid, scaled)
            gs = GridSearchCV(est, grid, scoring=f1_scorer, cv=3, n_jobs=-1, verbose=0)
            gs.fit(X_raw, y)          # refit=True -> best_estimator_ is trained on all data
            finals[model_name] = (gs, file_prefix)
            print(f"{model_name}: best params {gs.best_params_} | inner CV F1={gs.best_score_:.3f}")
        except Exception as e:
            print(f"{model_name} final fit failed: {e}")

    if not finals:
        print("No final model could be trained.")
        return

    # best model = highest mean outer-CV F1 (honest estimate); fall back to inner CV score
    scored = {n: cv_mean_f1[n] for n in finals if n in cv_mean_f1}
    best_name = max(scored, key=scored.get) if scored else max(finals, key=lambda n: finals[n][0].best_score_)

    saved = []
    for model_name, (gs, file_prefix) in finals.items():
        is_best = model_name == best_name
        fname = f"{file_prefix}_best_{reference_score}.joblib" if is_best else f"{file_prefix}_{reference_score}.joblib"
        path = os.path.join(model_dir, fname)
        joblib.dump({
            "model": gs.best_estimator_,            # Pipeline (scaler+model) or plain estimator
            "features": feature_columns,
            "target": target_column,
            "reference_score": reference_score,
            "model_name": model_name,
            "is_best": is_best,
            "best_params": gs.best_params_,
            "inner_cv_f1": float(gs.best_score_),
            "outer_cv_f1_mean": float(cv_mean_f1[model_name]) if model_name in cv_mean_f1 else None,
            "n_train_rows": int(len(df)),
            "trained_at": timestamp,
            "versions": {
                "xgboost": xgboost.__version__,
                "scikit-learn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "joblib": joblib.__version__,
            },
        }, path)
        saved.append(fname)
        print(f"Saved {'(BEST) ' if is_best else ''}{path}")

    with open(os.path.join(model_dir, f"models_index_{reference_score}.json"), "w") as f:
        json.dump({"best_model": best_name, "files": saved, "outer_cv_f1_mean": cv_mean_f1}, f, indent=2)

    print(f"\nREFERENCE_SCORE={reference_score} finished. Best model: {best_name}")


for ref in REFERENCE_SCORES:
    run(ref)

print("\nFull grid search and model saving completed successfully.")
