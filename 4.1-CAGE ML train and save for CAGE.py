"""
Code-assessment model training

For every REFERENCE_SCORE:
  1) nested CV  -> honest performance estimate per model (+ dummy baseline)
  2) final fit  -> every model is tuned on ALL rows of that reference score
  3) save       -> atomic write, reload-and-compare verification, best model
                   promoted to <Prefix>_best_<ref>.joblib, stale "best" files archived
  4) index      -> models_index_<ref>.json
"""

import os
import re
import glob
import json
import shutil
import inspect
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import spearmanr, loguniform, uniform, randint

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    StratifiedKFold, StratifiedGroupKFold, GridSearchCV, RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler, StandardScaler, RobustScaler, QuantileTransformer, LabelEncoder
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, make_scorer
)
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier, BaggingClassifier,
    VotingClassifier, StackingClassifier, RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import (
    LogisticRegression, RidgeClassifier, SGDClassifier, Perceptron, Ridge,
)
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

try:                                    # deprecated in newer scikit-learn, skipped if gone
    from sklearn.linear_model import PassiveAggressiveClassifier
except ImportError:
    PassiveAggressiveClassifier = None
try:                                    # optional: pip install lightgbm
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
try:                                    # optional: pip install catboost
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
output_dir = "/content/drive/MyDrive/Colab Notebooks/CAGE-FULL/results2"
model_dir = os.path.join(output_dir, "models")
csv_path = "/content/drive/MyDrive/Colab Notebooks/CAGE-FULL/CAGE_TRAINING_FULL_20260514.csv"

# One full run (nested CV + final models) is done for each value in this list.
REFERENCE_SCORES = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18]

RANDOM_STATE = 42
OUTER_SPLITS = 5            # nested-CV outer folds (reduced automatically for tiny data)
INNER_SPLITS = 3            # hyperparameter-search folds
MIN_ROWS = 30               # reference scores with fewer usable rows are skipped

# None  -> same protocol as before (random stratified folds).
# "Student_ID" -> no student appears in both train and test folds (stricter, more honest
# if the model will be used on students it has never seen).
GROUP_COLUMN = None

# Which outer-CV metric chooses the "best" model: "f1" (weighted F1) or "spearman".
SELECTION_METRIC = "f1"

# Best model must beat the majority-class baseline by at least this much F1.
BASELINE_MARGIN = 0.02

# Rows where any feature equals -1 are cases where feature extraction failed
# (2.1 writes -1 for failures). They are reported; set True to drop them from training.
DROP_FAILED_FEATURE_ROWS = True

# True: besides the combined CSVs, write one predictions CSV per segment group
# (Exam_Name + Question_ID + Segment_ID) into segment_predictions_<ref>_<timestamp>/
SAVE_PER_SEGMENT_FILES = True

# None -> train every model in the zoo below (~30 algorithms: slow!).
# Or a list of names to train only those, e.g. ["RandomForest", "XGBoost", "LightGBM", "SVC_rbf"].
# Names = the keys of models_param_grid.
ENABLED_MODELS = None

# ---- hyperparameter search ----
# "auto":   exhaustive GridSearchCV when the space is finite and has <= n_iter candidates,
#           otherwise RandomizedSearchCV with n_iter sampled candidates.
# "random": always RandomizedSearchCV.
SEARCH_MODE = "auto"
N_ITER = 15                 # sampled candidates per model per search (more = better + slower)
# ~15 random samples cover the wide spaces about as well as a large fixed grid, and the
# total budget (~430 settings over all models) is close to v2's ~406.
N_ITER_PER_MODEL = {        # cheaper budgets for the slow models
    "Stacking": 5,
    "Voting": 8,
    "CatBoost": 10,
    "MLP": 10,
    "SVC_rbf": 12,
    "GradientBoosting": 10,
}
# Tune the scaler (MinMax / Standard / Robust / Quantile) for models that use one.
TUNE_SCALER = True

OVERWRITE = False           # False: skip reference scores already finished by this version
JOBLIB_COMPRESS = 3         # 0 = none; 3 keeps big forests small on Drive
PIPELINE_VERSION = 3

feature_columns = [
    'CFG_GraphletSampling_Similarity', 'AST_GraphletSampling_Similarity',
    'CFG_NeighborhoodHash_Similarity', 'CFG_Propagation_Similarity',
    'CFG_Embedding_Cosine_Distance',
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
segment_key = ['Exam_Name', 'Student_ID', 'Question_ID', 'Segment_ID', 'Ref_File']

f1_scorer = make_scorer(f1_score, average='weighted', zero_division=0)

VERSIONS = {
    "xgboost": xgboost.__version__,
    "scikit-learn": sklearn.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "joblib": joblib.__version__,
}


def _fill_missing_init_params(obj):
    """When an older pickle (fewer hyperparameters) is loaded into a newer wrapper class,
    give the new hyperparameters their defaults so get_params()/clone() keep working."""
    for k, p in inspect.signature(type(obj).__init__).parameters.items():
        if k != "self" and k not in obj.__dict__:
            setattr(obj, k, p.default)


# ----------------------------------------------------------------------------
# XGBoost wrapper: handles score classes that are missing from a training fold
# (XGBoost requires labels 0..k-1). Pickles the booster as JSON so saved files
# survive xgboost upgrades. This class must be defined (same name) wherever
# joblib.load is called.
# ----------------------------------------------------------------------------
class XGBClassifier_(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.1,
                 subsample=1.0, colsample_bytree=1.0, min_child_weight=1.0,
                 gamma=0.0, reg_alpha=0.0, reg_lambda=1.0, class_weight=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.class_weight = class_weight

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        # n_jobs=1: the search already parallelises across candidates
        self.model_ = XGBClassifier(
            n_estimators=int(self.n_estimators), max_depth=int(self.max_depth),
            learning_rate=float(self.learning_rate), subsample=float(self.subsample),
            colsample_bytree=float(self.colsample_bytree),
            min_child_weight=float(self.min_child_weight), gamma=float(self.gamma),
            reg_alpha=float(self.reg_alpha), reg_lambda=float(self.reg_lambda),
            random_state=RANDOM_STATE, n_jobs=1
        )
        sw = compute_sample_weight("balanced", y) if self.class_weight == "balanced" else None
        self.model_.fit(X, self.le_.transform(y), sample_weight=sw)
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.model_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_

    def __getstate__(self):
        state = self.__dict__.copy()
        if "model_" in state:
            m = state.pop("model_")
            state["_xgb_params"] = m.get_params()
            state["_xgb_json"] = bytes(m.get_booster().save_raw(raw_format="json"))
        return state

    def __setstate__(self, state):
        state = dict(state)
        xgb_json = state.pop("_xgb_json", None)
        xgb_params = state.pop("_xgb_params", None)
        self.__dict__.update(state)
        _fill_missing_init_params(self)
        if xgb_json is not None:
            m = XGBClassifier(**xgb_params)
            m.load_model(bytearray(xgb_json))
            self.model_ = m


# ----------------------------------------------------------------------------
# Ordinal-aware wrapper: scores are ordered (0..Ref_Score), so a regressor whose
# output is snapped to the nearest valid score is a natural extra family. It
# usually helps Spearman. Needs this class defined when loading its .joblib.
# ----------------------------------------------------------------------------
class RoundedRegressor(BaseEstimator, ClassifierMixin):
    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.regressor_ = clone(self.regressor).fit(X, np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        p = np.clip(self.regressor_.predict(X), self.classes_[0], self.classes_[-1])
        return self.classes_[np.abs(p[:, None] - self.classes_[None, :]).argmin(axis=1)]

    @property
    def feature_importances_(self):          # AttributeError (-> hasattr False) if absent
        return self.regressor_.feature_importances_

    @property
    def coef_(self):
        return self.regressor_.coef_


# ----------------------------------------------------------------------------
# CatBoost wrapper: CatBoost's multiclass predict() returns shape (n, 1) and it
# cannot cope with score classes missing from a fold, so labels are encoded and
# predictions flattened. Needs this class defined when loading its .joblib.
# ----------------------------------------------------------------------------
class CatBoostClassifier_(BaseEstimator, ClassifierMixin):
    def __init__(self, iterations=200, depth=6, learning_rate=0.1, l2_leaf_reg=3.0,
                 random_strength=1.0, bagging_temperature=1.0, auto_class_weights="Balanced"):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.auto_class_weights = auto_class_weights

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.model_ = CatBoostClassifier(
            iterations=int(self.iterations), depth=int(self.depth),
            learning_rate=float(self.learning_rate), l2_leaf_reg=float(self.l2_leaf_reg),
            random_strength=float(self.random_strength),
            bagging_temperature=float(self.bagging_temperature),
            loss_function="MultiClass" if len(self.classes_) > 2 else "Logloss",
            auto_class_weights=self.auto_class_weights, random_seed=RANDOM_STATE,
            thread_count=1, verbose=0, allow_writing_files=False,
        )
        self.model_.fit(X, self.le_.transform(y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(np.asarray(self.model_.predict(X)).ravel().astype(int))

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.get_feature_importance()

    def __setstate__(self, state):
        self.__dict__.update(state)
        _fill_missing_init_params(self)


# ----------------------------------------------------------------------------
# MODELS + SEARCH SPACES
# ----------------------------------------------------------------------------
# key -> (estimator, search space, file-name prefix, scaling)
#   scaling: True  -> a scaler step, tuned over SCALER_OPTIONS when TUNE_SCALER
#            "minmax" -> fixed MinMaxScaler (BernoulliNB thresholds assume [0, 1])
#            False -> no scaler (trees)
# A search space is a dict (or list of dicts) of lists and/or scipy distributions.
# Tree ensembles use n_jobs=1 because the search (n_jobs=-1) already uses all cores.
CW = [None, "balanced"]
TREE_DEPTH = [None, 3, 5, 8, 12, 16, 20, 30]
MAX_FEAT = ["sqrt", "log2", None, 0.3, 0.5, 0.7]


def scaler_options():
    return [MinMaxScaler(), StandardScaler(), RobustScaler(),
            QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                random_state=RANDOM_STATE)]


models_param_grid = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        # liblinear is OvR-only and recent scikit-learn rejects it for >2 score classes
        [{"C": loguniform(1e-4, 1e4), "solver": ["lbfgs", "newton-cg"], "class_weight": CW},
         {"C": loguniform(1e-4, 1e4), "solver": ["saga"], "penalty": ["elasticnet"],
          "l1_ratio": uniform(0, 1), "class_weight": CW}],
        "LogisticRegression", True
    ),
    "DecisionTree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": TREE_DEPTH, "min_samples_split": randint(2, 31),
         "min_samples_leaf": randint(1, 21), "criterion": ["gini", "entropy"],
         "max_features": [None, "sqrt", "log2", 0.5], "ccp_alpha": [0.0, 1e-4, 1e-3, 5e-3, 1e-2],
         "class_weight": CW},
        "DecisionTreeClassifier", False
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [100, 200, 300, 500], "max_depth": TREE_DEPTH,
         "min_samples_split": randint(2, 21), "min_samples_leaf": randint(1, 11),
         "max_features": MAX_FEAT, "criterion": ["gini", "entropy"],
         "bootstrap": [False, True], "class_weight": [None, "balanced", "balanced_subsample"]},
        "ExtraTreesClassifier", False
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [100, 200, 300, 500], "max_depth": TREE_DEPTH,
         "min_samples_split": randint(2, 21), "min_samples_leaf": randint(1, 11),
         "max_features": MAX_FEAT, "criterion": ["gini", "entropy"],
         "bootstrap": [True, False], "class_weight": [None, "balanced", "balanced_subsample"]},
        "RandomForestClassifier", False
    ),
    "AdaBoost": (
        AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                           random_state=RANDOM_STATE),
        {"n_estimators": [50, 100, 200, 300, 500], "learning_rate": loguniform(0.01, 2.0),
         "estimator__max_depth": [1, 2, 3, 4, 6], "estimator__class_weight": CW},
        "AdaBoostClassifier", False
    ),
    "kNN": (
        KNeighborsClassifier(),
        {"n_neighbors": randint(1, 41), "weights": ["uniform", "distance"], "p": [1, 2]},
        "KNeighborsClassifier", True
    ),
    "XGBoost": (
        XGBClassifier_(),
        {"n_estimators": [50, 100, 200, 300, 500], "max_depth": randint(2, 11),
         "learning_rate": loguniform(0.005, 0.3), "subsample": uniform(0.5, 0.5),
         "colsample_bytree": uniform(0.4, 0.6), "min_child_weight": [0.5, 1, 3, 5, 10],
         "gamma": [0, 0.1, 0.5, 1, 5], "reg_alpha": [0, 1e-3, 1e-2, 0.1, 1],
         "reg_lambda": [0.1, 1, 5, 10], "class_weight": CW},
        "XGBClassifier", False
    ),
}


def _ensemble_members():
    """Fresh, cheap base learners shared by the Voting and Stacking ensembles."""
    return [
        ("lr", LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                      random_state=RANDOM_STATE, n_jobs=1)),
        ("et", ExtraTreesClassifier(n_estimators=100, class_weight='balanced',
                                    random_state=RANDOM_STATE, n_jobs=1)),
        ("knn", KNeighborsClassifier(n_neighbors=7)),
        ("gnb", GaussianNB()),
    ]


ENSEMBLE_MEMBER_SPACE = {
    "lr__C": loguniform(1e-2, 1e2),
    "rf__max_depth": [None, 10, 20],
    "rf__min_samples_leaf": [1, 2, 5],
    "et__max_depth": [None, 10, 20],
    "knn__n_neighbors": [5, 7, 11, 15, 21],
    "knn__weights": ["uniform", "distance"],
}

models_param_grid.update({
    # --- linear / margin-based ---
    "RidgeClassifier": (
        RidgeClassifier(random_state=RANDOM_STATE),
        {"alpha": loguniform(1e-3, 1e3), "class_weight": CW},
        "RidgeClassifier", True
    ),
    "SGD": (
        SGDClassifier(max_iter=3000, tol=1e-3, random_state=RANDOM_STATE),
        {"loss": ["modified_huber", "log_loss", "hinge"], "alpha": loguniform(1e-6, 1e-1),
         "penalty": ["l2", "l1", "elasticnet"], "l1_ratio": uniform(0, 1), "class_weight": CW},
        "SGDClassifier", True
    ),
    "Perceptron": (
        Perceptron(max_iter=3000, tol=1e-3, random_state=RANDOM_STATE),
        {"alpha": loguniform(1e-6, 1e-2), "penalty": [None, "l2", "l1", "elasticnet"],
         "eta0": loguniform(1e-3, 1.0), "class_weight": CW},
        "Perceptron", True
    ),
    "LinearSVC": (
        LinearSVC(max_iter=10000, random_state=RANDOM_STATE),
        [{"C": loguniform(1e-3, 1e2), "penalty": ["l2"], "loss": ["squared_hinge", "hinge"],
          "class_weight": CW},
         {"C": loguniform(1e-3, 1e2), "penalty": ["l1"], "loss": ["squared_hinge"],
          "dual": [False], "class_weight": CW}],
        "LinearSVC", True
    ),
    "SVC_rbf": (
        SVC(kernel="rbf", random_state=RANDOM_STATE),   # probability=False: much faster
        [{"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 10), "class_weight": CW},
         {"C": loguniform(1e-2, 1e3), "gamma": ["scale", "auto"], "class_weight": CW}],
        "SVC_rbf", True
    ),
    # --- discriminant analysis / naive Bayes / prototype ---
    "LDA": (
        LinearDiscriminantAnalysis(),
        [{"solver": ["svd"], "tol": [1e-6, 1e-4, 1e-2]},
         {"solver": ["lsqr", "eigen"], "shrinkage": [None, "auto"]},
         {"solver": ["lsqr", "eigen"], "shrinkage": uniform(0, 1)}],
        "LinearDiscriminantAnalysis", True
    ),
    "QDA": (
        QuadraticDiscriminantAnalysis(),
        # Newer scikit-learn: the default 'svd' solver needs more samples per class than features
        # (small score classes break it), so use 'eigen' + shrinkage. Older versions: reg_param.
        ([{"solver": ["eigen"], "shrinkage": ["auto"]},
          {"solver": ["eigen"], "shrinkage": uniform(0.01, 0.98)}]
         if "solver" in QuadraticDiscriminantAnalysis().get_params()
         else {"reg_param": uniform(0.001, 0.998)}),
        "QuadraticDiscriminantAnalysis", True
    ),
    "GaussianNB": (
        GaussianNB(),
        {"var_smoothing": loguniform(1e-12, 1e-1)},
        "GaussianNB", False
    ),
    "BernoulliNB": (
        BernoulliNB(),
        {"alpha": loguniform(1e-3, 10), "binarize": uniform(0.1, 0.8), "fit_prior": [True, False]},
        "BernoulliNB", "minmax"          # thresholds assume features in [0, 1]
    ),
    "NearestCentroid": (
        NearestCentroid(),
        {"shrink_threshold": [None, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
         "metric": ["euclidean", "manhattan"]},
        "NearestCentroid", True
    ),
    # --- trees / ensembles ---
    "ExtraTree": (
        ExtraTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": TREE_DEPTH, "min_samples_split": randint(2, 31),
         "min_samples_leaf": randint(1, 21), "criterion": ["gini", "entropy"],
         "max_features": [None, "sqrt", "log2", 0.5], "class_weight": CW},
        "ExtraTreeClassifier", False
    ),
    "Bagging": (
        BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                          random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [10, 30, 50, 100, 200, 300], "max_samples": uniform(0.3, 0.7),
         "max_features": uniform(0.3, 0.7), "bootstrap": [True, False],
         "bootstrap_features": [False, True], "estimator__max_depth": [None, 5, 10, 20],
         "estimator__class_weight": CW},
        "BaggingClassifier", False
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [50, 100, 200, 300, 500], "learning_rate": loguniform(0.01, 0.3),
         "max_depth": [2, 3, 4, 5, 6], "subsample": uniform(0.5, 0.5),
         "min_samples_leaf": randint(1, 21), "max_features": [None, "sqrt", 0.5]},
        "GradientBoostingClassifier", False
    ),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        {"max_iter": [100, 200, 300], "learning_rate": loguniform(0.02, 0.3),
         "max_depth": [None, 3, 5, 8], "max_leaf_nodes": [7, 15, 31, 63],
         "min_samples_leaf": [3, 5, 10, 20, 40], "l2_regularization": [0, 1e-3, 1e-2, 0.1, 1, 10],
         "class_weight": CW},
        "HistGradientBoostingClassifier", False
    ),
    # --- neural network ---
    "MLP": (
        MLPClassifier(max_iter=600, random_state=RANDOM_STATE),
        {"hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
         "activation": ["relu", "tanh"], "alpha": loguniform(1e-5, 1e-1),
         "learning_rate_init": loguniform(1e-4, 1e-2), "batch_size": [32, 64, 128, "auto"]},
        "MLPClassifier", True
    ),
    # --- ordinal: regress the score, snap to the nearest valid score ---
    "RoundedRidge": (
        RoundedRegressor(Ridge()),
        {"regressor__alpha": loguniform(1e-3, 1e3)},
        "RoundedRidge", True
    ),
    "RoundedRandomForest": (
        RoundedRegressor(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1)),
        {"regressor__n_estimators": [100, 200, 400], "regressor__max_depth": TREE_DEPTH,
         "regressor__min_samples_leaf": [1, 2, 5, 10], "regressor__max_features": [1.0, "sqrt", 0.3, 0.5]},
        "RoundedRandomForest", False
    ),
    "RoundedSVR": (
        RoundedRegressor(SVR()),
        [{"regressor__C": loguniform(1e-2, 1e3), "regressor__gamma": loguniform(1e-4, 10),
          "regressor__epsilon": [0.05, 0.1, 0.25, 0.5, 1.0]},
         {"regressor__C": loguniform(1e-2, 1e3), "regressor__gamma": ["scale", "auto"],
          "regressor__epsilon": [0.05, 0.1, 0.25, 0.5, 1.0]}],
        "RoundedSVR", True
    ),
    "RoundedHistGradientBoosting": (
        RoundedRegressor(HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        {"regressor__max_iter": [100, 200, 300], "regressor__learning_rate": loguniform(0.02, 0.3),
         "regressor__max_depth": [None, 3, 5, 8], "regressor__max_leaf_nodes": [7, 15, 31, 63],
         "regressor__min_samples_leaf": [3, 5, 10, 20, 40],
         "regressor__l2_regularization": [0, 1e-3, 1e-2, 0.1, 1, 10]},
        "RoundedHistGradientBoosting", False
    ),
    # --- ensembles of several algorithms (their members are tuned too) ---
    "Voting": (
        VotingClassifier(_ensemble_members(), n_jobs=1),
        {"voting": ["hard", "soft"], **ENSEMBLE_MEMBER_SPACE},
        "VotingClassifier", True
    ),
    "Stacking": (
        StackingClassifier(_ensemble_members(),
                           final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                           cv=3, n_jobs=1),
        {"passthrough": [False, True], "final_estimator__C": loguniform(1e-2, 1e2),
         **ENSEMBLE_MEMBER_SPACE},
        "StackingClassifier", True
    ),
})

if PassiveAggressiveClassifier is not None:
    models_param_grid["PassiveAggressive"] = (
        PassiveAggressiveClassifier(max_iter=3000, tol=1e-3, random_state=RANDOM_STATE),
        {"C": loguniform(1e-3, 10), "loss": ["hinge", "squared_hinge"], "class_weight": CW},
        "PassiveAggressiveClassifier", True
    )
if LGBMClassifier is not None:
    models_param_grid["LightGBM"] = (
        LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, subsample_freq=1),
        {"n_estimators": [100, 200, 300, 500], "learning_rate": loguniform(0.01, 0.3),
         "num_leaves": [7, 15, 31, 63], "max_depth": [-1, 4, 6, 10],
         "min_child_samples": [3, 5, 10, 20, 40], "subsample": uniform(0.5, 0.5),
         "colsample_bytree": uniform(0.4, 0.6), "reg_alpha": [0, 1e-3, 1e-2, 0.1, 1],
         "reg_lambda": [0, 1e-2, 0.1, 1, 10], "class_weight": CW},
        "LGBMClassifier", False
    )
else:
    print("LightGBM not installed - skipping (pip install lightgbm)")
if CatBoostClassifier is not None:
    models_param_grid["CatBoost"] = (
        CatBoostClassifier_(),
        {"iterations": [100, 200, 400], "depth": [4, 5, 6],      # cost ~ 2^depth x iterations
         "learning_rate": loguniform(0.03, 0.3), "l2_leaf_reg": loguniform(1, 30),
         "random_strength": [0.5, 1, 2, 5], "bagging_temperature": uniform(0, 1),
         "auto_class_weights": [None, "Balanced", "SqrtBalanced"]},
        "CatBoostClassifier", False
    )
else:
    print("CatBoost not installed - skipping (pip install catboost)")

if ENABLED_MODELS is not None:
    unknown = [n for n in ENABLED_MODELS if n not in models_param_grid]
    if unknown:
        raise ValueError(f"ENABLED_MODELS has unknown names {unknown}; choose from {list(models_param_grid)}")
    models_param_grid = {n: models_param_grid[n] for n in ENABLED_MODELS}


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
def make_imputer():
    try:
        return SimpleImputer(strategy="median", keep_empty_features=True)
    except TypeError:                       # older scikit-learn
        return SimpleImputer(strategy="median")


def build(estimator, grid, scaled):
    """Every model is Pipeline(imputer -> [scaler] -> model). Imputer/scaler are fitted only
    on the training part of each CV split (no leakage) and are saved with the model, so a
    saved file can be applied directly to raw feature rows. NaN is median-imputed; replace
    +/-inf with NaN before predicting (load_data does this for training):
        X = X.replace([np.inf, -np.inf], np.nan)
    The XGBClassifier_, CatBoostClassifier_ and RoundedRegressor classes must be defined
    when loading those models."""
    steps = [("imputer", make_imputer())]
    if scaled:
        steps.append(("scaler", MinMaxScaler()))
    steps.append(("model", clone(estimator)))
    grids = grid if isinstance(grid, (list, tuple)) else [grid]
    new_grids = []
    for g in grids:
        d = {f"model__{k}": v for k, v in g.items()}
        if scaled is True and TUNE_SCALER:
            d["scaler"] = scaler_options()
        new_grids.append(d)
    return Pipeline(steps), (new_grids if len(new_grids) > 1 else new_grids[0])


def search_size(grid):
    """Number of candidates in a discrete space; inf if it contains a distribution."""
    total = 0
    for g in (grid if isinstance(grid, (list, tuple)) else [grid]):
        n = 1
        for v in g.values():
            if hasattr(v, "rvs"):
                return float("inf")
            n *= len(v)
        total += n
    return total


def final_step(est):
    return est.steps[-1][1] if isinstance(est, Pipeline) else est


def get_importance(est):
    m = final_step(est)
    if hasattr(m, "feature_importances_"):
        return np.asarray(m.feature_importances_), "feature_importances_"
    if hasattr(m, "coef_"):
        c = np.abs(m.coef_)
        return (c.mean(axis=0) if c.ndim > 1 else c), "coef_"
    return None, None


def make_splitter(n_splits, grouped):
    cls = StratifiedGroupKFold if grouped else StratifiedKFold
    return cls(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def fit_search(model_name, est, grid, X, y, groups):
    """Hyperparameter search with SHUFFLED inner folds (the CSV is ordered by exam/student,
    so unshuffled folds are not representative). Randomized search over the wide spaces;
    exhaustive grid search when the space is small and fully discrete.
    Invalid parameter combinations score NaN instead of aborting the model."""
    n_iter = N_ITER_PER_MODEL.get(model_name, N_ITER)
    common = dict(scoring=f1_scorer, refit=True, n_jobs=-1, verbose=0, error_score=np.nan,
                  cv=make_splitter(INNER_SPLITS, groups is not None))
    if SEARCH_MODE == "auto" and search_size(grid) <= n_iter:
        gs = GridSearchCV(est, grid, **common)
    else:
        gs = RandomizedSearchCV(est, grid, n_iter=n_iter, random_state=RANDOM_STATE, **common)
    if groups is not None:
        gs.fit(X, y, groups=groups)
    else:
        gs.fit(X, y)
    if not np.isfinite(gs.best_score_):
        raise RuntimeError("every candidate failed in the inner CV")
    return gs


def safe_spearman(y_true, y_pred):
    if len(set(y_pred)) < 2 or len(set(y_true)) < 2:
        return 0.0
    return float(np.nan_to_num(spearmanr(y_true, y_pred)[0]))


def atomic_dump(obj, path):
    """Write to a temp file, then rename: a Colab disconnect can never leave a half-written model."""
    tmp = path + ".tmp"
    joblib.dump(obj, tmp, compress=JOBLIB_COMPRESS)
    os.replace(tmp, path)


def atomic_json(obj, path):
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        return str(o)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=default)
    os.replace(tmp, path)


def verify_saved(path, model, X_check):
    """Reload the file from disk and make sure it predicts exactly like the in-memory model."""
    try:
        loaded = joblib.load(path)["model"]
        if not np.array_equal(loaded.predict(X_check), model.predict(X_check)):
            return False
        if hasattr(model, "predict_proba"):
            return bool(np.allclose(loaded.predict_proba(X_check), model.predict_proba(X_check), atol=1e-6))
        return True
    except Exception as e:
        print(f"   verification error: {e}")
        return False


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def load_data():
    # Identifier columns are read as text so IDs such as "007" or long numeric student numbers
    # come out of every exported CSV exactly as they went in (no lost zeros, no 1.2e+07).
    text_cols = ["Exam_Name", "Student_ID", "Question_ID", "Segment_ID", "Ref_File"]
    df = pd.read_csv(csv_path, dtype={c: str for c in text_cols})
    required = feature_columns + id_columns + [target_column, "violation_flag", "skip_flag"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if GROUP_COLUMN and GROUP_COLUMN not in df.columns:
        raise ValueError(f"GROUP_COLUMN '{GROUP_COLUMN}' not found in CSV")

    df[feature_columns] = (df[feature_columns].apply(pd.to_numeric, errors="coerce")
                           .replace([np.inf, -np.inf], np.nan))
    df[target_column] = pd.to_numeric(df[target_column], errors="coerce")
    df["Ref_Score"] = pd.to_numeric(df["Ref_Score"], errors="coerce")
    df[["violation_flag", "skip_flag"]] = df[["violation_flag", "skip_flag"]].fillna(0)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns from CSV")
    return df


def prepare(df_all, ref):
    df = df_all[df_all["Ref_Score"] == ref].copy()
    n_ref = len(df)
    if df.empty:
        return df

    # A segment with ANY violation/skip record is excluded entirely (a one-to-many join in 2.2
    # could otherwise leave a clean-looking duplicate row of a flagged segment).
    flagged = (df.groupby(segment_key, dropna=False)[["violation_flag", "skip_flag"]]
                 .transform("max").max(axis=1) > 0)
    df = df[~flagged]
    n_flag = n_ref - len(df)

    n_before = len(df)
    df = df[df[target_column].between(0, ref)]
    n_range = n_before - len(df)

    # Exact duplicates (e.g. 2.1 was run twice on the same exam) would land in both train
    # and test folds and inflate every CV score.
    n_before = len(df)
    df = df.drop_duplicates(subset=id_columns + feature_columns + [target_column])
    n_dupes = n_before - len(df)

    if len(df):
        failed = (df[feature_columns] == -1).any(axis=1)
        print(f"   rows containing a -1 'failed feature' value: {int(failed.sum())} ({failed.mean():.1%})")
        if DROP_FAILED_FEATURE_ROWS:
            df = df[~failed]
        n_nan = int(df[feature_columns].isna().any(axis=1).sum())
        if n_nan:
            print(f"   rows with NaN features (median-imputed inside the pipeline): {n_nan}")

    print(f"Rows for REF={ref}: {n_ref} -> removed {n_flag} flagged, {n_range} out-of-range, "
          f"{n_dupes} duplicates -> {len(df)} usable")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# 1) NESTED CV
# ----------------------------------------------------------------------------
SEGMENT_GROUP = ["Exam_Name", "Question_ID", "Segment_ID"]
QUESTION_GROUP = ["Exam_Name", "Question_ID"]


def _safe_filename(*parts):
    return "__".join(re.sub(r"[^\w.\-]+", "_", str(p)) for p in parts)


def group_metrics(wide, group_cols, models, ref):
    """F1 (weighted), Spearman and accuracy of every model inside every group.
    Spearman is NaN when it is undefined (all true or all predicted scores identical)."""
    rows = []
    for keys, g in wide.groupby(group_cols, dropna=False, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["Ref_Score"] = ref
        row["N"] = len(g)
        for mdl in models:
            valid = g[f"Pred_{mdl}"].notna()          # a model that failed a fold has no prediction there
            yt = g.loc[valid, "True_Grade"].to_numpy()
            yp = g.loc[valid, f"Pred_{mdl}"].to_numpy()
            if len(yt) == 0:
                row[f"F1-score {mdl}"] = row[f"Spearman Corr {mdl}"] = row[f"Accuracy {mdl}"] = np.nan
                continue
            row[f"F1-score {mdl}"] = f1_score(yt, yp, average='weighted', zero_division=0)
            row[f"Spearman Corr {mdl}"] = (float(spearmanr(yt, yp)[0])
                                           if len(set(yt)) > 1 and len(set(yp)) > 1 else np.nan)
            row[f"Accuracy {mdl}"] = accuracy_score(yt, yp)
        rows.append(row)
    cols = group_cols + ["Ref_Score", "N"]
    metric_cols = ([f"F1-score {m_}" for m_ in models] + [f"Spearman Corr {m_}" for m_ in models]
                   + [f"Accuracy {m_}" for m_ in models])
    return pd.DataFrame(rows, columns=cols + metric_cols)


def save_prediction_reports(pred_long, ref, timestamp):
    """Out-of-fold estimates (each row predicted by models that never saw it) written as:
       predictions_wide_<ref>_*.csv          every row: true score + one Pred_<model> column per model
       segment_predictions_<ref>_*/          one CSV per segment group (optional)
       segment_level_metrics_<ref>_*.csv     F1 / Spearman / accuracy per model per segment group
       question_level_metrics_<ref>_*.csv    same per question
       overall_metrics_<ref>_*.csv           same over all rows"""
    models = [n for n in models_param_grid if n in set(pred_long["Model"])]
    base = (pred_long.drop_duplicates("Row_ID")[["Row_ID"] + id_columns + ["Fold", "True_Grade"]]
            .set_index("Row_ID"))
    preds = pred_long.pivot(index="Row_ID", columns="Model", values="Predicted_Grade")[models]
    preds.columns = [f"Pred_{n}" for n in models]
    wide = (base.join(preds).reset_index()
            .sort_values(SEGMENT_GROUP + ["Student_ID"], kind="stable"))
    first = ["Row_ID", "Student_ID", "Exam_Name", "Question_ID", "Segment_ID", "Ref_File",
             "Ref_Score", "Fold", "True_Grade"]
    wide = wide[first + [c for c in wide.columns if c not in first]]   # Student_ID right after Row_ID

    wide.to_csv(f"{output_dir}/predictions_wide_{ref}_{timestamp}.csv", index=False)
    group_metrics(wide, SEGMENT_GROUP, models, ref).to_csv(
        f"{output_dir}/segment_level_metrics_{ref}_{timestamp}.csv", index=False)
    group_metrics(wide, QUESTION_GROUP, models, ref).to_csv(
        f"{output_dir}/question_level_metrics_{ref}_{timestamp}.csv", index=False)
    group_metrics(wide.assign(Scope="ALL"), ["Scope"], models, ref).to_csv(
        f"{output_dir}/overall_metrics_{ref}_{timestamp}.csv", index=False)

    n_files = 0
    if SAVE_PER_SEGMENT_FILES:
        folder = os.path.join(output_dir, f"segment_predictions_{ref}_{timestamp}")
        os.makedirs(folder, exist_ok=True)
        used = set()
        for keys, g in wide.groupby(SEGMENT_GROUP, dropna=False, sort=True):
            name = _safe_filename(*keys)
            while name in used:                    # two different groups that sanitise to one name
                name += "_x"
            used.add(name)
            g.to_csv(os.path.join(folder, name + ".csv"), index=False)
            n_files += 1
    print(f"Saved estimate/true-value CSVs for REF={ref}: {len(wide)} rows, "
          f"{wide.groupby(SEGMENT_GROUP, dropna=False).ngroups} segment groups"
          + (f", {n_files} per-segment files" if SAVE_PER_SEGMENT_FILES else ""))


def nested_cv(X, y, ids, groups, ref, timestamp):
    n_splits = int(min(OUTER_SPLITS, y.value_counts().max()))
    if n_splits < 2:
        print("Too few rows per class for an outer CV - skipping nested CV.")
        return {}, None

    outer_cv = make_splitter(n_splits, groups is not None)
    grid_results, final_predictions, feature_importances = [], [], []
    fold_metrics = {name: [] for name in models_param_grid}
    baseline = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups), 1):
        print(f"\n===== Fold {fold}/{n_splits} =====")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        g_train = groups.iloc[train_idx] if groups is not None else None

        dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
        baseline.append(f1_score(y_test, dummy.predict(X_test), average='weighted', zero_division=0))

        for model_name, (model, param_grid, _, scaled) in models_param_grid.items():
            print(f"\n-> Tuning {model_name}...")
            try:
                est, grid = build(model, param_grid, scaled)
                gs = fit_search(model_name, est, grid, X_train, y_train, g_train)
                best_model = gs.best_estimator_
                y_pred = best_model.predict(X_test)

                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                accuracy = accuracy_score(y_test, y_pred)
                spearman_corr = safe_spearman(y_test, y_pred)
                fold_metrics[model_name].append(
                    {"f1": f1, "spearman": spearman_corr, "accuracy": accuracy})

                for i, (params, mean, std) in enumerate(zip(gs.cv_results_["params"],
                                                            gs.cv_results_["mean_test_score"],
                                                            gs.cv_results_["std_test_score"])):
                    grid_results.append({
                        "Fold": fold, "Model": model_name, "Params": str(params),
                        "Mean_F1": mean, "Std_F1": std, "Best": i == gs.best_index_,
                        "REFERENCE_SCORE": ref
                    })
                grid_results.append({
                    "Fold": fold, "Model": model_name, "Params": str(gs.best_params_),
                    "Mean_F1": f1, "Std_F1": 0.0, "Best": True, "Spearman": spearman_corr,
                    "REFERENCE_SCORE": ref, "Source": "TEST_BEST_MODEL"
                })

                imp, imp_type = get_importance(best_model)
                if imp is not None and len(imp) == len(feature_columns):
                    feature_importances.append(pd.DataFrame({
                        "Feature": feature_columns, "Importance": imp,
                        "Importance_Type": imp_type, "Model": model_name,
                        "Fold": fold, "REFERENCE_SCORE": ref
                    }))

                test_ids = ids.iloc[test_idx].copy()
                test_ids.insert(0, "Row_ID", test_ids.index)      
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

                print(f"Best params: {gs.best_params_} | inner F1={gs.best_score_:.3f} | "
                      f"test F1={f1:.3f}, Spearman={spearman_corr:.3f}")
            except Exception as e:
                print(f"{model_name} failed on fold {fold}: {e}")

    grid_df = pd.DataFrame(grid_results)
    grid_df.to_csv(f"{output_dir}/gridsearch_results_cv_{ref}_{timestamp}.csv", index=False)
    if final_predictions:
        pred_long = pd.concat(final_predictions, ignore_index=True)
        pred_long.to_csv(f"{output_dir}/gridsearch_predictions_cv_{ref}_{timestamp}.csv", index=False)
        save_prediction_reports(pred_long, ref, timestamp)
    if feature_importances:
        pd.concat(feature_importances, ignore_index=True).to_csv(
            f"{output_dir}/feature_importances_{ref}_{timestamp}.csv", index=False)

    if "Source" in grid_df.columns:
        summary_df = grid_df[grid_df["Source"] == "TEST_BEST_MODEL"]
        if not summary_df.empty:
            summary = (summary_df.groupby("Model")[["Mean_F1", "Spearman"]]
                       .agg(["mean", "std"]).reset_index()
                       .sort_values(("Mean_F1", "mean"), ascending=False))
            summary["REFERENCE_SCORE"] = ref
            summary.to_csv(f"{output_dir}/summary_{ref}_{timestamp}.csv", index=False)
            print("\nAverage outer-CV performance per model (F1 & Spearman):\n", summary)

    cv_stats = {}
    for name, rows in fold_metrics.items():
        if rows:
            cv_stats[name] = {
                "f1_mean": float(np.mean([r["f1"] for r in rows])),
                "f1_std": float(np.std([r["f1"] for r in rows])),
                "spearman_mean": float(np.mean([r["spearman"] for r in rows])),
                "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
                "n_folds": len(rows),
            }
    baseline_f1 = float(np.mean(baseline)) if baseline else None
    if baseline_f1 is not None:
        print(f"Majority-class baseline F1 (outer CV): {baseline_f1:.3f}")
    return cv_stats, baseline_f1


# ----------------------------------------------------------------------------
# 2) FINAL MODELS
# ----------------------------------------------------------------------------
def fit_finals(X, y, groups):
    print(f"\n===== Fitting final models on all {len(X)} rows =====")
    finals = {}
    for model_name, (model, param_grid, file_prefix, scaled) in models_param_grid.items():
        try:
            est, grid = build(model, param_grid, scaled)
            gs = fit_search(model_name, est, grid, X, y, groups)   # refit=True -> trained on all rows
            finals[model_name] = (gs, file_prefix)
            print(f"{model_name}: best params {gs.best_params_} | inner CV F1={gs.best_score_:.3f}")
        except Exception as e:
            print(f"{model_name} final fit failed: {e}")
    return finals


def pick_best(candidates, cv_stats):
    """Best = highest mean OUTER-CV score among models that completed every fold
    (honest estimate); falls back to the inner-CV score if no outer CV is available."""
    key = "spearman_mean" if SELECTION_METRIC == "spearman" else "f1_mean"
    full = max((s["n_folds"] for s in cv_stats.values()), default=0)
    scored = {n: cv_stats[n][key] for n in candidates
              if n in cv_stats and cv_stats[n]["n_folds"] == full}
    if scored:
        return max(scored, key=scored.get), "outer_cv"
    return max(candidates, key=lambda n: candidates[n][0].best_score_), "inner_cv"


# ----------------------------------------------------------------------------
# 3) SAVE + VERIFY
# ----------------------------------------------------------------------------
def save_models(finals, X, y, ref, cv_stats, baseline_f1, basis_hint, timestamp):
    X_check = X.sample(min(500, len(X)), random_state=0)
    class_counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}

    def payload(name, gs, is_best, basis):
        est = gs.best_estimator_
        return {
            "model": est,                       # Pipeline(imputer [-> scaler] -> model)
            "features": feature_columns,
            "target": target_column,
            "classes": [c.item() if hasattr(c, "item") else c for c in est.classes_],
            "reference_score": ref,
            "model_name": name,
            "is_best": is_best,
            "selection_metric": SELECTION_METRIC,
            "selection_basis": basis,
            "best_params": gs.best_params_,
            "search": {"mode": type(gs).__name__,
                       "n_candidates": int(len(gs.cv_results_["params"]))},
            "inner_cv_f1": float(gs.best_score_),
            "outer_cv_f1_mean": cv_stats[name]["f1_mean"] if name in cv_stats else None,
            "outer_cv_stats": cv_stats.get(name),
            "baseline_f1": baseline_f1,
            "group_column": GROUP_COLUMN,
            "n_train_rows": int(len(X)),
            "class_counts": class_counts,
            "trained_at": timestamp,
            "versions": VERSIONS,
        }

    # phase 1: save every model under its plain name and verify the file from disk
    verified = {}
    for name, (gs, prefix) in finals.items():
        path = os.path.join(model_dir, f"{prefix}_{ref}.joblib")
        atomic_dump(payload(name, gs, False, basis_hint), path)
        if verify_saved(path, gs.best_estimator_, X_check):
            verified[name] = path
            print(f"Saved + verified {path}")
        else:
            os.remove(path)
            print(f"ERROR: {name} did not survive the save/reload check - file removed")
    if not verified:
        return None, None, None, None

    # phase 2: choose the best among VERIFIED models and promote it
    candidates = {n: finals[n] for n in verified}
    best_name, basis = pick_best(candidates, cv_stats)
    gs, prefix = finals[best_name]
    best_file = f"{prefix}_best_{ref}.joblib"
    best_path = os.path.join(model_dir, best_file)
    atomic_dump(payload(best_name, gs, True, basis), best_path)
    if not verify_saved(best_path, gs.best_estimator_, X_check):
        os.remove(best_path)
        raise RuntimeError(f"Best model {best_name} failed verification after promotion")
    os.remove(verified[best_name])              # the plain-named copy is replaced by the _best_ file
    saved = {n: os.path.basename(p) for n, p in verified.items()}
    saved[best_name] = best_file
    print(f"Saved (BEST) {best_path}")

    # archive "best" files from earlier runs that are no longer the best
    archive = os.path.join(model_dir, "archive")
    for old in glob.glob(os.path.join(model_dir, f"*_best_{ref}.joblib")):
        if os.path.basename(old) != best_file:
            os.makedirs(archive, exist_ok=True)
            target = os.path.join(archive, os.path.basename(old).replace(".joblib", f"_{timestamp}.joblib"))
            shutil.move(old, target)
            print(f"Archived stale best model -> {target}")
    return best_name, basis, best_file, saved


# ----------------------------------------------------------------------------
# ONE FULL RUN FOR A SINGLE REF_SCORE
# ----------------------------------------------------------------------------
def run(df_all, ref):
    print(f"\n################ REFERENCE_SCORE = {ref} ################")
    index_path = os.path.join(model_dir, f"models_index_{ref}.json")
    if os.path.exists(index_path) and not OVERWRITE:
        with open(index_path) as f:
            existing = json.load(f)
        if existing.get("pipeline_version") == PIPELINE_VERSION:
            print("Already finished with this pipeline version - skipping (set OVERWRITE=True to redo).")
            return existing

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = prepare(df_all, ref)
    if len(df) < MIN_ROWS:
        print(f"Only {len(df)} usable rows (< MIN_ROWS={MIN_ROWS}) - skipping.")
        return None
    if df[target_column].nunique() < 2:
        print("Only one score class present - nothing to learn, skipping.")
        return None

    X, y, ids = df[feature_columns], df[target_column], df[id_columns]
    groups = df[GROUP_COLUMN] if GROUP_COLUMN else None

    cv_stats, baseline_f1 = nested_cv(X, y, ids, groups, ref, timestamp)
    finals = fit_finals(X, y, groups)
    if not finals:
        print("No final model could be trained.")
        return None

    _, basis_hint = pick_best(finals, cv_stats)
    best_name, basis, best_file, saved = save_models(
        finals, X, y, ref, cv_stats, baseline_f1, basis_hint, timestamp)
    if best_name is None:
        print("No model passed the save/reload check - nothing saved for this reference score.")
        return None

    best_stats = cv_stats.get(best_name, {})
    best_f1 = best_stats.get("f1_mean")
    passes = None if (best_f1 is None or baseline_f1 is None) else bool(best_f1 >= baseline_f1 + BASELINE_MARGIN)
    if passes is False:
        print(f"WARNING: best model F1 {best_f1:.3f} does not clearly beat the majority-class "
              f"baseline {baseline_f1:.3f} - treat this reference score's model as unreliable.")

    index = {
        "pipeline_version": PIPELINE_VERSION,
        "reference_score": ref,
        "best_model": best_name,
        "best_file": best_file,
        "selection_metric": SELECTION_METRIC,
        "selection_basis": basis,
        "best_f1_mean": best_f1,
        "best_spearman_mean": best_stats.get("spearman_mean"),
        "baseline_f1": baseline_f1,
        "passes_baseline_check": passes,
        "n_train_rows": int(len(df)),
        "files": saved,
        "cv_stats": cv_stats,
        "search_mode": SEARCH_MODE,
        "n_iter": N_ITER,
        "n_iter_per_model": N_ITER_PER_MODEL,
        "tune_scaler": TUNE_SCALER,
        "trained_at": timestamp,
        "versions": VERSIONS,
    }
    atomic_json(index, index_path)      
    print(f"\nREFERENCE_SCORE={ref} finished. Best model: {best_name} ({best_file})")
    return index


def main():
    os.makedirs(model_dir, exist_ok=True)
    print(f"{len(models_param_grid)} models: {', '.join(models_param_grid)}")
    print(f"Search: {SEARCH_MODE}, n_iter={N_ITER} (overrides: {N_ITER_PER_MODEL}), "
          f"tune scaler={TUNE_SCALER}")
    df_all = load_data()
    overview = []
    for ref in REFERENCE_SCORES:
        info = run(df_all, ref)
        if info:
            overview.append(info)

    if overview:
        cols = ["reference_score", "best_model", "best_file", "best_f1_mean", "best_spearman_mean",
                "baseline_f1", "passes_baseline_check", "n_train_rows", "trained_at"]
        ov = pd.DataFrame(overview).reindex(columns=cols)
        ov.to_csv(f"{output_dir}/best_models_overview_{datetime.now():%Y%m%d_%H%M%S}.csv", index=False)
        print("\n=========== BEST MODEL PER REFERENCE SCORE ===========")
        print(ov.to_string(index=False))
    print("\nFull grid search and model saving completed.")


if __name__ == "__main__":
    main()
