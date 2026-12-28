"""
focus_model.py: the final focus model (an ensemble of three models).

It combines the tuned Logistic Regression, SVM and XGBoost pipelines from the model
notebooks. Their raw scores are on different scales (probabilities vs. SVM distances),
so each score is first turned into a percentile rank, using that model's own
out-of-fold scores on the development set as reference. The three ranks are then
averaged ("rank averaging").

The result is a LOW-FOCUS RISK between 0 and 1 (a ranking score, not a calibrated
probability). A clip is classified as low focus when risk >= threshold.

This class lives in its own file so that both capstone.ipynb (which builds and saves it)
and app.py (which loads outputs/final_model.joblib) can import it.
"""

import numpy as np


class FocusEnsemble:
    """Rank-average ensemble of already fitted pipelines.

    members    : dict name -> fitted pipeline (predict_proba or decision_function)
    references : dict name -> out-of-fold scores of that model on the development set
    features   : list of input columns, in order
    """

    def __init__(self, members, references, features):
        self.members = members
        # Sorted reference scores: the percentile of a new score is found by binary search
        self.references = {name: np.sort(np.asarray(ref)) for name, ref in references.items()}
        self.features = list(features)

    @staticmethod
    def raw_score(pipe, X):
        # Higher = more likely low focus (probability for LR/XGBoost, distance for the SVM)
        if hasattr(pipe, "predict_proba"):
            return pipe.predict_proba(X)[:, 1]
        return pipe.decision_function(X)

    def member_ranks(self, X):
        # Percentile rank (0-1) of every member's score, relative to its own reference scores
        X = X[self.features]
        return {name: np.searchsorted(self.references[name], self.raw_score(pipe, X)) / len(self.references[name])
                for name, pipe in self.members.items()}

    def risk(self, X):
        # Average of the members' percentile ranks = low-focus risk (0-1)
        return np.mean(list(self.member_ranks(X).values()), axis=0)

    def predict_proba(self, X):
        # sklearn-style output [high, low] so existing code can call predict_proba(X)[:, 1]
        r = self.risk(X)
        return np.column_stack([1 - r, r])
