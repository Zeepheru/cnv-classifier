from typing import Iterable

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted, validate_data

sklearn.set_config(enable_metadata_routing=True)


class HeirarchicalClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, clf_node_root: "ClfNode", verbose: int):
        self.clf_node_root = clf_node_root
        self.verbose = verbose

    def fit(self, X, y):
        # Check that X and y have correct shape, set n_features_in_, etc.
        X, y = validate_data(self, X, y)
        # Store the classes seen during fit
        self.classes_ = unique_labels(y)
        self.X_ = X
        self.y_ = y

        self.clf_node_root.fit(X, y)

        return self

    def predict(self, X):
        # Check if fit has been called
        check_is_fitted(self)
        # Input validation
        X = validate_data(self, X, reset=False)

        return self.clf_node_root.predict(X)

    def relabel(self, y):
        """Relabels a y array based on the groupings and enabled/disabled classifiers.

        Likely to be used for matching y_test to a produced y_pred."""
        return self.clf_node_root.relabel(y)

    def generate_grouped_names(self, names: list[str]) -> list[str]:
        indexed_names = self.clf_node_root.generate_grouped_names_indexes(names)

        sorted_indexed_names = sorted(indexed_names, key=lambda t: t[0])
        return [a[1] for a in sorted_indexed_names]

    def decision_function(self, X):
        n_samples = X.shape[0]
        # size is based on the last class index - very jank
        scores = np.full((n_samples, self.classes_[-1] + 1), 1).astype(
            float
        )  # init initial score of 1

        self.clf_node_root.decision_function_recursive(X, scores)

        return scores


class LabelMap:
    """Mapping object that helps convert discrimination_classes
    into a new set of labels [0...n-1]."""

    def __init__(self, discrimination_classes: list):
        """Initializes LabelMap.

        Args:
            discrimination_classes (list): List of integers and integer tuples
                e.g. [0, 3, (1, 2)]
        """

        self.discrimination_classes = discrimination_classes

        # initialize
        self.old_to_new_map = {}
        self.new_to_old_map = {}

        self.num_old_classes = 0
        self.num_clusters = 0
        self.new_labels_is_cluster = []

        for new_idx, c in enumerate(discrimination_classes):
            if isinstance(c, Iterable):
                self.num_old_classes += len(c)
                self.num_clusters += 1
                self.new_labels_is_cluster.append(True)

                self.new_to_old_map[new_idx] = c
                for old_idx in c:
                    self.old_to_new_map[old_idx] = new_idx
            else:
                # is int, non-cluster
                self.num_old_classes += 1
                self.new_labels_is_cluster.append(False)

                old_idx = c
                self.old_to_new_map[old_idx] = new_idx
                self.new_to_old_map[new_idx] = old_idx

        self.num_new_classes = len(discrimination_classes)

        self.new_labels = range(self.num_new_classes)


# Tree
# this is sone absolutely terrible 3 am code
class ClfNode:

    def __init__(
        self,
        classifier: BaseEstimator,
        discrimination_classes: list[int | tuple],
        children: list["ClfNode"] = [],
        enabled: bool = True,
        is_root: bool = False,
    ):
        self.classifier = classifier
        self.children = children
        self.discrimination_classes = discrimination_classes
        self.enabled = enabled
        self.is_root = is_root
        self.label_map = LabelMap(self.discrimination_classes)

        # other inits, very good coding techniques I know (sarcasm)
        if is_root:
            self.init_classifier_name("0")

    def init_classifier_name(self, this_name: str) -> str:
        self.name = this_name

        idx = 0
        for child in self.children:
            if not child.enabled:
                continue

            next_name = this_name + str(idx)
            child.init_classifier_name(next_name)
            idx += 1

    def generate_grouped_names_indexes(self, names: list[str]) -> list[tuple[int, str]]:
        # TODO: fix
        if not self.enabled:
            return []

        new_indexed_names = []
        node_idx = 0
        for cluster in self.discrimination_classes:
            if isinstance(cluster, int):
                new_idx = cluster

                next_name = names[cluster]
                next_name += "\n" + self.name
                new_indexed_names.append((new_idx, next_name))
                continue

            if self.children[node_idx].enabled:
                new_indexed_names += self.children[
                    node_idx
                ].generate_grouped_names_indexes(names)
            else:
                new_idx = min(cluster)

                next_name = "\n".join([a for i, a in enumerate(names) if i in cluster])
                next_name += "\n" + self.name
                new_indexed_names.append((new_idx, next_name))

            node_idx += 1

        return new_indexed_names

    def fit(self, X: np.ndarray, y: np.ndarray):
        y_grouped = y.copy()

        # map to new labels
        for y_val in np.unique(y):
            y_grouped[y == y_val] = self.label_map.old_to_new_map[int(y_val)]

        self.classifier.fit(X, y_grouped)

        # iterate through new classes to run children classifer fits
        child_idx = -1
        for i in range(self.label_map.num_new_classes):
            if not self.label_map.new_labels_is_cluster[i]:
                # not a cluster, skip
                continue

            new_class_index = self.label_map.new_labels[i]
            mask = y_grouped == new_class_index
            X_next = X[mask]
            y_next = y[mask]  # convert back to the original indexes before passing

            child_idx += 1

            if not self.children[child_idx].enabled:
                continue

            self.children[child_idx].fit(X_next, y_next)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # classifier prediction outputs new labels
        y_preds_grouped = self.classifier.predict(X)
        # print(
        #     f"{self.name}: Initial Prediction, pred classes: {np.unique(y_preds_grouped)}"
        # )

        y_pred = y_preds_grouped.copy()

        child_idx = -1
        for i in range(self.label_map.num_new_classes):
            mask = y_preds_grouped == i  # setup mask for this new class label

            if not self.label_map.new_labels_is_cluster[i]:
                # not a cluster, just assign back old label
                y_pred[mask] = self.label_map.new_to_old_map[i]
                continue

            # IS CLUSTER:
            child_idx += 1
            if not self.children[child_idx].enabled:
                # disabled child: take the minimum original class
                y_pred[mask] = min(self.discrimination_classes[i])
                continue

            # enabled
            X_next = X[mask]
            y_pred[mask] = self.children[child_idx].predict(X_next)

        # print(f"{self.name}: FINAL Prediction, pred classes: {np.unique(y_pred)}")

        return y_pred

    def relabel(self, y: np.ndarray) -> np.ndarray:
        """Relabels a y array based on the groupings and enabled/disabled classifiers.

        Likely to be used for matching y_test to a produced y_pred."""
        y_new = y.copy()

        child_idx = -1
        for i, c in enumerate(self.discrimination_classes):
            if not isinstance(c, Iterable):
                # not a cluster, ignore
                continue

            # IS CLUSTER
            mask = np.isin(y, c)

            child_idx += 1
            if not self.children[child_idx].enabled:
                # disabled child: take the minimum original class
                y_new[mask] = min(self.discrimination_classes[i])
                continue

            y_next = y_new[mask]
            y_new[mask] = self.children[child_idx].relabel(y_next)

        return y_new

    def decision_function_recursive(self, X: np.ndarray, scores: np.ndarray):
        # cluster_groups = [a for a in self.discrimination_classes if isinstance(a, Iterable)]

        # new_scores = np.abs(self.classifier.decision_function(X))
        new_scores = self.classifier.predict_proba(X)
        if len(new_scores.shape) == 1:
            # binary
            new_scores = new_scores[:, np.newaxis]
            new_scores = np.hstack((new_scores, -new_scores))

        # print(self.name, self.discrimination_classes)
        # print(f"Shape of new scores: {new_scores.shape}")

        child_idx = -1
        for i in range(self.label_map.num_new_classes):
            c = self.discrimination_classes[i]

            if isinstance(c, Iterable):
                # need to assign to multiple
                scores[:, c] = scores[:, c] * np.repeat(
                    new_scores[:, i][:, np.newaxis], len(c), axis=1
                )
            else:
                scores[:, c] = scores[:, c] * new_scores[:, i]

            if not self.label_map.new_labels_is_cluster[i]:
                # not a cluster
                continue

            # IS CLUSTER:
            child_idx += 1
            if not self.children[child_idx].enabled:
                # disabled child
                continue

            # cluster and enabled
            self.children[child_idx].decision_function_recursive(X, scores)
