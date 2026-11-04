"""
Sequential ADAPT-MS Ovarian Cancer Classifier — V2

Three architectural fixes over v1:

1. Feature selection on raw NaN-omit data.
   t-tests use `nan_policy='omit'` so proteins with limited detection are not
   inflated by KNN-imputed pseudo-values prior to FS. No min-n filter (we want
   to keep low-n, large-effect markers — the t-test penalises them naturally
   via degrees of freedom).

2. No 0-fill on val samples.
   Per-sample features = relaxed_list ∩ {proteins detected (non-NaN) in this
   sample}. The val sample row has no NaN by construction. Drops the silent
   information-loss path of the v1 0-fill.

3. Imputation only on the per-fit matrix.
   The growing training matrix is kept raw (with NaN). At each per-sample
   LR fit, only the sub-matrix (training rows × per-sample features) is KNN-
   imputed. Small matrix → fast; no leakage from sparsely-detected proteins
   into FS.

Modes
-----
- mode='basic'  : non-sequential. FS once on the discovery binary subset;
                  classify each val sample independently. No training-set growth.
- mode='oracle' : sequential. After each val sample's prediction, append it to
                  the growing training set with its true label. FS is re-run
                  every `update_features_every` samples added.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm
from typing import Iterable, Optional


class SequentialOvCaClassifierV2:

    def __init__(self,
                 prot_df: pd.DataFrame,
                 cat_df: pd.DataFrame,
                 between: str = 'pooled_category',
                 mode: str = 'oracle',                  # 'basic' or 'oracle'
                 penalty: str = 'elasticnet',
                 C: float = 1.0,
                 l1_ratio: float = 0.9,
                 update_features_every: int = 10,
                 min_features_for_fit: int = 10,
                 knn_neighbors: int = 5,
                 random_state: int = 42):
        """
        Parameters
        ----------
        prot_df  : (samples × proteins), RAW (NaN where not detected), log10.
        cat_df   : (samples × ...), has the `between` column.
        between  : category column.
        mode     : 'basic' (no sequential) | 'oracle' (true-label appended).
        """
        if mode not in ('basic', 'oracle'):
            raise ValueError(f"mode must be 'basic' or 'oracle', got {mode!r}")

        self.prot_df = prot_df.loc[:, ~prot_df.columns.duplicated()]
        self.cat_df = cat_df
        self.between = between
        self.mode = mode
        self.penalty = penalty
        self.C = C
        self.l1_ratio = l1_ratio
        self.update_features_every = update_features_every
        self.min_features_for_fit = min_features_for_fit
        self.knn_neighbors = knn_neighbors
        self.random_state = random_state

        # State
        self.X_train_growing_raw: Optional[pd.DataFrame] = None  # RAW (NaN-preserving)
        self.y_train_growing: Optional[pd.Series] = None
        self.selected_features: set = set()
        self.samples_added = 0
        self.addition_history: list = []
        self.validation_results: dict = {}
        self.category1 = None
        self.category2 = None

    def _get_model(self, random_state=None):
        rs = self.random_state if random_state is None else random_state
        if self.penalty == 'elasticnet':
            return LogisticRegression(
                penalty='elasticnet',
                solver='saga',
                C=self.C,
                l1_ratio=self.l1_ratio,
                max_iter=5000,
                random_state=rs,
            )
        else:
            return LogisticRegression(
                penalty='l2', C=self.C, max_iter=5000, random_state=rs)

    # ------------------------------------------------------------------
    # Data prep — discovery
    # ------------------------------------------------------------------
    def prepare_discovery_data(self, category1: str, category2: str):
        """Build binary discovery training set. Keeps RAW values (with NaN)."""
        self.category1 = category1
        self.category2 = category2

        d_ML = self.prot_df.join(self.cat_df[[self.between]], how='inner')
        X = d_ML.drop(columns=[self.between]).apply(pd.to_numeric, errors='coerce')
        y = d_ML[self.between]

        mask = y.isin([category1, category2])
        X_bin = X.loc[mask]
        y_bin = y.loc[mask].map({category1: 0, category2: 1})

        # NO IMPUTATION HERE — keep raw.
        self.X_train_growing_raw = X_bin
        self.y_train_growing = y_bin

        return X_bin, y_bin

    # ------------------------------------------------------------------
    # Feature selection — on raw NaN-omit data
    # ------------------------------------------------------------------
    def select_features(self, n_runs: int = 10, topn_features: int = 150):
        """t-test FS over n_runs random 80/20 stratified splits.

        Operates on raw (NaN-preserving) data; t-test uses nan_policy='omit'.
        Union of top-N features per split → relaxed list.
        """
        X = self.X_train_growing_raw
        y = self.y_train_growing
        all_selected = set()

        for i in range(n_runs):
            X_train, _, y_train, _ = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=i)

            p_values = np.full(X_train.shape[1], 1.0)
            for j, col in enumerate(X_train.columns):
                g1 = X_train.loc[y_train == 0, col].dropna()
                g2 = X_train.loc[y_train == 1, col].dropna()
                # No minimum-n filter by design; ttest_ind handles small n via df.
                if len(g1) >= 2 and len(g2) >= 2:
                    _, p = ttest_ind(g1, g2, nan_policy='omit', equal_var=False)
                    if np.isfinite(p):
                        p_values[j] = p

            _, q_values, _, _ = multipletests(p_values, method='fdr_bh')
            top_idx = np.argsort(q_values)[:topn_features]
            all_selected.update(X_train.columns[top_idx].tolist())

        self.selected_features = all_selected
        return all_selected

    # ------------------------------------------------------------------
    # Per-sample predict
    # ------------------------------------------------------------------
    def _impute_subset(self, X_sub: pd.DataFrame) -> pd.DataFrame:
        """KNN-impute a small sub-matrix (rows × per-sample features)."""
        if X_sub.isna().any().any():
            imp = KNNImputer(n_neighbors=self.knn_neighbors)
            arr = imp.fit_transform(X_sub.values)
            return pd.DataFrame(arr, index=X_sub.index, columns=X_sub.columns)
        return X_sub

    def _predict_one(self, sample_row: pd.Series):
        """Predict on a single sample's row (Series of protein → log10 intensity, with NaN).

        Returns (probability_class1, available_features list, status string).
        """
        relaxed = self.selected_features

        # Fix 2: per-sample feature set = relaxed ∩ detected (non-NaN) in this sample
        detected_in_sample = set(sample_row.dropna().index)
        available = sorted(relaxed & detected_in_sample)

        if len(available) < self.min_features_for_fit:
            return np.nan, available, 'skipped_too_few_features'

        # Build train sub-matrix on these features, impute (small)
        X_tr_sub = self.X_train_growing_raw[available]
        X_tr_imp = self._impute_subset(X_tr_sub)
        y_tr = self.y_train_growing.loc[X_tr_imp.index]

        # Val sample row — no NaN by construction
        x_te = sample_row[available].to_numpy().reshape(1, -1)

        model = self._get_model()
        model.fit(X_tr_imp.values, y_tr.values)
        prob = float(model.predict_proba(x_te)[:, 1][0])  # P(class=1) = P(Benign)
        return prob, available, 'ok'

    # ------------------------------------------------------------------
    # Loop over a list of val samples
    # ------------------------------------------------------------------
    def classify_validation_set(self,
                                val_samples: list,
                                dataset_name: str = 'Validation',
                                n_runs: int = 10,
                                topn_features: int = 150,
                                progress: bool = True):
        """Classify a list of val samples.

        val_samples : list of dicts {name, data (1xP DataFrame), label (string)}.
        For 'oracle' mode, append true label to growing training set after each
        prediction; re-run FS every update_features_every samples added.
        For 'basic', no append, no FS refresh.

        Returns: pd.DataFrame of per-sample predictions.
        """
        label_map = {self.category1: 0, self.category2: 1}

        if not self.selected_features:
            self.select_features(n_runs=n_runs, topn_features=topn_features)

        records = []
        initial_train_size = len(self.X_train_growing_raw)

        iterator = tqdm(val_samples, desc=f'{dataset_name} ({self.mode})') if progress else val_samples

        for idx, sample in enumerate(iterator):
            name = sample['name']
            true_label_str = sample['label']
            if true_label_str not in label_map:
                continue
            true_label_enc = label_map[true_label_str]

            # Sample row: 1xP DataFrame -> Series indexed by protein.
            d_sample = sample['data']
            sample_row = d_sample.iloc[0]

            prob, available, status = self._predict_one(sample_row)
            predicted_label = (1 if prob >= 0.5 else 0) if status == 'ok' else np.nan
            confidence = (abs(prob - 0.5) * 2) if status == 'ok' else np.nan

            records.append({
                'sample': name,
                'true_label': true_label_str,
                'true_label_encoded': true_label_enc,
                'probability': prob,
                'predicted_label': predicted_label,
                'confidence': confidence,
                'order': idx,
                'n_features_used': len(available),
                'status': status,
                'train_size_at_prediction': initial_train_size + self.samples_added,
                'samples_added_so_far': self.samples_added,
            })

            # Oracle mode: append val sample (raw, with NaN where not detected) to growing train
            if self.mode == 'oracle' and status == 'ok':
                # Align row to full proteomics column space; NaN where sample didn't detect
                new_row = pd.DataFrame(index=[name], columns=self.X_train_growing_raw.columns,
                                       dtype=float)
                for col in d_sample.columns:
                    if col in self.X_train_growing_raw.columns:
                        new_row.loc[name, col] = d_sample[col].iloc[0]
                self.X_train_growing_raw = pd.concat([self.X_train_growing_raw, new_row])
                self.y_train_growing = pd.concat(
                    [self.y_train_growing, pd.Series([true_label_enc], index=[name])])
                self.samples_added += 1
                self.addition_history.append({'sample': name, 'label': true_label_enc,
                                               'n_samples_after': len(self.X_train_growing_raw)})

                # Refresh FS every update_features_every samples
                if self.samples_added % self.update_features_every == 0:
                    self.select_features(n_runs=n_runs, topn_features=topn_features)

        df = pd.DataFrame(records)
        self.validation_results[dataset_name] = df
        return df

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def calculate_metrics(self, results_df, threshold=0.5, dataset_name='Dataset'):
        sub = results_df.dropna(subset=['probability', 'true_label_encoded'])
        y = sub['true_label_encoded'].astype(int).values
        p = sub['probability'].astype(float).values
        if len(np.unique(y)) < 2:
            return {'Dataset': dataset_name, 'N': len(sub), 'AUC': np.nan}, None
        auc = roc_auc_score(y, p)
        pred = (p >= threshold).astype(int)
        # Note: 0 = Malignant in our convention; AUC's "positive class" = 1 (Benign) so the
        # confusion-matrix labels below match Sequential v1.
        TP = int(((pred == 0) & (y == 0)).sum())
        TN = int(((pred == 1) & (y == 1)).sum())
        FP = int(((pred == 0) & (y == 1)).sum())
        FN = int(((pred == 1) & (y == 0)).sum())
        sens = TP / (TP + FN) if (TP + FN) else 0.0
        spec = TN / (TN + FP) if (TN + FP) else 0.0
        acc  = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0.0
        fpr, tpr, thr = roc_curve(y, p)
        return ({'Dataset': dataset_name, 'N': len(sub),
                 f'N_{self.category1}': int((y == 0).sum()),
                 f'N_{self.category2}': int((y == 1).sum()),
                 'AUC': float(auc), 'Sens': float(sens), 'Spec': float(spec),
                 'Acc': float(acc), 'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN},
                (fpr, tpr, thr))

    def reset_to_discovery(self):
        # Not strictly needed for fresh-instance grid runs, but provided for parity.
        raise NotImplementedError(
            'V2 is designed for fresh instances per run; create a new classifier instead.')
