"""Sequential logit-shift recalibration of a fixed classifier score, per deployment site.

The ADAPT-MS Basic model is never retrained. Each validation cohort is treated as a new
site whose samples arrive one by one in acquisition order. Its probability scale is
corrected by one additive offset on the logit,

    logit q_i = logit p_i + a_site,

re-estimated before every new sample from the labels that have come back so far. Because the
shift is monotone and (almost) constant within a site it leaves the site's ranking -- its AUC --
essentially untouched; what it changes is calibration and therefore every fixed probability
threshold.

Choices, each one the clinically realistic option:

* Prior. a_site ~ N(mu, tau^2) from the OTHER sites (empirical Bayes, leave-one-site-out):
  each other site's full-data offset a_k (MLE) and sampling variance v_k; mu is their
  inverse-variance weighted mean and tau^2 = max(0, Var(a_k) - mean(v_k)), floored at
  `min_tau`. Nothing from a site enters its own prior.
* Labels. Histology exists only for patients who are operated on. A sample is referred
  when its recalibrated P(benign) falls below the site's referral cutoff, and only referred
  samples ever contribute a label (verification bias is ignorable here: selection depends
  on the score alone, so P(y | score) is still estimated without bias).
* Delay. A label becomes available `delay` samples after its own sample (surgery and
  pathology take time), so the first `delay` samples of a site use the prior alone.
* Cutoff. 95% malignant sensitivity on the recalibrated scale of the OTHER sites, each
  aligned by its own full-data offset -- the cutoff a new site would inherit.

The posterior-mode offset (MAP, Newton) is used. Probabilities follow the classifier caches'
orientation: p = P(benign), y = 1 for benign.
"""
import numpy as np
import pandas as pd

DELAY = 20
TARGET_SENS = 0.95
MIN_TAU = 0.05


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, float), -500, 500)))


def mle_offset(z, y, n_iter=50):
    """Full-data offset a (logit q = z + a) and its sampling variance 1 / sum p(1-p)."""
    a = 0.0
    for _ in range(n_iter):
        p = sig(z + a)
        a -= (p - y).sum() / max((p * (1 - p)).sum(), 1e-9)
    p = sig(z + a)
    return float(a), float(1.0 / max((p * (1 - p)).sum(), 1e-9))


def map_offset(z, y, mu, sd, n_iter=25):
    """Posterior mode of a under the prior N(mu, sd^2); returns mu when there are no labels."""
    a = mu
    for _ in range(n_iter):
        p = sig(z + a)
        a -= ((p - y).sum() + (a - mu) / sd ** 2) / ((p * (1 - p)).sum() + 1 / sd ** 2)
    return float(a)


def site_priors(streams, min_tau=MIN_TAU, target_sens=TARGET_SENS):
    """Leave-one-site-out prior (mu, tau) and referral cutoff for every site.

    streams: {site: (p_benign, y_benign)} in acquisition order, no NaN.
    """
    full = {s: mle_offset(logit(p), y) for s, (p, y) in streams.items()}
    rows = []
    for s in streams:
        others = [k for k in streams if k != s]
        a = np.array([full[k][0] for k in others])
        v = np.array([full[k][1] for k in others])
        w = 1 / v
        mu = float((w * a).sum() / w.sum())
        tau = float(np.sqrt(max(0.0, a.var(ddof=1) - v.mean()))) if len(a) > 1 else 1.0
        # 95% of the other sites' malignant cases fall below the cutoff once aligned
        zc = np.concatenate([(logit(streams[k][0]) + full[k][0])[streams[k][1] == 0]
                             for k in others])
        cut = float(np.quantile(sig(zc), target_sens))
        # the same rule on the raw (unrecalibrated) scale, for the comparison arm
        zr = np.concatenate([logit(streams[k][0])[streams[k][1] == 0] for k in others])
        cut_raw = float(np.quantile(sig(zr), target_sens))
        rows.append(dict(site=s, mu=mu, tau=max(tau, min_tau), tau_raw=tau, cutoff=cut,
                         cutoff_raw=cut_raw,
                         own_full_offset=full[s][0], own_offset_var=full[s][1],
                         n=len(streams[s][1])))
    return pd.DataFrame(rows).set_index('site')


def recalibrate_stream(p, y, mu, sd, cutoff, delay=DELAY, labels='referred', force_refer=None):
    """Recalibrate one site's stream. labels: 'referred' | 'all' | 'none' (prior only).

    mu may be an array (one prior mean per sample, e.g. a companion stream's current offset).
    force_refer: optional boolean array of patients referred whatever the score says (e.g.
    O-RADS 4-5 on ultrasound); they are operated on and so also return a label.

    Returns a frame with q (recalibrated P(benign)), offset, referred, n_labels (labels the
    offset for that sample was fitted on).
    """
    z = logit(p)
    y = np.asarray(y, float)
    n = len(z)
    q, off = np.empty(n), np.empty(n)
    ref, nl = np.zeros(n, bool), np.zeros(n, int)
    for i in range(n):
        k = max(0, i - delay)
        use = {'referred': ref[:k], 'all': np.ones(k, bool), 'none': np.zeros(k, bool)}[labels]
        a = map_offset(z[:k][use], y[:k][use], float(np.broadcast_to(mu, n)[i]), sd)
        off[i], nl[i] = a, int(use.sum())
        q[i] = sig(z[i] + a)
        ref[i] = q[i] < cutoff or (force_refer is not None and bool(force_refer[i]))
    return pd.DataFrame({'q': q, 'offset': off, 'referred': ref, 'n_labels': nl})


def recalibrate_sites(streams, delay=DELAY, labels='referred', min_tau=MIN_TAU,
                      target_sens=TARGET_SENS, force_refer=None):
    """Recalibrate every site against its leave-one-site-out prior.

    Returns ({site: frame from recalibrate_stream}, priors frame).
    """
    pri = site_priors(streams, min_tau=min_tau, target_sens=target_sens)
    out = {}
    for s, (p, y) in streams.items():
        r = pri.loc[s]
        out[s] = recalibrate_stream(p, y, r['mu'], r['tau'], r['cutoff'], delay=delay,
                                    labels=labels,
                                    force_refer=None if force_refer is None else force_refer[s])
    return out, pri


def calibration_metrics(y_benign, q_benign):
    """AUC, Brier, calibration intercept (slope fixed at 1) and slope, malignant-positive."""
    from sklearn.metrics import roc_auc_score
    y = 1 - np.asarray(y_benign, int)               # 1 = malignant
    p = 1 - np.asarray(q_benign, float)             # P(malignant)
    z = logit(p)
    # intercept with slope fixed at 1 = offset that best re-aligns the scale
    a, _ = mle_offset(z, y)
    # slope (and its own intercept) by unpenalised logistic regression on the logit;
    # logits are bounded at +-10 (P = 4.5e-5) so saturated raw scores cannot blow it up
    from sklearn.linear_model import LogisticRegression
    zz = np.clip(z, -10, 10).reshape(-1, 1)
    b1 = float(LogisticRegression(C=1e6, max_iter=5000).fit(zz, y).coef_[0, 0])
    return dict(n=len(y), AUC=float(roc_auc_score(y, p)),
                Brier=float(np.mean((p - y) ** 2)), cal_intercept=float(a),
                cal_slope=float(b1), mean_pred=float(p.mean()), prevalence=float(y.mean()))
