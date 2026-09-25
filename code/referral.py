"""Confidence-guided referral rule (Section 2.5 of the article).

Eq. (1)  c_i = max_k p_ik; report argmax_k p_ik when c_i >= tau, otherwise refer.
Eq. (2)  R(tau), the share of referred images, and A(tau), the accuracy on the retained images.
Eq. (3)  expected calibration error (ECE) over M = 10 equal-width bins.
Algorithm 1 applies Eqs. (1)-(3) to a labeled image set, overall and per source.
"""
import numpy as np

TAU = 0.70
TAUS = [0.6, 0.7, 0.8, 0.9]


def confidence(proba):
    """Eq. (1): confidence c_i and predicted class for each row of softmax outputs."""
    proba = np.atleast_2d(np.asarray(proba, dtype=float))
    return proba.max(axis=1), proba.argmax(axis=1)


def referral_decision(proba, class_names, tau=TAU):
    """Eq. (1) for one image: report the arg-max class when c >= tau, otherwise refer."""
    c, k = confidence(proba)
    c, name = float(c[0]), class_names[int(k[0])]
    if c >= tau:
        return {"action": "report", "class": name, "confidence": c,
                "text": f"Report: {name} (confidence {c:.2f} >= {tau:.2f})"}
    return {"action": "refer", "class": name, "confidence": c,
            "text": f"Refer to a radiologist (confidence {c:.2f} < {tau:.2f}; top class {name})"}


def referral_share_and_accuracy(conf, correct, tau):
    """Eq. (2): R(tau) and A(tau); A is None when no image is retained."""
    keep = conf >= tau
    return float(1 - keep.mean()), (float(correct[keep].mean()) if keep.any() else None)


def expected_calibration_error(conf, correct, n_bins=10):
    """Eq. (3): ECE over equal-width bins (a, b] of the confidence."""
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            ece += s.mean() * abs(correct[s].mean() - conf[s].mean())
    return float(ece)


def referral_row(conf, correct, y, p, mask, tau, tb=1):
    """Eq. (2) on the images selected by mask, with the error and TB sensitivity counts."""
    keep = mask & (conf >= tau)
    tbk = keep & (y == tb)
    return {
        "n": int(mask.sum()),
        "referred_frac": float(1 - keep.sum() / max(1, mask.sum())),
        "errors_all": int((mask & ~correct).sum()),
        "errors_retained": int((keep & ~correct).sum()),
        "acc_retained": float(correct[keep].mean()) if keep.any() else None,
        "tb_sens_retained": [int((tbk & (p == tb)).sum()), int(tbk.sum())],
    }


def referral_analysis(conf, y, p, source, sources, taus=TAUS, tb=1):
    """Algorithm 1: R(tau) and A(tau) overall and per source for each tau, then the ECE."""
    correct = y == p
    everything = np.ones(len(y), bool)
    table = {str(t): {"All": referral_row(conf, correct, y, p, everything, t, tb),
                      **{s: referral_row(conf, correct, y, p, source == s, t, tb) for s in sources}}
             for t in taus}
    return table, expected_calibration_error(conf, correct)
