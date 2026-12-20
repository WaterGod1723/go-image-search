"""Round 19 residual SearchVerifier shared helpers (pre-registered, frozen).

Design: team/designs/round19_residual_verifier.md (MP-frozen Round 19 spec:
team/BOARD.md Round 19 + team/ideas/round19_residual_verification.md).

Final score (single definition, train/eval consistent):
    s_O_hybrid(q,k) = raw late_sim(q,k) inside O global top-50, -inf outside
                      (evaluate_mv.late_similarities + mask_to_topk)
    beta            = 1.0 / 0.07   (O training --late-temp 0.07; fixed constant)
    s_O_norm(q,k)   = beta * s_O_hybrid(q,k)
    s_final(q,k)    = s_O_norm(q,k) + g_theta(q,k)       (g = 54ch SearchVerifyHead)
    V_res           = beta * hsim + scatter_zero(g)      (eval; -inf outside top-50)

This module is NEW.  It does not modify any earlier file, run or weight.
"""

import numpy as np
import torch

from evaluate_mv import late_similarities
from eval_pair_verifier import CONDS, REG_CONDS

# ---------------------------------------------------------------------------
# frozen constants
# ---------------------------------------------------------------------------

RESIDUAL_MODE = "O_hybrid_over_0.07_plus_g"
RESIDUAL_BASE = "evaluate_mv.late_similarities*mask_to_topk(topk=50)"
O_LATE_TEMP = 0.07
RESIDUAL_BETA = 1.0 / 0.07                 # 14.285714285714286

# exact integer thresholds are derived from counts; these are the ratios.
VAL_ELIGIBLE_TOL = 0.01                    # 1pt regular regression tolerance
VAL_ELIGIBLE_SIM_OCCL_MIN = 0.85           # 374/440
VAL_GATE_SIM_OCCL_MIN = 0.90               # 396/440

# Round 13 val-only alignment T reference (in-pool n=439; runs/r13_s1_eval/
# diag_val.json, exact float values; report §3.3 rounds them to 3.1499 /
# 0.015689 / 0.4560).  Used only as a frontend-unchanged sanity reference.
ALIGN_T_REF_R13 = {
    "theta_deg_inpool_median": 3.149946689605713,
    "scale_abs_inpool_median": 0.015688538551330566,
    "shift_px_inpool_median": 0.45599886775016785,
    "align_top1_r1": 0.9068182110786438,
    "align_top1_correct": 399,
    "num_queries": 440,
    "inpool_count": 439,
    "source": "runs/r13_s1_eval/diag_val.json (val sim_occl, Round 13)",
}


def residual_ckpt_fields():
    """Metadata block written into every Round 19 checkpoint."""
    return {
        "residual_mode": RESIDUAL_MODE,
        "residual_beta": float(RESIDUAL_BETA),
        "residual_base": RESIDUAL_BASE,
    }


def check_residual_ckpt(ckpt, context="checkpoint"):
    """Assert a loaded checkpoint carries the frozen residual metadata.

    Raises RuntimeError when any field is missing or differs (MP frozen:
    missing/mismatch must error).
    """
    if not isinstance(ckpt, dict):
        raise RuntimeError("%s: not a dict checkpoint" % context)
    mode = ckpt.get("residual_mode")
    beta = ckpt.get("residual_beta")
    base = ckpt.get("residual_base")
    if mode != RESIDUAL_MODE:
        raise RuntimeError(
            "%s: residual_mode mismatch: expected %r got %r"
            % (context, RESIDUAL_MODE, mode)
        )
    if beta is None:
        raise RuntimeError("%s: residual_beta missing" % context)
    try:
        beta_f = float(beta)
    except Exception:
        raise RuntimeError("%s: residual_beta not numeric: %r" % (context, beta))
    if abs(beta_f - RESIDUAL_BETA) > 1e-12:
        raise RuntimeError(
            "%s: residual_beta mismatch: expected %.17g got %.17g"
            % (context, RESIDUAL_BETA, beta_f)
        )
    if base != RESIDUAL_BASE:
        raise RuntimeError(
            "%s: residual_base mismatch: expected %r got %r"
            % (context, RESIDUAL_BASE, base)
        )
    return {"mode": mode, "beta": beta_f, "base": base}


# ---------------------------------------------------------------------------
# raw late similarity for a candidate block (training side)
# ---------------------------------------------------------------------------

def late_sim_pairs(qt, gt_cand):
    """Raw late MaxSim for B queries x K candidate tokens.

    qt: [B, M, D] query tokens (L2-normalized by O);
    gt_cand: [B, K, M, D] candidate tokens.
    Returns [B, K] = mean_m max_n <q_m, c_n> (NO mask / weight / temperature).

    Implementation calls evaluate_mv.late_similarities on every (query, pair)
    directly, so it is bit-identical to the frozen definition (smoke: 0 diff).
    """
    B = int(qt.shape[0])
    K = int(gt_cand.shape[1])
    if B == 0 or K == 0:
        return qt.new_zeros((B, K))
    rows = []
    for b in range(B):
        row = []
        for k in range(K):
            row.append(late_similarities(qt[b:b + 1], gt_cand[b, k:k + 1])[0, 0])
        rows.append(torch.stack(row))
    return torch.stack(rows, 0)


# ---------------------------------------------------------------------------
# exact integer count helpers
# ---------------------------------------------------------------------------

def recall1_count(metric_rec):
    """Exact integer correct count from a metrics_from_sim recall@1 record."""
    n = int(metric_rec["num_queries"])
    r1 = float(metric_rec["recall@1"])
    return int(round(r1 * n)), n


def regular_count_ok(correct, o_correct, n, tol=VAL_ELIGIBLE_TOL):
    """Exact integer test: correct/n >= o_correct/n - tol (tol fraction).

    Uses 100*correct >= 100*o_correct - round(tol*100)*n so float32 recall
    values can never flip a boundary (e.g. 431/440 >= 435/440 - 1pt).
    """
    tol_pct = int(round(float(tol) * 100.0))
    return int(100 * int(correct)) >= int(100 * int(o_correct)) - tol_pct * int(n)


def sim_occl_count_ok(correct, n, min_ratio=VAL_ELIGIBLE_SIM_OCCL_MIN):
    pct = int(round(float(min_ratio) * 100.0))
    return int(100 * int(correct)) >= pct * int(n)


# ---------------------------------------------------------------------------
# val model selection (Round 19 new rule; do not reuse Round 13 selector)
# ---------------------------------------------------------------------------

def select_best_epoch_resv(val_history, o_val_hybrid, tol=VAL_ELIGIBLE_TOL,
                           sim_occl_min=VAL_ELIGIBLE_SIM_OCCL_MIN):
    """Round 19 pre-registered selection.

    eligible iff on val:
      clean/rot/sim/sim_extra verify_top50 R@1 >= O_val hybrid_top50 - 1pt
      AND sim_occl verify_top50 R@1 >= 0.85 (exact integer counts);
    among eligible pick max val sim_occl R@1 (tie: 5-cond mean, earlier epoch);
    if no eligible -> fallback = max 5-cond mean (tie: earlier epoch),
    fallback_used=True (test_allowed will be False).

    Adds rec["eligible"] and rec["mean5_verify_r1"] to each record.
    """
    eligible = []
    for rec in val_history:
        vtop = rec["verify_top50"]
        ok = True
        details = {}
        for c in REG_CONDS:
            correct, n = recall1_count(vtop[c])
            o_correct = int(round(float(o_val_hybrid[c]) * n))
            ok_c = regular_count_ok(correct, o_correct, n, tol=tol)
            details[c] = {
                "correct": int(correct), "o_correct": int(o_correct), "n": int(n),
                "ok": bool(ok_c),
            }
            if not ok_c:
                ok = False
        sim_correct, n_sim = recall1_count(vtop["sim_occl"])
        ok_sim = sim_occl_count_ok(sim_correct, n_sim, min_ratio=sim_occl_min)
        details["sim_occl"] = {
            "correct": int(sim_correct), "n": int(n_sim),
            "ok": bool(ok_sim), "min_ratio": float(sim_occl_min),
        }
        if not ok_sim:
            ok = False
        rec["eligible"] = bool(ok)
        rec["eligible_detail"] = details
        mean5 = sum(float(vtop[c]["recall@1"]) for c in CONDS) / float(len(CONDS))
        rec["mean5_verify_r1"] = float(mean5)
        if ok:
            eligible.append(rec)
    if eligible:
        best = max(
            eligible,
            key=lambda r: (
                r["verify_top50"]["sim_occl"]["recall@1"],
                r["mean5_verify_r1"],
                -r["epoch"],
            ),
        )
        return int(best["epoch"]), False
    best = max(val_history, key=lambda r: (r["mean5_verify_r1"], -r["epoch"]))
    return int(best["epoch"]), True


def build_val_gate(best_val, o_val_hybrid, fallback_used, checks,
                   tol=VAL_ELIGIBLE_TOL, gate_min=VAL_GATE_SIM_OCCL_MIN):
    """Round 19 val->test gate (exact integer counts + checks)."""
    vtop = best_val["verify_top50"]
    sim_correct, n = recall1_count(vtop["sim_occl"])
    sim_ratio = float(vtop["sim_occl"]["recall@1"])
    sim_pass = bool((not fallback_used) and sim_occl_count_ok(sim_correct, n, min_ratio=gate_min))
    reg_ok = True
    reg_delta_pt = {}
    reg_detail = {}
    for c in CONDS:
        correct, nc = recall1_count(vtop[c])
        o_correct = int(round(float(o_val_hybrid[c]) * nc))
        ok_c = regular_count_ok(correct, o_correct, nc, tol=tol)
        if c in REG_CONDS and not ok_c:
            reg_ok = False
        reg_delta_pt[c] = float((float(vtop[c]["recall@1"]) - float(o_val_hybrid[c])) * 100.0)
        reg_detail[c] = {
            "correct": int(correct), "o_correct": int(o_correct), "n": int(nc),
            "ok": bool(ok_c),
        }
    checks_pass = bool(all(bool(v) for v in checks.values()))
    passed = bool((not fallback_used) and sim_pass and reg_ok and checks_pass)
    return {
        "rule": ("test may be evaluated once iff best selected epoch is eligible "
                 "(not fallback) AND val verify_top50 sim_occl R@1 >= 0.90 "
                 "(exact integer: 100*correct >= 90*n) AND clean/rot/sim/sim_extra "
                 "regress <= 1pt vs O_val hybrid_top50 AND all checks pass"),
        "sim_occl_min": float(gate_min),
        "regression_tol_pt": float(tol * 100.0),
        "val_sim_occl": float(sim_ratio),
        "val_sim_occl_count": int(sim_correct),
        "num_val_queries": int(n),
        "eligible": bool(not fallback_used),
        "fallback_used": bool(fallback_used),
        "sim_occl_pass": bool(sim_pass),
        "reg_pass": bool(reg_ok),
        "checks_pass": bool(checks_pass),
        "checks": checks,
        "reg_delta_pt_vs_O": reg_delta_pt,
        "reg_detail": reg_detail,
        "pass": bool(passed),
        "test_allowed": bool(passed),
    }


# ---------------------------------------------------------------------------
# residual diagnostics (evaluation side, per condition)
# ---------------------------------------------------------------------------

def _arr_stats(x):
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": None, "std": None, "median": None,
                "q10": None, "q90": None, "min": None, "max": None}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "q10": float(np.quantile(a, 0.10)),
        "q90": float(np.quantile(a, 0.90)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _topk_stats(mat, include_abs=False):
    """Stats over a [Q, k] top-k candidate score matrix."""
    m = np.asarray(mat, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    pair = _arr_stats(m)
    spread = (m.max(axis=1) - m.min(axis=1)) if m.shape[1] > 0 else np.zeros(m.shape[0])
    out = dict(pair)
    out["spread_mean"] = float(spread.mean()) if spread.size else None
    out["spread_median"] = float(np.median(spread)) if spread.size else None
    if include_abs:
        am = np.abs(m)
        out["mean_abs"] = float(am.mean()) if am.size else None
        out["max_abs"] = float(am.max()) if am.size else None
    return out


def _rank_rows(mat):
    """Average-rank (tie-aware) rank transform along axis=1 (1-based)."""
    m = np.asarray(mat, dtype=np.float64)
    q, k = m.shape
    out = np.empty_like(m)
    for i in range(q):
        row = m[i]
        order = np.argsort(row, kind="mergesort")
        s = row[order]
        a = 0
        while a < k:
            b = a + 1
            while b < k and s[b] == s[a]:
                b += 1
            avg_rank = 0.5 * (a + 1 + b)      # mean of 1-based positions a+1..b
            out[i, order[a:b]] = avg_rank
            a = b
    return out


def _row_rank_corr(a, b):
    """Spearman rank correlation per row; returns mean/median/count."""
    ra = _rank_rows(a)
    rb = _rank_rows(b)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra * ra).sum(axis=1) * (rb * rb).sum(axis=1))
    valid = den > 1e-12
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"mean": None, "median": None, "n_queries_valid": 0}
    corr = (ra * rb).sum(axis=1)[valid] / den[valid]
    return {
        "mean": float(corr.mean()),
        "median": float(np.median(corr)),
        "n_queries_valid": int(n_valid),
    }


def residual_diag_condition(labels_cpu, hsim_cpu, V_res_cpu,
                            so_raw_topk, g_topk, beta):
    """Per-condition residual diagnostics (ideas §6.2, frozen definitions).

    labels_cpu: [Q] long; hsim_cpu / V_res_cpu: [Q, N] float (-inf outside);
    so_raw_topk: [Q, k] raw late_sim on the O global top-k candidates;
    g_topk: [Q, k] learned residual scalar g on those candidates;
    beta: constant scale applied to the base score.
    """
    labels = np.asarray(labels_cpu.detach().cpu().numpy(), dtype=np.int64).reshape(-1)
    hsim = np.asarray(hsim_cpu.detach().cpu().numpy(), dtype=np.float64)
    vres = np.asarray(V_res_cpu.detach().cpu().numpy(), dtype=np.float64)
    so_raw = np.asarray(so_raw_topk.detach().cpu().numpy(), dtype=np.float64)
    g = np.asarray(g_topk.detach().cpu().numpy(), dtype=np.float64)
    beta_f = float(beta)
    so_norm = so_raw * beta_f

    h_pred = hsim.argmax(axis=1)
    v_pred = vres.argmax(axis=1)
    o_ok = (h_pred == labels)
    v_ok = (v_pred == labels)
    changed = (v_pred != h_pred)
    fixed = int((~o_ok & v_ok).sum())
    broken = int((o_ok & ~v_ok).sum())
    o_correct = int(o_ok.sum())
    o_wrong = int((~o_ok).sum())
    preserved_when_o_correct = int((o_ok & v_ok).sum())

    abs_g = np.abs(g)
    if abs_g.ndim == 1:
        abs_g = abs_g[None, :]
    changed_pairs = np.broadcast_to(changed[:, None], abs_g.shape)
    g_abs_changed = abs_g[changed_pairs]
    g_abs_preserved = abs_g[~changed_pairs]

    so_raw_stats = _topk_stats(so_raw)
    so_norm_stats = _topk_stats(so_norm)
    g_stats = _topk_stats(g, include_abs=True)
    spread_base = so_norm_stats["spread_mean"]
    spread_g = g_stats["spread_mean"]
    ratio = None
    if spread_g is not None and spread_base is not None:
        ratio = float(spread_g / (spread_base + 1e-8))
    corr = _row_rank_corr(g, so_raw)

    return {
        "num_queries": int(labels.shape[0]),
        "topk": int(g.shape[1]) if g.ndim == 2 else 0,
        "s_o_raw_stats": so_raw_stats,
        "s_o_norm_stats": so_norm_stats,
        "g_stats": g_stats,
        "g_over_base_ratio": ratio,
        "rank_change_rate_vs_O": float(changed.mean()) if changed.size else None,
        "rank_change_count": int(changed.sum()),
        "flip_vs_O": {
            "fixed": fixed, "broken": broken, "net": fixed - broken,
            "base_wrong": o_wrong, "new_wrong": int((~v_ok).sum()),
            "num_queries": int(labels.shape[0]),
        },
        "top1_preserved_when_o_correct": {
            "o_correct": o_correct,
            "preserved": preserved_when_o_correct,
            "broken": broken,
            "preserved_rate": float(preserved_when_o_correct / o_correct) if o_correct > 0 else None,
            "fixed_when_o_wrong": fixed,
            "o_wrong": o_wrong,
            "fixed_rate_when_o_wrong": float(fixed / o_wrong) if o_wrong > 0 else None,
        },
        "g_abs_flipped_vs_preserved": {
            "flipped_queries": int(changed.sum()),
            "preserved_queries": int((~changed).sum()),
            "n_pairs_flipped": int(g_abs_changed.size),
            "n_pairs_preserved": int(g_abs_preserved.size),
            "mean_abs_g_on_flipped": (
                float(g_abs_changed.mean()) if g_abs_changed.size else None),
            "mean_abs_g_on_preserved": (
                float(g_abs_preserved.mean()) if g_abs_preserved.size else None),
        },
        "candidate_g_rank_corr_with_s_o": corr,
    }


def residual_diag_summary(by_condition, beta):
    """Aggregate per-condition residual_diag into the eval JSON block."""
    reg_spreads = []
    for c in REG_CONDS:
        if c in by_condition:
            v = by_condition[c]["g_stats"]["spread_mean"]
            if v is not None:
                reg_spreads.append(float(v))
    occ_spread = None
    if "sim_occl" in by_condition:
        occ_spread = by_condition["sim_occl"]["g_stats"]["spread_mean"]
    occ_ratio = None
    if occ_spread is not None and reg_spreads:
        occ_ratio = float(occ_spread / (float(np.mean(reg_spreads)) + 1e-8))
    reg_rc = [by_condition[c]["rank_change_rate_vs_O"] for c in REG_CONDS
              if c in by_condition and by_condition[c]["rank_change_rate_vs_O"] is not None]
    occ_rc = None
    if "sim_occl" in by_condition:
        occ_rc = by_condition["sim_occl"]["rank_change_rate_vs_O"]
    return {
        "definition": (
            "s_o_raw = late_sim on O global top-50; s_o_norm = beta*s_o_raw; "
            "g = SearchVerifyHead scalar on the same top-50 candidates; "
            "rank_change_rate_vs_O = fraction of queries with argmax(V_res) != "
            "argmax(hsim); g_abs_flipped_vs_preserved groups top-50 |g| by "
            "whether the query's top-1 changed; occ_ratio = g spread_mean "
            "(sim_occl) / mean g spread_mean over clean/rot/sim/sim_extra; "
            "candidate_g_rank_corr_with_s_o = per-query Spearman(g, s_o_raw) "
            "over the top-50 candidates.  Diagnostics only (not criteria)."
        ),
        "beta": float(beta),
        "by_condition": by_condition,
        "occ_ratio": occ_ratio,
        "g_spread_mean_by_condition": {
            c: by_condition[c]["g_stats"]["spread_mean"] for c in by_condition
        },
        "g_over_base_ratio_by_condition": {
            c: by_condition[c]["g_over_base_ratio"] for c in by_condition
        },
        "rank_change_rate_vs_O": {
            "regular_mean": float(np.mean(reg_rc)) if reg_rc else None,
            "occl": occ_rc,
            "per_condition": {
                c: by_condition[c]["rank_change_rate_vs_O"] for c in by_condition
            },
        },
    }
