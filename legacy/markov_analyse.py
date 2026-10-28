import numpy as np
import matplotlib.pyplot as plt
import argparse
from utils.config import load_config
from pathlib import Path

np.set_printoptions(linewidth=np.inf)


def load_count_matrices(beta: float, h: float, rc: str, c_matrix_in: str | None = None) -> tuple[list[int], dict[int, np.ndarray]]:
    if c_matrix_in is not None:
        data_path = Path(c_matrix_in)
    else:
        data_path = Path("data") / f"C_matrices_{beta:.3f}_{h:.3f}_{rc}.npz"
        if not data_path.exists() and rc == "cnn":
            legacy = Path("data") / f"C_matrices_{beta:.3f}_{h:.3f}.npz"
            if legacy.exists():
                data_path = legacy

    if not data_path.exists():
        raise FileNotFoundError(f"Missing count-matrix file: {data_path}")

    data = np.load(str(data_path))
    m_list = sorted(int(k.split("m")[-1]) for k in data.keys())
    C_dict: dict[int, np.ndarray] = {m: data[f"C_m{m}"] for m in m_list}
    return m_list, C_dict


def counts_to_transition_matrices(m_list: list[int], C_dict: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    T_dict: dict[int, np.ndarray] = {}
    for m in m_list:
        C = np.asarray(C_dict[m], dtype=float)
        row_sums = C.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            T = np.where(row_sums > 0, C / row_sums, 0.0)
        T_dict[m] = T
    return T_dict


def stochasticity_checks(T):
    row_sums = T.sum(axis=1)
    neg = np.any(T < -1e-12)
    return row_sums.min(), row_sums.max(), neg


def implied_timescales(T, tau):
    eigvals, _ = np.linalg.eig(T)
    eigvals = np.real(eigvals)
    idx = np.argsort(-eigvals)
    eigvals = eigvals[idx]
    nontrivial = eigvals[1:6]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        its = -tau / np.log(nontrivial)
    return eigvals, its


def locality_metric(T, band_radius=1):
    S = T.shape[0]
    total = T.sum()
    band_total = 0.0

    for i in range(S):
        j_min = max(0, i - band_radius)
        j_max = min(S, i + band_radius + 1)
        band_total += T[i, j_min:j_max].sum()

    return band_total / total


def ck_test(T_tau, T_2tau):
    T_pred = T_tau @ T_tau
    diff = T_pred - T_2tau
    return np.max(np.abs(diff)), np.linalg.norm(diff)


def stationary_distribution(T):
    eigvals, eigvecs = np.linalg.eig(T.T)
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)

    idx = np.argmin(np.abs(eigvals - 1.0))
    pi = eigvecs[:, idx]

    j = np.argmax(np.abs(pi))
    if pi[j] < 0:
        pi = -pi
    pi = np.maximum(pi, 0)
    pi /= pi.sum()
    return pi


def mfpt_A_to_B(T, tau, A_states, B_states):
    S = T.shape[0]
    all_states = np.arange(S)

    mask_R = np.ones(S, dtype=bool)
    mask_R[B_states] = False
    R = all_states[mask_R]

    T_RR = T[np.ix_(R, R)]
    I = np.eye(len(R))
    one = np.ones(len(R))

    try:
        t_R = np.linalg.solve(I - T_RR, tau * one)
    except np.linalg.LinAlgError:
        #print("Warning: Singular matrix encountered in MFPT calculation, returning inf")
        return np.inf

    # Ensure non-negative times
    t_R = np.maximum(t_R, 0)

    mfpts_A = []
    for a in A_states:
        idx_a = np.where(R == a)[0]
        if len(idx_a) > 0:
            mfpts_A.append(t_R[idx_a[0]])
        else:
            # A state is in B_states, return large value
            return np.inf

    MFPT_AB = np.mean(mfpts_A)
    return MFPT_AB


def bootstrap_J_AB_from_counts(C,
                               tau,
                               A_states,
                               B_states,
                               n_boot=500,
                               rng_seed=None):
    rng = np.random.default_rng(rng_seed)

    C = np.asarray(C, dtype=float)
    S = C.shape[0]

    row_sums = C.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        T_central = np.where(row_sums > 0, C / row_sums, 0.0)

    MFPT_AB = mfpt_A_to_B(T_central, tau, A_states, B_states)
    k_AB = 1.0 / MFPT_AB
    J_AB = k_AB / (64 * 64)

    p = np.zeros_like(T_central)
    row_sums_int = C.sum(axis=1)
    for i in range(S):
        Ni = row_sums_int[i]
        if Ni > 0:
            p[i] = C[i] / Ni
        else:
            p[i, :] = 0.0

    J_samples = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        C_b = np.zeros_like(C)
        for i in range(S):
            Ni = row_sums_int[i]
            if Ni > 0:
                C_b[i] = rng.multinomial(Ni, p[i])
            else:
                C_b[i, :] = 0

        C_b_float = C_b.astype(float)
        row_sums_b = C_b_float.sum(axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            T_b = np.where(row_sums_b > 0, C_b_float / row_sums_b, 0.0)

        MFPT_b = mfpt_A_to_B(T_b, tau, A_states, B_states)
        
        # Skip if MFPT calculation failed (returned inf)
        if not np.isfinite(MFPT_b):
            continue
            
        k_b = 1.0 / MFPT_b
        J_samples[b] = k_b / (64 * 64)

    J_mean = np.mean(J_samples)
    J_std = np.std(J_samples, ddof=1)
    J_low, J_high = np.percentile(J_samples, [2.5, 97.5])

    stats = {
        "J_central": J_AB,
        "J_mean": J_mean,
        "J_std": J_std,
        "J_ci_95": (J_low, J_high),
    }
    return stats


def lumped_basin_metrics(T, tau, A_states, B_states):
    pi = stationary_distribution(T)

    wA = pi[A_states].astype(float)
    if wA.sum() > 0:
        wA /= wA.sum()
    else:
        wA = np.ones(len(A_states), dtype=float) / len(A_states)

    wB = pi[B_states].astype(float)
    if wB.sum() > 0:
        wB /= wB.sum()
    else:
        wB = np.ones(len(B_states), dtype=float) / len(B_states)

    P_AA = float(np.sum(wA[:, None] * T[np.ix_(A_states, A_states)]))
    P_AB = float(np.sum(wA[:, None] * T[np.ix_(A_states, B_states)]))
    P_BB = float(np.sum(wB[:, None] * T[np.ix_(B_states, B_states)]))
    P_BA = float(np.sum(wB[:, None] * T[np.ix_(B_states, A_states)]))

    pi_A = float(pi[A_states].sum())
    pi_B = float(pi[B_states].sum())

    MFPT_AB = float(mfpt_A_to_B(T, tau, A_states, B_states))
    k_AB = float(1.0 / MFPT_AB)
    J_AB = float(k_AB / (64 * 64))

    return {
        "P_AA": P_AA,
        "P_AB": P_AB,
        "P_BB": P_BB,
        "P_BA": P_BA,
        "pi_A": pi_A,
        "pi_B": pi_B,
        "MFPT_AB": MFPT_AB,
        "k_AB": k_AB,
        "J_AB": J_AB,
    }


def rank_better_is_smaller(values):
    """Rank an array where smaller values get better (lower) ranks.
    Non-finite values get the worst rank.
    Returns ranks as 0-indexed (best rank is 0)."""
    values = np.asarray(values, dtype=float)
    n = len(values)

    # Initialize ranks with worst value
    ranks = np.full(n, n, dtype=float)

    # Identify finite values
    finite_mask = np.isfinite(values)

    if np.sum(finite_mask) > 0:
        finite_indices = np.where(finite_mask)[0]
        finite_values = values[finite_indices]

        # Sort indices by value (ascending, so smaller is better)
        sorted_idx = np.argsort(finite_values)

        # Assign ranks 0, 1, 2, ... to sorted positions
        for rank, idx_in_finite in enumerate(sorted_idx):
            original_idx = finite_indices[idx_in_finite]
            ranks[original_idx] = rank

    return ranks


def resample_count_matrix_to_samples(C_original: np.ndarray, target_samples_per_row: int, rng_seed: int | None = None) -> np.ndarray:
    """Resample a count matrix to a target number of samples per row.

    For each row, resamples transitions using the row's empirical distribution.
    """
    rng = np.random.default_rng(rng_seed)
    S = C_original.shape[0]
    C_resampled = np.zeros_like(C_original, dtype=float)

    for i in range(S):
        original_row = np.asarray(C_original[i], dtype=float)
        original_count = original_row.sum()

        if original_count == 0:
            # Empty row stays empty
            C_resampled[i] = 0.0
        else:
            # Get transition probabilities from original row
            p_i = original_row / original_count
            # Draw actual samples (capped at original count)
            actual_samples = min(int(target_samples_per_row), int(original_count))
            C_resampled[i] = rng.multinomial(actual_samples, p_i).astype(float)

    return C_resampled


def choose_best_lag_score(ms, J, ck, PAA, its_change):
    ms = np.asarray(ms)
    J = np.asarray(J, dtype=float)  # kept for compatibility but not used in scoring
    ck = np.asarray(ck, dtype=float)
    PAA = np.asarray(PAA, dtype=float)  # kept for compatibility but not used in scoring
    its_change = np.asarray(its_change, dtype=float)

    # Rank both metrics (smaller is better for both)
    rank_its = rank_better_is_smaller(its_change)
    rank_ck = rank_better_is_smaller(ck)

    score = rank_its

    # Find best lag by ITS stability, tie-break by CK error and then smallest m.
    best_score = np.min(score)
    candidates = np.where(score == best_score)[0]
    best_ck_rank = np.min(rank_ck[candidates])
    candidates = candidates[rank_ck[candidates] == best_ck_rank]
    best_idx = candidates[np.argmin(ms[candidates])]

    return {
        "best_idx": int(best_idx),
        "best_m": int(ms[best_idx]),
        "score": score,
        "its_change": its_change,
        "rank_its": rank_its,
        "rank_ck": rank_ck,
    }


def analyse_one(beta: float, h: float, rc: str, n_boot: int, rng_seed: int | None, verbose: bool,
                c_matrix_in: str | None = None) -> list[dict]:
    m_list, C_dict = load_count_matrices(beta, h, rc=rc, c_matrix_in=c_matrix_in)
    T_dict = counts_to_transition_matrices(m_list, C_dict)

    if verbose:
        print("\n=== MSM Analysis ===")

    records: list[dict] = []

    for m in m_list:
        T = T_dict[m]
        tau = m * 1.0

        if verbose:
            print(f"\n--- Lag m={m}, tau={tau} ---")

        rmin, rmax, neg = stochasticity_checks(T)
        eigvals, its = implied_timescales(T, tau)
        loc = locality_metric(T, band_radius=1)

        S_local = T.shape[0]
        A_states = np.array([0])
        B_states = np.array([S_local - 1])

        metrics = lumped_basin_metrics(T, tau, A_states, B_states)
        P_AA = metrics["P_AA"]
        P_AB = metrics["P_AB"]
        P_BB = metrics["P_BB"]
        P_BA = metrics["P_BA"]
        pi_A = metrics["pi_A"]
        pi_B = metrics["pi_B"]
        MFPT_AB = metrics["MFPT_AB"]
        k_AB = metrics["k_AB"]

        A_candidates = [
            np.array([0]),
            np.array([0, 1]) if S_local >= 2 else np.array([0]),
            np.array([0, 1, 2]) if S_local >= 3 else np.array([0]),
        ]
        candidate_metrics = []
        for A_cand in A_candidates:
            cand = lumped_basin_metrics(T, tau, A_cand, B_states)
            candidate_metrics.append((A_cand, cand))

        ck_max = np.nan
        ck_fro = np.nan
        if 2 * m in T_dict:
            ck_max, ck_fro = ck_test(T, T_dict[2 * m])

        C = C_dict[m]
        stats = bootstrap_J_AB_from_counts(
            C,
            tau,
            A_states,
            B_states,
            n_boot=int(n_boot),
            rng_seed=rng_seed,
        )

        J_central = float(stats["J_central"])
        J_low, J_high = stats["J_ci_95"]
        J_std = float(stats["J_std"])

        if verbose:
            print(f"Row sum min/max: {rmin:.6f}, {rmax:.6f}")
            print(f"Any negative entries: {neg}")
            print("Eigenvalues:", eigvals[:5])
            print(f"Locality (±1 bin): {loc:.4f}")
            print(f"P(A->A): {P_AA:.6f}")
            print(f"P(A->B): {P_AB:.6f}")
            print(f"P(B->B): {P_BB:.6f}")
            print(f"P(B->A): {P_BA:.6f}")
            print(f"pi(A): {pi_A:.6f}")
            print(f"pi(B): {pi_B:.6f}")
            print(f"MFPT A->B: {MFPT_AB:.6f}")
            print(f"k_AB: {k_AB:.6e}")

            print("Candidate lumped A basins:")
            for A_cand, cand in candidate_metrics:
                label = "{" + ",".join(str(int(x)) for x in A_cand) + "}"
                print(
                    f"  A={label}: "
                    f"P(A->A)={cand['P_AA']:.6f}, "
                    f"P(A->B)={cand['P_AB']:.6f}, "
                    f"pi(A)={cand['pi_A']:.6f}, "
                    f"MFPT={cand['MFPT_AB']:.6f}, "
                    f"k_AB={cand['k_AB']:.6e}, "
                    f"J_AB={cand['J_AB']:.6e}"
                )

            if np.isfinite(ck_max):
                print(f"CK max abs error (2tau vs T(tau)^2): {ck_max:.6e}")
                print(f"CK Frobenius error: {ck_fro:.6e}")
            else:
                print("CK test: skipped (2m matrix not available)")

            exp = int(np.floor(np.log10(abs(J_central)))) if J_central != 0 else 0
            coeff_central = J_central / (10**exp) if J_central != 0 else 0
            coeff_std = J_std / (10**exp) if J_central != 0 else 0
            coeff_low = float(J_low) / (10**exp) if J_central != 0 else 0
            coeff_high = float(J_high) / (10**exp) if J_central != 0 else 0
            exp_str = f"e{exp}"
            print(f"Nucleation rate: ({coeff_central:.3f} +/- {coeff_std:.3f}){exp_str}")
            print(f"95% CI: [{coeff_low:.3f}{exp_str}, {coeff_high:.3f}{exp_str}]")

        record = {
            "beta": float(beta),
            "h": float(h),
            "rc": str(rc),
            "m": int(m),
            "tau": float(tau),
            "row_sum_min": float(rmin),
            "row_sum_max": float(rmax),
            "any_negative": bool(neg),
            "eigvals_first5": np.asarray(eigvals[:5], dtype=float),
            "its_first5": np.asarray(its[:5], dtype=float),
            "locality_pm1": float(loc),
            "P_AA": P_AA,
            "P_AB": P_AB,
            "P_BB": P_BB,
            "P_BA": P_BA,
            "pi_A": pi_A,
            "pi_B": pi_B,
            "MFPT_AB": MFPT_AB,
            "k_AB": k_AB,
            "P_AA_01": float(candidate_metrics[1][1]["P_AA"]),
            "P_AA_012": float(candidate_metrics[2][1]["P_AA"]),
            "P_AB_01": float(candidate_metrics[1][1]["P_AB"]),
            "P_AB_012": float(candidate_metrics[2][1]["P_AB"]),
            "pi_A_01": float(candidate_metrics[1][1]["pi_A"]),
            "pi_A_012": float(candidate_metrics[2][1]["pi_A"]),
            "MFPT_AB_01": float(candidate_metrics[1][1]["MFPT_AB"]),
            "MFPT_AB_012": float(candidate_metrics[2][1]["MFPT_AB"]),
            "k_AB_01": float(candidate_metrics[1][1]["k_AB"]),
            "k_AB_012": float(candidate_metrics[2][1]["k_AB"]),
            "J_AB_01": float(candidate_metrics[1][1]["J_AB"]),
            "J_AB_012": float(candidate_metrics[2][1]["J_AB"]),
            "ck_max_abs": float(ck_max) if np.isfinite(ck_max) else np.nan,
            "ck_fro": float(ck_fro) if np.isfinite(ck_fro) else np.nan,
            "J_central": float(J_central),
            "J_mean": float(stats["J_mean"]),
            "J_std": float(J_std),
            "J_ci_low": float(J_low),
            "J_ci_high": float(J_high),
            "n_boot": int(n_boot),
            "rng_seed": (-1 if rng_seed is None else int(rng_seed)),
        }
        records.append(record)

    # Automatic lag selection summary
    ms = np.array([r["m"] for r in records], dtype=int)
    J = np.array([r["J_central"] for r in records], dtype=float)
    ck = np.array([r["ck_max_abs"] for r in records], dtype=float)
    PAA = np.array([r["P_AA"] for r in records], dtype=float)
    its_first5 = np.stack([r["its_first5"] for r in records], axis=0)
    t1 = its_first5[:, 0]
    its_change = np.full(len(t1), np.inf, dtype=float)
    if len(t1) > 1:
        its_change[:-1] = np.abs(t1[1:] - t1[:-1]) / np.maximum(np.abs(t1[:-1]), 1e-300)
    its_change[-1] = np.inf

    lag_choice = choose_best_lag_score(ms, J, ck, PAA, its_change)

    for i, r in enumerate(records):
        r["lag_score"] = float(lag_choice["score"][i])
        r["lag_its_change"] = float(lag_choice["its_change"][i])
        r["lag_is_selected"] = bool(i == lag_choice["best_idx"])

    if verbose:
        print("\n=== Automatic lag selection ===")
        for i, m in enumerate(ms):
            its = lag_choice["its_change"][i]
            its_str = f"{its:.6e}" if np.isfinite(its) else "inf"
            print(
                f"m={m:4d}  "
                f"rank_its={lag_choice['rank_its'][i]:.0f}  "
                f"rank_ck={lag_choice['rank_ck'][i]:.0f}  "
                f"score={lag_choice['score'][i]:.0f}  "
                f"ck={ck[i]:.6e}  "
                f"its_change={its_str}"
            )
        print(f"Selected lag: m={lag_choice['best_m']}")

    return records


def save_records_npz(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("No records to save")

    betas = np.array([r["beta"] for r in records], dtype=float)
    hs = np.array([r["h"] for r in records], dtype=float)
    rc = np.array([str(r.get("rc", "cnn")) for r in records], dtype=str)
    ms = np.array([r["m"] for r in records], dtype=int)
    taus = np.array([r["tau"] for r in records], dtype=float)

    row_sum_min = np.array([r["row_sum_min"] for r in records], dtype=float)
    row_sum_max = np.array([r["row_sum_max"] for r in records], dtype=float)
    any_negative = np.array([r["any_negative"] for r in records], dtype=bool)
    locality_pm1 = np.array([r["locality_pm1"] for r in records], dtype=float)

    eigvals_first5 = np.stack([r["eigvals_first5"] for r in records], axis=0)
    its_first5 = np.stack([r["its_first5"] for r in records], axis=0)

    P_AA = np.array([r["P_AA"] for r in records], dtype=float)
    P_AB = np.array([r["P_AB"] for r in records], dtype=float)
    P_BB = np.array([r["P_BB"] for r in records], dtype=float)
    P_BA = np.array([r["P_BA"] for r in records], dtype=float)
    pi_A = np.array([r["pi_A"] for r in records], dtype=float)
    pi_B = np.array([r["pi_B"] for r in records], dtype=float)
    MFPT_AB = np.array([r["MFPT_AB"] for r in records], dtype=float)
    k_AB = np.array([r["k_AB"] for r in records], dtype=float)

    P_AA_01 = np.array([r["P_AA_01"] for r in records], dtype=float)
    P_AA_012 = np.array([r["P_AA_012"] for r in records], dtype=float)
    P_AB_01 = np.array([r["P_AB_01"] for r in records], dtype=float)
    P_AB_012 = np.array([r["P_AB_012"] for r in records], dtype=float)
    pi_A_01 = np.array([r["pi_A_01"] for r in records], dtype=float)
    pi_A_012 = np.array([r["pi_A_012"] for r in records], dtype=float)
    MFPT_AB_01 = np.array([r["MFPT_AB_01"] for r in records], dtype=float)
    MFPT_AB_012 = np.array([r["MFPT_AB_012"] for r in records], dtype=float)
    k_AB_01 = np.array([r["k_AB_01"] for r in records], dtype=float)
    k_AB_012 = np.array([r["k_AB_012"] for r in records], dtype=float)
    J_AB_01 = np.array([r["J_AB_01"] for r in records], dtype=float)
    J_AB_012 = np.array([r["J_AB_012"] for r in records], dtype=float)

    ck_max_abs = np.array([r["ck_max_abs"] for r in records], dtype=float)
    ck_fro = np.array([r["ck_fro"] for r in records], dtype=float)

    J_central = np.array([r["J_central"] for r in records], dtype=float)
    J_mean = np.array([r["J_mean"] for r in records], dtype=float)
    J_std = np.array([r["J_std"] for r in records], dtype=float)
    J_ci_low = np.array([r["J_ci_low"] for r in records], dtype=float)
    J_ci_high = np.array([r["J_ci_high"] for r in records], dtype=float)

    lag_score = np.array([r["lag_score"] for r in records], dtype=float)
    lag_its_change = np.array([r["lag_its_change"] for r in records], dtype=float)
    lag_is_selected = np.array([r["lag_is_selected"] for r in records], dtype=bool)

    n_boot = np.array([r["n_boot"] for r in records], dtype=int)
    rng_seed = np.array([r["rng_seed"] for r in records], dtype=int)

    np.savez(
        str(out_path),
        beta=betas,
        h=hs,
        rc=rc,
        m=ms,
        tau=taus,
        row_sum_min=row_sum_min,
        row_sum_max=row_sum_max,
        any_negative=any_negative,
        locality_pm1=locality_pm1,
        eigvals_first5=eigvals_first5,
        its_first5=its_first5,
        P_AA=P_AA,
        P_AB=P_AB,
        P_BB=P_BB,
        P_BA=P_BA,
        pi_A=pi_A,
        pi_B=pi_B,
        MFPT_AB=MFPT_AB,
        k_AB=k_AB,
        P_AA_01=P_AA_01,
        P_AA_012=P_AA_012,
        P_AB_01=P_AB_01,
        P_AB_012=P_AB_012,
        pi_A_01=pi_A_01,
        pi_A_012=pi_A_012,
        MFPT_AB_01=MFPT_AB_01,
        MFPT_AB_012=MFPT_AB_012,
        k_AB_01=k_AB_01,
        k_AB_012=k_AB_012,
        J_AB_01=J_AB_01,
        J_AB_012=J_AB_012,
        ck_max_abs=ck_max_abs,
        ck_fro=ck_fro,
        J_central=J_central,
        J_mean=J_mean,
        J_std=J_std,
        J_ci_low=J_ci_low,
        J_ci_high=J_ci_high,
        lag_score=lag_score,
        lag_its_change=lag_its_change,
        lag_is_selected=lag_is_selected,
        n_boot=n_boot,
        rng_seed=rng_seed,
    )


def per_run_out_path(out_dir: Path, beta: float, h: float, rc: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"msm_analysis_{beta:.3f}_{h:.3f}_{rc}.npz"


def subsampling_rate_analysis(C_best: np.ndarray, 
                             tau: float,
                             A_states: np.ndarray,
                             B_states: np.ndarray,
                             sample_counts: list[int],
                             n_boot: int = 100,
                             rng_seed: int | None = None,
                             verbose: bool = True) -> dict:
    """Perform rate calculation on subsampled count matrices with bootstrapped errors.

    For each n_samples value:
      - Randomly select n_samples per row from C_best (bootstrap)
      - Calculate nucleation rate
      - Repeat n_boot times
      - Filter out NaN rates
      - Calculate mean rate and errors from valid rates

    Returns dict with:
      - sample_counts: List of subsample counts used
      - rates: List of median rates for each subsample count
      - rate_errors: List of error (std) for each subsample count
      - rate_ci_low: List of 95% CI lower bounds
      - rate_ci_high: List of 95% CI upper bounds
      - rate_mean: List of mean rates for each subsample count
      - n_valid: List of valid bootstrap rates for each subsample count
      - total_samples: Total count in C_best
      - n_states: Number of states

    Note: Brute force rate should be obtained from main plot, not from this function.
    """
    rng = np.random.default_rng(rng_seed)

    C_float = np.asarray(C_best, dtype=float)
    total_samples = int(C_float.sum())
    n_states = C_float.shape[0]
    
    S = C_float.shape[0]
    row_sums = C_float.sum(axis=1)
    
    # Compute transition probabilities once (they don't change across n_samples or bootstrap iterations)
    p = np.zeros((S, C_float.shape[1]), dtype=float)
    for i in range(S):
        if row_sums[i] > 0:
            p[i] = C_float[i] / row_sums[i]

    rates = []
    rate_errors = []
    rate_ci_low = []
    rate_ci_high = []
    rate_mean = []
    n_valid = []

    for n_samples in sample_counts:
        # Bootstrap: perform n_boot random selections of n_samples per row
        J_samples = []
        b = 0
        while b < int(n_boot):
            b += 1
            # Resample count matrix: randomly select n_samples per row
            C_boot = np.zeros_like(C_float)
            
            for i in range(S):
                if row_sums[i] > 0:
                    # Draw samples (capped at original count)
                    actual_samples = min(int(n_samples), int(row_sums[i]))
                    C_boot[i] = rng.multinomial(actual_samples, p[i]).astype(float)

            #if np.any(C_boot == n_samples):
                # If all rows have exactly n_samples, this is a degenerate case that can cause issues in MFPT calculation
                # Skip this bootstrap iteration
                #print(f"  Warning: Bootstrap iteration {b} has a row with exactly n_samples={n_samples}, skipping")
                #continue
            
            # Calculate rate for this bootstrap sample
            try:
                row_sums_b = C_boot.sum(axis=1, keepdims=True)
                with np.errstate(divide='ignore', invalid='ignore'):
                    T_b = np.where(row_sums_b > 0, C_boot / row_sums_b, 0.0)
                
                MFPT_b = mfpt_A_to_B(T_b, tau, A_states, B_states)
                
                # Skip if MFPT calculation failed (returned inf)
                if not np.isfinite(MFPT_b):
                    continue
                
                k_b = 1.0 / MFPT_b
                J_b = k_b / (64 * 64)

                if J_b < 1e-20:
                    continue

                if np.isfinite(J_b) and J_b > 0:
                    J_samples.append(float(J_b))
            
            except Exception:
                # Skip this bootstrap iteration if calculation fails
                pass
        
        # Filter out NaN/infinite rates
        J_valid = np.array([j for j in J_samples if np.isfinite(j)])
        
        if len(J_valid) == 0:
            if verbose:
                print(f"  Warning: No valid rates for n_samples={n_samples}, skipping")
            continue
        
        if len(J_valid) < 3:
            if verbose:
                print(f"  Warning: Only {len(J_valid)} valid rates for n_samples={n_samples}, CI may be unreliable")
        
        # Compute statistics
        # min and max j_valid
        if verbose:
            print(f"  n_samples={n_samples}: valid rates count={len(J_valid)}, min={J_valid.min():.3e}, max={J_valid.max():.3e}")
        J_mean = np.mean(J_valid)
        J_median = np.median(J_valid)
        J_std = np.std(J_valid, ddof=1) if len(J_valid) > 1 else 0.0
        
        # Percentile CI
        J_ci_low = np.percentile(J_valid, 2.5)
        J_ci_high = np.percentile(J_valid, 97.5)
        
        # Sanity check: CI should bracket the mean
        if verbose and (J_ci_low > J_median or J_ci_high < J_median):
            print(f"  Warning: CI does not bracket median for n_samples={n_samples}: CI=[{J_ci_low:.3e}, {J_ci_high:.3e}], median={J_median:.3e}")

        rates.append(float(J_median))
        rate_errors.append(J_std)
        rate_ci_low.append(float(J_ci_low))
        rate_ci_high.append(float(J_ci_high))
        rate_mean.append(float(J_mean))
        n_valid.append(int(len(J_valid)))

    return {
        "sample_counts": list(sample_counts),
        "rates": rates,
        "rate_errors": rate_errors,
        "rate_ci_low": rate_ci_low,
        "rate_ci_high": rate_ci_high,
        "rate_mean": rate_mean,
        "n_valid": n_valid,
        "total_samples": total_samples,
        "n_states": n_states,
    }


def save_subsampling_analysis_npz(beta: float,
                                  h: float,
                                  rc: str,
                                  best_m: int,
                                  analysis_results: dict,
                                  out_path: Path) -> None:
    """Save subsampling rate analysis results to NPZ file.

    Note: Brute force rate is NOT saved here. It should be read from main plot.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        str(out_path),
        beta=np.float64(beta),
        h=np.float64(h),
        rc=str(rc),
        best_m=np.int32(best_m),
        sample_counts=np.array(analysis_results["sample_counts"], dtype=np.int32),
        rates=np.array(analysis_results["rates"], dtype=np.float64),
        rate_errors=np.array(analysis_results["rate_errors"], dtype=np.float64),
        rate_ci_low=np.array(analysis_results["rate_ci_low"], dtype=np.float64),
        rate_ci_high=np.array(analysis_results["rate_ci_high"], dtype=np.float64),
        rate_mean=np.array(analysis_results.get("rate_mean", analysis_results["rates"]), dtype=np.float64),
        n_valid=np.array(analysis_results.get("n_valid", []), dtype=np.int32),
        total_samples=np.int32(analysis_results["total_samples"]),
        n_states=np.int32(analysis_results["n_states"]),
    )


def main() -> None:
    config = load_config("config.yaml")

    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, help="Override beta value")
    parser.add_argument("--h", type=float, help="Override h value")
    parser.add_argument(
        "--rc",
        choices=["cnn", "lcs"],
        default="cnn",
        help="Reaction coordinate: CNN committor or largest cluster size",
    )
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap samples per (beta,h,m)")
    parser.add_argument("--seed", type=int, default=12345, help="RNG seed for bootstrap")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data",
        help="Directory to write per-run MSM analysis files",
    )
    parser.add_argument(
        "--c-matrix-in",
        type=str,
        default=None,
        help="Explicit path to C-matrix .npz input (overrides data/C_matrices_...npz)",
    )
    parser.add_argument(
        "--msm-out",
        type=str,
        default=None,
        help="Explicit output path for the MSM analysis .npz (overrides --out-dir default)",
    )
    parser.add_argument(
        "--subsampling-out",
        type=str,
        default=None,
        help="Explicit output path for the subsampling analysis .npz",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-lag diagnostics",
    )
    args = parser.parse_args()

    beta = args.beta if args.beta is not None else config.parameters.beta
    h = args.h if args.h is not None else config.parameters.h
    out_dir = Path(args.out_dir)

    recs = analyse_one(
        beta=float(beta),
        h=float(h),
        rc=str(args.rc),
        n_boot=int(args.n_boot),
        rng_seed=int(args.seed),
        verbose=True,
        c_matrix_in=args.c_matrix_in,
    )
    if args.msm_out is not None:
        out_path = Path(args.msm_out)
    else:
        out_path = per_run_out_path(out_dir, float(beta), float(h), str(args.rc))

    save_records_npz(recs, out_path)
    print(f"Saved per-run results to {out_path}")

    # Perform subsampling rate analysis on the best lag
    m_list, C_dict = load_count_matrices(float(beta), float(h), rc=str(args.rc), c_matrix_in=args.c_matrix_in)
    T_dict = counts_to_transition_matrices(m_list, C_dict)

    # Find best lag from records
    best_lag_idx = None
    for i, rec in enumerate(recs):
        if rec.get("lag_is_selected", False):
            best_lag_idx = i
            break

    if best_lag_idx is None:
        print("Warning: No best lag found in records. Skipping subsampling analysis.")
        return

    best_record = recs[best_lag_idx]
    best_m = int(best_record["m"])
    best_tau = float(best_record["tau"])

    # Set up analysis parameters
    S_local = T_dict[best_m].shape[0]
    A_states = np.array([0])
    B_states = np.array([S_local - 1])

    # Sample counts to try (hardcoded list)
    sample_counts = [32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384]


    # Run subsampling analysis
    subsampling_results = subsampling_rate_analysis(
        C_best=C_dict[best_m],
        tau=best_tau,
        A_states=A_states,
        B_states=B_states,
        sample_counts=sample_counts,
        n_boot=int(args.n_boot),
        rng_seed=int(args.seed),
    )

    # Save subsampling results
    if args.subsampling_out is not None:
        subsampling_out_path = Path(args.subsampling_out)
    else:
        subsampling_out_path = out_dir / f"subsampling_analysis_{beta:.3f}_{h:.3f}_{args.rc}.npz"

    save_subsampling_analysis_npz(
        float(beta),
        float(h),
        str(args.rc),
        best_m,
        subsampling_results,
        subsampling_out_path,
    )
    print(f"Saved subsampling analysis to {subsampling_out_path}")

    # Print summary
    print(f"\n=== Subsampling Analysis Summary (Best Lag m={best_m}) ===")
    print(f"Total samples in C matrix: {subsampling_results['total_samples']}")
    print(f"Number of states: {subsampling_results['n_states']}")
    print("\nSubsampling results:")
    for n_samp, rate, err, ci_low, ci_high in zip(
        subsampling_results["sample_counts"],
        subsampling_results["rates"],
        subsampling_results["rate_errors"],
        subsampling_results["rate_ci_low"],
        subsampling_results["rate_ci_high"],
    ):
        print(f"  n_samples={n_samp:5d}: rate={rate:.6e} ± {err:.6e}  95% CI=[{ci_low:.6e}, {ci_high:.6e}]")


if __name__ == "__main__":
    main()
