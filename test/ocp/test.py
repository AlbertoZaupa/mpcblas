import numpy as np
import scipy
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def solve_riccati_inv(A, B, Q, R, n, m, N):
    """A, B, Q, R are lists of N numpy matrices."""
    K = [None] * N
    Ft = [None] * N
    S = [None] * N
    Q = [Q_el.copy() for Q_el in Q]

    for t in range(N-1, -1, -1):
        tmp = R[t] + B[t].T @ Q[t] @ B[t]
        S[t] = - np.linalg.inv(tmp)
        tmp = - np.linalg.solve(tmp, B[t].T)
        K[t] = tmp @ Q[t] @ A[t]
        Ft[t] = (A[t] + B[t] @ K[t]).T
        if t > 0:
            Q[t-1] += Ft[t] @ Q[t] @ A[t]
            Q[t-1] = (Q[t-1] + Q[t-1].T) * 0.5

    K_out  = np.vstack(K)    # (m*N, n)
    Ft_out = np.vstack(Ft)   # (n*N, n)
    S_out  = np.vstack(S)    # (m*N, m)
    Q_out = np.vstack(Q)
    return K_out, Ft_out, S_out, Q_out

def solve_riccati_hybrid(A, B, Q, R, n, m, N):
    K = [None] * N
    S = [None] * N
    Q = [Q_el.copy() for Q_el in Q]

    for t in range(N-1, -1, -1):
        tmp = R[t] + B[t].T @ Q[t] @ B[t]
        Lam = scipy.linalg.cholesky(tmp, lower=True)
        S[t] = -scipy.linalg.cho_solve((Lam, True), np.eye(m))
        rhs = B[t].T @ Q[t] @ A[t]
        K[t] = -scipy.linalg.cho_solve((Lam, True), rhs)
        L = scipy.linalg.solve(Lam, rhs).T
        if t > 0:
            Q[t-1] += A[t].T @ Q[t] @ A[t] - L @ L.T
            Q[t-1] = (Q[t-1] + Q[t-1].T) * 0.5
    K_out = np.vstack(K)
    S_out = np.vstack(S)
    Q_out = np.vstack(Q)
    return K_out, S_out, Q_out

def solve_riccati_sqrt(A, B, Q, R, n, m, N):
    L = [None] * N
    Lam = [None] * N
    Q = [Q_el.copy() for Q_el in Q]

    LP = scipy.linalg.cholesky(Q[-1], lower=True)
    for t in range(N-1, -1, -1):
        tmp1 = B[t].T @ LP
        tmp2 = A[t].T @ LP
        Lam[t] = scipy.linalg.cholesky(R[t] + tmp1 @ tmp1.T, lower=True)
        rhs = tmp1 @ tmp2.T
        L[t] = scipy.linalg.solve(Lam[t], rhs)
        if t > 0:
            Q[t-1] += tmp2 @ tmp2.T - L[t].T @ L[t]
            Q[t-1] = (Q[t-1] + Q[t-1].T) * 0.5
            LP = scipy.linalg.cholesky(Q[t-1], lower=True)

    L_out = np.vstack(L)
    Lam_out = np.vstack(Lam)
    return L_out, Lam_out

def solve_lqr(B, S, Ft, K, q, r, x0, n, m, N):
    """B is a list of N matrices. S, Ft, K are stacked 2D arrays."""
    x = np.zeros(n*(N+1))
    u = np.zeros(m*N)
    x[:n] = x0.copy()
    p = q[-n:].copy()

    for t in range(N-1, -1, -1):
        St  = S[t*m : (t+1)*m, :]
        Kt  = K[t*m : (t+1)*m, :]
        Ftt = Ft[t*n : (t+1)*n, :]
        u[t*m : (t+1)*m] = St @ (B[t].T @ p + r[t*m : (t+1)*m])
        p = q[t*n : (t+1)*n] + Ftt @ p + Kt.T @ r[t*m : (t+1)*m]
    
    for t in range(N):
        Kt  = K[t*m : (t+1)*m, :]
        Ftt = Ft[t*n : (t+1)*n, :]
        x[(t+1)*n : (t+2)*n] = Ftt.T @ x[t*n : (t+1)*n] + B[t] @ u[t*m : (t+1)*m]
        u[t*m : (t+1)*m] += Kt @ x[t*n : (t+1)*n]

    return x, u

def solve_lqr_hybrid(A, B, S, At, K, q, r, x0, n, m, N):
    """Hybrid LQR recursion coupled with riccati_solve_hybrid outputs."""
    x = np.zeros(n * (N + 1), dtype=np.float32)
    u = np.zeros(m * N, dtype=np.float32)
    x[:n] = x0.copy()
    p = q[-n:].copy()

    for t in range(N - 1, -1, -1):
        St = S[t * m : (t + 1) * m, :]
        Kt = K[t * m : (t + 1) * m, :]
        At_t = At[t * n : (t + 1) * n, :]
        l = r[t * m : (t + 1) * m] + B[t].T @ p
        u[t * m : (t + 1) * m] = St @ l
        p = q[t * n : (t + 1) * n] + At_t @ p + Kt.T @ l

    for t in range(N):
        Kt = K[t * m : (t + 1) * m, :]
        At_t = At[t * n : (t + 1) * n, :]
        xt = x[t * n : (t + 1) * n]
        ut = u[t * m : (t + 1) * m]
        u[t * m : (t + 1) * m] = ut + Kt @ xt
        x[(t + 1) * n : (t + 2) * n] = At_t.T @ xt + B[t] @ u[t * m : (t + 1) * m]

    return x, u

def solve_lqr_chol(A, B, Lam, L, q, r, x0, n, m, N):
    x = np.zeros(n * (N+1), dtype=np.float32)
    u = np.zeros(m*N, dtype=np.float32)
    x[:n] = x0.copy()
    p = q[-n:].copy()

    for t in range(N-1, -1, -1):
        Lamt = Lam[t*m : (t+1)*m, :]
        Lt = L[t*m : (t+1)*m, :]
        u[t*m : (t+1)*m] = np.linalg.solve(Lamt, r[t*m : (t+1)*m] + B[t].T @ p)
        p = q[t*n : (t+1)*n] + A[t].T @ p - Lt.T @ u[t*m : (t+1)*m]
    
    for t in range(N):
        Lt = L[t*m : (t+1)*m, :]
        Lamt = Lam[t*m : (t+1)*m, :]
        xt = x[t*n : (t+1)*n]
        u[t*m : (t+1)*m] = -np.linalg.solve(Lamt.T, Lt @ xt + u[t*m : (t+1)*m])
        x[(t+1)*n : (t+2)*n] = A[t] @ xt + B[t] @ u[t*m : (t+1)*m]

    return x, u

def call_c_riccati(ocp_mod, A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti=0):
    """Call c_riccati with optional ti arg (backward compatible)."""
    return ocp_mod.c_riccati(A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti)

def call_c_lqr(ocp_mod, B_list, S, Ft, K, q, r, x0, n, m, N, algo_id, ti=0):
    return ocp_mod.c_lqr(B_list, S, Ft, K, q, r, x0, n, m, N, algo_id, ti)

def check_rel_norm(ref, got, rel_tol, abs_tol=1e-4):
    """
    Mixed relative/absolute norm check:
        ||ref - got||_2 <= abs_tol * sqrt(n) + rel_tol * ||ref||_2
    Returns (ok, rel_err, abs_max, diff_norm, ref_norm, bound).
    """
    diff = (ref - got).reshape(-1)
    diff_norm = np.linalg.norm(diff)
    ref_norm = np.linalg.norm(ref.reshape(-1))
    bound = abs_tol * np.sqrt(diff.size) + rel_tol * max(ref_norm, 1e-12)
    rel_err = diff_norm / max(ref_norm, 1e-12)
    abs_max = np.max(np.abs(diff))
    return diff_norm <= bound, rel_err, abs_max, diff_norm, ref_norm, bound

# ─── test data generation ────────────────────────────────────────────

def make_test_data(n, m, N, rng):
    """Generate well-conditioned test data in float32."""
    # New test data
    data = np.load("test/test_data/atlas.npz")
    A = data["A"]
    B = data["B"]
    Q = data["Q"]
    R = data["R"]
    q = data["q"]
    r = data["r"]
    x0 = data["x0"]
    A_list = [A[t*n : (t+1)*n, :] for t in range(N)]
    Q_list = [Q[t*n : (t+1)*n, :] for t in range(N)]
    B_list = [B[t*n : (t+1)*n, :] for t in range(N)]
    R_list = [R[t*m : (t+1)*m, :] for t in range(N)]
    q = np.hstack([q[:n], q])

    return A_list, B_list, Q_list, R_list, q, r, x0

# ─── main ────────────────────────────────────────────────────────────

def main():
    try:
        import ocp
    except ImportError:
        print("ERROR: 'ocp' module not found. Build it first:")
        print("  make libocp && conda run -n osmpc python setup.py build_ext --inplace")
        sys.exit(1)

    # NOTE: n and m should remain multiples of TH=16 to match tiled kernels.
    n, m, N = 64, 32, 30
    rng = np.random.default_rng(42)
    A_list, B_list, Q_list, R_list, q, r, x0 = make_test_data(n, m, N, rng)

    # ── Riccati ──────────────────────────────────────────────────────
    # Use mixed norm tolerances (relative + small absolute floor).
    # This is more robust than pure absolute checks for ill-conditioned OCPs.
    ric_rel_tol = 2e-3
    lqr_rel_tol = 1e-4
    abs_tol = 1e-4

    # Python references in f32 (same precision as C)
    K_inv_py, Ft_inv_py, S_inv_py, P_inv_py = solve_riccati_inv(A_list, B_list, Q_list, R_list, n, m, N)
    K_hyb_py, S_hyb_py, P_hyb_py = solve_riccati_hybrid(A_list, B_list, Q_list, R_list, n, m, N)
    L_py, Lam_py = solve_riccati_sqrt(A_list, B_list, Q_list, R_list, n, m, N)
    K_inv, Ft_inv, S_inv, P_inv = call_c_riccati(ocp, A_list, B_list, Q_list, R_list, n, m, N, 0)
    K_hyb, _, S_hyb, P_hyb = call_c_riccati(ocp, A_list, B_list, Q_list, R_list, n, m, N, 1)
    L_chol, _, Lam_chol, P_chol = call_c_riccati(ocp, A_list, B_list, Q_list, R_list, n, m, N, 2)
    L_sqrt, _, Lam_sqrt, _ = call_c_riccati(ocp, A_list, B_list, Q_list, R_list, n, m, N, 3)

    ok_all = True

    def display_error(lab, ref, got, rel_tol):
        ok, rel_err, abs_max, diff_norm, ref_norm, bound = check_rel_norm(
            ref, got, rel_tol=rel_tol, abs_tol=abs_tol
        )
        status = "PASS" if ok else "FAIL"
        print(
            f"  {lab:3s} {status}: rel2={rel_err:.6e}, max|diff|={abs_max:.6e}, "
            f"||diff||2={diff_norm:.6e}, bound={bound:.6e}, ||ref||2={ref_norm:.6e}"
        )

    # riccati_inv
    print(f"Testing Riccati/inv (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    ok_K,  *_ = check_rel_norm(K_inv_py, K_inv, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_Ft, *_ = check_rel_norm(Ft_inv_py, Ft_inv, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_S,  *_ = check_rel_norm(S_inv_py, S_inv, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_P,  *_ = check_rel_norm(P_inv_py, P_inv, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_test = ok_K and ok_Ft and ok_S and ok_P
    ok_all = ok_all and ok_test
    print("PASS" if ok_test else "FAIL")
    if not ok_K: display_error("K", K_inv_py, K_inv, ric_rel_tol)
    if not ok_Ft: display_error("Ft", Ft_inv_py, Ft_inv, ric_rel_tol)
    if not ok_S: display_error("S", S_inv_py, S_inv, ric_rel_tol)
    if not ok_P: display_error("P", P_inv_py, P_inv, ric_rel_tol)

    # riccati_hybrid
    print(f"Testing Riccati/hybrid (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    ok_K, *_ = check_rel_norm(K_hyb_py, K_hyb, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_S, *_ = check_rel_norm(S_hyb_py, S_hyb, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_P, *_ = check_rel_norm(P_hyb_py, P_hyb, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_test = ok_K and ok_S and ok_P
    ok_all = ok_all and ok_test
    print("PASS" if ok_test else "FAIL")
    if not ok_K: display_error("K", K_hyb_py, K_hyb, ric_rel_tol)
    if not ok_S: display_error("S", S_hyb_py, S_hyb, ric_rel_tol)
    if not ok_P: display_error("P", P_hyb_py, P_hyb, ric_rel_tol)

    # riccati_chol
    print(f"Testing Riccati/chol (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    ok_P, *_ = check_rel_norm(P_hyb_py, P_chol, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_all = ok_all and ok_P
    print("PASS" if ok_P else "FAIL")
    if not ok_P: display_error("P", P_hyb_py, P_chol, ric_rel_tol)

    # riccati sqrt
    print(f"Testing Riccati/sqrt, (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    ok_Lam, *_ = check_rel_norm(Lam_py, Lam_sqrt, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_L, *_ = check_rel_norm(L_py, L_sqrt, rel_tol=ric_rel_tol, abs_tol=abs_tol)
    ok_all = ok_all and ok_Lam and ok_L
    print("PASS" if ok_all else "FAIL")
    if not ok_Lam: display_error("Lam", Lam_py, Lam_sqrt, ric_rel_tol)
    if not ok_L: display_error("L", L_py, L_sqrt, ric_rel_tol)
    
    
    # ─── LQR ──────────────────────────────────────────────────────────
    lqr_ok_all = True

    # inv coupling: lqrsolve_inv <-> riccati_solve_inv
    print(f"Testing LQR/inv   (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_inv, Ft_inv, S_inv = K_inv_py, Ft_inv_py, S_inv_py
    x_py_inv, u_py_inv = solve_lqr(B_list, S_inv, Ft_inv, K_inv, q, r, x0, n, m, N)
    x_c_inv, u_c_inv = call_c_lqr(ocp, B_list, S_inv, Ft_inv, K_inv, q, r, x0, n, m, N, 0, 0)
    ok_x_inv, *_ = check_rel_norm(x_py_inv, x_c_inv, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    ok_u_inv, *_ = check_rel_norm(u_py_inv, u_c_inv, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    if ok_x_inv and ok_u_inv:
        print("PASS")
    else:
        print("FAIL")
        lqr_ok_all = False
        if not ok_x_inv:
            display_error("x", x_py_inv, x_c_inv, lqr_rel_tol)
        if not ok_u_inv:
            display_error("u", u_py_inv, u_c_inv, lqr_rel_tol)

    # lqrsolve_hybrid <-> riccati_solve_hybrid
    print(f"Testing LQR/hybrid(n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_hyb, At_hyb, S_hyb = K_hyb_py, np.vstack([A.T for A in A_list]), S_hyb_py
    x_py_hyb, u_py_hyb = solve_lqr_hybrid(A_list, B_list, S_hyb, At_hyb, K_hyb, q, r, x0, n, m, N)
    x_c_hyb, u_c_hyb = call_c_lqr(ocp, B_list, S_hyb, At_hyb, K_hyb, q, r, x0, n, m, N, 1, 0)
    ok_x_hyb, *_ = check_rel_norm(x_py_hyb, x_c_hyb, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    ok_u_hyb, *_ = check_rel_norm(u_py_hyb, u_c_hyb, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    if ok_x_hyb and ok_u_hyb:
        print("PASS")
    else:
        print("FAIL")
        lqr_ok_all = False
        if not ok_x_hyb:
            display_error("x", x_py_hyb, x_c_hyb, lqr_rel_tol)
        if not ok_u_hyb:
            display_error("u", u_py_hyb, u_c_hyb, lqr_rel_tol)
    
    # lqrsolve_chol <-> riccati_solve_chol
    print(f"Testing LQR/chol(n={n}, m={m}, N={N}) ...", end="", flush=True)
    At_chol = At_hyb
    x_py_chol, u_py_chol = solve_lqr_chol(A_list, B_list, Lam_chol, L_chol, q, r, x0, n, m, N)
    x_c_chol, u_c_chol = call_c_lqr(ocp, B_list, Lam_chol, At_chol, L_chol, q, r, x0, n, m, N, 2, 0)
    ok_x_chol, *_ = check_rel_norm(x_py_chol, x_c_chol, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    ok_u_chol, *_ = check_rel_norm(u_py_chol, u_c_chol, rel_tol=lqr_rel_tol, abs_tol=abs_tol)
    if ok_x_chol and ok_u_chol:
        print("PASS")
    else:
        print("FAIL")
        lqr_ok_all = False
        if not ok_x_chol:
            display_error("x", x_py_chol, x_c_chol, lqr_rel_tol)
        if not ok_u_chol:
            display_error("u", u_py_chol, u_c_chol, lqr_rel_tol)

    # ── summary ──────────────────────────────────────────────────────
    passed = (ok_all and lqr_ok_all)
    print("\n" + ("ALL TESTS PASSED" if passed else "SOME TESTS FAILED"))
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
