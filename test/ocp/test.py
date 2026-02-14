import numpy as np
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def solve_riccati(A, B, Q, R, n, m, N):
    """A, B, Q, R are lists of N numpy matrices."""
    P = Q[N-1].copy()
    K = [None] * N
    Ft = [None] * N
    S = [None] * N

    for t in range(N-1, -1, -1):
        tmp = R[t] + B[t].T @ P @ B[t]
        S[t] = - np.linalg.inv(tmp)
        tmp = - np.linalg.solve(tmp, B[t].T)
        K[t] = tmp @ P @ A[t]
        Ft[t] = (A[t] + B[t] @ K[t]).T
        if t > 0:
            P = Q[t-1] + Ft[t] @ P @ A[t]
            P = (P + P.T) * 0.5

    K_out  = np.vstack(K)    # (m*N, n)
    Ft_out = np.vstack(Ft)   # (n*N, n)
    S_out  = np.vstack(S)    # (m*N, m)
    return K_out, Ft_out, S_out

def solve_riccati_P(A, B, Q, R, n, m, N):
    """Reference stacked P matrices with shape (n*N, n)."""
    P_cur = Q[N - 1].copy()
    P = [None] * N
    P[N - 1] = P_cur.copy()

    for t in range(N - 1, 0, -1):
        gram = R[t] + B[t].T @ P_cur @ B[t]
        K = -np.linalg.solve(gram, B[t].T) @ P_cur @ A[t]
        Ft = (A[t] + B[t] @ K).T
        P_cur = Q[t - 1] + Ft @ P_cur @ A[t]
        P_cur = (P_cur + P_cur.T) * 0.5
        P[t - 1] = P_cur.copy()

    return np.vstack(P)

def solve_riccati_ti(A, B, Q, R, n, m, N):
    """Reference Riccati for time-invariant A,B (A[0], B[0])."""
    A0 = A[0]
    B0 = B[0]
    P = Q[N - 1].copy()
    K = [None] * N
    Ft = [None] * N
    S = [None] * N

    for t in range(N - 1, -1, -1):
        tmp = R[t] + B0.T @ P @ B0
        S[t] = -np.linalg.inv(tmp)
        tmp = -np.linalg.solve(tmp, B0.T)
        K[t] = tmp @ P @ A0
        Ft[t] = (A0 + B0 @ K[t]).T
        if t > 0:
            P = Q[t - 1] + Ft[t] @ P @ A0
            P = (P + P.T) * 0.5

    return np.vstack(K), np.vstack(Ft), np.vstack(S)

def solve_riccati_P_ti(A, B, Q, R, n, m, N):
    """Reference stacked P matrices for time-invariant A,B."""
    A0 = A[0]
    B0 = B[0]
    P_cur = Q[N - 1].copy()
    P = [None] * N
    P[N - 1] = P_cur.copy()

    for t in range(N - 1, 0, -1):
        gram = R[t] + B0.T @ P_cur @ B0
        K = -np.linalg.solve(gram, B0.T) @ P_cur @ A0
        Ft = (A0 + B0 @ K).T
        P_cur = Q[t - 1] + Ft @ P_cur @ A0
        P_cur = (P_cur + P_cur.T) * 0.5
        P[t - 1] = P_cur.copy()

    return np.vstack(P)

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

def solve_lqr_ti(B, S, Ft, K, q, r, x0, n, m, N):
    """Reference for lqrsolve_inv_time_invariant."""
    B0 = B[0]
    x = np.zeros(n * (N + 1), dtype=np.float32)
    u = np.zeros(m * N, dtype=np.float32)
    x[:n] = x0.copy()
    p = q[-n:].copy()

    for t in range(N - 1, -1, -1):
        St = S[t * m : (t + 1) * m, :]
        Kt = K[t * m : (t + 1) * m, :]
        Ftt = Ft[t * n : (t + 1) * n, :]
        u[t * m : (t + 1) * m] = St @ (B0.T @ p + r[t * m : (t + 1) * m])
        p = q[t * n : (t + 1) * n] + Ftt @ p + Kt.T @ r[t * m : (t + 1) * m]

    for t in range(N):
        Kt = K[t * m : (t + 1) * m, :]
        Ftt = Ft[t * n : (t + 1) * n, :]
        x[(t + 1) * n : (t + 2) * n] = Ftt.T @ x[t * n : (t + 1) * n] + B0 @ u[t * m : (t + 1) * m]
        u[t * m : (t + 1) * m] += Kt @ x[t * n : (t + 1) * n]

    return x, u

def solve_lqr_hybrid_ti(A, B, S, At, K, q, r, x0, n, m, N):
    """Reference for lqrsolve_hybrid_time_invariant."""
    A0 = A[0]
    B0 = B[0]
    At0 = A0.T
    x = np.zeros(n * (N + 1), dtype=np.float32)
    u = np.zeros(m * N, dtype=np.float32)
    x[:n] = x0.copy()
    p = q[-n:].copy()

    for t in range(N - 1, -1, -1):
        St = S[t * m : (t + 1) * m, :]
        Kt = K[t * m : (t + 1) * m, :]
        l = r[t * m : (t + 1) * m] + B0.T @ p
        u[t * m : (t + 1) * m] = St @ l
        p = q[t * n : (t + 1) * n] + At0 @ p + Kt.T @ l

    for t in range(N):
        Kt = K[t * m : (t + 1) * m, :]
        xt = x[t * n : (t + 1) * n]
        u[t * m : (t + 1) * m] = u[t * m : (t + 1) * m] + Kt @ xt
        x[(t + 1) * n : (t + 2) * n] = At0.T @ xt + B0 @ u[t * m : (t + 1) * m]

    return x, u

def call_c_riccati(ocp_mod, A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti):
    """Call c_riccati with optional ti arg (backward compatible)."""
    try:
        return ocp_mod.c_riccati(A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti)
    except TypeError:
        return ocp_mod.c_riccati(A_list, B_list, Q_list, R_list, n, m, N, algo_id)

def call_c_riccati_P(ocp_mod, A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti):
    """Call c_riccati_P with optional ti arg (backward compatible)."""
    try:
        return ocp_mod.c_riccati_P(A_list, B_list, Q_list, R_list, n, m, N, algo_id, ti)
    except TypeError:
        return ocp_mod.c_riccati_P(A_list, B_list, Q_list, R_list, n, m, N, algo_id)

def call_c_lqr(ocp_mod, B_list, S, Ft, K, q, r, x0, n, m, N, algo_id, ti):
    """Call c_lqr with optional algo_id (backward compatible)."""
    try:
        return ocp_mod.c_lqr(B_list, S, Ft, K, q, r, x0, n, m, N, algo_id, ti)
    except TypeError:
        # Older wrappers expose c_lqr without solver id.
        return ocp_mod.c_lqr(B_list, S, Ft, K, q, r, x0, n, m, N, algo_id)

# ─── test data generation ────────────────────────────────────────────

def make_test_data(n, m, N, rng):
    """Generate well-conditioned test data in float32."""
    A_list, B_list, Q_list, R_list = [], [], [], []
    for _ in range(N):
        # Stable A
        A = rng.standard_normal((n, n)).astype(np.float32)
        A /= (1.1 * np.max(np.abs(np.linalg.eigvals(A))))
        A_list.append(A)

        B = rng.standard_normal((n, m)).astype(np.float32) * 0.1
        B_list.append(B)

        # SPD Q (strongly diagonal)
        tmp = rng.standard_normal((n, n)).astype(np.float32) * 0.05
        Q = tmp @ tmp.T + 2.0 * np.eye(n, dtype=np.float32)
        Q_list.append(Q)

        # SPD R (strongly diagonal)
        tmp = rng.standard_normal((m, m)).astype(np.float32) * 0.05
        R = tmp @ tmp.T + 2.0 * np.eye(m, dtype=np.float32)
        R_list.append(R)

    q = rng.standard_normal((N+1)*n).astype(np.float32) * 0.01
    r = rng.standard_normal(N*m).astype(np.float32) * 0.01
    x0 = rng.standard_normal(n).astype(np.float32) * 0.1

    return A_list, B_list, Q_list, R_list, q, r, x0

# ─── main ────────────────────────────────────────────────────────────

def main():
    try:
        import ocp
    except ImportError:
        print("ERROR: 'ocp' module not found. Build it first:")
        print("  make libocp && conda run -n osmpc python setup.py build_ext --inplace")
        sys.exit(1)

    # NOTE: n and m must be multiples of 64 to satisfy the alignment
    # constraints of the internal assembly routines (memcpy_64 etc.).
    n, m, N = 64, 32, 30
    rng = np.random.default_rng(42)
    A_list, B_list, Q_list, R_list, q, r, x0 = make_test_data(n, m, N, rng)

    # ── Riccati ──────────────────────────────────────────────────────
    atol = 1e-2

    # Python references in f32 (same precision as C)
    K_py, Ft_py, S_py = solve_riccati(A_list, B_list, Q_list, R_list, n, m, N)
    P_py = solve_riccati_P(A_list, B_list, Q_list, R_list, n, m, N)

    riccati_ok_all = True
    riccati_outputs = {}
    At_stack = np.vstack([A.T for A in A_list])

    # IDs: 0=inv, 1=hybrid, 2=chol
    for algo_id, algo_name in [(0, "inv"), (1, "hybrid"), (2, "chol")]:
        print(f"Testing Riccati/{algo_name:6s} (n={n}, m={m}, N={N}) ... ", end="", flush=True)
        K_tmp, Ft_tmp, S_tmp = call_c_riccati(ocp, A_list, B_list, Q_list, R_list, n, m, N, algo_id, 0)
        P_tmp = call_c_riccati_P(ocp, A_list, B_list, Q_list, R_list, n, m, N, algo_id, 0)

        if algo_id == 0:
            refK, refFt, refS = K_py, Ft_py, S_py
            lblK, lblS = "K", "S"
            ok_K  = np.allclose(refK, K_tmp, atol=atol, rtol=0)
            ok_Ft = np.allclose(refFt, Ft_tmp, atol=atol, rtol=0)
            ok_S  = np.allclose(refS, S_tmp, atol=atol, rtol=0)
        elif algo_id == 1:
            refK, refFt, refS = K_py, At_stack, S_py
            lblK, lblS = "K", "S"
            ok_K  = np.allclose(refK, K_tmp, atol=atol, rtol=0)
            ok_Ft = np.allclose(refFt, Ft_tmp, atol=atol, rtol=0)
            ok_S  = np.allclose(refS, S_tmp, atol=atol, rtol=0)
        else:
            ok_K, ok_Ft, ok_S = True, True, True
            lblK, lblS = "K", "S"

        ok_P = np.allclose(P_py, P_tmp, atol=atol, rtol=0)

        if ok_K and ok_Ft and ok_S and ok_P:
            print("PASS")
        else:
            print("FAIL")
            riccati_ok_all = False
            if not ok_K and algo_id in (0, 1):
                diff = np.abs(refK - K_tmp)
                print(f"  {lblK:3s} max diff = {diff.max():.6e}  (max |{lblK}|={np.abs(refK).max():.4f})")
            if not ok_Ft and algo_id in (0, 1):
                diff = np.abs(refFt - Ft_tmp)
                print(f"  Ft  max diff = {diff.max():.6e}  (max |Ft|={np.abs(refFt).max():.4f})")
            if not ok_S and algo_id in (0, 1):
                diff = np.abs(refS - S_tmp)
                print(f"  {lblS:3s} max diff = {diff.max():.6e}  (max |{lblS}|={np.abs(refS).max():.4f})")
            if not ok_P:
                diff = np.abs(P_py - P_tmp)
                print(f"  P   max diff = {diff.max():.6e}  (max |P|={np.abs(P_py).max():.4f})")

        riccati_outputs[algo_name] = (K_tmp, Ft_tmp, S_tmp)

    # ─── LQR ──────────────────────────────────────────────────────────
    lqr_ok_all = True

    # inv coupling: lqrsolve_inv <-> riccati_solve_inv
    print(f"Testing LQR/inv   (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_inv, Ft_inv, S_inv = riccati_outputs["inv"]
    x_py_inv, u_py_inv = solve_lqr(B_list, S_inv, Ft_inv, K_inv, q, r, x0, n, m, N)
    x_c_inv, u_c_inv = call_c_lqr(ocp, B_list, S_inv, Ft_inv, K_inv, q, r, x0, n, m, N, 0, 0)
    ok_x_inv = np.allclose(x_py_inv, x_c_inv, atol=atol, rtol=0)
    ok_u_inv = np.allclose(u_py_inv, u_c_inv, atol=atol, rtol=0)
    if ok_x_inv and ok_u_inv:
        print("PASS")
    else:
        print("FAIL")
        lqr_ok_all = False
        if not ok_x_inv:
            diff = np.abs(x_py_inv - x_c_inv)
            print(f"  x max diff = {diff.max():.6e}  (max |x|={np.abs(x_py_inv).max():.4f})")
        if not ok_u_inv:
            diff = np.abs(u_py_inv - u_c_inv)
            print(f"  u max diff = {diff.max():.6e}  (max |u|={np.abs(u_py_inv).max():.4f})")

    # hybrid coupling: lqrsolve_hybrid <-> riccati_solve_hybrid
    print(f"Testing LQR/hybrid(n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_hyb, At_hyb, S_hyb = riccati_outputs["hybrid"]
    x_py_hyb, u_py_hyb = solve_lqr_hybrid(A_list, B_list, S_hyb, At_hyb, K_hyb, q, r, x0, n, m, N)
    x_c_hyb, u_c_hyb = call_c_lqr(ocp, B_list, S_hyb, At_hyb, K_hyb, q, r, x0, n, m, N, 1, 0)
    ok_x_hyb = np.allclose(x_py_hyb, x_c_hyb, atol=atol, rtol=0)
    ok_u_hyb = np.allclose(u_py_hyb, u_c_hyb, atol=atol, rtol=0)
    if ok_x_hyb and ok_u_hyb:
        print("PASS")
    else:
        print("FAIL")
        lqr_ok_all = False
        if not ok_x_hyb:
            diff = np.abs(x_py_hyb - x_c_hyb)
            print(f"  x max diff = {diff.max():.6e}  (max |x|={np.abs(x_py_hyb).max():.4f})")
        if not ok_u_hyb:
            diff = np.abs(u_py_hyb - u_c_hyb)
            print(f"  u max diff = {diff.max():.6e}  (max |u|={np.abs(u_py_hyb).max():.4f})")

    # ─── Time-invariant A/B tests (ti=1) ─────────────────────────────
    A_ti = [A_list[0].copy() for _ in range(N)]
    B_ti = [B_list[0].copy() for _ in range(N)]
    At0_stack = np.vstack([A_ti[0].T for _ in range(N)])

    K_py_ti, Ft_py_ti, S_py_ti = solve_riccati_ti(A_ti, B_ti, Q_list, R_list, n, m, N)
    P_py_ti = solve_riccati_P_ti(A_ti, B_ti, Q_list, R_list, n, m, N)

    riccati_ti_ok_all = True
    riccati_ti_outputs = {}

    for algo_id, algo_name in [(0, "inv"), (1, "hybrid"), (2, "chol")]:
        print(f"Testing Riccati/{algo_name:6s} TI (n={n}, m={m}, N={N}) ... ", end="", flush=True)
        K_tmp, Ft_tmp, S_tmp = call_c_riccati(ocp, A_ti, B_ti, Q_list, R_list, n, m, N, algo_id, 1)
        P_tmp = call_c_riccati_P(ocp, A_ti, B_ti, Q_list, R_list, n, m, N, algo_id, 1)

        if algo_id == 0:
            refK, refFt, refS = K_py_ti, Ft_py_ti, S_py_ti
            ok_K  = np.allclose(refK, K_tmp, atol=atol, rtol=0)
            ok_Ft = np.allclose(refFt, Ft_tmp, atol=atol, rtol=0)
            ok_S  = np.allclose(refS, S_tmp, atol=atol, rtol=0)
        elif algo_id == 1:
            refK, refFt, refS = K_py_ti, At0_stack, S_py_ti
            ok_K  = np.allclose(refK, K_tmp, atol=atol, rtol=0)
            ok_Ft = np.allclose(refFt, Ft_tmp, atol=atol, rtol=0)
            ok_S  = np.allclose(refS, S_tmp, atol=atol, rtol=0)
        else:
            ok_K, ok_Ft, ok_S = True, True, True

        ok_P = np.allclose(P_py_ti, P_tmp, atol=atol, rtol=0)

        if ok_K and ok_Ft and ok_S and ok_P:
            print("PASS")
        else:
            print("FAIL")
            riccati_ti_ok_all = False

        riccati_ti_outputs[algo_name] = (K_tmp, Ft_tmp, S_tmp)

    lqr_ti_ok_all = True

    print(f"Testing LQR/inv   TI (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_inv_ti, Ft_inv_ti, S_inv_ti = riccati_ti_outputs["inv"]
    x_py_inv_ti, u_py_inv_ti = solve_lqr_ti(B_ti, S_inv_ti, Ft_inv_ti, K_inv_ti, q, r, x0, n, m, N)
    x_c_inv_ti, u_c_inv_ti = call_c_lqr(ocp, B_ti, S_inv_ti, Ft_inv_ti, K_inv_ti, q, r, x0, n, m, N, 0, 1)
    ok_x_inv_ti = np.allclose(x_py_inv_ti, x_c_inv_ti, atol=atol, rtol=0)
    ok_u_inv_ti = np.allclose(u_py_inv_ti, u_c_inv_ti, atol=atol, rtol=0)
    if ok_x_inv_ti and ok_u_inv_ti:
        print("PASS")
    else:
        print("FAIL")
        lqr_ti_ok_all = False

    print(f"Testing LQR/hybrid TI (n={n}, m={m}, N={N}) ... ", end="", flush=True)
    K_hyb_ti, At_hyb_ti, S_hyb_ti = riccati_ti_outputs["hybrid"]
    x_py_hyb_ti, u_py_hyb_ti = solve_lqr_hybrid_ti(A_ti, B_ti, S_hyb_ti, At_hyb_ti, K_hyb_ti, q, r, x0, n, m, N)
    x_c_hyb_ti, u_c_hyb_ti = call_c_lqr(ocp, B_ti, S_hyb_ti, At_hyb_ti, K_hyb_ti, q, r, x0, n, m, N, 1, 1)
    ok_x_hyb_ti = np.allclose(x_py_hyb_ti, x_c_hyb_ti, atol=atol, rtol=0)
    ok_u_hyb_ti = np.allclose(u_py_hyb_ti, u_c_hyb_ti, atol=atol, rtol=0)
    if ok_x_hyb_ti and ok_u_hyb_ti:
        print("PASS")
    else:
        print("FAIL")
        lqr_ti_ok_all = False

    # ── summary ──────────────────────────────────────────────────────
    passed = (riccati_ok_all and lqr_ok_all and riccati_ti_ok_all and lqr_ti_ok_all)
    print("\n" + ("ALL TESTS PASSED" if passed else "SOME TESTS FAILED"))
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
