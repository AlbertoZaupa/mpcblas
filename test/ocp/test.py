import numpy as np
import sys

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
    print(f"Testing Riccati  (n={n}, m={m}, N={N}) ... ", end="", flush=True)

    # Python reference in f32 (same precision as C)
    K_py, Ft_py, S_py = solve_riccati(A_list, B_list, Q_list, R_list, n, m, N)

    # C implementation
    K_c, Ft_c, S_c = ocp.c_riccati(A_list, B_list, Q_list, R_list, n, m, N)

    # f32 operations accumulate rounding → relative tolerance
    atol = 1e-2
    ok_K  = np.allclose(K_py, K_c, atol=atol, rtol=0)
    ok_Ft = np.allclose(Ft_py, Ft_c, atol=atol, rtol=0)
    ok_S  = np.allclose(S_py, S_c, atol=atol, rtol=0)

    if ok_K and ok_Ft and ok_S:
        print("PASS")
    else:
        print("FAIL")
        if not ok_K:
            diff = np.abs(K_py - K_c)
            print(f"  K  max diff = {diff.max():.6e}  (max |K|={np.abs(K_py).max():.4f})")
        if not ok_Ft:
            diff = np.abs(Ft_py - Ft_c)
            print(f"  Ft max diff = {diff.max():.6e}  (max |Ft|={np.abs(Ft_py).max():.4f})")
        if not ok_S:
            diff = np.abs(S_py - S_c)
            print(f"  S  max diff = {diff.max():.6e}  (max |S|={np.abs(S_py).max():.4f})")

    # ─── LQR ──────────────────────────────────────────────────────────
    # Feed the SAME riccati output to both solvers for a fair comparison.
    print(f"Testing LQR      (n={n}, m={m}, N={N}) ... ", end="", flush=True)

    # Python reference using C riccati output (ensures same inputs)
    x_py, u_py = solve_lqr(B_list, S_c, Ft_c, K_c,
                            q, r, x0, n, m, N)

    # C implementation using C riccati output
    x_c, u_c = ocp.c_lqr(B_list, S_c, Ft_c, K_c, q, r, x0, n, m, N)

    ok_x = np.allclose(x_py, x_c, atol=atol, rtol=0)
    ok_u = np.allclose(u_py, u_c, atol=atol, rtol=0)

    if ok_x and ok_u:
        print("PASS")
    else:
        print("FAIL")
        if not ok_x:
            diff = np.abs(x_py - x_c)
            print(f"  x max diff = {diff.max():.6e}  (max |x|={np.abs(x_py).max():.4f})")
        if not ok_u:
            diff = np.abs(u_py - u_c)
            print(f"  u max diff = {diff.max():.6e}  (max |u|={np.abs(u_py).max():.4f})")

    # ── summary ──────────────────────────────────────────────────────
    passed = (ok_K and ok_Ft and ok_S and ok_x and ok_u)
    print("\n" + ("ALL TESTS PASSED" if passed else "SOME TESTS FAILED"))
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main()
