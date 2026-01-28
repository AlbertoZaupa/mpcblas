import numpy as np
import chol

def test_chol():
    print("Testing cholesky_tiled8 ... ", end="")
    for n in range(8, 129, 8):
        for _ in range(10):
            P = np.random.randn(n, n)
            P = P @ P.T
            P += np.eye(n)
            L_np = np.linalg.cholesky(P)
            L = chol.cholesky_tiled8(P)
            assert np.allclose(L_np, L, atol=1e-4, rtol=0), f"Cholesky failed on n = {n}\nL_np:\n{L_np}\n\nL:\n{L}"
    print("passed!")

def time_chol():
    for n in range(64, 31, -8):
        P = np.random.randn(n, n)
        P = P @ P.T
        P += np.eye(n)

        avg_time_us = chol.time_cholesky(P, 100000)
        print(f"Avg Cholesky factorization time for n = {n}: {avg_time_us} µs.")

if __name__ == '__main__':
    test_chol()
    time_chol()
