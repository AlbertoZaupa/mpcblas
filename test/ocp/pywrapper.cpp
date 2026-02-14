#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <linalg.h>
#include <misc.h>
#include <mempool.h>
#include <ocp/riccati.h>
#include <ocp/lqr.h>

namespace py = pybind11;

const u64 TH = 16;

// ─── helpers ────────────────────────────────────────────────────────────

/* Round up to the next multiple of 64 */
static inline u64 round_up_64(u64 x) { return (x + 63) & ~(u64)63; }

/*  row-major numpy (n×m, f32)  →  tiled buffer (already allocated, n*m floats) */
static void np_to_tiled(py::array_t<f32, py::array::c_style | py::array::forcecast>& arr,
                        f32* dst, u64 n, u64 m)
{
    f32* src = static_cast<f32*>(arr.request().ptr);
    row_major_to_tiled(src, dst, n, m, TH);
}

/*  tiled buffer (n*m floats)  →  new numpy array (n×m, f32, row-major) */
static py::array_t<f32> tiled_to_np(f32* src, u64 n, u64 m)
{
    auto result = py::array_t<f32>({(py::ssize_t)n, (py::ssize_t)m});
    f32* dst = static_cast<f32*>(result.request().ptr);
    tiled_to_row_major(src, dst, n, m, TH);
    return result;
}

/*  transpose an (r×c) row-major array  →  new (c×r) array */
static py::array_t<f32> np_transpose(py::array_t<f32>& in, u64 r, u64 c)
{
    auto out = py::array_t<f32>({(py::ssize_t)c, (py::ssize_t)r});
    f32* ip = static_cast<f32*>(in.request().ptr);
    f32* op = static_cast<f32*>(out.request().ptr);
    for (u64 i = 0; i < r; ++i)
        for (u64 j = 0; j < c; ++j)
            op[j * r + i] = ip[i * c + j];
    return out;
}

// ─── c_riccati ──────────────────────────────────────────────────────────

/*
    c_riccati(A_list, B_list, Q_list, R_list, n, m, N)
    Returns (K, Ft, S) with shapes (m*N, n), (n*N, n), (m*N, m).
*/
static py::tuple c_riccati(
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> A_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> B_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> Q_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> R_list,
    u64 n, u64 m, u64 N, u64 algo_id = 0, u64 ti = 0)
{
    if (A_list.size() != N   || B_list.size() != N ||
        Q_list.size() != N || R_list.size() != N)
        throw std::runtime_error("List lengths must equal N");

    u64 nn = n * n, nm = n * m, mm = m * m;

    if (algo_id > 2) throw std::runtime_error("algo_id must be one of {0,1,2}");
    if (ti > 1) throw std::runtime_error("ti must be one of {0,1}");
    void (*riccati_solver)(struct riccatiws*) = riccati_solve_inv;
    if (algo_id == 0) riccati_solver = ti ? riccati_solve_inv_time_invariant : riccati_solve_inv;
    else if (algo_id == 1) riccati_solver = ti ? riccati_solve_hybrid_time_invariant : riccati_solve_hybrid;
    else if (algo_id == 2) riccati_solver = ti ? riccati_solve_chol_time_invariant : riccati_solve_chol;

    /* Allocate tiled input arrays ---------------------------------------- */
    mempool pool;
    u64 total = (N * nn + N * nm + N * nn + N * mm) * sizeof(f32);
    mempool_init(&pool, total, 1);

    f32* A_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nn * sizeof(f32));
    f32* B_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nm * sizeof(f32));
    f32* Q_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nn * sizeof(f32));
    f32* R_t = (f32*) mempool_alloc_64B_aligned(&pool, N * mm * sizeof(f32));

    for (u64 t = 0; t < N; ++t) {
        np_to_tiled(A_list[t], A_t + t * nn, n, n);
        np_to_tiled(B_list[t], B_t + t * nm, n, m);
        np_to_tiled(Q_list[t], Q_t + t * nn, n, n);
        np_to_tiled(R_list[t], R_t + t * mm, m, m);
    }

    /* Solve -------------------------------------------------------------- */
    riccatiws ws;
    init_riccati_ws(&ws, A_t, B_t, Q_t, R_t, n, m, N);
    riccati_solver(&ws);

    /* Extract results --------------------------------------------------- */
    // Kt is stored n×m per stage (tiled). Python expects K as m×n per stage.
    auto K_out = py::array_t<f32>({(py::ssize_t)(m * N), (py::ssize_t)n});
    f32* K_ptr = static_cast<f32*>(K_out.request().ptr);
    for (u64 t = 0; t < N; ++t) {
        auto Kt_stage = tiled_to_np(ws.Kt + t * nm, n, m);   // n×m row-major
        auto K_stage  = np_transpose(Kt_stage, n, m);          // m×n row-major
        f32* src = static_cast<f32*>(K_stage.request().ptr);
        std::memcpy(K_ptr + t * m * n, src, m * n * sizeof(f32));
    }

    // Ft: n×n per stage (tiled) → row-major n×n
    auto Ft_out = py::array_t<f32>({(py::ssize_t)(n * N), (py::ssize_t)n});
    f32* Ft_ptr = static_cast<f32*>(Ft_out.request().ptr);
    for (u64 t = 0; t < N; ++t) {
        auto stage = tiled_to_np(ws.Ft + t * nn, n, n);
        f32* src = static_cast<f32*>(stage.request().ptr);
        std::memcpy(Ft_ptr + t * n * n, src, nn * sizeof(f32));
    }

    // S: m×m per stage (tiled) → row-major m×m
    auto S_out = py::array_t<f32>({(py::ssize_t)(m * N), (py::ssize_t)m});
    f32* S_ptr = static_cast<f32*>(S_out.request().ptr);
    for (u64 t = 0; t < N; ++t) {
        auto stage = tiled_to_np(ws.S + t * mm, m, m);
        f32* src = static_cast<f32*>(stage.request().ptr);
        std::memcpy(S_ptr + t * m * m, src, mm * sizeof(f32));
    }

    riccati_ws_dealloc(&ws);
    mempool_free(&pool);

    return py::make_tuple(K_out, Ft_out, S_out);
}

/*
    c_riccati_P(A_list, B_list, Q_list, R_list, n, m, N, algo_id=0)
    Returns stacked P with shape (n*N, n), where stage t occupies rows [t*n:(t+1)*n].
*/
static py::array_t<f32> c_riccati_P(
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> A_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> B_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> Q_list,
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> R_list,
    u64 n, u64 m, u64 N, u64 algo_id = 0, u64 ti = 0)
{
    if (A_list.size() != N || B_list.size() != N ||
        Q_list.size() != N || R_list.size() != N)
        throw std::runtime_error("List lengths must equal N");

    u64 nn = n * n, nm = n * m, mm = m * m;

    if (algo_id > 2) throw std::runtime_error("algo_id must be one of {0,1,2}");
    if (ti > 1) throw std::runtime_error("ti must be one of {0,1}");
    void (*riccati_solver)(struct riccatiws*) = riccati_solve_inv;
    if (algo_id == 0) riccati_solver = ti ? riccati_solve_inv_time_invariant : riccati_solve_inv;
    else if (algo_id == 1) riccati_solver = ti ? riccati_solve_hybrid_time_invariant : riccati_solve_hybrid;
    else if (algo_id == 2) riccati_solver = ti ? riccati_solve_chol_time_invariant : riccati_solve_chol;

    mempool pool;
    u64 total = (N * nn + N * nm + N * nn + N * mm) * sizeof(f32);
    mempool_init(&pool, total, 1);

    f32* A_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nn * sizeof(f32));
    f32* B_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nm * sizeof(f32));
    f32* Q_t = (f32*) mempool_alloc_64B_aligned(&pool, N * nn * sizeof(f32));
    f32* R_t = (f32*) mempool_alloc_64B_aligned(&pool, N * mm * sizeof(f32));

    for (u64 t = 0; t < N; ++t) {
        np_to_tiled(A_list[t], A_t + t * nn, n, n);
        np_to_tiled(B_list[t], B_t + t * nm, n, m);
        np_to_tiled(Q_list[t], Q_t + t * nn, n, n);
        np_to_tiled(R_list[t], R_t + t * mm, m, m);
    }

    riccatiws ws;
    init_riccati_ws(&ws, A_t, B_t, Q_t, R_t, n, m, N);
    riccati_solver(&ws);

    auto P_out = py::array_t<f32>({(py::ssize_t)(n * N), (py::ssize_t)n});
    f32* P_ptr = static_cast<f32*>(P_out.request().ptr);
    for (u64 t = 0; t < N; ++t) {
        auto stage = tiled_to_np(ws.Q + t * nn, n, n);
        f32* src = static_cast<f32*>(stage.request().ptr);
        std::memcpy(P_ptr + t * n * n, src, nn * sizeof(f32));
    }

    riccati_ws_dealloc(&ws);
    mempool_free(&pool);

    return P_out;
}

// ─── c_lqr ──────────────────────────────────────────────────────────────

/*
    c_lqr(B_list, S, Ft, K, q, r, x0, n, m, N)
    Returns (x, u) with shapes ((N+1)*n,) and (N*m,).

    IMPORTANT: init_lqrws internally uses memcpy_64 which requires element
    counts to be multiples of 64. We therefore allocate padded buffers
    (rounded up to multiples of 64 floats) for all arrays.
*/
static py::tuple c_lqr(
    std::vector<py::array_t<f32, py::array::c_style | py::array::forcecast>> B_list,
    py::array_t<f32, py::array::c_style | py::array::forcecast> S_in,
    py::array_t<f32, py::array::c_style | py::array::forcecast> Ft_in,
    py::array_t<f32, py::array::c_style | py::array::forcecast> K_in,
    py::array_t<f32, py::array::c_style | py::array::forcecast> q_in,
    py::array_t<f32, py::array::c_style | py::array::forcecast> r_in,
    py::array_t<f32, py::array::c_style | py::array::forcecast> x0_in,
    u64 n, u64 m, u64 N, u64 algo_id = 0, u64 ti = 0)
{
    if (algo_id > 1) throw std::runtime_error("algo_id must be one of {0,1}");
    if (ti > 1) throw std::runtime_error("ti must be one of {0,1}");
    void (*lqr_solver)(struct lqrws*) = lqrsolve_inv;
    if (algo_id == 0) lqr_solver = ti ? lqrsolve_inv_time_invariant : lqrsolve_inv;
    else if (algo_id == 1) lqr_solver = ti ? lqrsolve_hybrid_time_invariant : lqrsolve_hybrid;

    u64 nn = n * n, nm = n * m, mm = m * m;

    /* Padded sizes (multiples of 64 floats) for memcpy_64 safety */
    u64 Bnm_pad  = round_up_64(N * nm);
    u64 Fnn_pad  = round_up_64(N * nn);
    u64 Knm_pad  = round_up_64(N * nm);
    u64 Smm_pad  = round_up_64(N * mm);
    u64 q_pad    = round_up_64((N + 1) * n);
    u64 r_pad    = round_up_64(N * m);
    u64 x0_pad   = round_up_64(n);

    u64 total = (Bnm_pad + Fnn_pad + Knm_pad + Smm_pad +
                 q_pad + r_pad + x0_pad) * sizeof(f32);

    mempool pool;
    mempool_init(&pool, total, 1);

    f32* B_t    = (f32*) mempool_alloc_64B_aligned(&pool, Bnm_pad * sizeof(f32));
    f32* Ft_t   = (f32*) mempool_alloc_64B_aligned(&pool, Fnn_pad * sizeof(f32));
    f32* Kt_t   = (f32*) mempool_alloc_64B_aligned(&pool, Knm_pad * sizeof(f32));
    f32* S_t    = (f32*) mempool_alloc_64B_aligned(&pool, Smm_pad * sizeof(f32));
    f32* q_buf  = (f32*) mempool_alloc_64B_aligned(&pool, q_pad * sizeof(f32));
    f32* r_buf  = (f32*) mempool_alloc_64B_aligned(&pool, r_pad * sizeof(f32));
    f32* x0_buf = (f32*) mempool_alloc_64B_aligned(&pool, x0_pad * sizeof(f32));

    /* Convert B list to tiled.
       algo_id=0 (inv):    B is n×m
       algo_id=1 (hybrid): Bt is m×n */
    if (algo_id == 0) {
        for (u64 t = 0; t < N; ++t)
            np_to_tiled(B_list[t], B_t + t * nm, n, m);
    } else {
        std::vector<f32> Bt_rm(nm);
        for (u64 t = 0; t < N; ++t) {
            f32* B_rm = static_cast<f32*>(B_list[t].request().ptr);
            for (u64 i = 0; i < n; ++i)
                for (u64 j = 0; j < m; ++j)
                    Bt_rm[j * n + i] = B_rm[i * m + j];
            row_major_to_tiled(Bt_rm.data(), B_t + t * nm, m, n, TH);
        }
    }

    /* Convert Ft (n*N, n) → N stages of n×n tiled */
    {
        f32* Ft_rm = static_cast<f32*>(Ft_in.request().ptr);
        for (u64 t = 0; t < N; ++t)
            row_major_to_tiled(Ft_rm + t * nn, Ft_t + t * nn, n, n, TH);
    }

    /* Convert K (m*N, n) → Kt (n×m per stage, tiled).
       Python K[t] is m×n. C Kt[t] is n×m. So we transpose then tile. */
    {
        f32* K_rm = static_cast<f32*>(K_in.request().ptr);
        std::vector<f32> tmp(nm);
        for (u64 t = 0; t < N; ++t) {
            for (u64 i = 0; i < m; ++i)
                for (u64 j = 0; j < n; ++j)
                    tmp[j * m + i] = K_rm[t * m * n + i * n + j];
            row_major_to_tiled(tmp.data(), Kt_t + t * nm, n, m, TH);
        }
    }

    /* Convert S (m*N, m) → N stages of m×m tiled */
    {
        f32* S_rm = static_cast<f32*>(S_in.request().ptr);
        for (u64 t = 0; t < N; ++t)
            row_major_to_tiled(S_rm + t * mm, S_t + t * mm, m, m, TH);
    }

    /* Copy vectors — buffers are zero-padded (mempool_init zeros memory) */
    {
        f32* qp = static_cast<f32*>(q_in.request().ptr);
        std::memcpy(q_buf, qp, (N + 1) * n * sizeof(f32));
    }
    {
        f32* rp = static_cast<f32*>(r_in.request().ptr);
        std::memcpy(r_buf, rp, N * m * sizeof(f32));
    }
    {
        f32* xp = static_cast<f32*>(x0_in.request().ptr);
        std::memcpy(x0_buf, xp, n * sizeof(f32));
    }

    /* Solve -------------------------------------------------------------- */
    lqrws ws;
    init_lqrws(&ws, B_t, Ft_t, Kt_t, S_t, q_buf, r_buf, x0_buf, n, m, N);
    lqr_solver(&ws);

    /* Extract results --------------------------------------------------- */
    auto x_out = py::array_t<f32>((py::ssize_t)((N + 1) * n));
    auto u_out = py::array_t<f32>((py::ssize_t)(N * m));
    std::memcpy(static_cast<f32*>(x_out.request().ptr), ws.x,
                (N + 1) * n * sizeof(f32));
    std::memcpy(static_cast<f32*>(u_out.request().ptr), ws.u,
                N * m * sizeof(f32));

    lqrws_dealloc(&ws);
    mempool_free(&pool);

    return py::make_tuple(x_out, u_out);
}

// ─── module ─────────────────────────────────────────────────────────────

PYBIND11_MODULE(ocp, mod) {
    mod.doc() = "Pybind11 wrapper for Riccati and LQR solvers";
    mod.def("c_riccati", &c_riccati,
        py::arg("A_list"), py::arg("B_list"), py::arg("Q_list"), py::arg("R_list"),
        py::arg("n"), py::arg("m"), py::arg("N"), py::arg("algo_id") = 0, py::arg("ti") = 0,
        "Solve Riccati recursion. Returns (K, Ft, S). algo_id: 0=inv, 1=hybrid, 2=chol. ti: 0=time-varying, 1=time-invariant A/B.");
        mod.def("c_riccati_P", &c_riccati_P,
            py::arg("A_list"), py::arg("B_list"), py::arg("Q_list"), py::arg("R_list"),
            py::arg("n"), py::arg("m"), py::arg("N"), py::arg("algo_id") = 0, py::arg("ti") = 0,
            "Solve Riccati recursion and return stacked P matrices. algo_id: 0=inv, 1=hybrid, 2=chol. ti: 0=time-varying, 1=time-invariant A/B.");
    mod.def("c_lqr", &c_lqr,
            py::arg("B_list"), py::arg("S"), py::arg("Ft"), py::arg("K"),
            py::arg("q"), py::arg("r"), py::arg("x0"),
            py::arg("n"), py::arg("m"), py::arg("N"), py::arg("algo_id") = 0, py::arg("ti") = 0,
            "Solve LQR problem. Returns (x, u). ti: 0=time-varying, 1=time-invariant A/B.");
}
