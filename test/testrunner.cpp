#include <linalg.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

extern "C" {
void d_cholesky_blocked_8x8(f64*, f64*);
void d_cholesky_rank8_update(f64*, f64*, u64, u64);
}

namespace {
unsigned tests_run = 0, tests_failed = 0;

// References use their own layout calculation and extended precision, rather
// than calling another library kernel that could share the same defect.
u64 index(u64 th, u64 cols, u64 i, u64 j) {
    return (i / th) * th * cols + j * th + i % th;
}
u64 storage(u64 th, u64 rows, u64 cols) {
    return ((rows + th - 1) / th) * th * cols;
}
std::string shape(u64 n, u64 m, u64 k = 0) {
    return " [" + std::to_string(n) + "x" + std::to_string(m) +
           (k ? ", k=" + std::to_string(k) : "") + "]";
}
void report(const std::string& name, bool ok) {
    ++tests_run;
    if (!ok) ++tests_failed;
    std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
}

// Keep SIMD operands aligned, including small vectors, and catch writes just
// outside the allocated storage. Padding inside a partial tile is unspecified.
template<class T> class Buffer {
    static constexpr u64 guard = 64 / sizeof(T);
    T* allocation;
public:
    const u64 size;
    T* const data;
    explicit Buffer(u64 n) :
        allocation(static_cast<T*>(std::aligned_alloc(
            64, ((n * sizeof(T) + 63) / 64 + 2) * 64))),
        size(n), data(allocation ? allocation + guard : nullptr) {
        if (!allocation) throw std::bad_alloc();
        std::fill(allocation, data, T(12345));
        std::fill(data, data + n, T(0));
        std::fill(data + n, data + n + guard, T(12345));
    }
    ~Buffer() { std::free(allocation); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T& operator[](u64 i) { return data[i]; }
    const T& operator[](u64 i) const { return data[i]; }
    bool intact() const {
        for (u64 i = 0; i < guard; ++i)
            if (allocation[i] != T(12345) || data[size + i] != T(12345)) return false;
        return true;
    }
    void fill(T x) { std::fill(data, data + size, x); }
};

template<class T> T sample(u64 i, u64 salt = 0) {
    // Fixed integer mixing makes cases repeatable across platforms and avoids
    // tying later inputs to the number of random draws made by earlier tests.
    uint32_t x = static_cast<uint32_t>(i + 1 + salt * 101);
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15;
    return T(static_cast<int>(x % 1021) - 510) / T(1024);
}
template<class T> void populate(Buffer<T>& a, u64 salt = 0) {
    for (u64 i = 0; i < a.size; ++i) a[i] = sample<T>(i, salt);
}
template<class T> bool close(T got, long double expected) {
    const long double tol = std::is_same<T, float>::value ? 3e-5L : 2e-11L;
    return std::isfinite(got) && std::isfinite(expected) &&
           std::abs(static_cast<long double>(got) - expected) <= tol * (1 + std::abs(expected));
}
template<class T> bool check(const std::string& name, const Buffer<T>& got,
                             const std::vector<long double>& ref,
                             u64 th = 1, u64 cols = 1, bool lower = false) {
    bool ok = got.intact();
    if (!ok) std::cout << "  " << name << ": output buffer boundary overwritten\n";
    for (u64 p = 0; p < ref.size(); ++p) {
        u64 i = p / cols, j = p % cols;
        if (lower && j > i) continue;
        u64 at = index(th, cols, i, j);
        if (!close(got[at], ref[p])) {
            std::cout << "  " << name << " at (" << i << ',' << j << "): got "
                      << got[at] << ", expected " << ref[p] << '\n';
            ok = false;
            break;
        }
    }
    report(name, ok);
    return ok;
}
template<class T> std::vector<T> snapshot(const Buffer<T>& b) {
    return std::vector<T>(b.data, b.data + b.size);
}
template<class T> bool unchanged(const Buffer<T>& b, const std::vector<T>& before) {
    return b.intact() && std::memcmp(b.data, before.data(), b.size * sizeof(T)) == 0;
}

void test_layout() {
    for (u64 th : {8u, 16u}) {
        bool ok = true;
        for (u64 n : std::initializer_list<u64>{1u, 7u, 8u, 17u, 32u})
            for (u64 m : {1u, 5u, 16u, 33u}) {
                ok &= get_mat_numel(n, m, th) == storage(th, n, m);
                for (u64 i = 0; i < n; ++i)
                    for (u64 j = 0; j < m; ++j) {
                        u64 r = 0, c = 0, at = index(th, m, i, j);
                        linear_tiled_idx_to_row_major(th, m, at, &r, &c);
                        ok &= to_tiled_idx(th, m, i, j) == at && r == i && c == j;
                    }
            }
        report("layout helpers th" + std::to_string(th), ok);
    }
}

template<class T> void test_vectors(const std::string& prefix,
    void (*add)(T*, T*, u64), void (*axpy)(T*, T*, T, T, u64),
    void (*copy)(T*, T*, u64), void (*zero)(T*, u64), void (*scale)(T*, T, u64)) {
    for (u64 n : std::initializer_list<u64>{1u, 3u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 129u, 1024u}) {
        Buffer<T> x(n), y(n), dst(n);
        populate(x); populate(y, 1);
        auto sx = snapshot(x), sy = snapshot(y);
        std::vector<long double> ref(n);
        std::string label = prefix + " n=" + std::to_string(n);
        copy(dst.data, x.data, n);
        for (u64 i = 0; i < n; ++i) ref[i] = x[i];
        check(label + " memcpy", dst, ref);
        add(dst.data, y.data, n);
        for (u64 i = 0; i < n; ++i) ref[i] = static_cast<long double>(x[i]) + y[i];
        check(label + " add", dst, ref);
        for (T a : {T(0), T(1), T(-1.75)}) {
            for (T b : {T(0), T(1), T(-0.5)}) {
                std::copy(sy.begin(), sy.end(), dst.data);
                for (u64 i = 0; i < n; ++i) ref[i] = a * static_cast<long double>(x[i]) + b * static_cast<long double>(y[i]);
                axpy(x.data, dst.data, a, b, n);
                check(label + " axpy a=" + std::to_string(a) + " b=" + std::to_string(b), dst, ref);
            }
            std::copy(sx.begin(), sx.end(), dst.data);
            for (u64 i = 0; i < n; ++i) ref[i] = a * static_cast<long double>(x[i]);
            scale(dst.data, a, n);
            check(label + " scale=" + std::to_string(a), dst, ref);
        }
        zero(dst.data, n);
        std::fill(ref.begin(), ref.end(), 0);
        check(label + " zero", dst, ref);
        report(label + " inputs preserved", unchanged(x, sx) && unchanged(y, sy));
    }
}

template<class T> void test_identity(const std::string& name, u64 th, void (*fn)(T*, u64)) {
    for (u64 n : std::initializer_list<u64>{th, 2 * th, 3 * th, 64ul, 128ul}) {
        Buffer<T> dst(n * n); dst.fill(T(-7));
        std::vector<long double> ref(n * n, 0);
        for (u64 i = 0; i < n; ++i) ref[i * n + i] = 1;
        fn(dst.data, n);
        check(name + shape(n, n), dst, ref, th, n);
    }
}
template<class T> void test_patch(const std::string& name, u64 th, void (*fn)(T*, u64)) {
    for (u64 n : std::initializer_list<u64>{1ul, th - 1, th, th + 1, 2 * th - 1, 2 * th + 1, 64ul}) {
        Buffer<T> dst(storage(th, n, n)); populate(dst);
        std::vector<long double> ref(dst.size);
        for (u64 i = 0; i < n; ++i) dst[index(th, n, i, i)] = T(0.75) + T(i % 7) / 8;
        for (u64 p = 0; p < dst.size; ++p) ref[p] = dst[p];
        for (u64 i = 0; i < n; ++i) ref[index(th, n, i, i)] = 1.L / dst[index(th, n, i, i)];
        fn(dst.data, n);
        // Flat comparison also verifies off-diagonal entries and tile padding.
        check(name + shape(n, n), dst, ref);
    }
}
template<class T> void test_transpose(const std::string& name, u64 th,
                                      void (*fn)(T*, T*, u64, u64)) {
    for (auto dims : {std::pair<u64,u64>{th, th}, {th, 3 * th}, {3 * th, th}, {32,64}, {64,32}, {128,128}}) {
        u64 n = dims.first, m = dims.second;
        Buffer<T> src(n * m), dst(n * m), back(n * m); populate(src);
        auto before = snapshot(src);
        std::vector<long double> ref(n * m), original(n * m);
        for (u64 i = 0; i < n; ++i)
            for (u64 j = 0; j < m; ++j) {
                ref[j * n + i] = src[index(th, m, i, j)];
                original[i * m + j] = src[index(th, m, i, j)];
            }
        dst.fill(std::numeric_limits<T>::quiet_NaN());
        fn(dst.data, src.data, n, m);
        check(name + shape(n,m), dst, ref, th, n);
        fn(back.data, dst.data, m, n);
        check(name + " round trip" + shape(n,m), back, original, th, m);
        report(name + " input preserved" + shape(n,m), unchanged(src, before));
    }
}
template<class T> void test_diagonal(const std::string& name, u64 th,
                                     void (*fn)(T*,T*,T*,u64,u64)) {
    for (auto dims : {std::pair<u64,u64>{th,th}, {2*th,3*th}, {64,32}, {32,64}}) {
        u64 n = dims.first, m = dims.second;
        Buffer<T> a(n*m), d(m), dst(n*m); populate(a); populate(d,2);
        auto sa = snapshot(a), sd = snapshot(d);
        std::vector<long double> ref(n*m);
        for (u64 i=0; i<n; ++i) for (u64 j=0; j<m; ++j)
            ref[i*m+j] = static_cast<long double>(a[index(th,m,i,j)]) * d[j];
        fn(dst.data,a.data,d.data,n,m);
        check(name + shape(n,m),dst,ref,th,m);
        report(name + " inputs preserved" + shape(n,m),unchanged(a,sa) && unchanged(d,sd));
    }
}

template<class T> void test_mv(const std::string& name, u64 th, bool transpose,
    void (*fn)(T*,T*,T*,T*,u64,u64), int sign = 1) {
    for (auto dims : {std::pair<u64,u64>{th,th}, {th,3*th}, {3*th,th}, {32,64}, {64,32}, {128,128}}) {
        u64 n=dims.first, m=dims.second, out=transpose?m:n, in=transpose?n:m;
        Buffer<T> a(n*m), x(in), y(out), dst(out); populate(a); populate(x,1); populate(y,2);
        auto sa=snapshot(a), sx=snapshot(x), sy=snapshot(y);
        for (bool zero_product : {false,true}) {
            if (zero_product) x.fill(T(0));
            std::vector<long double> ref(out);
            for (u64 i=0; i<out; ++i) {
                ref[i]=y[i];
                for (u64 j=0; j<in; ++j)
                    ref[i] += sign * static_cast<long double>(a[index(th,m,transpose?j:i,transpose?i:j)]) * x[j];
            }
            dst.fill(std::numeric_limits<T>::quiet_NaN());
            fn(dst.data,y.data,a.data,x.data,n,m);
            check(name + (zero_product?" zero product":"") + shape(n,m),dst,ref);
            // Accumulating into y is used throughout the solvers.
            std::copy(sy.begin(),sy.end(),dst.data);
            fn(dst.data,dst.data,a.data,x.data,n,m);
            check(name + " dst=y" + (zero_product?" zero product":"") + shape(n,m),dst,ref);
            report(name + " inputs preserved" + shape(n,m),unchanged(a,sa) && unchanged(y,sy) &&
                   x.intact() && (zero_product || unchanged(x,sx)));
        }
    }
}

template<class T> void test_mm(const std::string& name, u64 th,
    void (*fn)(T*,T*,T*,T*,u64,u64,u64)) {
    struct Dims {u64 n,m,k;};
    for (auto d : {Dims{th,th,th}, {th,3*th,2*th}, {3*th,th,th}, {32,64,16}, {64,32,48}, {128,128,128}}) {
        Buffer<T> a(d.n*d.k), b(d.m*d.k), c(d.n*d.m), dst(d.n*d.m);
        populate(a); populate(b,1); populate(c,2);
        auto sa=snapshot(a), sb=snapshot(b), sc=snapshot(c);
        for (bool zero_product : {false,true}) {
            if (zero_product) a.fill(T(0));
            std::vector<long double> ref(d.n*d.m);
            for (u64 i=0; i<d.n; ++i) for (u64 j=0; j<d.m; ++j) {
                long double sum=c[index(th,d.m,i,j)];
                for (u64 k=0; k<d.k; ++k)
                    sum += static_cast<long double>(a[index(th,d.k,i,k)]) * b[index(th,d.k,j,k)];
                ref[i*d.m+j]=sum;
            }
            std::string label=name + (zero_product?" zero product":"") + shape(d.n,d.m,d.k);
            dst.fill(std::numeric_limits<T>::quiet_NaN());
            fn(dst.data,c.data,a.data,b.data,d.n,d.m,d.k);
            check(label,dst,ref,th,d.m);
            std::copy(sc.begin(),sc.end(),dst.data);
            fn(dst.data,dst.data,a.data,b.data,d.n,d.m,d.k);
            check(label+" dst=C",dst,ref,th,d.m);
            report(label+" inputs preserved",a.intact() && (zero_product || unchanged(a,sa)) && unchanged(b,sb) && unchanged(c,sc));
        }
    }
}

// A known, well-conditioned triangular factor gives an independent SPD input
// and an exact expected Cholesky factor, including non-unit diagonals.
template<class T> std::vector<long double> make_spd(Buffer<T>& p,u64 n,u64 th,bool diagonal) {
    std::vector<long double> l(n*n,0);
    for (u64 i=0;i<n;++i) for (u64 j=0;j<=i;++j)
        l[i*n+j] = i==j ? 1.5L + (i%7)/8.L : diagonal ? 0.L : sample<T>(i*n+j,4)/8.L;
    for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
        long double sum=0;
        for (u64 k=0;k<=std::min(i,j);++k) sum+=l[i*n+k]*l[j*n+k];
        p[index(th,n,i,j)]=T(sum);
    }
    return l;
}
void test_double_cholesky_microkernels() {
    for (bool diagonal : {false, true}) for (double scale : {0.125, 1.0, 8.0}) {
        Buffer<double> p(64), l(64);
        auto expected = make_spd(p, 8, 8, diagonal);
        for (u64 i = 0; i < 8; ++i) for (u64 j = 0; j < 8; ++j) {
            p[index(8, 8, i, j)] *= scale * scale;
            if (j > i) p[index(8, 8, i, j)] = std::numeric_limits<double>::quiet_NaN();
            expected[i*8+j] *= scale;
        }
        for (u64 i = 0; i < 8; ++i) expected[i*8+i] = 1 / expected[i*8+i];
        auto original = snapshot(p);
        std::string label = "d_cholesky_blocked_8x8 " +
            std::string(diagonal ? "diagonal" : "dense") + " scale=" + std::to_string(scale);
        l.fill(std::numeric_limits<double>::quiet_NaN());
        d_cholesky_blocked_8x8(l.data, p.data);
        // Check all 64 outputs, including zeroed upper-triangular entries.
        check(label, l, expected, 8, 8);
        report(label + " input preserved", unchanged(p, original));
        d_cholesky_blocked_8x8(p.data, p.data);
        check(label + " in place", p, expected, 8, 8);
    }

    for (u64 nb : {0u, 1u, 2u, 3u, 8u}) {
        // Leave padding columns after the trailing blocks to test the stride.
        u64 ts = 8 * (8 * nb + 16);
        Buffer<double> panel(nb * ts), p(nb * ts);
        populate(panel, 9); populate(p, 10);
        auto original_panel = snapshot(panel);
        std::vector<long double> expected(p.data, p.data + p.size);
        for (u64 j = 0; j < nb; ++j) for (u64 k = 0; k <= j; ++k)
            for (u64 c = 0; c < 8; ++c) for (u64 r = 0; r < 8; ++r) {
                u64 at = j * ts + k * 64 + c * 8 + r;
                for (u64 z = 0; z < 8; ++z)
                    expected[at] -= static_cast<long double>(panel[j * ts + z * 8 + r]) *
                                    panel[k * ts + z * 8 + c];
            }
        d_cholesky_rank8_update(panel.data, p.data, nb, ts);
        std::string label = "d_cholesky_rank8_update nb=" + std::to_string(nb);
        // Diagonal blocks are dense; upper blocks and padding stay untouched.
        check(label, p, expected);
        report(label + " panel preserved", unchanged(panel, original_panel));
    }
}

template<class T> void test_cholesky(const std::string& name,u64 th,
                                    void (*fn)(T*,T*,u64),bool reciprocal) {
    for (u64 n : std::initializer_list<u64>{1ul,th-1,th,th+1,2*th-1,2*th+1,32ul,64ul,128ul})
        for (bool diagonal : {false,true}) {
            Buffer<T> p(storage(th,n,n)), l(storage(th,n,n));
            auto expected=make_spd(p,n,th,diagonal);
            auto original=snapshot(p);
            fn(l.data,p.data,n);
            auto stored=expected;
            if (reciprocal) for (u64 i=0;i<n;++i) stored[i*n+i]=1/expected[i*n+i];
            std::string label=name + (diagonal?" diagonal":" dense") + shape(n,n);
            check(label,l,stored,th,n,true);
            std::vector<long double> reconstructed(n*n);
            for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
                long double sum=0;
                for (u64 k=0;k<=std::min(i,j);++k) {
                    long double a=l[index(th,n,i,k)], b=l[index(th,n,j,k)];
                    if (reciprocal && i==k) a=1/a;
                    if (reciprocal && j==k) b=1/b;
                    sum+=a*b;
                }
                reconstructed[i*n+j]=sum;
            }
            // Compare the residual to the original input, which may be overwritten.
            Buffer<T> saved(p.size); std::copy(original.begin(),original.end(),saved.data);
            check(label+" L*L^T",saved,reconstructed,th,n);
            report(label+" bounds",p.intact() && l.intact());
        }
}

template<class T> void build_triangular(Buffer<T>& l,u64 n,u64 th) {
    l.fill(T(0));
    for (u64 i=0;i<n;++i) for (u64 j=0;j<=i;++j)
        l[index(th,n,i,j)]= i==j ? T(1)/(T(1.5)+T(i%7)/8) : sample<T>(i*n+j,3)/T(8);
}
template<class T> long double coefficient(const Buffer<T>& l,u64 th,u64 n,u64 i,u64 j) {
    return i==j ? 1.L/l[index(th,n,i,j)] : l[index(th,n,i,j)];
}
template<class T> void test_trsv(const std::string& name,u64 th,bool transpose,
                                void (*fn)(T*,T*,T*,u64)) {
    for (u64 n : std::initializer_list<u64>{th,2*th,3*th,64ul,128ul}) {
        Buffer<T> l(n*n), rhs(n), x(n); build_triangular(l,n,th);
        auto sl=snapshot(l);
        std::vector<long double> expected(n);
        for (u64 i=0;i<n;++i) expected[i]=sample<T>(i,5);
        for (u64 i=0;i<n;++i) {
            long double sum=0;
            for (u64 j=0;j<n;++j)
                if (transpose ? j>=i : j<=i)
                    sum+=coefficient(l,th,n,transpose?j:i,transpose?i:j)*expected[j];
            rhs[i]=T(sum);
        }
        fn(rhs.data,x.data,l.data,n);
        check(name+shape(n,1),x,expected);
        report(name+" bounds/input"+shape(n,1),rhs.intact() && unchanged(l,sl));
    }
}
template<class T> void test_trsm(const std::string& name,u64 th,
                                void (*fn)(T*,T*,T*,u64,u64)) {
    for (auto dims : {std::pair<u64,u64>{1,1}, {th-1,th+1}, {th+1,th-1}, {th,th}, {3*th,2*th}, {32,64}, {64,32}, {65,33}}) {
        u64 n=dims.first,m=dims.second;
        Buffer<T> l(storage(th,m,m)), b(storage(th,n,m)), x(storage(th,n,m));
        build_triangular(l,m,th); auto sl=snapshot(l);
        std::vector<long double> expected(n*m);
        for (u64 i=0;i<n*m;++i) expected[i]=sample<T>(i,6);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<m;++j) {
            long double sum=0;
            for (u64 k=0;k<=j;++k) sum+=expected[i*m+k]*coefficient(l,th,m,j,k);
            b[index(th,m,i,j)]=T(sum);
        }
        auto sb=snapshot(b);
        fn(b.data,x.data,l.data,n,m);
        check(name+shape(n,m),x,expected,th,m);
        std::copy(sb.begin(),sb.end(),b.data);
        fn(b.data,b.data,l.data,n,m);
        check(name+" B=X"+shape(n,m),b,expected,th,m);
        report(name+" bounds/input"+shape(n,m),x.intact() && unchanged(l,sl));
    }
}

template<class T> void test_syrk(const std::string& name,u64 th,int sign,
                                void (*fn)(T*,T*,T*,u64,u64)) {
    std::vector<std::pair<u64,u64>> cases = {
        {1,1}, {th-1,3}, {th+1,th-1}, {th,th}, {2*th,3*th}, {32,64}, {64,32}, {65,17}
    };
    // Exercise each partial-column tail in the first and later diagonal tiles,
    // with zero, short, unrolled, and remainder iterations of the inner loop.
    for (u64 n : std::initializer_list<u64>{th-3,th-2,th-1,2*th-3,2*th-2,2*th-1,4*th-1})
        for (u64 k : {0u,1u,2u,3u,4u,5u,7u,16u,17u,32u}) cases.emplace_back(n,k);
    // The generic driver must preserve its row-tile index across mirroring,
    // including when that index exceeds eight. Also cover the full-tile path.
    for (u64 n : {73u,75u,80u,100u})
        for (u64 k : {1u,17u,32u}) cases.emplace_back(n,k);
    for (auto dims : cases) {
        u64 n=dims.first,k=dims.second;
        Buffer<T> a(storage(th,n,k)), b(storage(th,n,n)), dst(storage(th,n,n));
        populate(a);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<=i;++j)
            b[index(th,n,i,j)]=b[index(th,n,j,i)]=sample<T>(i*n+j,7);
        auto sa=snapshot(a), sb=snapshot(b);
        std::vector<long double> ref(n*n);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
            long double sum=b[index(th,n,i,j)];
            for (u64 p=0;p<k;++p) sum+=sign*static_cast<long double>(a[index(th,k,i,p)])*a[index(th,k,j,p)];
            ref[i*n+j]=sum;
        }
        fn(dst.data,b.data,a.data,n,k);
        check(name+shape(n,n,k),dst,ref,th,n);
        report(name+" inputs preserved"+shape(n,n,k),unchanged(a,sa) && unchanged(b,sb));
        fn(b.data,b.data,a.data,n,k);
        check(name+" dst=B"+shape(n,n,k),b,ref,th,n);
    }
}
template<class T> void test_trmm(const std::string& name,u64 th,
                                void (*fn)(T*,T*,T*,u64,u64)) {
    for (auto dims : {std::pair<u64,u64>{th,th}, {th,3*th}, {3*th,th}, {32,64}, {64,32}}) {
        u64 n=dims.first,k=dims.second;
        Buffer<T> a(n*k), l(k*k), dst(n*k); populate(a);
        for (u64 i=0;i<k;++i) for (u64 j=0;j<=i;++j)
            l[index(th,k,i,j)]=i==j ? T(1.5) : sample<T>(i*k+j,8);
        // TRMM multiplies the stored diagonal as an ordinary matrix value.
        auto sa=snapshot(a), sl=snapshot(l);
        std::vector<long double> ref(n*k);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<k;++j) {
            long double sum=0;
            for (u64 p=j;p<k;++p) sum+=static_cast<long double>(a[index(th,k,i,p)])*l[index(th,k,p,j)];
            ref[i*k+j]=sum;
        }
        fn(dst.data,a.data,l.data,n,k);
        check(name+shape(n,k),dst,ref,th,k);
        report(name+" inputs preserved"+shape(n,k),unchanged(a,sa) && unchanged(l,sl));
    }
}
template<class T> void test_inverse(const std::string& name,u64 th,void (*fn)(T*,T*,u64)) {
    for (u64 n : std::initializer_list<u64>{th,2*th,32ul,64ul,128ul}) for (bool diagonal : {false,true}) {
        Buffer<T> p(n*n), inv(n*n); make_spd(p,n,th,diagonal);
        auto original=snapshot(p);
        fn(inv.data,p.data,n);
        Buffer<T> product(n*n);
        std::vector<long double> identity(n*n,0), symmetric(n*n);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
            long double sum=0;
            for (u64 k=0;k<n;++k) sum+=static_cast<long double>(original[index(th,n,i,k)])*inv[index(th,n,k,j)];
            product[index(th,n,i,j)]=T(sum);
            identity[i*n+j]=i==j?1:0;
            symmetric[i*n+j]=inv[index(th,n,j,i)];
        }
        std::string label=name+(diagonal?" diagonal":" dense")+shape(n,n);
        check(label+" P*inverse=I",product,identity,th,n);
        check(label+" symmetry",inv,symmetric,th,n);
        report(label+" bounds",p.intact() && inv.intact());
    }
}
template<class T> void test_uut(const std::string& name,u64 th,void (*fn)(T*,T*,u64)) {
    for (u64 n : std::initializer_list<u64>{th,2*th,3*th,64ul,128ul}) {
        Buffer<T> u(n*n), dst(n*n);
        for (u64 i=0;i<n;++i) for (u64 j=i;j<n;++j) u[index(th,n,i,j)]=sample<T>(i*n+j,9);
        auto su=snapshot(u);
        std::vector<long double> ref(n*n);
        for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
            long double sum=0;
            for (u64 k=std::max(i,j);k<n;++k) sum+=static_cast<long double>(u[index(th,n,i,k)])*u[index(th,n,j,k)];
            ref[i*n+j]=sum;
        }
        fn(dst.data,u.data,n);
        check(name+shape(n,n),dst,ref,th,n);
        report(name+" input preserved"+shape(n,n),unchanged(u,su));
    }
}

void test_lu() {
    for (u64 n : std::initializer_list<u64>{1u,7u,8u,9u,15u,16u,17u,31u,32u,33u,64u,65u,128u})
        for (bool alias : {false,true}) {
            Buffer<double> h(storage(8,n,n)), l(storage(8,n,n)), u(storage(8,n,n));
            make_spd(h,n,8,false);
            // Add a skew-symmetric part: H+H^T stays positive definite, while
            // L and the transposed U must now be different factors.
            for (u64 i=0;i<n;++i) for (u64 j=0;j<i;++j) {
                double v=sample<double>(i*n+j,10)/16;
                h[index(8,n,i,j)]+=v; h[index(8,n,j,i)]-=v;
            }
            auto original=snapshot(h);
            double* lp=alias?h.data:l.data;
            d_lu_spd_th8(lp,u.data,h.data,n);
            Buffer<double> product(storage(8,n,n));
            std::vector<long double> ref(n*n);
            for (u64 i=0;i<n;++i) for (u64 j=0;j<n;++j) {
                long double sum=0;
                for (u64 k=0;k<=std::min(i,j);++k) {
                    long double a=lp[index(8,n,i,k)], b=u[index(8,n,j,k)];
                    if (i==k) a=1/a;
                    if (j==k) b=1/b;
                    sum+=a*b;
                }
                product[index(8,n,i,j)]=double(sum);
                ref[i*n+j]=original[index(8,n,i,j)];
            }
            std::string label="d_lu_spd_th8"+std::string(alias?" L=H":"")+shape(n,n);
            check(label+" L*U",product,ref,8,n);
            report(label+" bounds",h.intact() && l.intact() && u.intact());
        }
}
} // namespace

int main() {
    std::cout << "mpcblas deterministic correctness suite\n";
    try {
        test_layout();
        test_vectors<float>("s",s_add,s_axpy,s_memcpy,s_zero,s_scalar_multiply);
        test_vectors<double>("d",d_add,d_axpy,d_memcpy,d_zero,d_scalar_multiply);
        test_identity("s_identity_th8",8,s_materialize_identity_th8);
        test_identity("s_identity_th16",16,s_materialize_identity_th16);
        test_identity("d_identity_th8",8,d_materialize_identity_th8);
        test_patch("s_patch_th8",8,s_patch_chol_diag_th8);
        test_patch("s_patch_th16",16,s_patch_chol_diag_th16);
        test_patch("d_patch_th8",8,d_patch_chol_diag_th8);
        test_transpose("s_transpose_th16",16,s_transpose_th16);
        test_transpose("d_transpose_th8",8,d_transpose_th8);
        test_diagonal("s_right_diag_th8",8,s_right_diag_multiply_th8);
        test_diagonal("s_right_diag_th16",16,s_right_diag_multiply_th16);
        test_diagonal("d_right_diag_th8",8,d_right_diag_multiply_th8);
        test_mv("s_fma_mv_n",16,false,s_fma_mv_n_th16_c4);
        test_mv("s_fma_mv_t",16,true,s_fma_mv_t_th16);
        test_mv("d_fma_mv_n",8,false,d_fma_mv_n_th8_c4);
        test_mv("d_fma_mv_t",8,true,d_fma_mv_t_th8);
#if defined(__aarch64__) || defined(__arm64__)
        // Subtracting MV entry points currently exist only in the ARM backend.
        test_mv("s_fms_mv_n",16,false,s_fms_mv_n_th16_c4,-1);
        test_mv("s_fms_mv_t",16,true,s_fms_mv_t_th16,-1);
        test_mv("d_fms_mv_n",8,false,d_fms_mv_n_th8_c4,-1);
        test_mv("d_fms_mv_t",8,true,d_fms_mv_t_th8,-1);
#endif
        test_mm("s_fma_mm_8x8",8,s_fma_mm_nt_8x8_th8);
        test_mm("s_fma_mm_16x4",16,s_fma_mm_nt_16x4_th16);
        test_mm("d_fma_mm_8x4",8,d_fma_mm_nt_8x4_th8);
#if defined(__AVX2__) && defined(__linux__)
        test_mm("s_fma_mm_16x6",16,s_fma_mm_nt_16x6_th16);
        test_mm("d_fma_mm_8x6",8,d_fma_mm_nt_8x6_th8);
#endif
        test_double_cholesky_microkernels();
        test_cholesky("s_cholesky_th8",8,s_cholesky_th8,true);
        test_cholesky("s_cholesky_th16",16,s_cholesky_th16,true);
        test_cholesky("d_cholesky_th8",8,d_cholesky_th8,true);
        test_cholesky("s_cholesky_noinvd_th8",8,s_cholesky_noinvd_th8,false);
        test_cholesky("s_cholesky_noinvd_th16",16,s_cholesky_noinvd_th16,false);
        test_cholesky("d_cholesky_noinvd_th8",8,d_cholesky_noinvd_th8,false);
        test_trsv("s_trsv_ln_th8",8,false,s_trsv_ln_th8);
        test_trsv("s_trsv_lt_th8",8,true,s_trsv_lt_th8);
        test_trsv("s_trsv_ln_th16",16,false,s_trsv_ln_th16);
        test_trsv("s_trsv_lt_th16",16,true,s_trsv_lt_th16);
        test_trsv("d_trsv_ln_th8",8,false,d_trsv_ln_th8);
        test_trsv("d_trsv_lt_th8",8,true,d_trsv_lt_th8);
        test_trsm("s_trsm_rlt_th16",16,s_trsm_rlt_th16);
        test_trsm("d_trsm_rlt_th8",8,d_trsm_rlt_th8);
        test_syrk("s_syrk",16,1,s_syrk_nt_16x4_th16);
        test_syrk("s_synrk",16,-1,s_synrk_nt_16x4_th16);
        test_syrk("d_syrk",8,1,d_syrk_nt_8x4_th8);
        test_syrk("d_synrk",8,-1,d_synrk_nt_8x4_th8);
        test_trmm("s_trmm",16,s_trmm_rl_16x4_th16);
        test_trmm("d_trmm",8,d_trmm_rl_8x4_th8);
        test_uut("s_UUt",16,s_spdinv_UUt_kernel_th16);
        test_uut("d_UUt",8,d_spdinv_UUt_kernel_th8);
        test_inverse("s_spdinv",16,s_spdinv_th16);
        test_inverse("d_spdinv",8,d_spdinv_th8);
        test_lu();
    } catch (const std::exception& e) {
        report(std::string("unexpected exception: ")+e.what(),false);
    }
    std::cout << '\n' << tests_run-tests_failed << '/' << tests_run
              << " checks passed; " << tests_failed << " failed\n";
    return tests_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
