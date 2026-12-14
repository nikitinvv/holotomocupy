import cupy as cp

# Shared by all three Radon kernels, which must agree to the last bit or R
# stops being the adjoint of RT.  method 0 = init (nd = n, nfreq = n),
# 1 = dr1 (nd = 1.5n, nfreq = nd + 2E).
fun_radon_fr = r"""
// Detector frequency of bin k, in cycles per object pixel.
__device__ __forceinline__ float radon_fr(int k, int n, int nfreq, int method)
{
    if (method == 0) return (k - n * 0.5f) / (float)n;        // integer grid
    return (1.5f / (float)nfreq) * (k - 0.5f * (nfreq - 1));  // half-integer grid
}
// Half a detector pixel, in object pixels: n/nd/2.
__device__ __forceinline__ float radon_halfdet(int method)
{
    return method == 0 ? 0.5f : 1.0f / 3.0f;
}
"""

gather_kernel = cp.RawKernel(
    r"""
// Forward only: R gathers polar samples out of the padded Cartesian spectrum.
// The adjoint is `scatter_binned` below, which must stay consistent with every
// geometry decision made here -- the guard, the d_ax phase and the stencil.
"""
    + fun_radon_fr
    + r"""
extern "C" __global__ void gather(float2* g, float2* f, float* theta, int m, float* mu,
                                  int n, int ntheta, int nz, int nfreq, int method)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= nfreq || ty >= ntheta || tz >= nz) return;

    const float PI     = 3.141592653589793238f;
    const int   twon   = 2 * n;
    const float ftwon  = (float)twon;
    const float mu0    = mu[0];
    const float coeff0 = PI / mu0;
    const float coeff1 = -PI * PI / mu0;
    const float inv_twon = 1.0f / ftwon;

    const int g_ind = tx + tz * nfreq + ty * nfreq * nz;  // swapped axes

    const float fr = radon_fr(tx, n, nfreq, method);

    float x0 =  fr * __cosf(theta[ty]);
    float y0 = -fr * __sinf(theta[ty]);

    // init: zero nodes outside the spectrum square; dr1: fold them back in.
    if (method == 0) {
        if (x0 < -0.5f || x0 > 0.5f || y0 < -0.5f || y0 > 0.5f)
        {
            g[g_ind] = make_float2(0.0f, 0.0f);
            return;
        }
    } else {
        x0 -= rintf(x0);
        y0 -= rintf(y0);
    }

    // Rotation axis at (n-1)/2 and detector origin at (nd-1)/2, as one phase.
    const float d_ax = 0.5f * (__cosf(theta[ty]) - __sinf(theta[ty]))
                     - radon_halfdet(method);
    float sn_ax, cs_ax;
    __sincosf(-6.283185307179586f * fr * d_ax, &sn_ax, &cs_ax);

    float2 g0 = make_float2(0.0f, 0.0f);

    const int base_x  = (int)floorf(ftwon * x0) - m;
    const int base_y  = (int)floorf(ftwon * y0) - m;
    const int tz_off  = tz * twon * twon;
    const int len     = 2 * m + 1;

    // Precompute x-direction exponential factors once.
    // Reduces expf calls from (2m+1)^2 to 2*(2m+1).
    float ex[32];  // 2*m+1 entries; m is small (typically 4-5)
    for (int i0 = 0; i0 < len; i0++) {
        float w0 = (base_x + i0) * inv_twon - x0;
        ex[i0] = __expf(coeff1 * w0 * w0);
    }

    for (int i1 = 0; i1 < len; i1++)
    {
        int   ell1    = base_y + i1;
        float w1      = ell1 * inv_twon - y0;
        float ey      = coeff0 * __expf(coeff1 * w1 * w1);
        int   f_indy  = (n + ell1 + twon) % twon;
        int   row_off = twon * f_indy + tz_off;

        for (int i0 = 0; i0 < len; i0++)
        {
            float w    = ex[i0] * ey;
            int   ell0 = base_x + i0;
            int   f_ind = (n + ell0 + twon) % twon + row_off;

            g0.x += w * f[f_ind].x;
            g0.y += w * f[f_ind].y;
        }
    }

    const float gx = cs_ax * g0.x - sn_ax * g0.y;          // phase * g0
    const float gy = sn_ax * g0.x + cs_ax * g0.y;
    g[g_ind].x = gx / n;
    g[g_ind].y = gy / n;
}
""",
    "gather",
)

# Binned scatter: RT, the adjoint of `gather`.  Pushing each sample straight
# to global memory costs (2m+1)^2 atomicAdds -- 4.6 billion at n = 2048 -- so
# `sample_tiles` lists which samples reach which b x b tile and
# `scatter_binned` accumulates a tile per block in shared memory: 2.5-3.1x
# faster.  Both must match `gather`'s chop/fold and d_ax phase exactly.

sample_tiles_kernel = cp.RawKernel(
    fun_radon_fr
    + r"""
extern "C" __global__ void sample_tiles(int* out, const float* theta, int m,
                                        int n, int a0, int na, int b, int ntx,
                                        int nfreq, int method)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;   // frequency bin
    int ty = blockDim.y * blockIdx.y + threadIdx.y;   // angle, relative to a0
    if (tx >= nfreq || ty >= na) return;

    const int   twon  = 2 * n;
    const float ftwon = (float)twon;

    const float fr = radon_fr(tx, n, nfreq, method);
    float x0 =  fr * __cosf(theta[a0 + ty]);
    float y0 = -fr * __sinf(theta[a0 + ty]);

    const int o = 4 * (ty * nfreq + tx);

    // As in gather: chopped samples belong to no tile, folded ones wrap.
    if (method != 0) { x0 -= rintf(x0); y0 -= rintf(y0); }
    if (method == 0 && (x0 < -0.5f || x0 > 0.5f || y0 < -0.5f || y0 > 0.5f)) {
        out[o + 0] = -1; out[o + 1] = -1; out[o + 2] = -1; out[o + 3] = -1;
        return;
    }

    int px = n + (int)floorf(ftwon * x0) - m;  if (px < 0) px += twon;
    int py = n + (int)floorf(ftwon * y0) - m;  if (py < 0) py += twon;

    int ex = px + 2 * m;  if (ex >= twon) ex -= twon;
    int ey = py + 2 * m;  if (ey >= twon) ey -= twon;

    // At most two tiles per axis, so four entries suffice.  The host picks b so
    // that every tile, including a partial last one, is at least 2m+1 wide --
    // a narrower one could sit entirely inside a stencil and be missed here.
    int ix0 = px / b, ix1 = ex / b;
    int iy0 = py / b, iy1 = ey / b;

    out[o + 0] = iy0 * ntx + ix0;
    out[o + 1] = (ix1 != ix0)               ? (iy0 * ntx + ix1) : -1;
    out[o + 2] = (iy1 != iy0)               ? (iy1 * ntx + ix0) : -1;
    out[o + 3] = (ix1 != ix0 && iy1 != iy0) ? (iy1 * ntx + ix1) : -1;
}
""",
    "sample_tiles",
)


scatter_binned_kernel = cp.RawKernel(
    fun_radon_fr
    + r"""
#define CH 256                     // samples staged per pass == blockDim.x
extern "C" __global__ void scatter_binned(
    float2* __restrict__ f, const float2* __restrict__ g,
    const float* __restrict__ theta,
    const int* __restrict__ bin_samples,
    const int* __restrict__ sub_tile,
    const int* __restrict__ sub_beg,
    const int* __restrict__ sub_end,
    const unsigned char* __restrict__ sub_atomic,
    int m, const float* __restrict__ mu,
    int n, int ntheta, int nz, int b, int ntx, int nfreq, int method)
{
    // Real and imaginary as two planes with row stride b+1, not interleaved
    // float2: interleaved, a warp's .x writes hit only 16 of the 32 banks and
    // serialise.  With this layout the shared atomics cost nothing measurable
    // (143.7 ms against 144.1 ms for plain racy adds at n = 3072).
    extern __shared__ float sh[];          // 2 * b * (b+1) floats
    __shared__ int    ss[CH];              // staged sample indices
    __shared__ float2 sg[CH];              // staged sinogram values
    const int sub = blockIdx.x;
    const int tz  = blockIdx.y;
    const int nt  = b * (b + 1);
    float* const shx = sh;
    float* const shy = sh + nt;

    for (int i = threadIdx.x; i < 2 * nt; i += blockDim.x) sh[i] = 0.0f;

    const int tile = sub_tile[sub];
    const int tx0  = (tile % ntx) * b;
    const int ty0  = (tile / ntx) * b;

    const float PI       = 3.141592653589793238f;
    const int   twon     = 2 * n;
    // ceil(2n/b) tiles per axis, so a last row or column may hang off the grid;
    // bw/bh are this tile's real extent and everything below clips to them.
    const int   bw       = min(b, twon - tx0);
    const int   bh       = min(b, twon - ty0);
    const float ftwon    = (float)twon;
    const float mu0      = mu[0];
    const float coeff0   = PI / mu0;
    const float coeff1   = -PI * PI / mu0;
    const float inv_twon = 1.0f / ftwon;
    const int   len      = 2 * m + 1;

    const int beg = sub_beg[sub], end = sub_end[sub];

    // Consecutive entries are one angle's adjacent detector bins, 2 grid cells
    // apart, so giving them to adjacent lanes recreates the contention binning
    // exists to remove.  Stage coalesced (lane j reads entry j), then process
    // entry perm(j), which spreads a warp 16 cells apart -- wider than the
    // stencil, so no two lanes in a warp touch the same cell.
    const int jperm = (threadIdx.x & 31) * (CH / 32) + (threadIdx.x >> 5);

    for (int base = beg; base < end; base += CH)
    {
      const int cnt = min(CH, end - base);
      __syncthreads();
      if (threadIdx.x < cnt) {
          int s0 = bin_samples[base + threadIdx.x];
          int a0i = s0 / nfreq;
          ss[threadIdx.x] = s0;
          sg[threadIdx.x] = g[(s0 - a0i * nfreq) + tz * nfreq + a0i * nfreq * nz];
      }
      __syncthreads();
      if (jperm < cnt)
      {
        const int s = ss[jperm];
        const int a = s / nfreq;           // angle
        const int c = s - a * nfreq;       // frequency bin

        const float fr  = radon_fr(c, n, nfreq, method);
        const float cs_t = __cosf(theta[a]), sn_t = __sinf(theta[a]);
        float x0 =  fr * cs_t;
        float y0 = -fr * sn_t;
        // Must match the gather exactly, or RT stops being R's adjoint.
        if (method != 0) { x0 -= rintf(x0); y0 -= rintf(y0); }   // chopped: not listed

        // The gather kernel's rotation-axis phase, conjugated: this is the
        // adjoint of the phase R applies after gathering.
        const float d_ax = 0.5f * (cs_t - sn_t) - radon_halfdet(method);
        float sn_ax, cs_ax;
        __sincosf(-6.283185307179586f * fr * d_ax, &sn_ax, &cs_ax);
        const float2 gin = sg[jperm];
        const float2 g0  = make_float2( cs_ax * gin.x + sn_ax * gin.y,
                                       -sn_ax * gin.x + cs_ax * gin.y);

        const int base_x = (int)floorf(ftwon * x0) - m;
        const int base_y = (int)floorf(ftwon * y0) - m;
        int px = n + base_x;  if (px < 0) px += twon;
        int py = n + base_y;  if (py < 0) py += twon;

        // The part of the stencil in this tile is a contiguous run of i0, so a
        // first index and an offset suffice -- no (index, weight) list.  With
        // offx = tx0 - px it is [0, len) clamped to [offx, offx + bw); if that
        // is empty the stencil reaches the tile by wrapping, which shifts offx
        // by twon.  Both cases non-empty would need a stencil wider than 2n.
        int offx = tx0 - px;
        int ia = max(0, offx), ib = min(len, offx + bw);
        if (ib <= ia) { offx += twon; ia = max(0, offx); ib = min(len, offx + bw); }
        if (ib <= ia) goto done;

        int offy = ty0 - py;
        int ja = max(0, offy), jb = min(len, offy + bh);
        if (jb <= ja) { offy += twon; ja = max(0, offy); jb = min(len, offy + bh); }
        if (jb <= ja) goto done;

        float wxs[32];                     // 2m+1 entries, as gather's ex[32]
        for (int i0 = ia; i0 < ib; i0++) {
            float w0 = (base_x + i0) * inv_twon - x0;
            wxs[i0 - ia] = __expf(coeff1 * w0 * w0);
        }

        for (int i1 = ja; i1 < jb; i1++) {
            float w1  = (base_y + i1) * inv_twon - y0;
            float ey  = coeff0 * __expf(coeff1 * w1 * w1);
            int   row = (i1 - offy) * (b + 1) - offx;
            for (int i0 = ia; i0 < ib; i0++) {
                float w = wxs[i0 - ia] * ey;
                int   o = row + i0;
                atomicAdd(&shx[o], w * g0.x);
                atomicAdd(&shy[o], w * g0.y);
            }
        }
      }
      done: ;
    }
    __syncthreads();

    // A tile small enough to be one subproblem is owned outright by this
    // block, so it can be stored rather than accumulated.  Split tiles have to
    // combine, but at b*b global atomics per subproblem instead of 81 per
    // sample -- and most of a split tile's cells are usually still zero.
    float2* ftile = f + (size_t)tz * twon * twon;
    const bool at = sub_atomic[sub];
    // bw x bh, not b x b: the overhang of a last-row or last-column tile has
    // no cells in f and nothing ever accumulated into it.
    for (int c0 = threadIdx.x; c0 < bw * bh; c0 += blockDim.x) {
        int   lx = c0 % bw, ly = c0 / bw;
        int   i  = ly * (b + 1) + lx;
        float vx = shx[i], vy = shy[i];
        size_t o = (size_t)(ty0 + ly) * twon + (tx0 + lx);
        if (at) {
            if (vx != 0.0f) atomicAdd(&ftile[o].x, vx);
            if (vy != 0.0f) atomicAdd(&ftile[o].y, vy);
        } else {
            ftile[o] = make_float2(vx, vy);
        }
    }
}
""",
    "scatter_binned",
)

pad_fwd_kernel = cp.RawKernel(
    r"""
extern "C" void __global__ pad_fwd(float2* __restrict__ g,
                                    const float2* __restrict__ f,
                                    int n, int nz, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;
    if (tx >= 2*n || ty >= 2*nz || tz >= ntheta) return;

    int txx = (tx < n/2)       ? (n/2  - tx - 1)         :
              (tx >= n + n/2)   ? (2*n  - tx + n/2  - 1)  : (tx - n/2);
    int tyy = (ty < nz/2)      ? (nz/2 - ty - 1)         :
              (ty >= nz + nz/2) ? (2*nz - ty + nz/2 - 1)  : (ty - nz/2);

    g[tz*2*n*2*nz + ty*2*n + tx] = f[tz*n*nz + tyy*n + txx];
}
""",
    "pad_fwd",
)

pad_adj_kernel = cp.RawKernel(
    r"""
/* Adjoint of pad_fwd: launch over f (n x nz).
   Each f[tx,ty] gathers from exactly 4 symmetric locations in g — no atomics. */
extern "C" void __global__ pad_adj(const float2* __restrict__ g,
                                    float2* __restrict__ f,
                                    int n, int nz, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;
    if (tx >= n || ty >= nz || tz >= ntheta) return;

    int gx_c = tx + n/2;
    int gx_m = (tx < n/2) ? (n/2 - 1 - tx) : (2*n + n/2 - 1 - tx);
    int gy_c = ty + nz/2;
    int gy_m = (ty < nz/2) ? (nz/2 - 1 - ty) : (2*nz + nz/2 - 1 - ty);

    const float2* base = g + tz * 2*n * 2*nz;
    float2 v0 = base[gy_c*2*n + gx_c];
    float2 v1 = base[gy_c*2*n + gx_m];
    float2 v2 = base[gy_m*2*n + gx_c];
    float2 v3 = base[gy_m*2*n + gx_m];
    f[tz*n*nz + ty*n + tx] = {v0.x+v1.x+v2.x+v3.x, v0.y+v1.y+v2.y+v3.y};
}
""",
    "pad_adj",
)

# B-spline basis functions and derivatives.
# Use fabsf instead of an integer sgn variable to avoid branching.
fun_phi = r"""
__device__ __forceinline__ float phi(float t)
{
    if (-2.0f < t && t <= -1.0f) return (t + 2.0f) * (t + 2.0f) * (t + 2.0f);
    if (-1.0f < t && t <=  1.0f) return 4.0f - 6.0f*t*t + 3.0f*fabsf(t)*t*t;
    if ( 1.0f < t && t <=  2.0f) return (2.0f - t) * (2.0f - t) * (2.0f - t);
    return 0.0f;
}
__device__ __forceinline__ int sym_idx(int i, int N)
{
    if (i < 0)   i = -i;
    if (i >= N)  i = 2*N - 2 - i;
    return i;
}
"""

fun_dphi = r"""
__device__ __forceinline__ float dphi(float t)
{
    if (-2.0f < t && t <= -1.0f) return 3.0f * (t + 2.0f) * (t + 2.0f);
    if (-1.0f < t && t <=  1.0f) return -12.0f*t + 9.0f*fabsf(t)*t;
    if ( 1.0f < t && t <=  2.0f) return -3.0f * (2.0f - t) * (2.0f - t);
    return 0.0f;
}
"""

fun_d2phi = r"""
__device__ __forceinline__ float d2phi(float t)
{
    if (-2.0f < t && t <= -1.0f) return 6.0f * (t + 2.0f);
    if (-1.0f < t && t <=  1.0f) return -12.0f + 18.0f*fabsf(t);
    if ( 1.0f < t && t <=  2.0f) return 6.0f * (2.0f - t);
    return 0.0f;
}
"""

s_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + r"""
void __global__ s(float2* g, float2* f, float* r, float* mag,
                  int n, int npsi, int nz, int nzpsi, int ntheta, bool dir)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x      = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y      = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix     = (int)floorf(x);
    const int   iy     = (int)floorf(y);
    const float dx     = x - ix;
    const float dy     = y - iy;
    const int   g_ind  = tx + ty * n + tz * n * nz;
    const int   tz_off = tz * npsi * nzpsi;

    // Precompute x-direction phi values once (4 evals instead of 16).
    float px[4];
    for (int jx = -1; jx < 3; jx++) px[jx + 1] = phi(dx - jx);

    float2 g0 = (dir == 0) ? make_float2(0.0f, 0.0f) : g[g_ind];

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float pdym    = phi(dy - jy);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w   = px[jx + 1] * pdym;
            int   idx = indx_s + row_off;

            if (dir == 0)
            {
                g0.x += w * f[idx].x;
                g0.y += w * f[idx].y;
            }
            else
            {
                atomicAdd(&(f[idx].x), w * g0.x);
                atomicAdd(&(f[idx].y), w * g0.y);
            }
        }
    }

    if (dir == 0) g[g_ind] = g0;
}
}
""",
    "s",
)


# extra for paganin

fun_phi_back = r"""
__device__ __forceinline__ float phi(float t, float m)
{
    t /= m;
    if (-2.0f < t && t <= -1.0f) return (t + 2.0f) * (t + 2.0f) * (t + 2.0f);
    if (-1.0f < t && t <=  1.0f) return 4.0f - 6.0f*t*t + 3.0f*fabsf(t)*t*t;
    if ( 1.0f < t && t <=  2.0f) return (2.0f - t) * (2.0f - t) * (2.0f - t);
    return 0.0f;
}
"""

sback_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + r"""
void __global__ sback(float2* g, float2* f, float* r, float* mag,
                      int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;  // in [0, npsi)
    int ty = blockDim.y * blockIdx.y + threadIdx.y;  // in [0, nzpsi)
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= npsi || ty >= nzpsi || tz >= ntheta) return;

    const float x      = (tx - (npsi-1) * 0.5f + r[2 * tz + 1]) / mag[2 * tz + 1] + (n-1)   * 0.5f;
    const float y      = (ty - (nzpsi-1)* 0.5f + r[2 * tz + 0]) / mag[2 * tz + 0] + (nz-1)  * 0.5f;
    const int   ix     = (int)floorf(x);
    const int   iy     = (int)floorf(y);
    const float dx     = x - ix;
    const float dy     = y - iy;
    const int   g_ind  = tx + ty * npsi + tz * npsi * nzpsi;
    const int   tz_off = tz * n * nz;

    float px[4];
    for (int jx = -1; jx < 3; jx++) px[jx + 1] = phi(dx - jx);

    float2 g0 = make_float2(0.0f, 0.0f);

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        if (indy < 0 || indy >= nz) continue;
        float pdym    = phi(dy - jy);
        int   row_off = indy * n + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            if (indx < 0 || indx >= n) continue;
            float w   = px[jx + 1] * pdym;
            int   idx = indx + row_off;
            g0.x += w * f[idx].x;
            g0.y += w * f[idx].y;
        }
    }

    g[g_ind] = g0;
}
}
""",
    "sback",
)








d2s_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + fun_d2phi
    + r"""
// SLOT PAIRING: w1 is built from Deltar1 and multiplies c1, w2 from Deltar2
// and multiplies c2 -- each coefficient is contracted with the shift in its
// OWN slot. The mixed second differential needs the opposite, so the CALLER
// passes the coefficients crossed (see Shift.d2curlySc and Rec.d2F_dF3). The
// unfused reference splits this into dT(c1, dr2) + dT(c2, dr1) + d2T(c), where
// the crossing is visible in the Python instead.
void __global__ d2s(float2* res, float2* c, float2* c1, float2* c2, float* r, float* mag,
                    float* Deltar1, float* Deltar2,
                    int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x        = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y        = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix       = (int)floorf(x);
    const int   iy       = (int)floorf(y);
    const float dx       = x - ix;
    const float dy       = y - iy;
    const float Deltar1x = Deltar1[2 * tz + 1];
    const float Deltar1y = Deltar1[2 * tz + 0];
    const float Deltar2x = Deltar2[2 * tz + 1];
    const float Deltar2y = Deltar2[2 * tz + 0];
    const float cross    = Deltar1x * Deltar2y + Deltar1y * Deltar2x;
    const int   tz_off   = tz * npsi * nzpsi;

    // Precompute x-direction phi, dphi, d2phi values (12 evals instead of 48).
    float px[4], dpx[4], d2px[4];
    for (int jx = -1; jx < 3; jx++) {
        float d   = dx - jx;
        px[jx + 1]   = phi(d);
        dpx[jx + 1]  = dphi(d);
        d2px[jx + 1] = d2phi(d);
    }

    float2 r0 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        float d2pdym  = d2phi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w  = d2px[jx + 1] * pdym    * Deltar1x * Deltar2x
                     + dpx[jx + 1]  * dpdym   * cross
                     + px[jx + 1]   * d2pdym  * Deltar1y * Deltar2y;
            float w1 = dpx[jx + 1] * pdym  * Deltar1x
                     + dpdym        * px[jx + 1] * Deltar1y;
            float w2 = dpx[jx + 1] * pdym  * Deltar2x
                     + dpdym        * px[jx + 1] * Deltar2y;
            int idx = indx_s + row_off;
            r0.x += w  * c[idx].x;
            r0.y += w  * c[idx].y;
            r0.x -= w1 * c1[idx].x;
            r0.y -= w1 * c1[idx].y;
            r0.x -= w2 * c2[idx].x;
            r0.y -= w2 * c2[idx].y;
        }
    }

    res[tx + ty * n + tz * n * nz] = r0;
}
}
""",
    "d2s",
)


ds_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + r"""
void __global__ ds(float2* res, float2* c, float2* c1, float* r, float* mag, float* Deltar,
                   int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x       = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y       = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix      = (int)floorf(x);
    const int   iy      = (int)floorf(y);
    const float dx      = x - ix;
    const float dy      = y - iy;
    const float Deltarx = Deltar[2 * tz + 1];
    const float Deltary = Deltar[2 * tz + 0];
    const int   tz_off  = tz * npsi * nzpsi;

    // Precompute x-direction phi and dphi values (8 evals instead of 32).
    float px[4], dpx[4];
    for (int jx = -1; jx < 3; jx++) {
        float d = dx - jx;
        px[jx + 1]  = phi(d);
        dpx[jx + 1] = dphi(d);
    }

    float2 r0 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w   = dpx[jx + 1] * pdym  * Deltarx
                      + dpdym        * px[jx + 1] * Deltary;
            float w1  = px[jx + 1] * pdym;

            int   idx = indx_s + row_off;
            r0.x -= w * c[idx].x;
            r0.y -= w * c[idx].y;
            r0.x += w1 * c1[idx].x;
            r0.y += w1 * c1[idx].y;
        }
    }

    res[tx + ty * n + tz * n * nz] = r0;
}
}
""",
    "ds",
)


dsadj_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + r"""
void __global__ dsadj(float2* f, float2* dt1, float2* dt2, float2* c, float2 *g, float* r, float* mag,
                      int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x      = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y      = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix     = (int)floorf(x);
    const int   iy     = (int)floorf(y);
    const float dx     = x - ix;
    const float dy     = y - iy;
    const int   tz_off = tz * npsi * nzpsi;
    const int   g_ind  = tx + ty * n + tz * n * nz;

    // Precompute x-direction phi and dphi values (8 evals instead of 32).
    float px[4], dpx[4];
    for (int jx = -1; jx < 3; jx++) {
        float d = dx - jx;
        px[jx + 1]  = phi(d);
        dpx[jx + 1] = dphi(d);
    }

    float2 g0 = g[g_ind];
    float2 dt10 = {};
    float2 dt20 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w1  = -dpdym       * px[jx + 1];
            float w2  = -dpx[jx + 1] * pdym;
            int   idx = indx_s + row_off;

            dt10.x += w1 * c[idx].x;
            dt10.y += w1 * c[idx].y;
            dt20.x += w2 * c[idx].x;
            dt20.y += w2 * c[idx].y;

            float w3 = px[jx + 1] * pdym;
            atomicAdd(&(f[idx].x), w3 * g0.x);
            atomicAdd(&(f[idx].y), w3 * g0.y);
        }
    }

    int out_ind = tx + ty * n + tz * n * nz;
    dt1[out_ind] = dt10;
    dt2[out_ind] = dt20;
}
}
""",
    "dsadj",
)


# Magnification-differentiating variants of ds / d2s / dsadj.  Sampling at
# x = mag_x*(tx - (n-1)/2) - r_x + (npsi-1)/2 gives d/dmag = -tau*d/dr, with
# tau the pixel coordinate from the tile centre, so a Delta_m folds into an
# effective Delta_r_eff = Delta_r - tau*Delta_m: one extra launch, not a sweep.

dsm_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + r"""
void __global__ dsm(float2* res, float2* c, float2* c1,
                    float* r, float* mag, float* Deltar, float* Deltam,
                    int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x       = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y       = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix      = (int)floorf(x);
    const int   iy      = (int)floorf(y);
    const float dx      = x - ix;
    const float dy      = y - iy;

    // Effective per-pixel r-direction: Delta_r - tau * Delta_m.
    const float taux    = tx - (n  - 1) * 0.5f;
    const float tauy    = ty - (nz - 1) * 0.5f;
    const float Deltarx = Deltar[2 * tz + 1] - taux * Deltam[2 * tz + 1];
    const float Deltary = Deltar[2 * tz + 0] - tauy * Deltam[2 * tz + 0];
    const int   tz_off  = tz * npsi * nzpsi;

    float px[4], dpx[4];
    for (int jx = -1; jx < 3; jx++) {
        float d = dx - jx;
        px[jx + 1]  = phi(d);
        dpx[jx + 1] = dphi(d);
    }

    float2 r0 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w   = dpx[jx + 1] * pdym  * Deltarx
                      + dpdym        * px[jx + 1] * Deltary;
            float w1  = px[jx + 1] * pdym;

            int   idx = indx_s + row_off;
            r0.x -= w * c[idx].x;
            r0.y -= w * c[idx].y;
            r0.x += w1 * c1[idx].x;
            r0.y += w1 * c1[idx].y;
        }
    }

    res[tx + ty * n + tz * n * nz] = r0;
}
}
""",
    "dsm",
)


d2sm_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + fun_d2phi
    + r"""
// SLOT PAIRING: w1 is built from Deltar1 and multiplies c1, w2 from Deltar2
// and multiplies c2 -- each coefficient is contracted with the shift in its
// OWN slot. The mixed second differential needs the opposite, so the CALLER
// passes the coefficients crossed (see Shift.d2curlySc and Rec.d2F_dF3). The
// unfused reference splits this into dT(c1, dr2) + dT(c2, dr1) + d2T(c), where
// the crossing is visible in the Python instead.
void __global__ d2sm(float2* res, float2* c, float2* c1, float2* c2, float* r, float* mag,
                     float* Deltar1, float* Deltam1, float* Deltar2, float* Deltam2,
                     int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x        = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y        = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix       = (int)floorf(x);
    const int   iy       = (int)floorf(y);
    const float dx       = x - ix;
    const float dy       = y - iy;

    const float taux     = tx - (n  - 1) * 0.5f;
    const float tauy     = ty - (nz - 1) * 0.5f;
    const float Deltar1x = Deltar1[2 * tz + 1] - taux * Deltam1[2 * tz + 1];
    const float Deltar1y = Deltar1[2 * tz + 0] - tauy * Deltam1[2 * tz + 0];
    const float Deltar2x = Deltar2[2 * tz + 1] - taux * Deltam2[2 * tz + 1];
    const float Deltar2y = Deltar2[2 * tz + 0] - tauy * Deltam2[2 * tz + 0];
    const float cross    = Deltar1x * Deltar2y + Deltar1y * Deltar2x;
    const int   tz_off   = tz * npsi * nzpsi;

    float px[4], dpx[4], d2px[4];
    for (int jx = -1; jx < 3; jx++) {
        float d   = dx - jx;
        px[jx + 1]   = phi(d);
        dpx[jx + 1]  = dphi(d);
        d2px[jx + 1] = d2phi(d);
    }

    float2 r0 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        float d2pdym  = d2phi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w  = d2px[jx + 1] * pdym    * Deltar1x * Deltar2x
                     + dpx[jx + 1]  * dpdym   * cross
                     + px[jx + 1]   * d2pdym  * Deltar1y * Deltar2y;
            float w1 = dpx[jx + 1] * pdym  * Deltar1x
                     + dpdym        * px[jx + 1] * Deltar1y;
            float w2 = dpx[jx + 1] * pdym  * Deltar2x
                     + dpdym        * px[jx + 1] * Deltar2y;
            int idx = indx_s + row_off;
            r0.x += w  * c[idx].x;
            r0.y += w  * c[idx].y;
            r0.x -= w1 * c1[idx].x;
            r0.y -= w1 * c1[idx].y;
            r0.x -= w2 * c2[idx].x;
            r0.y -= w2 * c2[idx].y;
        }
    }

    res[tx + ty * n + tz * n * nz] = r0;
}
}
""",
    "d2sm",
)


dsmadj_kernel = cp.RawKernel(
    r"""
extern "C"
{
"""
    + fun_phi
    + fun_dphi
    + r"""
void __global__ dsmadj(float2* f,
                       float2* dt1,  float2* dt2,
                       float2* dtm1, float2* dtm2,
                       float2* c, float2 *g, float* r, float* mag,
                       int n, int npsi, int nz, int nzpsi, int ntheta)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;
    int ty = blockDim.y * blockIdx.y + threadIdx.y;
    int tz = blockDim.z * blockIdx.z + threadIdx.z;

    if (tx >= n || ty >= nz || tz >= ntheta) return;

    const float x      = mag[2 * tz + 1] * (tx - (n-1) * 0.5f) - r[2 * tz + 1] + (npsi-1) * 0.5f;
    const float y      = mag[2 * tz + 0] * (ty - (nz-1) * 0.5f) - r[2 * tz + 0] + (nzpsi-1) * 0.5f;
    const int   ix     = (int)floorf(x);
    const int   iy     = (int)floorf(y);
    const float dx     = x - ix;
    const float dy     = y - iy;
    const int   tz_off = tz * npsi * nzpsi;
    const int   g_ind  = tx + ty * n + tz * n * nz;

    float px[4], dpx[4];
    for (int jx = -1; jx < 3; jx++) {
        float d = dx - jx;
        px[jx + 1]  = phi(d);
        dpx[jx + 1] = dphi(d);
    }

    float2 g0 = g[g_ind];
    float2 dt10 = {};
    float2 dt20 = {};

    for (int jy = -1; jy < 3; jy++)
    {
        int indy = iy + jy;
        int indy_s = sym_idx(indy, nzpsi);
        float dym     = dy - jy;
        float pdym    = phi(dym);
        float dpdym   = dphi(dym);
        int   row_off = indy_s * npsi + tz_off;

        for (int jx = -1; jx < 3; jx++)
        {
            int indx = ix + jx;
            int indx_s = sym_idx(indx, npsi);

            float w1  = -dpdym       * px[jx + 1];
            float w2  = -dpx[jx + 1] * pdym;
            int   idx = indx_s + row_off;

            dt10.x += w1 * c[idx].x;
            dt10.y += w1 * c[idx].y;
            dt20.x += w2 * c[idx].x;
            dt20.y += w2 * c[idx].y;

            float w3 = px[jx + 1] * pdym;
            atomicAdd(&(f[idx].x), w3 * g0.x);
            atomicAdd(&(f[idx].y), w3 * g0.y);
        }
    }

    // d/dmag_axis = -tau_axis * d/dr_axis, evaluated per pixel before the
    // redot reduction over (y, x) that turns these into scalars.
    const float tauy = ty - (nz - 1) * 0.5f;
    const float taux = tx - (n  - 1) * 0.5f;
    int out_ind = tx + ty * n + tz * n * nz;
    dt1 [out_ind] = dt10;
    dt2 [out_ind] = dt20;
    dtm1[out_ind].x = -tauy * dt10.x;
    dtm1[out_ind].y = -tauy * dt10.y;
    dtm2[out_ind].x = -taux * dt20.x;
    dtm2[out_ind].y = -taux * dt20.y;
}
}
""",
    "dsmadj",
)




# ---------------------------------------------------------------- laminography
# L = F2^-1 G2 G1 (lamino.py).  Every kernel computes sample frequencies with
# _rn intrinsics (no FMA contraction), so the gathers and their adjoints pick
# the same stencils and L stays the exact adjoint of L^H.
lamino_module = cp.RawModule(code=r"""
#define PI_F 3.14159265358979f

__device__ __forceinline__ float lam_kv(int i, int deth)
{
    return __fdiv_rn((float)(i - deth / 2), (float)deth);
}

// (kx, ky) of detector bin (i, j) at angle (ct, st) = (cos, sin) theta.
__device__ __forceinline__ void lam_kxy(float ct, float st, float cphi, int i, int j,
                                        int deth, int detw, float *kx, float *ky)
{
    float ku  = __fdiv_rn((float)(j - detw / 2), (float)detw);
    float kvc = __fmul_rn(lam_kv(i, deth), cphi);
    *kx = __fadd_rn(__fmul_rn(ku, ct), __fmul_rn(kvc, st));
    *ky = __fsub_rn(__fmul_rn(kvc, ct), __fmul_rn(ku, st));
}

// ---- G1: 1-D USFFT along z, (n0, ncol) -> (deth, ncol); fde is (2 n0, ld)

extern "C" __global__ void deapod1d(float2 *fde, float2 *f, int n0, int ncol, int ld,
                                    int ldf, float mu, int adj)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int a   = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= ncol || a >= 2 * n0) return;
    int z = a - n0 / 2;
    bool in = (z >= 0 && z < n0);
    if (adj && !in) return;
    float2 v = make_float2(0.f, 0.f);
    float p = (float)(a - n0);
    float s = __expf(mu * p * p) * ((a & 1) ? -1.f : 1.f);
    if (adj) {
        v = fde[(size_t)a * ld + col];
        f[(size_t)z * ldf + col] = make_float2(v.x * s, v.y * s);
    } else {
        if (in) { v = f[(size_t)z * ldf + col]; v.x *= s; v.y *= s; }
        fde[(size_t)a * ld + col] = v;
    }
}

extern "C" __global__ void gather1d(float2 *g, const float2 *fde, int n0, int ncol, int ld,
                                    int ldg, int deth, float sphi, int m, float mu, float scale)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int i   = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= ncol || i >= deth) return;
    const int twon = 2 * n0;
    const float c = -PI_F * PI_F / mu;
    float kz = __fmul_rn(lam_kv(i, deth), sphi);
    int base = (int)floorf(__fmul_rn((float)twon, kz)) - m;
    float2 acc = make_float2(0.f, 0.f);
    for (int q = 0; q <= 2 * m; q++) {
        int ell = base + q;
        float w = __fsub_rn(__fdiv_rn((float)ell, (float)twon), kz);
        float wt = __expf(c * w * w);
        int b = n0 + ell;
        b += (b < 0) ? twon : 0;
        b -= (b >= twon) ? twon : 0;
        if (b & 1) wt = -wt;                       // post-FFT centring sign
        float2 v = fde[(size_t)b * ld + col];
        acc.x += wt * v.x;
        acc.y += wt * v.y;
    }
    g[(size_t)i * ldg + col] = make_float2(acc.x * scale, acc.y * scale);
}

// Adjoint of gather1d written as a gather over the samples whose stencil
// covers cell b: no atomics, kz is monotone in i.
extern "C" __global__ void gather1d_adj(float2 *fde, const float2 *g, int n0, int ncol, int ld,
                                        int ldg, int deth, float sphi, int m, float mu, float scale)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= ncol || b >= 2 * n0) return;
    const int twon = 2 * n0;
    const float c = -PI_F * PI_F / mu;
    float2 acc = make_float2(0.f, 0.f);
    for (int q = -1; q <= 1; q++) {
        int ell = b - n0 + q * twon;
        double lo = (double)(ell - m - 1) / (twon * (double)sphi);
        double hi = (double)(ell + m + 1) / (twon * (double)sphi);
        int i0 = max(0, (int)floor(lo * deth + deth / 2) - 1);
        int i1 = min(deth - 1, (int)ceil(hi * deth + deth / 2) + 1);
        for (int i = i0; i <= i1; i++) {
            float kz = __fmul_rn(lam_kv(i, deth), sphi);
            int base = (int)floorf(__fmul_rn((float)twon, kz)) - m;
            if (ell < base || ell > base + 2 * m) continue;
            float w = __fsub_rn(__fdiv_rn((float)ell, (float)twon), kz);
            float wt = __expf(c * w * w);
            float2 v = g[(size_t)i * ldg + col];
            acc.x += wt * v.x;
            acc.y += wt * v.y;
        }
    }
    float s = (b & 1) ? -scale : scale;
    fde[(size_t)b * ld + col] = make_float2(acc.x * s, acc.y * s);
}

// ---- G2: 2-D USFFT per detector row, (nr, n1, n2) -> (ntheta, nr, detw);
// fde is (nr, 2 n1, 2 n2), mask (n1, n2) or null

extern "C" __global__ void deapod2d(float2 *fde, float2 *f, const float *mask,
                                    int n1, int n2, int nr, float mu1, float mu2, int adj)
{
    int a2 = blockIdx.x * blockDim.x + threadIdx.x;
    int a1 = blockIdx.y * blockDim.y + threadIdx.y;
    int r  = blockIdx.z;
    if (a2 >= 2 * n2 || a1 >= 2 * n1 || r >= nr) return;
    int y = a1 - n1 / 2, x = a2 - n2 / 2;
    bool in = (y >= 0 && y < n1 && x >= 0 && x < n2);
    if (adj && !in) return;
    size_t gi = ((size_t)r * 2 * n1 + a1) * 2 * n2 + a2;
    float2 v = make_float2(0.f, 0.f);
    float s = 0.f;
    if (in) {
        float p1 = (float)(a1 - n1), p2 = (float)(a2 - n2);
        s = __expf(mu1 * p1 * p1 + mu2 * p2 * p2) * (((a1 + a2) & 1) ? -1.f : 1.f);
        if (mask) s *= mask[y * n2 + x];
    }
    size_t fi = ((size_t)r * n1 + y) * n2 + x;
    if (adj) {
        v = fde[gi];
        f[fi] = make_float2(v.x * s, v.y * s);
    } else {
        if (in) { v = f[fi]; v.x *= s; v.y *= s; }
        fde[gi] = v;
    }
}

// Detector-plane factor of bin (t, i, j): centring phase, both conventions'
// half-pixel origins, and the pre-IFFT checkerboard of the detector FFT.
__device__ __forceinline__ float2 lam_phase(float kx, float ky, float kz, int i, int j,
                                            int deth, int detw)
{
    float ku = __fdiv_rn((float)(j - detw / 2), (float)detw);
    float a  = kx + ky + kz - ku - lam_kv(i, deth);
    float s, c;
    sincospif(-a, &s, &c);
    if ((i + j) & 1) { s = -s; c = -c; }
    return make_float2(c, s);
}

extern "C" __global__ void gather2d(float2 *g, const float2 *fde, const float *cth,
                                    const float *sth, const int *rows, int ntheta, int nr,
                                    int ldr, int deth, int detw, int n1, int n2, float cphi, float sphi,
                                    int m, float mu1, float mu2, float scale)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    int r = blockIdx.z;
    if (j >= detw || t >= ntheta || r >= nr) return;
    size_t gi = ((size_t)t * ldr + r) * detw + j;
    const int i = rows[r];
    float kx, ky;
    lam_kxy(cth[t], sth[t], cphi, i, j, deth, detw, &kx, &ky);
    if (kx < -0.5f || kx > 0.5f || ky < -0.5f || ky > 0.5f) {
        g[gi] = make_float2(0.f, 0.f);
        return;
    }
    const int tw1 = 2 * n1, tw2 = 2 * n2;
    const float c1 = -PI_F * PI_F / mu1, c2 = -PI_F * PI_F / mu2;
    const int bx = (int)floorf(__fmul_rn((float)tw2, kx)) - m;
    const int by = (int)floorf(__fmul_rn((float)tw1, ky)) - m;
    float ex[17];
    int ix[17];
    for (int q = 0; q <= 2 * m; q++) {
        int ell = bx + q;
        float w = __fsub_rn(__fdiv_rn((float)ell, (float)tw2), kx);
        int a = n2 + ell;
        a += (a < 0) ? tw2 : 0;
        a -= (a >= tw2) ? tw2 : 0;
        ex[q] = (a & 1) ? -__expf(c2 * w * w) : __expf(c2 * w * w);
        ix[q] = a;
    }
    const float2 *fr = fde + (size_t)r * tw1 * tw2;
    float2 acc = make_float2(0.f, 0.f);
    for (int q1 = 0; q1 <= 2 * m; q1++) {
        int ell = by + q1;
        float w = __fsub_rn(__fdiv_rn((float)ell, (float)tw1), ky);
        int a = n1 + ell;
        a += (a < 0) ? tw1 : 0;
        a -= (a >= tw1) ? tw1 : 0;
        float ey = (a & 1) ? -__expf(c1 * w * w) : __expf(c1 * w * w);
        const float2 *row = fr + (size_t)a * tw2;
        float2 s = make_float2(0.f, 0.f);
        for (int q = 0; q <= 2 * m; q++) {
            float2 v = row[ix[q]];
            s.x += ex[q] * v.x;
            s.y += ex[q] * v.y;
        }
        acc.x += ey * s.x;
        acc.y += ey * s.y;
    }
    float2 ph = lam_phase(kx, ky, __fmul_rn(lam_kv(i, deth), sphi), i, j, deth, detw);
    g[gi] = make_float2(scale * (ph.x * acc.x - ph.y * acc.y),
                        scale * (ph.x * acc.y + ph.y * acc.x));
}

// Adjoint of gather2d, without atomics.  One block per (32 x 32 tile of the
// padded plane, detector row).  The samples of one angle lie on a line, so the
// ones whose stencil meets the tile are an interval of j, found analytically
// (each lane does one angle).  A warp then takes the samples one at a time,
// its lanes spreading the (2m+1)^2 taps -- distinct cells, so plain adds into
// the warp's own copy of the tile are race-free; the copies are summed at the
// end and the block writes its tile.  One warp per block and an unpadded
// tile measured fastest (occupancy beats bank conflicts; README).
#define LTS 32
#define LNW 1
#define LW 9                       // 2m+1: m = 4 at accuracy 1e-3, for every n
#define LST LTS
extern "C" __global__ void __launch_bounds__(LNW * 32)
scatter2d(float2 *fde, const float2 *g, const float *cth, const float *sth, const int *rows,
          int ntheta, int nr, int ldr, int deth, int detw, int n1, int n2, float cphi,
          float sphi, int m, float mu1, float mu2, float scale, int tb, int ntx)
{
    __shared__ float2 acc[LNW][LTS][LST];
    const int r = blockIdx.y;
    const int A2 = (blockIdx.x % ntx) * tb, A1 = (blockIdx.x / ntx) * tb;
    const int tw1 = 2 * n1, tw2 = 2 * n2, w = LW;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float2 *a0 = &acc[warp][0][0];
    for (int k = lane; k < LTS * LST; k += 32) a0[k] = make_float2(0.f, 0.f);
    __syncwarp();

    const float c1 = -PI_F * PI_F / mu1, c2 = -PI_F * PI_F / mu2;
    const int i = rows[r];
    const float kv = lam_kv(i, deth);
    const float kz = __fmul_rn(kv, sphi);
    const double kvc = (double)__fmul_rn(kv, cphi);
    // tiles within a stencil of the plane's edge also see wrapped samples
    const int e2 = (A2 < m + 1 || A2 + tb > tw2 - m - 1) ? 1 : 0;
    const int e1 = (A1 < m + 1 || A1 + tb > tw1 - m - 1) ? 1 : 0;

    for (int t0 = warp * 32; t0 < ntheta; t0 += LNW * 32) {
        const int tl = t0 + lane;
        const float ctl = tl < ntheta ? cth[tl] : 1.f, stl = tl < ntheta ? sth[tl] : 0.f;
        for (int qy = -e1; qy <= e1; qy++)
        for (int qx = -e2; qx <= e2; qx++) {
            const int L2 = A2 - n2 + qx * tw2, L1 = A1 - n1 + qy * tw1;
            // this lane's angle: ku interval where floor(2n k) may reach the
            // tile, in double and widened; every sample is re-checked exactly
            int j0 = 0, j1 = -1;
            if (tl < ntheta) {
                const double d = 1e-5;
                double xa = (double)(L2 - m) / tw2 - d, xb = (double)(L2 + tb + m) / tw2 + d;
                double ya = (double)(L1 - m) / tw1 - d, yb = (double)(L1 + tb + m) / tw1 + d;
                double ox = kvc * stl, oy = kvc * ctl, lo = -1e30, hi = 1e30;
                bool ok = true;
                if (fabs((double)ctl) > 1e-12) {
                    double u0 = (xa - ox) / ctl, u1 = (xb - ox) / ctl;
                    lo = fmax(lo, fmin(u0, u1)); hi = fmin(hi, fmax(u0, u1));
                } else ok = ok && ox >= xa && ox <= xb;
                if (fabs((double)stl) > 1e-12) {
                    double u0 = (oy - ya) / stl, u1 = (oy - yb) / stl;
                    lo = fmax(lo, fmin(u0, u1)); hi = fmin(hi, fmax(u0, u1));
                } else ok = ok && oy >= ya && oy <= yb;
                if (ok && lo <= hi) {
                    j0 = max(0, (int)floor(lo * detw + detw / 2) - 1);
                    j1 = min(detw - 1, (int)ceil(hi * detw + detw / 2) + 1);
                }
            }
            unsigned todo = __ballot_sync(0xffffffffu, j0 <= j1);
            while (todo) {
                const int src = __ffs(todo) - 1;
                todo &= todo - 1;
                const int t = t0 + src;
                const float ct = __shfl_sync(0xffffffffu, ctl, src);
                const float st = __shfl_sync(0xffffffffu, stl, src);
                const int ja = __shfl_sync(0xffffffffu, j0, src);
                const int jb = __shfl_sync(0xffffffffu, j1, src);
                // 32 consecutive samples prepared by the lanes at once, then
                // spread one at a time by the whole warp
                for (int jj = ja; jj <= jb; jj += 32) {
                    const int j = jj + lane;
                    float kx = 0.f, ky = 0.f, vx = 0.f, vy = 0.f;
                    int bx = 0, by = 0;
                    bool ok = j <= jb;
                    if (ok) {
                        lam_kxy(ct, st, cphi, i, j, deth, detw, &kx, &ky);
                        ok = !(kx < -0.5f || kx > 0.5f || ky < -0.5f || ky > 0.5f);
                    }
                    if (ok) {
                        bx = (int)floorf(__fmul_rn((float)tw2, kx)) - m;
                        by = (int)floorf(__fmul_rn((float)tw1, ky)) - m;
                        ok = !(bx + 2 * m < L2 || bx > L2 + tb - 1 ||
                               by + 2 * m < L1 || by > L1 + tb - 1);
                    }
                    if (ok) {
                        float2 ph = lam_phase(kx, ky, kz, i, j, deth, detw);
                        float2 v = g[((size_t)t * ldr + r) * detw + j];
                        vx = scale * (ph.x * v.x + ph.y * v.y);           // conj(phase) * v
                        vy = scale * (ph.x * v.y - ph.y * v.x);
                    }
                    unsigned live = __ballot_sync(0xffffffffu, ok);
                    while (live) {
                        const int sl = __ffs(live) - 1;
                        live &= live - 1;
                        const float skx = __shfl_sync(0xffffffffu, kx, sl);
                        const float sky = __shfl_sync(0xffffffffu, ky, sl);
                        const int sbx = __shfl_sync(0xffffffffu, bx, sl);
                        const int sby = __shfl_sync(0xffffffffu, by, sl);
                        const float svx = __shfl_sync(0xffffffffu, vx, sl);
                        const float svy = __shfl_sync(0xffffffffu, vy, sl);
                        // lanes 0..2m: x weights, lanes 2m+1..4m+1: y weights
                        float e = 0.f;
                        if (lane < 2 * w) {
                            const bool isx = lane < w;
                            const int ell = isx ? sbx + lane : sby + lane - w;
                            const float wv = isx ? __fsub_rn(__fdiv_rn((float)ell, (float)tw2), skx)
                                                 : __fsub_rn(__fdiv_rn((float)ell, (float)tw1), sky);
                            e = __expf((isx ? c2 : c1) * wv * wv);
                            if (((isx ? n2 : n1) + ell) & 1) e = -e;
                        }
                        #pragma unroll
                        for (int k0 = 0; k0 < LW * LW; k0 += 32) {
                            const int k = k0 + lane, qy = k / LW, qx = k - qy * LW;
                            const float ex = __shfl_sync(0xffffffffu, e, qx);
                            const float ey = __shfl_sync(0xffffffffu, e, (LW + qy) & 31);
                            const int ly = sby + qy - L1, lx = sbx + qx - L2;
                            if (k < LW * LW && ly >= 0 && ly < tb && lx >= 0 && lx < tb) {
                                const float wt = ex * ey;
                                const int o = ly * LST + lx;
                                float2 c = a0[o];
                                c.x += wt * svx;
                                c.y += wt * svy;
                                a0[o] = c;
                            }
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    float2 *fr = fde + (size_t)r * tw1 * tw2;
    for (int k = threadIdx.x; k < tb * tb; k += blockDim.x) {
        const int sy = k / tb, sx = k - sy * tb, a1i = A1 + sy, a2i = A2 + sx;
        if (a1i >= tw1 || a2i >= tw2) continue;
        const int o = sy * LST + sx;
        float re = 0.f, im = 0.f;
        for (int q = 0; q < LNW; q++) { re += acc[q][0][o].x; im += acc[q][0][o].y; }
        fr[(size_t)a1i * tw2 + a2i] = make_float2(re, im);
    }
}

// ---- F2: centred detector FFT; out = scale * (-1)^(i+j) * in
extern "C" __global__ void checker(float2 *out, const float2 *in, int nt, int deth, int detw,
                                   float scale)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int t = blockIdx.z;
    if (j >= detw || i >= deth || t >= nt) return;
    size_t k = ((size_t)t * deth + i) * detw + j;
    float s = ((i + j) & 1) ? -scale : scale;
    float2 v = in[k];
    out[k] = make_float2(v.x * s, v.y * s);
}
""")
