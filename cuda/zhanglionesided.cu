#include "amul.h"
#include "constants.h"
#include "float3.h"
#include "stencil.h"
#include <stdint.h>

#define PREFACTOR ((MUB) / (2 * QE * GAMMA0))

// Neighbor j is magnetic if m[j] != 0 and j != i (j == i when clamped at the mesh edge).
#define ismag(j) ((j) != i && (mx[j]*mx[j] + my[j]*my[j] + mz[j]*mz[j]) != 0.0f)

// Zhang-Li torque as in zhangli2.cu, but the derivatives (u·∇)m use one-sided
// differences next to non-magnetic cells (outside the geometry or Msat = 0)
// instead of central differences with m = 0: needed when the current has
// components normal to a staircased surface, e.g. a current that follows a
// curved film.
extern "C" __global__ void
addzhanglitorqueonesided(float* __restrict__ tx, float* __restrict__ ty, float* __restrict__ tz,
                         float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                         float* __restrict__ Ms_, float Ms_mul,
                         float* __restrict__ jx_, float jx_mul,
                         float* __restrict__ jy_, float jy_mul,
                         float* __restrict__ jz_, float jz_mul,
                         float* __restrict__ alpha_, float alpha_mul,
                         float* __restrict__ xi_, float xi_mul,
                         float* __restrict__ pol_, float pol_mul,
                         float cx, float cy, float cz,
                         int Nx, int Ny, int Nz, uint8_t PBC) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int i = idx(ix, iy, iz);
    float3 m = make_float3(mx[i], my[i], mz[i]);
    if (m.x == 0.0f && m.y == 0.0f && m.z == 0.0f) {
        return;
    }

    float alpha = amul(alpha_, alpha_mul, i);
    float xi    = amul(xi_, xi_mul, i);
    float pol   = amul(pol_, pol_mul, i);
    float invMs = inv_Msat(Ms_, Ms_mul, i);
    float b = invMs * PREFACTOR / (1.0f + xi*xi);
    float3 J = pol*vmul(jx_, jy_, jz_, jx_mul, jy_mul, jz_mul, i);

    float3 hspin = make_float3(0.0f, 0.0f, 0.0f); // (u·∇)m
    float  c[3]  = {cx, cy, cz};
    float  Jc[3] = {J.x, J.y, J.z};
    for (int k = 0; k < 3; k++) {
        if (Jc[k] == 0.0f) {
            continue;
        }
        int h, l; // high and low neighbor along axis k
        if (k == 0) {
            h = idx(hclampx(ix+1), iy, iz);
            l = idx(lclampx(ix-1), iy, iz);
        } else if (k == 1) {
            h = idx(ix, hclampy(iy+1), iz);
            l = idx(ix, lclampy(iy-1), iz);
        } else {
            h = idx(ix, iy, hclampz(iz+1));
            l = idx(ix, iy, lclampz(iz-1));
        }
        // delta = 2 c dm/dx, consistent with the central difference m[h]-m[l]
        float3 mh = make_float3(mx[h], my[h], mz[h]);
        float3 ml = make_float3(mx[l], my[l], mz[l]);
        float3 delta = make_float3(0.0f, 0.0f, 0.0f);
        bool hm = ismag(h), lm = ismag(l);
        if (hm && lm) {
            delta = mh - ml;
        } else if (hm) {
            delta = 2.0f * (mh - m);
        } else if (lm) {
            delta = 2.0f * (m - ml);
        }
        hspin += (b/c[k])*Jc[k] * delta;
    }

    float3 torque = (-1.0f/(1.0f + alpha*alpha)) * (
                        (1.0f+xi*alpha) * cross(m, cross(m, hspin))
                        +(  xi-alpha) * cross(m, hspin)           );

    tx[i] += torque.x;
    ty[i] += torque.y;
    tz[i] += torque.z;
}
