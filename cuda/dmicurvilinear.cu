#include <stdint.h>
#include "exchange.h"
#include "float3.h"
#include "stencil.h"
#include "amul.h"

// Exchange + interfacial Dzyaloshinskii-Moriya interaction on a curved film,
// with a per-cell unit normal n instead of the z axis (see dmi.cu for n = z):
//
//	E_DMI = D [ m_n (∇·m) - (m·∇) m_n ],  m_n = m·n
//	B_DMI = (2D/Ms) [ ∇(m·n) - n (∇·m) ]
//
// Kravchuk et al., PRB 94, 144402 (2016). The gradient of n is taken into
// account through ∇(m·n), so curvature-induced terms are included. All three
// directions are treated alike since n can point anywhere. Missing neighbors
// are extrapolated with the boundary condition 2A ∂m/∂ν = D (ν×n)×m for a
// boundary with outward normal ν, which reduces to the one in dmi.cu for n = z.
// m: normalized magnetization
// H: effective field in Tesla
// n: surface normal, unit vectors
// D: dmi strength (J/m2)
// A: Aex
extern "C" __global__ void
adddmicurvilinear(float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
                  float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                  float* __restrict__ nx, float* __restrict__ ny, float* __restrict__ nz,
                  float* __restrict__ Ms_, float Ms_mul,
                  float* __restrict__ aLUT2d, float* __restrict__ dLUT2d, uint8_t* __restrict__ regions,
                  float* __restrict__ vol,
                  float cx, float cy, float cz, int Nx, int Ny, int Nz, uint8_t PBC, uint8_t OpenBC) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int I = idx(ix, iy, iz);                      // central cell index
    float3 h = make_float3(0.0,0.0,0.0);          // add to H
    float3 m0 = make_float3(mx[I], my[I], mz[I]); // central m
    float3 n0 = make_float3(nx[I], ny[I], nz[I]); // central normal
    uint8_t r0 = regions[I];

    if(is0(m0)) {
        return;
    }

    // loop over the 6 neighbors: axis c (x, y, z) and side s (-1, +1)
    for (int c=0; c<3; c++) {
        if (c == 2 && Nz == 1) {
            continue; // only take vertical derivative for 3D sim
        }
        float  cs = (c==0)? cx: ((c==1)? cy: cz);  // cell size along c
        float3 e  = make_float3(c==0, c==1, c==2); // unit vector along c

        for (int s=-1; s<=1; s+=2) {
            int jx = ix + s*(c==0);
            int jy = iy + s*(c==1);
            int jz = iz + s*(c==2);
            bool inside = (c==0)? (jx >= 0 && jx < Nx) || PBCx:
                          (c==1)? (jy >= 0 && jy < Ny) || PBCy:
                                  (jz >= 0 && jz < Nz) || PBCz;
            jx = (s<0)? lclampx(jx): hclampx(jx);
            jy = (s<0)? lclampy(jy): hclampy(jy);
            jz = (s<0)? lclampz(jz): hclampz(jz);
            int j = idx(jx, jy, jz);

            float3 m1 = make_float3(0.0f, 0.0f, 0.0f); // neighbor m, 0 if outside grid
            float3 n1 = n0;                            // neighbor normal
            if (inside) {
                m1 = make_float3(mx[j], my[j], mz[j]);
                n1 = make_float3(nx[j], ny[j], nz[j]);
            }
            int r1 = is0(m1)? r0 : regions[j];  // don't use inter region params if m1=0
            float A1 = aLUT2d[symidx(r0, r1)];  // inter-region Aex
            float D1 = dLUT2d[symidx(r0, r1)];  // inter-region Dex

            float f = is0(m1)? 1.0f: bondfactor(vol, I, j); // EdgeSmooth bond factor

            if (is0(m1) && OpenBC) {
                continue; // do nothing at an open boundary
            }
            if (is0(m1)) {
                // neighbor missing: extrapolate m from the boundary condition, keep n
                float3 nu = float(s) * e; // outward normal of the boundary
                m1 = m0 + (cs * 0.5f*D1/A1) * cross(cross(nu, n0), m0);
                n1 = n0;
            }
            h += (f*2.0f*A1/(cs*cs)) * (m1 - m0); // exchange
            // central differences: 2D ∇(m·n) - 2D n (∇·m), this neighbor's part
            float m1c = (c==0)? m1.x: ((c==1)? m1.y: m1.z);
            h += (f*float(s)*D1/cs) * (dot(m1, n1) * e - m1c * n0);
        }
    }

    // write back, result is H + Hdmi + Hex
    float invMs = inv_Msat(Ms_, Ms_mul, I);
    Hx[I] += h.x*invMs;
    Hy[I] += h.y*invMs;
    Hz[I] += h.z*invMs;
}
