#include <stdint.h>
#include "exchange.h"
#include "float3.h"
#include "stencil.h"
#include "amul.h"

// Exchange + interfacial DMI on a curved film (see dmicurvilinear.cu) with a
// weight per bond (see engine/ext_staircase.go): bw[c][i] is the weight of
// the bond between cell i and its +c neighbor. Missing neighbors are always
// skipped (open boundary): the weights already account for the surfaces of
// the staircase. The weights are symmetric, so the field remains the gradient
// of the energy -1/2 M.B.
extern "C" __global__ void
adddmicurvilinearstaircase(float* __restrict__ Hx, float* __restrict__ Hy, float* __restrict__ Hz,
                           float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                           float* __restrict__ nx, float* __restrict__ ny, float* __restrict__ nz,
                           float* __restrict__ bwx, float* __restrict__ bwy, float* __restrict__ bwz,
                           float* __restrict__ Ms_, float Ms_mul,
                           float* __restrict__ aLUT2d, float* __restrict__ dLUT2d, uint8_t* __restrict__ regions,
                           float cx, float cy, float cz, int Nx, int Ny, int Nz, uint8_t PBC) {

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Nx || iy >= Ny || iz >= Nz) {
        return;
    }

    int I = idx(ix, iy, iz);
    float3 h = make_float3(0.0,0.0,0.0);
    float3 m0 = make_float3(mx[I], my[I], mz[I]);
    float3 n0 = make_float3(nx[I], ny[I], nz[I]);
    uint8_t r0 = regions[I];

    if(is0(m0)) {
        return;
    }

    for (int c=0; c<3; c++) {
        if (c == 2 && Nz == 1) {
            continue;
        }
        float  cs = (c==0)? cx: ((c==1)? cy: cz);
        float3 e  = make_float3(c==0, c==1, c==2);
        float* bw = (c==0)? bwx: ((c==1)? bwy: bwz);

        for (int s=-1; s<=1; s+=2) {
            int jx = ix + s*(c==0);
            int jy = iy + s*(c==1);
            int jz = iz + s*(c==2);
            bool inside = (c==0)? (jx >= 0 && jx < Nx) || PBCx:
                          (c==1)? (jy >= 0 && jy < Ny) || PBCy:
                                  (jz >= 0 && jz < Nz) || PBCz;
            if (!inside) {
                continue;
            }
            jx = (s<0)? lclampx(jx): hclampx(jx);
            jy = (s<0)? lclampy(jy): hclampy(jy);
            jz = (s<0)? lclampz(jz): hclampz(jz);
            int j = idx(jx, jy, jz);

            float3 m1 = make_float3(mx[j], my[j], mz[j]);
            if (is0(m1)) {
                continue; // open boundary
            }
            float3 n1 = make_float3(nx[j], ny[j], nz[j]);
            float w = (s>0)? bw[I]: bw[j]; // bond weight
            float A1 = w * aLUT2d[symidx(r0, regions[j])];
            float D1 = w * dLUT2d[symidx(r0, regions[j])];

            h += (2.0f*A1/(cs*cs)) * (m1 - m0); // exchange
            float m1c = (c==0)? m1.x: ((c==1)? m1.y: m1.z);
            h += (float(s)*D1/cs) * (dot(m1, n1) * e - m1c * n0); // DMI
        }
    }

    float invMs = inv_Msat(Ms_, Ms_mul, I);
    Hx[I] += h.x*invMs;
    Hy[I] += h.y*invMs;
    Hz[I] += h.z*invMs;
}
