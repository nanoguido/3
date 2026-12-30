#include <stdint.h>
#include "float3.h"
#include "constants.h"
#include "amul.h"

// Damping-like and field-like spin-orbit torque from a charge current j
// flowing in a heavy-metal layer under a (possibly curved) film with unit
// normal n pointing away from the heavy metal. The spin Hall effect injects a
// spin current along n with polarization
//
//     p = n × j / |n × j|,
//
// and the torque is the Slonczewski torque of slonczewski2.cu with
// J = |n × j| (the current density tangent to the film), Pol = thetaSH and
// a fixed layer below the free layer. With n = z it equals the usual recipe
// J = (0, 0, |j|), FixedLayer = z × j, Pol = thetaSH.
// A NULL normal pointer means n = (nx_mul, ny_mul, nz_mul) everywhere.
extern "C" __global__ void
addspinorbittorque(float* __restrict__ tx, float* __restrict__ ty, float* __restrict__ tz,
                   float* __restrict__ mx, float* __restrict__ my, float* __restrict__ mz,
                   float* __restrict__ Ms_,        float  Ms_mul,
                   float* __restrict__ jx_,        float  jx_mul,
                   float* __restrict__ jy_,        float  jy_mul,
                   float* __restrict__ jz_,        float  jz_mul,
                   float* __restrict__ nx_,        float  nx_mul,
                   float* __restrict__ ny_,        float  ny_mul,
                   float* __restrict__ nz_,        float  nz_mul,
                   float* __restrict__ alpha_,     float  alpha_mul,
                   float* __restrict__ theta_,     float  theta_mul,
                   float* __restrict__ lambda_,    float  lambda_mul,
                   float* __restrict__ epsPrime_,  float  epsPrime_mul,
                   float* __restrict__ thickness_, float  thickness_mul,
                   float meshThickness,
                   int N) {

    int i =  ( blockIdx.y*gridDim.x + blockIdx.x ) * blockDim.x + threadIdx.x;
    if (i < N) {

        float3 j  = vmul(jx_, jy_, jz_, jx_mul, jy_mul, jz_mul, i);
        float3 n  = vmul(nx_, ny_, nz_, nx_mul, ny_mul, nz_mul, i);
        float3 nj = cross(n, j);
        float  J  = len(nj);
        float  Ms = amul(Ms_, Ms_mul, i);

        if (J == 0.0f || Ms == 0.0f) {
            return;
        }

        float3 m            = make_float3(mx[i], my[i], mz[i]);
        float3 p            = nj * (1.0f / J);
        float  alpha        = amul(alpha_, alpha_mul, i);
        float  theta        = amul(theta_, theta_mul, i);
        float  lambda       = amul(lambda_, lambda_mul, i);
        float  epsilonPrime = amul(epsPrime_, epsPrime_mul, i);

        float thickness = amul(thickness_, thickness_mul, i);
        if (thickness == 0.0f) { // if thickness is not set, use the thickness of the mesh instead
            thickness = meshThickness;
        }

        float beta    = (HBAR / QE) * (J / (thickness*Ms) );
        float lambda2 = lambda * lambda;
        float epsilon = theta * lambda2 / ((lambda2 + 1.0f) + (lambda2 - 1.0f) * dot(p, m));

        float A = beta * epsilon;
        float B = beta * epsilonPrime;

        float gilb     = 1.0f / (1.0f + alpha * alpha);
        float mxpxmFac = gilb * (A + alpha * B);
        float pxmFac   = gilb * (B - alpha * A);

        float3 pxm      = cross(p, m);
        float3 mxpxm    = cross(m, pxm);

        tx[i] += mxpxmFac * mxpxm.x + pxmFac * pxm.x;
        ty[i] += mxpxmFac * mxpxm.y + pxmFac * pxm.y;
        tz[i] += mxpxmFac * mxpxm.z + pxmFac * pxm.z;
    }
}
