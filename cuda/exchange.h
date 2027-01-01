#ifndef _EXCHANGE_H_
#define _EXCHANGE_H_

// indexing in symmetric matrix
#define symidx(i, j) ( (j<=i)? ( (((i)*((i)+1)) /2 )+(j) )  :  ( (((j)*((j)+1)) /2 )+(i) ) )

// Bond factor for cells with a partial volume (EdgeSmooth, see ext_EdgeSmoothBonds).
// Energies are weighted by the cell volume fraction vol, so a bond term between
// magnetic cells i and j gets the symmetric weight min(vol_i, vol_j). The field
// in cell i due to neighbor j is then scaled by min(vol_i, vol_j) / vol_i, which
// makes it the exact gradient of the energy. Returns 1 when vol == NULL.
// Only to be used for magnetic neighbors (m_j != 0); missing neighbors keep
// their boundary conditions unscaled.
inline __device__ float bondfactor(float *vol, int i, int j) {
    if (vol == NULL) {
        return 1.0f;
    }
    float vi = vol[i];
    float vj = vol[j];
    return (vj < vi)? (vj / vi): 1.0f;
}

#endif
