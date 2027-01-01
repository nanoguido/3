package engine

// EdgeSmooth-consistent exchange and DMI fields.
//
// With EdgeSmooth > 0 every energy is weighted by the cell volume fraction vol
// (M_full = Msat m vol), but the exchange and DMI kernels add the field of each
// neighbor with weight 1. The resulting field is then not the gradient of the
// reported energy, so that energy minimization stalls at edge cells.
// With ext_EdgeSmoothBonds = true, the bond between magnetic cells i and j gets
// the symmetric weight min(vol_i, vol_j): the field in cell i due to neighbor j is
// scaled by min(vol_i, vol_j)/vol_i <= 1. The field is then the exact gradient of
// E_exch, with no stiffer dynamics. Boundary conditions at missing neighbors are
// unchanged. See cuda/exchange.h.

import (
	"github.com/mumax/3/data"
)

var EdgeSmoothBonds = false

func init() {
	DeclVar("ext_EdgeSmoothBonds", &EdgeSmoothBonds,
		"Weight exchange/DMI bonds by min(vol_i, vol_j) so the field is the gradient of the energy with EdgeSmooth (default=false)")
}

// Cell volume fractions used to weight the exchange/DMI bonds,
// or nil (all weights 1) when disabled or without a geometry.
func bondVolume() *data.Slice {
	vol := geometry.Gpu()
	if !EdgeSmoothBonds || vol.IsNil() {
		return nil
	}
	return vol
}
