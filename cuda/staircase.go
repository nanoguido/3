package cuda

import (
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// AddExchangeStaircase adds the exchange field to B with a weight per bond:
// bw.Comp(c)[i] is the weight of the bond between cell i and its +c neighbor.
// With all weights 1 it equals AddExchange. See exchangestaircase.cu.
func AddExchangeStaircase(B, m, bw *data.Slice, Aex SymmLUT, Msat MSlice, regions *Bytes, mesh *data.Mesh) {
	c := mesh.CellSize()
	wx := float32(2 / (c[X] * c[X]))
	wy := float32(2 / (c[Y] * c[Y]))
	wz := float32(2 / (c[Z] * c[Z]))
	N := mesh.Size()
	util.Argument(m.Size() == N && bw.Size() == N && bw.NComp() == 3)
	pbc := mesh.PBC_code()
	cfg := make3DConf(N)
	k_addexchangestaircase_async(B.DevPtr(X), B.DevPtr(Y), B.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		bw.DevPtr(X), bw.DevPtr(Y), bw.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), regions.Ptr,
		wx, wy, wz, N[X], N[Y], N[Z], pbc, cfg)
}

// AddDMICurvilinearStaircase adds exchange + interfacial DMI with respect to
// the per-cell normal n (as AddDMICurvilinear with OpenBC) with a weight per
// bond, see AddExchangeStaircase and dmicurvilinearstaircase.cu.
func AddDMICurvilinearStaircase(Beff, m, n, bw *data.Slice, Aex, Dex SymmLUT, Msat MSlice, regions *Bytes, mesh *data.Mesh) {
	cellsize := mesh.CellSize()
	N := Beff.Size()
	util.Argument(m.Size() == N && n.Size() == N && bw.Size() == N && bw.NComp() == 3)
	cfg := make3DConf(N)
	k_adddmicurvilinearstaircase_async(Beff.DevPtr(X), Beff.DevPtr(Y), Beff.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		n.DevPtr(X), n.DevPtr(Y), n.DevPtr(Z),
		bw.DevPtr(X), bw.DevPtr(Y), bw.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), unsafe.Pointer(Dex), regions.Ptr,
		float32(cellsize[X]), float32(cellsize[Y]), float32(cellsize[Z]), N[X], N[Y], N[Z], mesh.PBC_code(), cfg)
}
