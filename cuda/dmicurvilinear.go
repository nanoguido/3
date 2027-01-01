package cuda

import (
	"unsafe"

	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

// Add effective field of interfacial Dzyaloshinskii-Moriya interaction on a
// curved film to Beff (Tesla), with per-cell unit normal n instead of the z axis.
// See dmicurvilinear.cu
func AddDMICurvilinear(Beff *data.Slice, m *data.Slice, n *data.Slice, Aex, Dex SymmLUT, Msat MSlice, regions *Bytes, vol *data.Slice, mesh *data.Mesh, OpenBC bool) {
	cellsize := mesh.CellSize()
	N := Beff.Size()
	util.Argument(m.Size() == N && n.Size() == N)
	cfg := make3DConf(N)
	var openBC byte
	if OpenBC {
		openBC = 1
	}

	k_adddmicurvilinear_async(Beff.DevPtr(X), Beff.DevPtr(Y), Beff.DevPtr(Z),
		m.DevPtr(X), m.DevPtr(Y), m.DevPtr(Z),
		n.DevPtr(X), n.DevPtr(Y), n.DevPtr(Z),
		Msat.DevPtr(0), Msat.Mul(0),
		unsafe.Pointer(Aex), unsafe.Pointer(Dex), regions.Ptr, vol.DevPtr(0),
		float32(cellsize[X]), float32(cellsize[Y]), float32(cellsize[Z]), N[X], N[Y], N[Z], mesh.PBC_code(), openBC, cfg)
}
