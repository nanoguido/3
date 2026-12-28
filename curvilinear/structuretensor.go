package curvilinear

import (
	"math"
	"runtime"
	"sync"
)

// Grid holds a scalar field on a regular grid, indexed [iz][iy][ix],
// with physical cell sizes (SI units).
type Grid struct {
	N    [3]int     // nx, ny, nz
	Cell [3]float64 // cx, cy, cz
	Data []float32  // len nx*ny*nz, x fastest
}

func (g *Grid) idx(ix, iy, iz int) int { return (iz*g.N[1]+iy)*g.N[0] + ix }

// NormalsFromGeometry estimates, for every cell, the unit normal to the
// sample surface from the fill fraction geom (0..1) using a structure tensor:
//
//	T = G_σT * (∇g ∇gᵀ),  g = G_σg * geom
//
// and returns the principal eigenvector of T. Because T is quadratic in ∇g,
// the result is independent of the sign of the gradient: the inner and outer
// surfaces of a thin shell give the same axis, which is what a uniaxial
// anisotropy needs. sigmaGrad smooths the staircase before differentiating
// (≈ 1 cell is a good choice); sigmaTensor spreads the surface information
// through the shell thickness (≈ half the thickness).
//
// Cells outside the geometry (geom == 0) get a zero vector. Cells inside the
// geometry where the tensor vanishes (too far from any surface) also get a
// zero vector and are counted in undefined.
//
// Boundaries of the box use replicate (zero-flux) padding, so a sample that
// is cut by the box (e.g. a tube running through the z faces) does not get a
// spurious end-cap normal.
func NormalsFromGeometry(geom *Grid, sigmaGrad, sigmaTensor float64) (nx, ny, nz []float32, undefined int) {
	N := geom.N
	ncell := N[0] * N[1] * N[2]

	g := append([]float32(nil), geom.Data...)
	gaussianBlur(g, N, sigmaCells(sigmaGrad, geom.Cell))

	// six independent components of ∇g ∇gᵀ: xx yy zz xy xz yz
	var T [6][]float32
	for k := range T {
		T[k] = make([]float32, ncell)
	}
	parallelZ(N[2], func(iz int) {
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				gx := centralDiff(g, N, ix, iy, iz, 0) / geom.Cell[0]
				gy := centralDiff(g, N, ix, iy, iz, 1) / geom.Cell[1]
				gz := centralDiff(g, N, ix, iy, iz, 2) / geom.Cell[2]
				i := geom.idx(ix, iy, iz)
				T[0][i] = float32(gx * gx)
				T[1][i] = float32(gy * gy)
				T[2][i] = float32(gz * gz)
				T[3][i] = float32(gx * gy)
				T[4][i] = float32(gx * gz)
				T[5][i] = float32(gy * gz)
			}
		}
	})
	sT := sigmaCells(sigmaTensor, geom.Cell)
	for k := range T {
		gaussianBlur(T[k], N, sT)
	}

	// reference scale to decide when the tensor is "zero"
	var maxTrace float64
	for i := 0; i < ncell; i++ {
		if tr := float64(T[0][i] + T[1][i] + T[2][i]); tr > maxTrace {
			maxTrace = tr
		}
	}
	eps := 1e-6 * maxTrace

	nx = make([]float32, ncell)
	ny = make([]float32, ncell)
	nz = make([]float32, ncell)
	var mu sync.Mutex
	parallelZ(N[2], func(iz int) {
		und := 0
		for iy := 0; iy < N[1]; iy++ {
			for ix := 0; ix < N[0]; ix++ {
				i := geom.idx(ix, iy, iz)
				if geom.Data[i] == 0 {
					continue
				}
				t := [6]float64{float64(T[0][i]), float64(T[1][i]), float64(T[2][i]),
					float64(T[3][i]), float64(T[4][i]), float64(T[5][i])}
				if t[0]+t[1]+t[2] <= eps {
					und++
					continue
				}
				v := principalEigenvector(t)
				nx[i], ny[i], nz[i] = float32(v[0]), float32(v[1]), float32(v[2])
			}
		}
		mu.Lock()
		undefined += und
		mu.Unlock()
	})
	return nx, ny, nz, undefined
}

func sigmaCells(sigma float64, cell [3]float64) [3]float64 {
	return [3]float64{sigma / cell[0], sigma / cell[1], sigma / cell[2]}
}

// centralDiff returns g(i+1)-g(i-1) / 2 along axis, with replicate padding.
func centralDiff(g []float32, N [3]int, ix, iy, iz, axis int) float64 {
	p := [3]int{ix, iy, iz}
	lo, hi := p, p
	lo[axis] = clampInt(p[axis]-1, 0, N[axis]-1)
	hi[axis] = clampInt(p[axis]+1, 0, N[axis]-1)
	d := hi[axis] - lo[axis]
	if d == 0 {
		return 0
	}
	a := g[(lo[2]*N[1]+lo[1])*N[0]+lo[0]]
	b := g[(hi[2]*N[1]+hi[1])*N[0]+hi[0]]
	return float64(b-a) / float64(d)
}

func clampInt(i, lo, hi int) int {
	if i < lo {
		return lo
	}
	if i > hi {
		return hi
	}
	return i
}

// gaussianBlur applies a separable Gaussian blur in place, with sigma given
// in cells per axis (replicate padding). Axes with sigma < 0.1 cell are skipped.
func gaussianBlur(f []float32, N [3]int, sigma [3]float64) {
	for axis := 0; axis < 3; axis++ {
		if sigma[axis] < 0.1 || N[axis] == 1 {
			continue
		}
		k := gaussKernel(sigma[axis])
		blurAxis(f, N, axis, k)
	}
}

func gaussKernel(sigma float64) []float64 {
	r := int(math.Ceil(3 * sigma))
	k := make([]float64, 2*r+1)
	var s float64
	for i := -r; i <= r; i++ {
		v := math.Exp(-float64(i*i) / (2 * sigma * sigma))
		k[i+r] = v
		s += v
	}
	for i := range k {
		k[i] /= s
	}
	return k
}

func blurAxis(f []float32, N [3]int, axis int, k []float64) {
	r := len(k) / 2
	stride := [3]int{1, N[0], N[0] * N[1]}[axis]
	n := N[axis]
	// iterate over all lines along axis
	var o1, o2 int // the two other axes
	switch axis {
	case 0:
		o1, o2 = 1, 2
	case 1:
		o1, o2 = 0, 2
	case 2:
		o1, o2 = 0, 1
	}
	parallelZ(N[o2], func(j2 int) {
		line := make([]float32, n)
		for j1 := 0; j1 < N[o1]; j1++ {
			p := [3]int{}
			p[o1], p[o2] = j1, j2
			base := (p[2]*N[1]+p[1])*N[0] + p[0]
			for i := 0; i < n; i++ {
				line[i] = f[base+i*stride]
			}
			for i := 0; i < n; i++ {
				var s float64
				for j := -r; j <= r; j++ {
					s += k[j+r] * float64(line[clampInt(i+j, 0, n-1)])
				}
				f[base+i*stride] = float32(s)
			}
		}
	})
}

// principalEigenvector returns the unit eigenvector of the largest eigenvalue
// of the symmetric positive semi-definite matrix t = (xx yy zz xy xz yz).
func principalEigenvector(t [6]float64) [3]float64 {
	A := [3][3]float64{
		{t[0], t[3], t[4]},
		{t[3], t[1], t[5]},
		{t[4], t[5], t[2]},
	}
	// start from the column with the largest norm (never orthogonal to the
	// dominant eigenvector for a PSD matrix with nonzero trace)
	best, bestN := 0, -1.0
	for c := 0; c < 3; c++ {
		n := A[0][c]*A[0][c] + A[1][c]*A[1][c] + A[2][c]*A[2][c]
		if n > bestN {
			best, bestN = c, n
		}
	}
	v := [3]float64{A[0][best], A[1][best], A[2][best]}
	normalize(&v)
	for it := 0; it < 100; it++ {
		w := [3]float64{
			A[0][0]*v[0] + A[0][1]*v[1] + A[0][2]*v[2],
			A[1][0]*v[0] + A[1][1]*v[1] + A[1][2]*v[2],
			A[2][0]*v[0] + A[2][1]*v[1] + A[2][2]*v[2],
		}
		if !normalize(&w) {
			break
		}
		d := math.Abs(w[0]*v[0] + w[1]*v[1] + w[2]*v[2])
		v = w
		if 1-d < 1e-12 {
			break
		}
	}
	return v
}

func normalize(v *[3]float64) bool {
	l := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
	if l == 0 {
		return false
	}
	v[0] /= l
	v[1] /= l
	v[2] /= l
	return true
}

// parallelZ runs f(i) for i in [0, n) on all CPUs.
func parallelZ(n int, f func(i int)) {
	workers := runtime.NumCPU()
	if workers > n {
		workers = n
	}
	var wg sync.WaitGroup
	next := make(chan int, n)
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				f(i)
			}
		}()
	}
	wg.Wait()
}
