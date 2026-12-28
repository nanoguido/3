package engine

// On-the-fly spatially resolved Fourier transform ("mode maps").
//
// For a set of frequencies f_k, the complex Fourier amplitude of a quantity q
// (normally m) is accumulated per cell on the GPU after every accepted solver
// step, so that spin-wave / FMR mode profiles can be obtained without saving
// time series of snapshots:
//
//	A_k(r) = 2/T ∫_{t0}^{t0+T} δq(r,t) exp(-i 2π f_k (t-t0)) dt
//
// with δq = q - q(t0) (ext_ModeMapsSubtractStatic = true, default) or δq = q.
// The integral is evaluated with the trapezoidal rule on the (adaptive) time
// steps actually taken by the solver. With this normalization a signal
// δq = a cos(2π f_k (t-t0) + φ) yields A_k = a exp(iφ) (for T ≫ 1/f_k).
// Real and imaginary parts are saved as vector OVF files by ext_SaveModeMaps.

import (
	"fmt"
	"math"
	"reflect"

	"github.com/mumax/3/cuda"
	"github.com/mumax/3/data"
	"github.com/mumax/3/util"
)

var modeMaps struct {
	q              Quantity
	freqs          []float64     // frequencies (Hz)
	re, im         []*data.Slice // accumulated ∫ δq cos(ωt) dt and -∫ δq sin(ωt) dt
	q0, dqPrev     *data.Slice   // q(t0) and δq at previous step
	t0, tPrev      float64       // start time and time of previous accumulation
	nAcc           int           // number of accumulated steps
	stale          bool          // q changed outside of a regular time step (e.g. relax)
	subtractStatic bool
}

var ModeMapsSubtractStatic = true

func init() {
	DeclFunc("ext_ModeMaps", ModeMaps, "ext_ModeMaps(q, fmin, fmax, df): (re)start on-the-fly Fourier transform of quantity q (e.g. m) at frequencies fmin, fmin+df, ..., fmax (Hz), starting at the current time t0. Kernel exp(-iωt): Re += δq cos(ω(t-t0)) dt, Im -= δq sin(ω(t-t0)) dt (trapezoidal rule), normalized by 2/T")
	DeclFunc("ext_ModeMapsAdd", ModeMapsAdd, "Add a frequency (Hz) to the mode maps (uses m if ext_ModeMaps was not called). Only before accumulation has started")
	DeclFunc("ext_SaveModeMaps", SaveModeMaps, "Save real and imaginary part of the mode maps as modemap_f<GHz>_re/_im (e.g. modemap_f5.2500GHz_re.ovf), normalized so that δq = a cos(ω(t-t0)+φ) gives re + i im = a exp(iφ)")
	DeclFunc("ext_ClearModeMaps", ClearModeMaps, "Stop accumulating mode maps and free their GPU memory")
	DeclFunc("ext_ModeMapsCount", func() int { return len(modeMaps.freqs) }, "Number of mode map frequencies")
	DeclFunc("ext_ModeMapFreq", ModeMapFreq, "Frequency (Hz) of mode map i")
	DeclFunc("ext_ModeMapAmplitude", ModeMapAmplitude, "Norm of the spatially averaged complex amplitude of mode map i")
	DeclFunc("ext_ModeMapPhase", ModeMapPhase, "Phase (rad) of the spatially averaged component comp of mode map i")
	DeclVar("ext_ModeMapsSubtractStatic", &ModeMapsSubtractStatic, "Transform q-q(t0) instead of q (default=true). Takes effect at the next ext_ModeMaps")
}

// ModeMaps (re)starts the accumulation of q at frequencies fmin:df:fmax.
func ModeMaps(q Quantity, fmin, fmax, df float64) {
	util.Argument(df > 0 && fmax >= fmin)
	ClearModeMaps()
	modeMaps.q = q
	n := int(math.Floor((fmax-fmin)/df+1e-6)) + 1
	for i := 0; i < n; i++ {
		modeMapsAddFreq(fmin + float64(i)*df)
	}
	modeMapsStart()
}

// ModeMapsAdd adds a single frequency. Starts accumulating m if nothing is
// being accumulated yet.
func ModeMapsAdd(f float64) {
	if modeMaps.q == nil {
		modeMaps.q = &M
		modeMapsStart()
	}
	if modeMaps.nAcc > 0 {
		util.Fatal("ext_ModeMapsAdd: accumulation already started, call ext_ModeMaps or ext_ClearModeMaps first")
	}
	modeMapsAddFreq(f)
	modeMapsLogMem()
}

func modeMapsAddFreq(f float64) {
	size := SizeOf(modeMaps.q)
	nc := modeMaps.q.NComp()
	re := cuda.NewSlice(nc, size)
	im := cuda.NewSlice(nc, size)
	cuda.Zero(re)
	cuda.Zero(im)
	modeMaps.freqs = append(modeMaps.freqs, f)
	modeMaps.re = append(modeMaps.re, re)
	modeMaps.im = append(modeMaps.im, im)
}

func modeMapsStart() {
	q := modeMaps.q
	size := SizeOf(q)
	nc := q.NComp()
	modeMaps.q0 = cuda.NewSlice(nc, size)
	modeMaps.dqPrev = cuda.NewSlice(nc, size)
	q.EvalTo(modeMaps.q0)
	modeMaps.subtractStatic = ModeMapsSubtractStatic
	if modeMaps.subtractStatic {
		cuda.Zero(modeMaps.dqPrev)
	} else {
		data.Copy(modeMaps.dqPrev, modeMaps.q0)
	}
	modeMaps.t0 = Time
	modeMaps.tPrev = Time
	modeMaps.nAcc = 0
	modeMaps.stale = false
	if !modeMapsHooked() {
		PostStep(modeMapsStep)
	}
	modeMapsLogMem()
}

func modeMapsLogMem() {
	if modeMaps.q == nil {
		return
	}
	nc := modeMaps.q.NComp()
	ncell := prod(SizeOf(modeMaps.q))
	bytes := 4 * nc * ncell * (2*len(modeMaps.freqs) + 2)
	LogOut(fmt.Sprintf("ext_ModeMaps: %v, %v frequencies, t0=%v s, GPU memory %.1f MB",
		NameOf(modeMaps.q), len(modeMaps.freqs), modeMaps.t0, float64(bytes)/1e6))
}

// is modeMapsStep in the postStep list? (it may have been removed by ClearPostSteps)
func modeMapsHooked() bool {
	ptr := reflect.ValueOf(modeMapsStep).Pointer()
	for _, f := range postStep {
		if reflect.ValueOf(f).Pointer() == ptr {
			return true
		}
	}
	return false
}

// modeMapsStep is called after every solver step and adds the contribution
// of the interval [tPrev, Time] (trapezoidal rule).
func modeMapsStep() {
	if modeMaps.q == nil || len(modeMaps.freqs) == 0 {
		return
	}
	if relaxing {
		modeMaps.stale = true // relax/minimize do not represent dynamics
		return
	}
	dt := Time - modeMaps.tPrev
	if dt == 0 {
		return // undone step
	}

	q := modeMaps.q
	dq := cuda.Buffer(q.NComp(), SizeOf(q))
	q.EvalTo(dq)
	if modeMaps.subtractStatic {
		cuda.Madd2(dq, dq, modeMaps.q0, 1, -1)
	}

	if dt > 0 && !modeMaps.stale {
		tp := modeMaps.tPrev - modeMaps.t0
		tn := Time - modeMaps.t0
		h := 0.5 * dt
		for k, f := range modeMaps.freqs {
			w := 2 * math.Pi * f
			cp, sp := math.Cos(w*tp), math.Sin(w*tp)
			cn, sn := math.Cos(w*tn), math.Sin(w*tn)
			re, im := modeMaps.re[k], modeMaps.im[k]
			cuda.Madd3(re, re, modeMaps.dqPrev, dq, 1, float32(h*cp), float32(h*cn))
			cuda.Madd3(im, im, modeMaps.dqPrev, dq, 1, float32(-h*sp), float32(-h*sn))
		}
		modeMaps.nAcc++
	}
	// time went backwards or q was modified outside of the dynamics:
	// restart the trapezoid from the current state without accumulating.
	modeMaps.stale = false
	modeMaps.tPrev = Time
	modeMaps.dqPrev, dq = dq, modeMaps.dqPrev
	cuda.Recycle(dq)
}

// normalization 2/T, so that a cos(ωt+φ) yields amplitude a and phase φ.
func modeMapsNorm() float32 {
	T := modeMaps.tPrev - modeMaps.t0
	if T <= 0 {
		return 0
	}
	return float32(2 / T)
}

func modeMapsCheck(i int) {
	if i < 0 || i >= len(modeMaps.freqs) {
		util.Fatal("mode map index ", i, " out of range [0,", len(modeMaps.freqs), ")")
	}
}

// SaveModeMaps saves real and imaginary parts of all mode maps.
func SaveModeMaps() {
	if modeMaps.q == nil {
		LogErr("ext_SaveModeMaps: no mode maps")
		return
	}
	norm := modeMapsNorm()
	info := data.Meta{Time: Time, Unit: UnitOf(modeMaps.q), CellSize: MeshOf(modeMaps.q).CellSize()}
	for k, f := range modeMaps.freqs {
		for _, part := range []struct {
			s   *data.Slice
			suf string
		}{{modeMaps.re[k], "re"}, {modeMaps.im[k], "im"}} {
			h := part.s.HostCopy() // must be copy (async io)
			for _, c := range h.Host() {
				for i := range c {
					c[i] *= norm
				}
			}
			fname := fmt.Sprintf("%smodemap_f%.4fGHz_%s.%s", OD(), f/1e9, part.suf, StringFromOutputFormat[outputFormat])
			inf := info
			inf.Name = "modemap_" + part.suf
			format := outputFormat
			queOutput(func() { saveAs_sync(fname, h, inf, format) })
		}
	}
	LogOut(fmt.Sprintf("ext_SaveModeMaps: %v frequencies, T=%v s, %v steps", len(modeMaps.freqs), modeMaps.tPrev-modeMaps.t0, modeMaps.nAcc))
}

// ClearModeMaps stops accumulation and frees all buffers.
func ClearModeMaps() {
	for k := range modeMaps.freqs {
		modeMaps.re[k].Free()
		modeMaps.im[k].Free()
	}
	if modeMaps.q0 != nil {
		modeMaps.q0.Free()
		modeMaps.dqPrev.Free()
	}
	modeMaps.q = nil
	modeMaps.freqs = nil
	modeMaps.re = nil
	modeMaps.im = nil
	modeMaps.q0 = nil
	modeMaps.dqPrev = nil
	modeMaps.nAcc = 0
}

// After resizing the mesh the mode maps do not fit the grid anymore.
func removeModeMaps() {
	if modeMaps.q != nil {
		LogErr("mesh changed, removing mode maps")
		ClearModeMaps()
	}
}

func ModeMapFreq(i int) float64 {
	modeMapsCheck(i)
	return modeMaps.freqs[i]
}

// spatially averaged (over the magnet) complex amplitude of map i.
func modeMapAverage(i int) (re, im []float64) {
	modeMapsCheck(i)
	n := float64(modeMapsNorm())
	re = sAverageMagnet(modeMaps.re[i])
	im = sAverageMagnet(modeMaps.im[i])
	for c := range re {
		re[c] *= n
		im[c] *= n
	}
	return
}

// ModeMapAmplitude returns sqrt(Σ_c |<A_c>|²) of map i.
func ModeMapAmplitude(i int) float64 {
	re, im := modeMapAverage(i)
	a := 0.0
	for c := range re {
		a += re[c]*re[c] + im[c]*im[c]
	}
	return math.Sqrt(a)
}

// ModeMapPhase returns arg(<A_comp>) of map i.
func ModeMapPhase(i, comp int) float64 {
	re, im := modeMapAverage(i)
	util.Argument(comp >= 0 && comp < len(re))
	return math.Atan2(im[comp], re[comp])
}
