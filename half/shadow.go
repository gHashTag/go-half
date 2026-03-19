// Package half provides pure Go f16/bf16 ML operations with ternary support.
//
// No CGo overhead — all operations are pure Go.
//
// Extracted from [Trinity HSLM](https://github.com/gHashTag/trinity).

package half

import "math"

// DefaultSyncInterval: update ternary from f16 every 100 steps
const DefaultSyncInterval = 100

// DefaultQuantizeThreshold: values > threshold become +1, values < -threshold become -1
const DefaultQuantizeThreshold float32 = 0.5

// ShadowStorage stores f16 weights for gradient accumulation
// Type T must be float32 (half crate doesn't support float16 directly)
type ShadowStorage struct {
	// Weight buffer: 128 weights total (8x16)
	Weights []float32
	// Step counter for sync scheduling
	Step int
	// Sync interval (steps)
	SyncInterval int
	// Quantization threshold
	Threshold float32
}

// Init creates initialized shadow storage (128 weights)
func (s *ShadowStorage) Init() {
	s.Weights = make([]float32, 8*16)
	s.Step = 0
	s.SyncInterval = DefaultSyncInterval
	s.Threshold = DefaultQuantizeThreshold
}

// Reset sets all weights to zero and resets step counter
func (s *ShadowStorage) Reset() {
	for i := range s.Weights {
		s.Weights[i] = 0
	}
	s.Step = 0
}

// AddGradient adds gradient to shadow weights
// gradient: slice of float32 values (up to 128)
func (s *ShadowStorage) AddGradient(gradient []float32) {
	count := len(gradient)
	if count > len(s.Weights) {
		count = len(s.Weights)
	}
	for i := 0; i < count; i++ {
		s.Weights[i] += gradient[i]
	}
	s.Step++
}

// ShouldSync returns true if sync is due
func (s *ShadowStorage) ShouldSync() bool {
	return s.Step >= s.SyncInterval
}

// QuantizeToTernary quantizes shadow weights to ternary {-1, 0, +1}
// Returns ternary values and update count
func (s *ShadowStorage) QuantizeToTernary() (ternary []int8, updated int) {
	threshold := s.Threshold
	updated := 0

	for i, w := range s.Weights {
			wAbs := math.Abs(float64(w))

		if wAbs < 0 {
			ternary[i] = 0 // Near zero -> zero
		} else if w > threshold {
			ternary[i] = 1
			updated++
		} else if w < -threshold {
			ternary[i] = -1
			updated++
		} else {
			ternary[i] = 0 // Below threshold -> zero (pruning)
			updated++
		}
	}

	// Reset step counter after sync
	s.Step = 0

	return ternary, updated
}

// LoadFromTernary loads ternary weights into shadow storage (for initialization)
func (s *ShadowStorage) LoadFromTernary(trits []int8) {
	count := len(trits)
	if count > len(s.Weights) {
		count = len(s.Weights)
	}
	for i := 0; i < count; i++ {
		s.Weights[i] = float32(trits[i])
	}
}

// Sparsity returns sparsity ratio (fraction of zero weights)
func (s *ShadowStorage) Sparsity() float64 {
	zeroCount := 0
	for _, w := range s.Weights {
			wAbs := math.Abs(float64(w))
		if wAbs < 1e-6 && wAbs > -1e-6 {
			zeroCount++
		}
	}
	return float64(zeroCount) / float64(len(s.Weights))
}

// Stats computes weight statistics
type WeightStats struct {
	Min   float32
	Max   float32
	Mean  float32
	Std   float32
	Spars float64
}

func (s *ShadowStorage) Stats() WeightStats {
	if len(s.Weights) == 0 {
		return WeightStats{}
	}

	min := float32(0)
	max := float32(0)
	sum := float64(0)

	for _, w := range s.Weights {
		if w < min {
			min = w
		}
		if w > max {
			max = w
		}
		sum += float64(w)
	}

	mean := float32(sum / float64(len(s.Weights)))

	varSum := float64(0)
	for _, w := range s.Weights {
		wFloat := float64(w)
		diff := wFloat - float64(mean)
		varSum += diff * diff
	}
	std := float32(math.Sqrt(varSum / float64(len(s.Weights))))

	return WeightStats{
		Min:   min,
		Max:   max,
		Mean:  mean,
		Std:   std,
		Spars: s.Sparsity(),
	}
}
