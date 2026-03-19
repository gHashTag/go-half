package half

// Package half provides f16/bf16 ML operations for Go.
//
// Pure Go implementation — no CGo overhead.
//
// Features:
//   - Ternary pack/unpack (2-bit encoding for {-1, 0, +1})
//   - Sparse ternary dot product with zero-skip optimization
//
// # Example
//
//   import "github.com/gHashTag/go-half/half"
//
//   trits := []int8{-1, 0, 1, -1}
//   packed := half.Pack16([16]int8(trits))
//   unpacked := half.Unpack16(packed)
