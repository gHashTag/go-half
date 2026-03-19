package half

// Sparse ternary dot product (pure Go, no CGo)
func TernaryDotSparse(trits []int8, values []float32, indices []int) float64 {
    sum := 0.0
    for _, idx := range indices {
        if trits[idx] == 0 {
            continue // Skip zero weights
        }
        sum += float64(trits[idx]) * float64(values[idx])
    }
    return sum
}
