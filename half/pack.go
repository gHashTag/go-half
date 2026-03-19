package half

// Pack 16 ternary values into 32 bits (2 bits per trit)
func Pack16(trits [16]int8) uint32 {
    var result uint32 = 0
    for i, t := range trits {
        var bits uint32
        switch t {
        case -1:
            bits = 0b01
        case 0:
            bits = 0b00
        case 1:
            bits = 0b10
        default:
            bits = 0b00
        }
        result |= bits << uint32(i*2)
    }
    return result
}

func Unpack16(packed uint32) [16]int8 {
    var trits [16]int8
    for i := 0; i < 16; i++ {
        bits := uint8((packed >> uint32(i*2)) & 0b11)
        switch bits {
        case 0b01:
            trits[i] = -1
        case 0b00:
            trits[i] = 0
        case 0b10:
            trits[i] = 1
        default:
            trits[i] = 0
        }
    }
    return trits
}
