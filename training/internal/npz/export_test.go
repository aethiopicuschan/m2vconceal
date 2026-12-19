package npz

// CRC32Combine exports crc32Combine for tests.
func CRC32Combine(crc1 uint32, crc2 uint32, len2 int64) (crc uint32) {
	crc = crc32Combine(crc1, crc2, len2)
	return
}
