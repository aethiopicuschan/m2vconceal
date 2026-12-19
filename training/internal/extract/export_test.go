package extract

// Derive exports derive for the tests.
var Derive = derive

// MBFlag exports mbFlag for the tests.
var MBFlag = mbFlag

// AmbiguousTimes returns the decode indices that ambiguous finds for
// pictures with decode indices 0, 1, 2 and so on, the given time stamps and
// derived flags.
func AmbiguousTimes(pts []int64, derived []bool) (indices map[int]bool) {
	var times []pictureTime
	for i := range pts {
		times = append(times, pictureTime{decodeIndex: i, pts: pts[i], derived: derived[i]})
	}
	indices = ambiguous(times)
	return
}
