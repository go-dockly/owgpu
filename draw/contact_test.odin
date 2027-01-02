package draw

import "core:math"
import "core:math/linalg"
import "core:testing"

@(private = "file")
EYE :: [3]f32{3, 2, 5}

@(private = "file")
views :: proc() -> [2]Mat4 {
	look := look_at(EYE, {0, 1, 0}, {0, 1, 0})
	return {perspective(45, 1.6, 0.05, 400) * look, ortho(-4, 4, -3, 3, -100, 400) * look}
}

// So far off as it is along the way the camera looks, in metres, whatever the camera:
// without perspective not from the eye, for that is nowhere, but the difference of two.
@(test)
how_far_off_a_place_is :: proc(t: ^testing.T) {
	ahead := linalg.normalize([3]f32{0, 1, 0} - EYE)
	a, b := [3]f32{0.3, 0.2, -1}, [3]f32{-1, 1.5, 0.7}
	for v, i in views() {
		way := contact_way(v)
		off :: proc(way: [4]f32, p: [3]f32) -> f32 {return linalg.dot(way.xyz, p) + way.w}
		testing.expect(t, abs((off(way, a) - off(way, b)) - linalg.dot(a - b, ahead)) < 1e-3)
		if i == 0 do testing.expect(t, abs(off(way, a) - linalg.dot(a - EYE, ahead)) < 1e-3)
	}
}

// A picture of an odd size has looks that reach beyond it: a place has to be at the
// same pixel in both, counted from the top left.
@(test)
looks_lie_on_the_pixels :: proc(t: ^testing.T) {
	w, h :: 801, 599
	wide, high :: 802, 600
	for v in views() {
		m := contact_onto(v, {f32(w) / wide, f32(h) / high})
		for p in ([][3]f32{{0, 1, 0}, {1, 0.2, 0.5}, {-0.7, 1.4, -2}}) {
			at :: proc(m: Mat4, p: [3]f32, w, h: f32) -> [2]f32 {
				q := m * [4]f32{p.x, p.y, p.z, 1}
				return {(q.x / q.w + 1) / 2 * w, (1 - q.y / q.w) / 2 * h}
			}
			off := at(v, p, w, h) - at(m, p, wide, high)
			testing.expect(t, math.abs(off.x) < 0.01 && math.abs(off.y) < 0.01)
		}
	}
}
