package draw

import "core:math"
import "core:math/linalg"
import "core:testing"

// The volume the triangles close in: six times it is the sum of their corners'
// triple products, positive when every triangle faces out.
@(private = "file")
volume :: proc(v: []Solid_Vertex) -> (vol: f32) {
	for i := 0; i < len(v); i += 3 do vol += linalg.dot(v[i].pos, linalg.cross(v[i + 1].pos, v[i + 2].pos)) / 6
	return
}

// No triangle turned over: each faces away from the middle.
@(private = "file")
faces_out :: proc(v: []Solid_Vertex, middle: [3]f32) -> bool {
	for i := 0; i < len(v); i += 3 {
		c := (v[i].pos + v[i + 1].pos + v[i + 2].pos) / 3
		if linalg.dot(v[i].normal, c - middle) < -1e-5 do return false
	}
	return true
}

@(test)
shapes_are_closed_and_face_out :: proc(t: ^testing.T) {
	near :: proc(a, b, share: f32) -> bool {return abs(a - b) <= share * abs(b)}
	at := [3]f32{3, -2, 5}
	along := linalg.normalize([3]f32{1, 2, -0.5})
	s: Shapes
	defer shapes_destroy(&s)

	shape_box(&s, at, {2, 3, 4}, 255)
	testing.expect(t, near(volume(s.opaque[:]), 24, 1e-4), "box")
	testing.expect(t, faces_out(s.opaque[:], at))
	clear(&s.opaque)

	shape_cylinder(&s, at, at + along * 4, 0.5, 48, 255)
	testing.expect(t, near(volume(s.opaque[:]), math.PI * 0.25 * 4, 0.01), "cylinder")
	testing.expect(t, faces_out(s.opaque[:], at + along * 2))
	clear(&s.opaque)

	shape_sphere(&s, at, 1.5, 255, rings = 32, sides = 48)
	testing.expect(t, near(volume(s.opaque[:]), 4.0 / 3 * math.PI * 3.375, 0.02), "sphere")
	testing.expect(t, faces_out(s.opaque[:], at))
	clear(&s.opaque)

	shape_capsule(&s, at, at + along * 2, 0.5, 255, rings = 16, sides = 48)
	testing.expect(t, near(volume(s.opaque[:]), math.PI * 0.25 * 2 + 4.0 / 3 * math.PI * 0.125, 0.02), "capsule")
	testing.expect(t, faces_out(s.opaque[:], at + along))
}

@(test)
see_through_shapes_are_kept_apart :: proc(t: ^testing.T) {
	s: Shapes
	defer shapes_destroy(&s)
	shape_box(&s, 0, 1, {1, 2, 3, 254})
	testing.expect_value(t, len(s.opaque), 0)
	testing.expect_value(t, len(s.blend), 36)
	shape_box_edges(&s, 0, 1, 255)
	testing.expect_value(t, len(s.lines), 24)
}
