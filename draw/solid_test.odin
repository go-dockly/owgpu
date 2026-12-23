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

@(test)
mips_halve_down_to_one :: proc(t: ^testing.T) {
	texels := make([][4]u8, 12 * 5)
	defer delete(texels)
	for &c in texels do c = {200, 100, 50, 255}
	mips := solid_mips(12, 5, texels)
	defer solid_mips_free(mips)
	sizes := [][2]u32{{6, 2}, {3, 1}, {1, 1}}
	testing.expect_value(t, len(mips), len(sizes))
	for m, i in mips {
		testing.expect_value(t, [2]u32{m.w, m.h}, sizes[i])
		for c in m.texels do testing.expect_value(t, c, [4]u8{200, 100, 50, 255}) // one colour stays it
	}
	testing.expect_value(t, len(solid_mips(1, 1, texels, context.temp_allocator)), 0)
}

// Black and white squares give the grey that shines half as bright, not 128.
@(test)
mips_average_light :: proc(t: ^testing.T) {
	mips := solid_mips(2, 2, {{0, 0, 0, 255}, {255, 255, 255, 255}, {255, 255, 255, 255}, {0, 0, 0, 255}})
	defer solid_mips_free(mips)
	testing.expect_value(t, mips[0].texels[0], [4]u8{180, 180, 180, 255})
}

// Red leaves over a quarter of it, on nothing that is green.
@(test)
mips_of_a_cut_out_keep_its_share_and_colour :: proc(t: ^testing.T) {
	N :: 64
	texels := make([][4]u8, N * N)
	defer delete(texels)
	seed := u32(1)
	for &c in texels {
		seed ~= seed << 13
		seed ~= seed >> 17
		seed ~= seed << 5
		c = {200, 30, 30, 255} if seed >> 30 == 0 else {0, 255, 0, 0}
	}
	mips := solid_mips(N, N, texels)
	defer solid_mips_free(mips)
	for m in mips {
		there := 0
		for c in m.texels {
			if c.a >= 128 do there += 1
			if c.a > 0 do testing.expect_value(t, [3]u8{c.r, c.g, c.b}, [3]u8{200, 30, 30})
		}
		if m.w >= 8 do testing.expectf(t, abs(f32(there) / f32(len(m.texels)) - 0.25) < 0.07, "%v x %v: %v", m.w, m.h, there)
		testing.expectf(t, there > 0, "%v x %v: all gone", m.w, m.h)
	}

	glass := solid_mips(2, 2, {{9, 9, 9, 100}, {9, 9, 9, 100}, {9, 9, 9, 140}, {9, 9, 9, 100}}) // see-through, not cut out
	defer solid_mips_free(glass)
	testing.expect_value(t, glass[0].texels[0].a, 110)
}
