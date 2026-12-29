package draw

import "core:math"
import "core:math/linalg"
import "core:testing"

@(private = "file")
SUN :: [3]f32{-0.5, -1, -0.35}

// The game's camera: 45 degrees round, 38 down, so many metres high.
@(private = "file")
view :: proc(target: [3]f32, height: f32) -> Mat4 {
	az, el := f32(math.PI / 4), math.to_radians(f32(38))
	eye := target + 60 * [3]f32{math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)}
	return ortho(-height * 8 / 9, height * 8 / 9, -height / 2, height / 2, -1500, 4000) * look_at(eye, target, {0, 1, 0})
}

@(private = "file")
on :: proc(m: Mat4, p: [3]f32) -> [3]f32 {
	q := m * [4]f32{p.x, p.y, p.z, 1}
	return q.xyz / q.w
}

// All that the camera sees between the ground and the highest roof is on the
// map, through both kinds of camera, and the map is not much larger.
@(test)
the_map_covers_what_is_seen :: proc(t: ^testing.T) {
	lo, hi := [3]f32{0, -0.1, 0}, [3]f32{200, 15, 200}
	eye := [3]f32{130, 40, 130}
	for vp in ([]Mat4{view({100, 1, 100}, 32), view({100, 1, 100}, 70), view({2, 1, 198}, 32), perspective(50, 1.6, 0.1, 500) * look_at(eye, {100, 0, 100}, {0, 1, 0})}) {
		fit, ok := sun_fit(vp, SUN, lo, hi, 2048)
		testing.expect(t, ok)
		seen := 0
		a, b: [3]f32 = 1, -1
		for x in 0 ..= 100 do for z in 0 ..= 100 do for y in ([]f32{lo.y, 5, hi.y}) {
			p := [3]f32{f32(x) * 2, y, f32(z) * 2}
			q := on(vp, p)
			if abs(q.x) > 1 || abs(q.y) > 1 || q.z < 0 || q.z > 1 do continue
			seen += 1
			s := on(fit.sun, p)
			testing.expectf(t, abs(s.x) <= 1 && abs(s.y) <= 1 && s.z >= -1e-4 && s.z <= 1, "%v is at %v", p, s)
			a, b = linalg.min(a, s), linalg.max(b, s)
		}
		testing.expect(t, seen > 50)
		testing.expectf(t, b.x - a.x > 1.4 && b.y - a.y > 1.4, "only %v of the map's 2 x 2 is of use", b - a)
	}
	// as fine as the picture: 32 m high is 4.4 cm a pixel of 720
	fit, _ := sun_fit(view({100, 1, 100}, 32), SUN, lo, hi, 2048)
	testing.expectf(t, fit.texel < 0.05, "%v m a texel", fit.texel)
}

// What is nearer the sun has less depth, along the sun's own way nothing
// moves across the map, and a metre is as long as it should be.
@(test)
the_map_looks_along_the_sun :: proc(t: ^testing.T) {
	fit, _ := sun_fit(view({100, 1, 100}, 32), SUN, {0, 0, 0}, {200, 15, 200}, 2048)
	low := [3]f32{100, 0, 100}
	high := low - SUN * 8
	a, b := on(fit.sun, low), on(fit.sun, high)
	testing.expect(t, b.z < a.z)
	testing.expectf(t, linalg.length(a.xy - b.xy) < 1e-4, "%v, %v", a, b)
}

// The camera pans: the map keeps its size, and the ground's places stay where
// they were on their texels.
@(test)
panning_moves_whole_texels :: proc(t: ^testing.T) {
	first, _ := sun_fit(view({100, 1, 100}, 32), SUN, {0, 0, 0}, {200, 15, 200}, 2048)
	p := [3]f32{101.3, 0, 98.7}
	was := on(first.sun, p) * 1024
	moved := false
	for k in 1 ..= 40 {
		by := f32(k) * 0.0137
		fit, _ := sun_fit(view({100 + by, 1, 100 - by * 0.6}, 32), SUN, {0, 0, 0}, {200, 15, 200}, 2048)
		testing.expect_value(t, fit.texel, first.texel)
		now := on(fit.sun, p) * 1024
		d := now.xy - was.xy
		if linalg.length(d) > 0.5 do moved = true
		for c in d do testing.expectf(t, abs(c - math.round(c)) < 0.02, "%v m on: by %v texels", by, d)
	}
	testing.expect(t, moved)
}

@(test)
no_map_of_nothing :: proc(t: ^testing.T) {
	_, seen := sun_fit(view({100, 1, 100}, 32), SUN, {5000, 0, 5000}, {5010, 1, 5010}, 2048)
	testing.expect(t, !seen)
	_, shines := sun_fit(view({100, 1, 100}, 32), 0, {0, 0, 0}, {200, 15, 200}, 2048)
	testing.expect(t, !shines)
}

// A mark is drawn but is no thing: it goes apart from those.
@(test)
signs_go_apart :: proc(t: ^testing.T) {
	s: Shapes
	defer shapes_destroy(&s)
	shape_box(&s, 0, 1, 255)
	s.sign = true
	shape_box(&s, 0, 1, 255)
	shape_box(&s, 0, 1, {255, 255, 255, 90})
	testing.expect_value(t, len(s.opaque), 36)
	testing.expect_value(t, len(s.signs), 36)
	testing.expect_value(t, len(s.blend), 36)
}
