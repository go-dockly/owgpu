package glb

import "core:math/linalg"
import "core:testing"

// An arm 2 along x with a hand 1 further on it; the clip "wave" turns the arm
// a quarter about z in a second. The hand comes first in the file.
ARM :: #directory + "../testdata/arm.gltf"

@(private = "file")
near :: proc(a, b: [3]f32) -> bool {return linalg.length(a - b) < 1e-4}

@(private = "file")
at :: proc(m: Mat4, p: [3]f32) -> [3]f32 {return (m * [4]f32{p.x, p.y, p.z, 1}).xyz}

@(test)
apart_puts_together_as_one_piece :: proc(t: ^testing.T) {
	one, _ := load(CAR)
	defer destroy(&one)
	m, err := load(CAR, apart = true)
	defer destroy(&m)
	testing.expect_value(t, err, "")
	testing.expect_value(t, len(m.parts), len(one.parts))
	testing.expect(t, near(m.lo, one.lo) && near(m.hi, one.hi), "bounds")
	r := rest(m, context.temp_allocator)
	for p, i in m.parts do for v, k in p.vertices {
		if near(at(r[p.node], v.pos), one.parts[i].vertices[k].pos) do continue
		testing.expectf(t, false, "part %d, vertex %d", i, k)
		return
	}
}

@(test)
a_clip_moves_a_node_and_what_hangs_on_it :: proc(t: ^testing.T) {
	m, err := load(ARM, apart = true)
	defer destroy(&m)
	testing.expect_value(t, err, "")
	hand, arm := find(m, "hand"), find(m, "arm")
	testing.expect_value(t, m.nodes[hand].parent, arm)
	testing.expect_value(t, find(m, "foot"), -1)
	c := m.clips[find_clip(m, "wave")]
	testing.expect_value(t, c.duration, 1)

	poses := []Pose{m.nodes[0].pose, m.nodes[1].pose}
	out: [2]Mat4
	places(m, poses, out[:])
	testing.expect(t, near(at(out[hand], 0), {3, 0, 0}), "at rest")
	clip_pose(c, 1, poses)
	places(m, poses, out[:])
	testing.expect(t, near(at(out[hand], 0), {2, 1, 0}), "a quarter turn")
	clip_pose(c, 0.5, poses)
	places(m, poses, out[:])
	s := linalg.sqrt(f32(0.5))
	testing.expect(t, near(at(out[hand], 0), {2 + s, s, 0}), "half way, on the circle")
	clip_pose(c, 7, poses)
	places(m, poses, out[:])
	testing.expect(t, near(at(out[hand], 0), {2, 1, 0}), "held at the end")
}
