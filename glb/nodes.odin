package glb

// The nodes of a model loaded apart, and the clips that move them.
//
//   m, _ := glb.load("locomotive.glb", apart = true)
//   poses := make([]glb.Pose, len(m.nodes))
//   places := make([]glb.Mat4, len(m.nodes))
//   for n, i in m.nodes do poses[i] = n.pose          // at rest
//   glb.clip_pose(m.clips[0], t, poses)               // what the clip moves
//   poses[wheel].rotation = ...                       // what the program moves
//   glb.places(m, poses, places)                      // each part: places[part.node]
//
// Who moves which node is the caller's: a clip has no clock of its own.

import "core:math/linalg"
import "core:strings"

import "vendor:cgltf"

Mat4 :: matrix[4, 4]f32

// To the parent's space: scale, then turn, then move.
Pose :: struct {
	translation: [3]f32,
	rotation:    quaternion128,
	scale:       [3]f32,
}

Node :: struct {
	name:   string,
	parent: int, // -1: the model
	pose:   Pose, // at rest
}

Channel :: enum {
	Translation,
	Rotation,
	Scale,
}

// One node's one channel; a rotation's values are x, y, z, w.
Track :: struct {
	node:    int,
	channel: Channel,
	times:   []f32, // seconds, rising
	values:  [][4]f32,
	step:    bool, // holds each value up to the next
}

Clip :: struct {
	name:     string,
	duration: f32,
	tracks:   []Track,
}

// -1: no node of that name.
find :: proc(m: Model, name: string) -> int {
	for n, i in m.nodes do if n.name == name do return i
	return -1
}

find_clip :: proc(m: Model, name: string) -> int {
	for c, i in m.clips do if c.name == name do return i
	return -1
}

pose_matrix :: proc(p: Pose) -> Mat4 {
	return linalg.matrix4_from_trs(p.translation, p.rotation, p.scale)
}

// Where every node stands in the model, from its pose in its parent.
places :: proc(m: Model, poses: []Pose, out: []Mat4) {
	for i in 0 ..< len(m.nodes) {
		out[i] = pose_matrix(poses[i])
		for up, steps := m.nodes[i].parent, 0; up >= 0 && steps < len(m.nodes); up, steps = m.nodes[up].parent, steps + 1 {
			out[i] = pose_matrix(poses[up]) * out[i]
		}
	}
}

// The same with nothing moved.
rest :: proc(m: Model, allocator := context.allocator) -> []Mat4 {
	poses := make([]Pose, len(m.nodes), context.temp_allocator)
	for n, i in m.nodes do poses[i] = n.pose
	out := make([]Mat4, len(m.nodes), allocator)
	places(m, poses, out)
	return out
}

// Writes what the clip moves at t seconds, held at both ends; the rest of
// poses is left as it is.
clip_pose :: proc(c: Clip, t: f32, poses: []Pose) {
	for tr in c.tracks {
		n := len(tr.times)
		if n == 0 do continue
		lo, hi := 0, n - 1 // the last key not after t
		for lo < hi {
			mid := (lo + hi + 1) / 2
			if tr.times[mid] <= t do lo = mid
			else do hi = mid - 1
		}
		a, b, u := tr.values[lo], tr.values[min(lo + 1, n - 1)], f32(0)
		if lo + 1 < n && !tr.step do u = clamp((t - tr.times[lo]) / max(tr.times[lo + 1] - tr.times[lo], 1e-9), 0, 1)
		p := &poses[tr.node]
		switch tr.channel {
		case .Translation:
			p.translation = linalg.lerp(a, b, u).xyz
		case .Scale:
			p.scale = linalg.lerp(a, b, u).xyz
		case .Rotation:
			qa, qb := quaternion(x = a.x, y = a.y, z = a.z, w = a.w), quaternion(x = b.x, y = b.y, z = b.z, w = b.w)
			p.rotation = linalg.quaternion_slerp(qa, qb, u)
		}
	}
}

@(private)
load_nodes :: proc(data: ^cgltf.data) -> []Node {
	out := make([]Node, len(data.nodes))
	for &n, i in data.nodes {
		local: Mat4
		cgltf.node_transform_local(&n, raw_data(&local))
		p := Pose{local[3].xyz, 1, 1}
		if n.has_matrix {
			for k in 0 ..< 3 do p.scale[k] = linalg.length(local[k].xyz)
			p.rotation = linalg.quaternion_from_matrix3(matrix[3, 3]f32{
				local[0, 0] / p.scale.x, local[0, 1] / p.scale.y, local[0, 2] / p.scale.z,
				local[1, 0] / p.scale.x, local[1, 1] / p.scale.y, local[1, 2] / p.scale.z,
				local[2, 0] / p.scale.x, local[2, 1] / p.scale.y, local[2, 2] / p.scale.z,
			})
		} else {
			if n.has_rotation do p.rotation = quaternion(x = n.rotation.x, y = n.rotation.y, z = n.rotation.z, w = n.rotation.w)
			if n.has_scale do p.scale = n.scale
		}
		out[i] = {strings.clone_from_cstring(n.name), int(cgltf.node_index(data, n.parent)) if n.parent != nil else -1, p}
	}
	return out
}

@(private)
load_clips :: proc(data: ^cgltf.data) -> []Clip {
	out := make([]Clip, len(data.animations))
	for &an, i in data.animations {
		tracks := make([dynamic]Track)
		c := Clip{name = strings.clone_from_cstring(an.name)}
		for ch in an.channels {
			tr: Track
			#partial switch ch.target_path {
			case .translation: tr.channel = .Translation
			case .rotation:    tr.channel = .Rotation
			case .scale:       tr.channel = .Scale
			case:              continue
			}
			if ch.target_node == nil || ch.sampler == nil || ch.sampler.input.count == 0 do continue
			tr.node = int(cgltf.node_index(data, ch.target_node))
			tr.step = ch.sampler.interpolation == .step
			// a spline's key is its tangent in, value, tangent out: the values, joined straight
			spline := ch.sampler.interpolation == .cubic_spline
			tr.times = make([]f32, ch.sampler.input.count)
			tr.values = make([][4]f32, len(tr.times))
			for &t, k in tr.times {
				_ = cgltf.accessor_read_float(ch.sampler.input, uint(k), &t, 1)
				_ = cgltf.accessor_read_float(ch.sampler.output, uint(k * 3 + 1 if spline else k), raw_data(&tr.values[k]), 4 if tr.channel == .Rotation else 3)
			}
			c.duration = max(c.duration, tr.times[len(tr.times) - 1])
			append(&tracks, tr)
		}
		c.tracks = tracks[:]
		out[i] = c
	}
	return out
}

@(private)
destroy_nodes :: proc(m: ^Model) {
	for n in m.nodes do delete(n.name)
	for c in m.clips {
		for t in c.tracks {
			delete(t.times)
			delete(t.values)
		}
		delete(c.tracks)
		delete(c.name)
	}
	delete(m.nodes)
	delete(m.clips)
}
