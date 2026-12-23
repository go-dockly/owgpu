package draw

// View and projection matrices for WebGPU: y up, clip depth 0 at near to 1 at
// far (linalg's projections are OpenGL's, -1 to 1). projection * view * point.

import "core:math"
import "core:math/linalg"

Mat4 :: matrix[4, 4]f32

// Looking down -z.
look_at :: proc(eye, target, up: [3]f32) -> Mat4 {
	f := linalg.normalize(target - eye)
	s := linalg.normalize(linalg.cross(f, up))
	u := linalg.cross(s, f)
	return Mat4{
		s.x, s.y, s.z, -linalg.dot(s, eye),
		u.x, u.y, u.z, -linalg.dot(u, eye),
		-f.x, -f.y, -f.z, linalg.dot(f, eye),
		0, 0, 0, 1,
	}
}

// The vertical field of view in degrees.
perspective :: proc(fovy_deg, aspect, near, far: f32) -> Mat4 {
	f := 1 / math.tan(math.to_radians(fovy_deg) * 0.5)
	return Mat4{
		f / aspect, 0, 0, 0,
		0, f, 0, 0,
		0, 0, far / (near - far), near * far / (near - far),
		0, 0, -1, 0,
	}
}

ortho :: proc(left, right, bottom, top, near, far: f32) -> Mat4 {
	return Mat4{
		2 / (right - left), 0, 0, -(right + left) / (right - left),
		0, 2 / (top - bottom), 0, -(top + bottom) / (top - bottom),
		0, 0, 1 / (near - far), near / (near - far),
		0, 0, 0, 1,
	}
}
