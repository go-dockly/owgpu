package draw

// The sun's shadows: what was added to a Solid, drawn once more as the sun sees
// it, into depth only. solid_draw then asks of every place whether the sun got
// there first. One map a frame, laid over just what the camera sees.
//
//   solid_add(..), shape_box(..)            all that is in the frame
//   solid_shadow(g, &s, enc, view_proj, SUN)
//   pass := begin the scene's pass
//   solid_draw(g, &s, pass, view_proj)
//
// Without solid_shadow nothing has a shadow and nothing else changes. What is
// FLAT, a line, a sign (Shapes) or see-through casts none and takes none.
//
// It needs what solid_add calls `world` to be the world: everything in one
// frame is then in the same metres, and the light comes from one side.

import "core:math"
import "core:math/linalg"

import "vendor:wgpu"

import "../gpu"

SHADOW_TEXELS :: 2048 // the map's width and height

Shadow :: struct {
	texture:   wgpu.Texture,
	view:      wgpu.TextureView,
	texels:    u32,
	sampler:   wgpu.Sampler, // compares, and mixes four answers
	bgl:       wgpu.BindGroupLayout,
	group:     wgpu.BindGroup,
	pl:        wgpu.PipelineLayout,
	pipelines: [2]wgpu.RenderPipeline, // [1]: cuts out what its texture does
}

// What the shaders know of a whole frame.
@(private)
Frame_Params :: struct {
	sun:   Mat4,   // from the world onto the map, depth 0 nearest the sun
	texel: [4]f32, // a texel's width in the map's u and v, and in the world; w: 1 if there is a map
}

@(private)
shadow_init :: proc(g: ^gpu.Device, s: ^Solid, attributes: []wgpu.VertexAttribute) -> (ok: bool) {
	h := &s.shadow
	entries := [2]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, texture = {sampleType = .Depth, viewDimension = ._2D}},
		{binding = 1, visibility = {.Fragment}, sampler = {type = .Comparison}},
	}
	h.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "shadow", entryCount = len(entries), entries = &entries[0]})
	h.sampler = wgpu.DeviceCreateSampler(g.device, &{
		label = "shadow", addressModeU = .ClampToEdge, addressModeV = .ClampToEdge,
		magFilter = .Linear, minFilter = .Linear, lodMaxClamp = 32, compare = .LessEqual, maxAnisotropy = 1,
	})
	h.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "shadow", bindGroupLayoutCount = len(s.bgl), bindGroupLayouts = &s.bgl[0]})
	attributes := attributes
	for &p, cut in h.pipelines {
		p = wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "shadow", layout = h.pl,
			vertex = {
				module = s.module, entryPoint = "vs_sun", bufferCount = 1,
				buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Solid_Vertex), attributeCount = uint(len(attributes)), attributes = &attributes[0]},
			},
			fragment = &{module = s.module, entryPoint = "fs_sun"} if cut == 1 else nil,
			// models are open where nobody looks, so both sides stop the sun
			primitive = {topology = .TriangleList, frontFace = .CCW, cullMode = .None},
			depthStencil = &{
				format = DEPTH_FORMAT, depthWriteEnabled = .True, depthCompare = .LessEqual,
				stencilFront = {compare = .Always}, stencilBack = {compare = .Always},
			},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
		if p == nil do return false
	}
	shadow_size(g, h, 1) // something to bind until there is a map
	return true
}

@(private)
shadow_size :: proc(g: ^gpu.Device, h: ^Shadow, texels: u32) {
	if h.texels == texels do return
	shadow_map_free(h)
	h.texels = texels
	h.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "shadow", usage = {.RenderAttachment, .TextureBinding}, dimension = ._2D,
		size = {texels, texels, 1}, format = DEPTH_FORMAT, mipLevelCount = 1, sampleCount = 1,
	})
	h.view = wgpu.TextureCreateView(h.texture, nil)
	e := [2]wgpu.BindGroupEntry{{binding = 0, textureView = h.view}, {binding = 1, sampler = h.sampler}}
	h.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "shadow", layout = h.bgl, entryCount = len(e), entries = &e[0]})
}

@(private = "file")
shadow_map_free :: proc(h: ^Shadow) {
	if h.group != nil do wgpu.BindGroupRelease(h.group)
	if h.view != nil do wgpu.TextureViewRelease(h.view)
	if h.texture != nil {
		wgpu.TextureDestroy(h.texture)
		wgpu.TextureRelease(h.texture)
	}
	h.group, h.view, h.texture, h.texels = nil, nil, nil, 0
}

@(private)
shadow_destroy :: proc(h: ^Shadow) {
	shadow_map_free(h)
	for p in h.pipelines do if p != nil do wgpu.RenderPipelineRelease(p)
	if h.pl != nil do wgpu.PipelineLayoutRelease(h.pl)
	if h.sampler != nil do wgpu.SamplerRelease(h.sampler)
	if h.bgl != nil do wgpu.BindGroupLayoutRelease(h.bgl)
	h^ = {}
}

// The shadow map of all that was added since the last solid_draw, for the next
// one. After the last solid_add and shape, before the scene's pass begins, with
// the view solid_draw will have.
solid_shadow :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, view_proj: Mat4, sun: Light, texels: u32 = SHADOW_TEXELS) {
	solid_ready(g, s, view_proj)
	fit, ok := sun_over(s, view_proj, sun.dir, texels)
	if !ok do return
	shadow_size(g, &s.shadow, texels)
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &Frame_Params{sun = fit.sun, texel = {1 / f32(texels), 1 / f32(texels), fit.texel, 1}}, size_of(Frame_Params))

	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "shadow",
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = s.shadow.view, depthLoadOp = .Clear, depthStoreOp = .Store, depthClearValue = 1},
	})
	for cut in ([]bool{false, true}) {
		wgpu.RenderPassEncoderSetPipeline(pass, s.shadow.pipelines[1 if cut else 0])
		for item, i in s.items do if casts(item) && item.cut == cut {
			lo, hi := box_seen(fit.sun, item.lo, item.hi)
			if lo.x > 1 || lo.y > 1 || hi.x < -1 || hi.y < -1 || lo.z > 1 do continue
			solid_draw_item(s, pass, item, i)
		}
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

@(private)
casts :: proc(item: Item) -> bool {return item.lit && (item.kind == .Opaque || item.kind == .Two_Sided)}

// Where the map lies.
@(private)
Sun_Fit :: struct {
	sun:   Mat4,
	texel: f32, // the wider side of one, in the world
}

// Over all of a frame that is lit and seen.
@(private = "file")
sun_over :: proc(s: ^Solid, view_proj: Mat4, dir: [3]f32, texels: u32) -> (fit: Sun_Fit, ok: bool) {
	lo, hi: [3]f32 = max(f32), min(f32)
	for item in s.items do if item.lit && item.kind != .Lines && box_in_view(view_proj, item.lo, item.hi) {
		lo, hi = linalg.min(lo, item.lo), linalg.max(hi, item.hi)
	}
	if lo.x > hi.x do return
	fit = sun_fit(view_proj, dir, lo, hi, texels) or_return
	// back to the first thing that stands between the sun and what is seen
	first := f32(0)
	for item in s.items do if casts(item) {
		a, b := box_seen(fit.sun, item.lo, item.hi)
		if a.x <= 1 && a.y <= 1 && b.x >= -1 && b.y >= -1 do first = min(first, a.z)
	}
	if first < 0 { // depth from there on
		for c in 0 ..< 4 do fit.sun[2, c] /= 1 - first
		fit.sun[2, 3] -= first / (1 - first)
	}
	return fit, true
}

// A map of `texels` a side over the part of the box lo .. hi that the camera
// sees, its depth 0 to 1 over that part. The camera may pan: the map keeps its
// size and moves in whole texels, so an edge falls on the same ones and does
// not shimmer. false: nothing of it is seen, or the sun has no direction.
@(private)
sun_fit :: proc(view_proj: Mat4, dir, lo, hi: [3]f32, texels: u32) -> (fit: Sun_Fit, ok: bool) {
	Vec :: [3]f64
	d := linalg.normalize0(linalg.array_cast(dir, f64))
	if d == 0 do return
	points, n := seen_corners(view_proj, lo, hi)
	if n == 0 do return

	// across as the picture is, so that the map is not laid askew over it
	r := Vec{f64(view_proj[0, 0]), f64(view_proj[0, 1]), f64(view_proj[0, 2])}
	r -= d * linalg.dot(r, d)
	if linalg.length(r) < 1e-9 * linalg.length(Vec{f64(view_proj[0, 0]), f64(view_proj[0, 1]), f64(view_proj[0, 2])}) || r == 0 {
		r = linalg.cross(Vec{0, 0, 1} if abs(d.z) < 0.9 else Vec{1, 0, 0}, d)
	}
	r = linalg.normalize(r)
	u := linalg.cross(r, d)

	from, to: Vec = max(f64), min(f64)
	for p in points[:n] {
		q := Vec{linalg.dot(p, r), linalg.dot(p, u), linalg.dot(p, d)}
		from, to = linalg.min(from, q), linalg.max(to, q)
	}
	m: [3][4]f64
	for axis, k in ([2]Vec{r, u}) {
		// in steps of a twelfth, so that a hair's breadth changes nothing; with
		// room for whole texels and for looking at a place's neighbours
		wide := (to[k] - from[k]) * f64(texels) / f64(max(texels, 16) - 8)
		wide = math.pow(2, math.ceil(math.log2(max(wide, 1e-9)) * 8 - 1e-3) / 8)
		texel := wide / f64(texels)
		middle := math.round((from[k] + to[k]) / 2 / texel) * texel
		m[k] = {axis.x * 2 / wide, axis.y * 2 / wide, axis.z * 2 / wide, -middle * 2 / wide}
		fit.texel = max(fit.texel, f32(texel))
	}
	// a little beyond, or the farthest ground would lie on the very end
	deep := max((to.z - from.z) * 1.02, 1e-9)
	m[2] = {d.x / deep, d.y / deep, d.z / deep, -from.z / deep}
	for y in 0 ..< 3 do for x in 0 ..< 4 do fit.sun[y, x] = f32(m[y][x])
	fit.sun[3, 3] = 1
	return fit, true
}

// The corners of what a view and a box have in common: each is an end of an
// edge of the one, cut short by the sides of the other. Some come twice.
@(private = "file")
seen_corners :: proc(view_proj: Mat4, lo, hi: [3]f32) -> (points: [48][3]f64, n: int) {
	vp: matrix[4, 4]f64
	for y in 0 ..< 4 do for x in 0 ..< 4 do vp[y, x] = f64(view_proj[y, x])
	back := linalg.inverse(vp)
	row :: proc(m: matrix[4, 4]f64, y: int) -> [4]f64 {return {m[y, 0], m[y, 1], m[y, 2], m[y, 3]}}
	x, y, z, w := row(vp, 0), row(vp, 1), row(vp, 2), row(vp, 3)
	view := [6][4]f64{w + x, w - x, w + y, w - y, z, w - z}
	box: [6][4]f64
	for k in 0 ..< 3 {
		box[2 * k][k], box[2 * k][3] = 1, -f64(lo[k])
		box[2 * k + 1][k], box[2 * k + 1][3] = -1, f64(hi[k])
	}

	seen, of_box: [8][3]f64
	for k in 0 ..< 8 {
		q := back * [4]f64{1 if k & 1 != 0 else -1, 1 if k & 2 != 0 else -1, 1 if k & 4 != 0 else 0, 1}
		seen[k] = q.xyz / q.w
		of_box[k] = linalg.array_cast(box_corner_of(lo, hi, k), f64)
	}
	cut :: proc(points: ^[48][3]f64, n: ^int, a, b: [3]f64, sides: ^[6][4]f64) {
		from, to := 0.0, 1.0
		for s in sides {
			at_a, at_b := linalg.dot(s.xyz, a) + s.w, linalg.dot(s.xyz, b) + s.w
			if at_a < 0 && at_b < 0 do return
			if at_a < 0 do from = max(from, at_a / (at_a - at_b))
			if at_b < 0 do to = min(to, at_a / (at_a - at_b))
		}
		if from > to do return
		points[n^], points[n^ + 1] = a + (b - a) * from, a + (b - a) * to
		n^ += 2
	}
	for a in 0 ..< 8 do for bit in ([3]int{1, 2, 4}) do if a & bit == 0 {
		cut(&points, &n, seen[a], seen[a | bit], &box)
		cut(&points, &n, of_box[a], of_box[a | bit], &view)
	}
	return
}

@(private)
box_corner_of :: proc(lo, hi: [3]f32, k: int) -> [3]f32 {
	return {hi.x if k & 1 != 0 else lo.x, hi.y if k & 2 != 0 else lo.y, hi.z if k & 4 != 0 else lo.z}
}

// The box round a box, seen through a matrix without perspective.
@(private)
box_seen :: proc(m: Mat4, lo, hi: [3]f32) -> (a, b: [3]f32) {
	a, b = max(f32), min(f32)
	for k in 0 ..< 8 {
		p := box_corner_of(lo, hi, k)
		q := (m * [4]f32{p.x, p.y, p.z, 1}).xyz
		a, b = linalg.min(a, q), linalg.max(b, q)
	}
	return
}

// Not all of it beyond one side of the picture.
@(private = "file")
box_in_view :: proc(view_proj: Mat4, lo, hi: [3]f32) -> bool {
	out := [6]int{}
	for k in 0 ..< 8 {
		p := box_corner_of(lo, hi, k)
		q := view_proj * [4]f32{p.x, p.y, p.z, 1}
		for beyond, i in ([6]bool{q.x < -q.w, q.x > q.w, q.y < -q.w, q.y > q.w, q.z < 0, q.z > q.w}) do if beyond do out[i] += 1
	}
	for n in out do if n == 8 do return false
	return true
}
