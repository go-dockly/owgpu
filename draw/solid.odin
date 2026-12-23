package draw

// Solid things: triangles with a normal, a texture and a colour, lit by one
// sun, and flat shapes and lines, all with depth, so that whatever else is
// drawn into the same target can be tested against them.
//
// A mesh is uploaded once (solid_mesh) and added to a frame as often as
// wanted, each time with its own place (solid_add). What moves or is only
// there for a frame is built as shapes (shape_box and the rest). solid_draw
// draws what was added since the last one: opaque meshes, shapes, lines, then
// what is see-through. One solid_draw a submit, as its buffers are written
// once.

import "core:fmt"
import "core:math"
import "core:math/linalg"

import "vendor:wgpu"

import "../gpu"

SOLID_WGSL :: `
struct Item {
	mvp: mat4x4<f32>,
	turn: mat4x4<f32>, // normals: the inverse transpose of the mesh's place
	tint: vec4<f32>,
	light: vec4<f32>,  // where the sun shines to, and in w the share of light that is everywhere; 1: flat
}
@group(0) @binding(0) var<uniform> D: Item;
@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct V {
	@builtin(position) pos: vec4<f32>,
	@location(0) normal: vec3<f32>,
	@location(1) uv: vec2<f32>,
	@location(2) colour: vec4<f32>,
}

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) colour: vec4<f32>) -> V {
	return V(D.mvp * vec4<f32>(pos, 1.0), (D.turn * vec4<f32>(normal, 0.0)).xyz, uv, colour);
}

fn shade(v: V, front: bool) -> vec4<f32> {
	let albedo = textureSample(image, samp, v.uv) * D.tint * v.colour;
	var n = v.normal / max(length(v.normal), 1e-20);
	if (!front) { n = -n; }
	let d = max(dot(n, -D.light.xyz), 0.0);
	return vec4<f32>(albedo.rgb * (D.light.w + (1.0 - D.light.w) * d), albedo.a);
}

@fragment
fn fs_main(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> { return shade(v, front); }

// what is cut out of a texture (grilles, leaves) is not there, and the rest is
// opaque: a target read for its coverage counts it as solid
@fragment
fn fs_cut(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
	let c = shade(v, front);
	if (c.a < 0.5) { discard; }
	return vec4<f32>(c.rgb, 1.0);
}
`

Solid_Vertex :: struct {
	pos:    [3]f32,
	normal: [3]f32,
	uv:     [2]f32,
	colour: [4]u8, // straight alpha
}
#assert(size_of(Solid_Vertex) == 36)

Solid_Kind :: enum {
	Opaque,    // its back faces are not drawn
	Two_Sided,
	Blend,     // see-through, nor are its: tests its depth, writes none
	Lines,
}

Solid_Mesh :: struct {
	vertices: wgpu.Buffer,
	indices:  wgpu.Buffer, // nil: every three vertices a triangle
	count:    u32,         // of indices, or vertices
}

Solid_Texture :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	group:   wgpu.BindGroup,
}

// The sun: where it shines to (any length), and the share of light that comes
// from everywhere.
Light :: struct {
	dir:     [3]f32,
	ambient: f32,
}

FLAT :: Light{{0, -1, 0}, 1} // no shading: the colours as they are

@(private = "file")
Item :: struct {
	kind:    Solid_Kind,
	mesh:    Solid_Mesh,
	texture: wgpu.BindGroup,
	first:   u32, // vertex; for the shapes, which share a buffer
}

@(private = "file")
Item_Params :: struct {
	mvp:   matrix[4, 4]f32,
	turn:  matrix[4, 4]f32,
	tint:  [4]f32,
	light: [4]f32,
}

SOLID_STRIDE :: 256 // WebGPU's largest minUniformBufferOffsetAlignment
#assert(size_of(Item_Params) <= SOLID_STRIDE)

Shapes :: struct {
	opaque: [dynamic]Solid_Vertex, // triangles
	blend:  [dynamic]Solid_Vertex, // triangles
	lines:  [dynamic]Solid_Vertex, // pairs
}

Solid :: struct {
	using shapes: Shapes, // this frame's
	module:       wgpu.ShaderModule,
	bgl:          [2]wgpu.BindGroupLayout,
	pl:           wgpu.PipelineLayout,
	pipelines:    [Solid_Kind]wgpu.RenderPipeline,
	sampler:      wgpu.Sampler,
	white:        Solid_Texture,
	uniforms:     wgpu.Buffer,
	room:         int, // items the uniforms hold
	group:        wgpu.BindGroup,
	shape_vb:     wgpu.Buffer,
	shape_bytes:  u64,
	items:        [dynamic]Item,
	params:       [dynamic][SOLID_STRIDE]u8,
}

solid_init :: proc(g: ^gpu.Device) -> (s: Solid, ok: bool) {
	s.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "solid.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SOLID_WGSL}})
	s.bgl[0] = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "solid", entryCount = 1, entries = &wgpu.BindGroupLayoutEntry{
		binding = 0, visibility = {.Vertex, .Fragment}, buffer = {type = .Uniform, hasDynamicOffset = true, minBindingSize = size_of(Item_Params)},
	}})
	texture := [2]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
		{binding = 1, visibility = {.Fragment}, sampler = {type = .Filtering}},
	}
	s.bgl[1] = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "solid texture", entryCount = len(texture), entries = &texture[0]})
	s.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "solid", bindGroupLayoutCount = len(s.bgl), bindGroupLayouts = &s.bgl[0]})
	attributes := [?]wgpu.VertexAttribute{
		{format = .Float32x3, offset = u64(offset_of(Solid_Vertex, pos)), shaderLocation = 0},
		{format = .Float32x3, offset = u64(offset_of(Solid_Vertex, normal)), shaderLocation = 1},
		{format = .Float32x2, offset = u64(offset_of(Solid_Vertex, uv)), shaderLocation = 2},
		{format = .Unorm8x4, offset = u64(offset_of(Solid_Vertex, colour)), shaderLocation = 3},
	}
	over := wgpu.BlendState{
		color = {operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha},
		alpha = {operation = .Add, srcFactor = .One, dstFactor = .OneMinusSrcAlpha},
	}
	for &p, kind in s.pipelines {
		see_through := kind == .Blend || kind == .Lines
		p = wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "solid", layout = s.pl,
			vertex = {
				module = s.module, entryPoint = "vs_main", bufferCount = 1,
				buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Solid_Vertex), attributeCount = len(attributes), attributes = &attributes[0]},
			},
			fragment = &{
				module = s.module, entryPoint = "fs_main" if see_through else "fs_cut", targetCount = 1,
				targets = &wgpu.ColorTargetState{format = g.config.format, blend = &over if see_through else nil, writeMask = wgpu.ColorWriteMaskFlags_All},
			},
			primitive = {topology = .LineList if kind == .Lines else .TriangleList, frontFace = .CCW, cullMode = .Back if kind == .Opaque || kind == .Blend else .None},
			depthStencil = &{
				format = DEPTH_FORMAT, depthWriteEnabled = .False if kind == .Blend else .True, depthCompare = .LessEqual,
				stencilFront = {compare = .Always}, stencilBack = {compare = .Always},
			},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
		if p == nil {
			fmt.eprintln("solid: no pipeline (the error is printed above)")
			return s, false
		}
	}
	// repeated; near by the texels as they are, from afar their averages
	// (solid_mips), so that a pixel covering many shows what they come to and
	// not the one it happens to hit
	s.sampler = wgpu.DeviceCreateSampler(g.device, &{
		label = "solid", addressModeU = .Repeat, addressModeV = .Repeat,
		minFilter = .Linear, mipmapFilter = .Linear, lodMaxClamp = 32, maxAnisotropy = 1,
	})
	s.white = solid_texture(g, &s, 1, 1, {{255, 255, 255, 255}})
	return s, true
}

solid_destroy :: proc(s: ^Solid) {
	delete(s.opaque)
	delete(s.blend)
	delete(s.lines)
	delete(s.items)
	delete(s.params)
	solid_texture_free(&s.white)
	gpu.release_buffer(s.shape_vb)
	gpu.release_buffer(s.uniforms)
	if s.group != nil do wgpu.BindGroupRelease(s.group)
	if s.sampler != nil do wgpu.SamplerRelease(s.sampler)
	for p in s.pipelines do if p != nil do wgpu.RenderPipelineRelease(p)
	if s.pl != nil do wgpu.PipelineLayoutRelease(s.pl)
	for l in s.bgl do if l != nil do wgpu.BindGroupLayoutRelease(l)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	s^ = {}
}

// Without indices every three vertices are a triangle, or every two a line.
solid_mesh :: proc(g: ^gpu.Device, vertices: []Solid_Vertex, indices: []u32 = nil) -> (m: Solid_Mesh) {
	if len(vertices) == 0 do return
	upload :: proc(g: ^gpu.Device, usage: wgpu.BufferUsageFlags, data: rawptr, bytes: int) -> wgpu.Buffer {
		b := wgpu.DeviceCreateBuffer(g.device, &{label = "solid mesh", usage = usage, size = u64(bytes)})
		wgpu.QueueWriteBuffer(g.queue, b, 0, data, uint(bytes))
		return b
	}
	m.vertices = upload(g, {.Vertex, .CopyDst}, raw_data(vertices), len(vertices) * size_of(Solid_Vertex))
	m.count = u32(len(vertices))
	if len(indices) > 0 {
		m.indices = upload(g, {.Index, .CopyDst}, raw_data(indices), len(indices) * 4)
		m.count = u32(len(indices))
	}
	return
}

solid_mesh_free :: proc(m: ^Solid_Mesh) {
	gpu.release_buffer(m.vertices)
	gpu.release_buffer(m.indices)
	m^ = {}
}

// A texture's next smaller size.
Mip :: struct {
	w, h:   u32,
	texels: [][4]u8,
}

// A texture halved again and again down to 1 x 1, each texel the average of
// those under it: of their light, so fine patterns get no darker, and by their
// alpha, so what is cut out lends no colour to its edges. Where alpha is all
// or nothing (grilles, leaves) every size keeps the share that is there, which
// plain averages thin out until fs_cut drops it all.
solid_mips :: proc(w, h: u32, texels: [][4]u8, allocator := context.allocator) -> []Mip {
	out := make([dynamic]Mip, allocator)
	there, between := 0, 0
	for t in texels[:w * h] {
		if t.a >= 128 do there += 1
		if t.a > 8 && t.a < 247 do between += 1
	}
	cut := there < int(w * h) && between * 10 < int(w * h)

	from := Mip{w, h, texels}
	for from.w > 1 || from.h > 1 {
		to := Mip{w = max(from.w / 2, 1), h = max(from.h / 2, 1)}
		to.texels = make([][4]u8, to.w * to.h, allocator)
		for y in 0 ..< to.h do for x in 0 ..< to.w {
			// two by two, three where a side is odd
			light: [3]f32
			alpha, n: f32
			for fy in y * from.h / to.h ..< (y + 1) * from.h / to.h do for fx in x * from.w / to.w ..< (x + 1) * from.w / to.w {
				t := from.texels[fy * from.w + fx]
				a := f32(t.a)
				c := [3]f32{f32(t.r), f32(t.g), f32(t.b)}
				light += c * c * a // near enough to undoing sRGB's curve
				alpha += a
				n += 1
			}
			if alpha > 0 do light /= alpha
			for c, i in light do to.texels[y * to.w + x][i] = u8(math.sqrt(c) + 0.5)
			to.texels[y * to.w + x].a = u8(alpha / n + 0.5)
		}
		append(&out, to)
		from = to
	}
	if cut do for m in out do keep_share(m.texels, f32(there) / f32(w * h))
	return out[:]
}

// Alphas scaled so that this share of them is half or more.
@(private = "file")
keep_share :: proc(texels: [][4]u8, share: f32) {
	count: [256]int
	for t in texels do count[t.a] += 1
	want := max(int(share * f32(len(texels)) + 0.5), 1 if share > 0 else 0)
	least, have := 255, count[255]
	for ; least > 1 && have < want; have += count[least] do least -= 1
	// many have the same: without those, if that is nearer
	if before := have - count[least]; before > 0 && want - before < have - want do least += 1
	for &t in texels do t.a = u8(min(int(t.a) * 128 / least, 255))
}

solid_mips_free :: proc(mips: []Mip) {
	for m in mips do delete(m.texels)
	delete(mips)
}

// w x h texels, straight alpha.
solid_texture :: proc(g: ^gpu.Device, s: ^Solid, w, h: u32, texels: [][4]u8) -> (t: Solid_Texture) {
	assert(len(texels) >= int(w * h))
	mips := solid_mips(w, h, texels)
	defer solid_mips_free(mips)
	t.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "solid", usage = {.TextureBinding, .CopyDst}, dimension = ._2D,
		size = {w, h, 1}, format = .RGBA8Unorm, mipLevelCount = u32(len(mips) + 1), sampleCount = 1,
	})
	write :: proc(g: ^gpu.Device, t: wgpu.Texture, level: int, m: Mip) {
		wgpu.QueueWriteTexture(g.queue, &{texture = t, mipLevel = u32(level)}, raw_data(m.texels), uint(m.w * m.h * 4), &{bytesPerRow = m.w * 4, rowsPerImage = m.h}, &{m.w, m.h, 1})
	}
	write(g, t.texture, 0, {w, h, texels})
	for m, i in mips do write(g, t.texture, i + 1, m)
	t.view = wgpu.TextureCreateView(t.texture, nil)
	e := [2]wgpu.BindGroupEntry{{binding = 0, textureView = t.view}, {binding = 1, sampler = s.sampler}}
	t.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "solid texture", layout = s.bgl[1], entryCount = len(e), entries = &e[0]})
	return
}

solid_texture_free :: proc(t: ^Solid_Texture) {
	if t.group != nil do wgpu.BindGroupRelease(t.group)
	if t.view != nil do wgpu.TextureViewRelease(t.view)
	if t.texture != nil {
		wgpu.TextureDestroy(t.texture)
		wgpu.TextureRelease(t.texture)
	}
	t^ = {}
}

// A mesh into this frame. world: its place; tint: times its colours; texture
// nil: none.
solid_add :: proc(s: ^Solid, m: Solid_Mesh, view_proj, world: Mat4, kind := Solid_Kind.Opaque, light := FLAT, tint := [4]f32{1, 1, 1, 1}, texture: ^Solid_Texture = nil) {
	if m.count == 0 do return
	add_item(s, {kind = kind, mesh = m, texture = texture.group if texture != nil && texture.group != nil else s.white.group}, view_proj, world, light, tint)
}

@(private = "file")
add_item :: proc(s: ^Solid, item: Item, view_proj, world: Mat4, light: Light, tint: [4]f32) {
	d := linalg.normalize0(light.dir)
	params := Item_Params{
		mvp   = view_proj * world,
		turn  = linalg.transpose(linalg.inverse(world)),
		tint  = tint,
		light = {d.x, d.y, d.z, light.ambient},
	}
	slot: [SOLID_STRIDE]u8
	(^Item_Params)(&slot)^ = params
	append(&s.items, item)
	append(&s.params, slot)
}

// Everything added since the last time, into a pass whose depth target is of
// DEPTH_FORMAT, and forgets it.
solid_draw :: proc(g: ^gpu.Device, s: ^Solid, pass: wgpu.RenderPassEncoder, view_proj: Mat4) {
	defer {
		clear(&s.opaque)
		clear(&s.blend)
		clear(&s.lines)
		clear(&s.items)
		clear(&s.params)
	}
	// the shapes: one buffer, a part a kind
	total := len(s.opaque) + len(s.blend) + len(s.lines)
	if total > 0 {
		bytes := u64(total * size_of(Solid_Vertex))
		if bytes > s.shape_bytes {
			gpu.release_buffer(s.shape_vb)
			s.shape_bytes = max(bytes * 3 / 2, 64 * 1024) / 4 * 4
			s.shape_vb = wgpu.DeviceCreateBuffer(g.device, &{label = "solid shapes", usage = {.Vertex, .CopyDst}, size = s.shape_bytes})
		}
		first := 0
		part :: proc(g: ^gpu.Device, s: ^Solid, kind: Solid_Kind, v: []Solid_Vertex, first: ^int, view_proj: Mat4) {
			if len(v) == 0 do return
			wgpu.QueueWriteBuffer(g.queue, s.shape_vb, u64(first^ * size_of(Solid_Vertex)), raw_data(v), uint(len(v) * size_of(Solid_Vertex)))
			add_item(s, {kind = kind, mesh = {vertices = s.shape_vb, count = u32(len(v))}, texture = s.white.group, first = u32(first^)}, view_proj, 1, FLAT, 1)
			first^ += len(v)
		}
		part(g, s, .Two_Sided, s.opaque[:], &first, view_proj)
		part(g, s, .Lines, s.lines[:], &first, view_proj)
		part(g, s, .Blend, s.blend[:], &first, view_proj)
	}
	if len(s.items) == 0 do return

	if len(s.items) > s.room {
		gpu.release_buffer(s.uniforms)
		if s.group != nil do wgpu.BindGroupRelease(s.group)
		s.room = max(len(s.items) * 3 / 2, 64)
		s.uniforms = wgpu.DeviceCreateBuffer(g.device, &{label = "solid uniforms", usage = {.Uniform, .CopyDst}, size = u64(s.room) * SOLID_STRIDE})
		s.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "solid", layout = s.bgl[0], entryCount = 1, entries = &wgpu.BindGroupEntry{binding = 0, buffer = s.uniforms, size = size_of(Item_Params)}})
	}
	wgpu.QueueWriteBuffer(g.queue, s.uniforms, 0, raw_data(s.params), uint(len(s.params) * SOLID_STRIDE))

	for kind in ([]Solid_Kind{.Opaque, .Two_Sided, .Lines, .Blend}) {
		set := false
		for item, i in s.items {
			if item.kind != kind do continue
			if !set do wgpu.RenderPassEncoderSetPipeline(pass, s.pipelines[kind])
			set = true
			wgpu.RenderPassEncoderSetBindGroup(pass, 0, s.group, {u32(i) * SOLID_STRIDE})
			wgpu.RenderPassEncoderSetBindGroup(pass, 1, item.texture)
			wgpu.RenderPassEncoderSetVertexBuffer(pass, 0, item.mesh.vertices, 0, wgpu.WHOLE_SIZE)
			if item.mesh.indices != nil {
				wgpu.RenderPassEncoderSetIndexBuffer(pass, item.mesh.indices, .Uint32, 0, wgpu.WHOLE_SIZE)
				wgpu.RenderPassEncoderDrawIndexed(pass, item.mesh.count, 1, 0, 0, 0)
			} else {
				wgpu.RenderPassEncoderDraw(pass, item.mesh.count, 1, item.first, 0)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Shapes, in world space, in one flat colour; see-through ones apart. A
// Shapes can also be filled once and made a mesh of (solid_mesh).
// ---------------------------------------------------------------------------

shapes_destroy :: proc(s: ^Shapes) {
	delete(s.opaque)
	delete(s.blend)
	delete(s.lines)
	s^ = {}
}

shape_triangle :: proc(s: ^Shapes, a, b, c: [3]f32, colour: [4]u8) {
	n := linalg.normalize0(linalg.cross(b - a, c - a))
	to := &s.opaque if colour.a == 255 else &s.blend
	append(to, Solid_Vertex{pos = a, normal = n, colour = colour}, Solid_Vertex{pos = b, normal = n, colour = colour}, Solid_Vertex{pos = c, normal = n, colour = colour})
}

// a b c d in turn round it
shape_quad :: proc(s: ^Shapes, a, b, c, d: [3]f32, colour: [4]u8) {
	shape_triangle(s, a, b, c, colour)
	shape_triangle(s, a, c, d, colour)
}

shape_line :: proc(s: ^Shapes, a, b: [3]f32, colour: [4]u8) {
	append(&s.lines, Solid_Vertex{pos = a, colour = colour}, Solid_Vertex{pos = b, colour = colour})
}

@(private = "file")
box_corner :: proc(centre, size: [3]f32, k: int) -> [3]f32 {
	return centre + size * 0.5 * {1 if k & 1 != 0 else -1, 1 if k & 2 != 0 else -1, 1 if k & 4 != 0 else -1}
}

shape_box :: proc(s: ^Shapes, centre, size: [3]f32, colour: [4]u8) {
	FACES :: [6][4]int{{1, 3, 7, 5}, {0, 4, 6, 2}, {2, 6, 7, 3}, {0, 1, 5, 4}, {4, 5, 7, 6}, {0, 2, 3, 1}} // counter-clockwise from outside
	for f in FACES do shape_quad(s, box_corner(centre, size, f[0]), box_corner(centre, size, f[1]), box_corner(centre, size, f[2]), box_corner(centre, size, f[3]), colour)
}

shape_box_edges :: proc(s: ^Shapes, centre, size: [3]f32, colour: [4]u8) {
	for a in 0 ..< 8 do for bit in ([3]int{1, 2, 4}) do if a & bit == 0 do shape_line(s, box_corner(centre, size, a), box_corner(centre, size, a | bit), colour)
}

// A tube from a to b, closed at both ends.
shape_cylinder :: proc(s: ^Shapes, a, b: [3]f32, radius: f32, sides: int, colour: [4]u8) {
	u, v, ok := across(b - a)
	if !ok do return
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		shape_quad(s, a + p, a + q, b + q, b + p, colour)
		shape_triangle(s, b, b + p, b + q, colour)
		shape_triangle(s, a, a + q, a + p, colour)
	}
}

shape_sphere :: proc(s: ^Shapes, centre: [3]f32, radius: f32, colour: [4]u8, rings := 12, sides := 16) {
	u, v := [3]f32{1, 0, 0}, [3]f32{0, 0, -1}
	for r in 0 ..< rings do band(s, centre, centre, {0, 1, 0}, u, v, radius, -0.5 + f32(r) / f32(rings), -0.5 + f32(r + 1) / f32(rings), sides, colour)
}

// A tube from a to b with round ends beyond them.
shape_capsule :: proc(s: ^Shapes, a, b: [3]f32, radius: f32, colour: [4]u8, rings := 6, sides := 12) {
	u, v, ok := across(b - a)
	if !ok {
		shape_sphere(s, a, radius, colour)
		return
	}
	axis := linalg.normalize(b - a)
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		shape_quad(s, a + p, a + q, b + q, b + p, colour)
	}
	for r in 0 ..< rings {
		lo, hi := f32(r) / f32(2 * rings), f32(r + 1) / f32(2 * rings)
		band(s, b, b, axis, u, v, radius, lo, hi, sides, colour)
		band(s, a, a, axis, u, v, radius, -hi, -lo, sides, colour)
	}
}

// Two axes across `along`, so that (u, v, along) is right-handed.
@(private = "file")
across :: proc(along: [3]f32) -> (u, v: [3]f32, ok: bool) {
	l := linalg.length(along)
	if !(l > 1e-20) do return
	d := along / l
	u = linalg.normalize(linalg.cross([3]f32{0, 0, 1} if abs(d.z) < 0.9 else [3]f32{1, 0, 0}, d))
	return u, linalg.cross(d, u), true
}

@(private = "file")
round :: proc(u, v: [3]f32, radius: f32, i, sides: int) -> [3]f32 {
	sn, cs := math.sincos(2 * math.PI * f32(i % sides) / f32(sides))
	return (u * cs + v * sn) * radius
}

// The part of a sphere between two latitudes, in half turns (-0.5 to 0.5).
@(private = "file")
band :: proc(s: ^Shapes, lo_centre, hi_centre, axis, u, v: [3]f32, radius, lo, hi: f32, sides: int, colour: [4]u8) {
	sl, cl := math.sincos(lo * math.PI)
	sh, ch := math.sincos(hi * math.PI)
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		a, b := lo_centre + p * cl + axis * sl * radius, lo_centre + q * cl + axis * sl * radius
		c, d := hi_centre + q * ch + axis * sh * radius, hi_centre + p * ch + axis * sh * radius
		if lo > -0.5 do shape_triangle(s, a, b, c, colour) // at a pole one of the two has no area
		else do shape_triangle(s, a, c, d, colour)
		if lo > -0.5 && hi < 0.5 do shape_triangle(s, a, c, d, colour)
	}
}
