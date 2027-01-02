package draw

// Contact: where things come close to one another, less of the light that is
// everywhere gets in, under a boot, a strap, a collar. The sun's shadows know
// nothing of that, and without it things float.
//
//   solid_shadow(g, &s, enc, view_proj, SUN)
//   solid_contact(g, &s, enc, view_proj, w, h)   the size of the scene's pass
//   pass := begin the scene's pass
//   solid_draw(g, &s, pass, view_proj)
//
// Without solid_contact nothing else changes. It takes from the light that comes
// from everywhere, never from the sun's or a lamp's: those have their shadows.
// What is FLAT, a line, a sign (Shapes) or see-through neither gives nor takes
// any, nor does a .Stand_In: a capture has its own in it, and gets none of the
// things' either.
//
// The things are drawn once more before, only how far off they are and which way
// they look, and each place looks round itself in that picture (after McGuire's
// Alchemy, 2011). One look for so many pixels a side, and every pixel takes from
// the looks next to it the one that is as far off as itself. So it knows only what
// the camera sees, and costs by the picture's size, not by what is in it.

import "core:fmt"
import "core:math/linalg"

import "vendor:wgpu"

import "../gpu"

CONTACT_REACH :: 0.35 // metres: so far off a thing still takes light away

@(private = "file")
CONTACT_WGSL :: `
struct How {
	onto: mat4x4<f32>, // from the world into the picture
	back: mat4x4<f32>, // and back
	way: vec4<f32>,    // how far off a place is: times that (contact_way)
	how: vec4<f32>,    // the reach; pixels a metre takes, times w; how strong; 0
}
@group(0) @binding(0) var<uniform> H: How;
@group(0) @binding(1) var depths: texture_depth_2d;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var looks: texture_2d<f32>; // the share of light that is left, and how far off

@vertex
fn vs_all(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
	return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn place(px: vec2<i32>, z: f32) -> vec3<f32> {
	let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(textureDimensions(depths));
	let q = H.back * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
	return q.xyz / q.w;
}
fn faces(px: vec2<i32>) -> vec3<f32> { return normalize(textureLoad(normals, px, 0).xyz * 2.0 - 1.0); }
fn a_metre(at: vec3<f32>) -> f32 { return H.how.y / (H.onto * vec4<f32>(at, 1.0)).w; }

const LOOKS = 14;
const FAR = 1e9;
@fragment
fn fs_look(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	let px = vec2<i32>(at.xy);
	let z = textureLoad(depths, px, 0);
	if (z >= 1.0) { return vec4<f32>(1.0, FAR, 0.0, 0.0); }
	let here = place(px, z);
	let off = dot(H.way.xyz, here) + H.way.w;
	let n = faces(px);
	let metre = a_metre(here);
	let size = vec2<i32>(textureDimensions(depths));
	// seen from very near it looks less far round, or the looks would lie too thin
	let wide = min(H.how.x * metre, 0.2 * f32(size.y));
	let counts = smoothstep(1.0, 3.0, wide); // and from so far nothing is to be seen
	if (counts == 0.0) { return vec4<f32>(1.0, off, 0.0, 0.0); }
	let reach = wide / metre;
	// each of four by four turned another way, which fs_even evens out
	let turn = f32(((px.x & 3) * 4 + (px.y & 3) * 9 + ((px.x ^ px.y) & 1) * 2) & 15) * 0.392699;
	// a flat place is not in its own way, as coarsely as it is seen
	let lean = 1.5 / metre;
	var sum = 0.0;
	for (var i = 0; i < LOOKS; i++) {
		let a = turn + f32(i) * 2.3999632;
		let r = max(wide * (f32(i) + 0.5) / f32(LOOKS), 1.0);
		let q = px + vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * r));
		if (any(q < vec2<i32>(0)) || any(q >= size)) { continue; }
		let to = place(q, textureLoad(depths, q, 0)) - here;
		let far = length(to);
		sum += clamp((dot(to, n) - lean) / max(far, 1e-5) - 0.05, 0.0, 1.0) * max(1.0 - far * far / (reach * reach), 0.0);
	}
	return vec4<f32>(exp(-sum / f32(LOOKS) * H.how.z * counts), off, 0.0, 0.0);
}

// The sixteen ways it was turned taken together, of those that lie in one plane.
@fragment
fn fs_even(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
	let px = vec2<i32>(at.xy);
	let own = textureLoad(looks, px, 0);
	if (own.y >= FAR) { return own; }
	let here = place(px, textureLoad(depths, px, 0));
	let n = faces(px);
	let size = vec2<i32>(textureDimensions(depths));
	let near = 0.01 + 3.0 / a_metre(here);
	var sum = vec2<f32>(0.0);
	for (var y = -2; y < 2; y++) {
		for (var x = -2; x < 2; x++) {
			let q = px + vec2<i32>(x, y);
			if (any(q < vec2<i32>(0)) || any(q >= size)) { continue; }
			let there = textureLoad(looks, q, 0);
			if (there.y >= FAR) { continue; }
			let w = max(1.0 - abs(dot(place(q, textureLoad(depths, q, 0)) - here, n)) / near, 0.0);
			sum += vec2<f32>(there.x * w, w);
		}
	}
	return vec4<f32>(sum.x / max(sum.y, 1e-4), own.y, 0.0, 0.0);
}
`

@(private = "file")
How :: struct {
	onto, back: Mat4,
	way, how:   [4]f32,
}

@(private = "file")
LOOK_FORMAT :: wgpu.TextureFormat.RG32Float
@(private = "file")
NORMAL_FORMAT :: wgpu.TextureFormat.RGBA8Unorm

@(private)
Contact_Kind :: enum {Two_Sided, Opaque}

@(private)
Contact :: struct {
	none:      wgpu.Texture, // to bind until there is one
	none_view: wgpu.TextureView,
	module:    wgpu.ShaderModule,
	bgl:       wgpu.BindGroupLayout,
	pl:        wgpu.PipelineLayout,
	before:    [Contact_Kind][2]wgpu.RenderPipeline, // the things; [1]: cuts out what its texture does
	passes:    [2]wgpu.RenderPipeline, // fs_look, fs_even
	how:       wgpu.Buffer,
	depth:     Depth,
	normals:   wgpu.Texture,
	faces:     wgpu.TextureView,
	textures:  [2]wgpu.Texture, // what the two passes make
	views:     [2]wgpu.TextureView,
	groups:    [2]wgpu.BindGroup,
	w, h:      u32,
}

// What is bound when there is none: before shadow_init, whose group has it.
@(private)
contact_none :: proc(g: ^gpu.Device, c: ^Contact) {
	c.none = wgpu.DeviceCreateTexture(g.device, &{
		label = "no contact", usage = {.TextureBinding}, dimension = ._2D,
		size = {1, 1, 1}, format = LOOK_FORMAT, mipLevelCount = 1, sampleCount = 1,
	})
	c.none_view = wgpu.TextureCreateView(c.none, nil)
}

// The pipelines, once somebody asks for it.
@(private = "file")
contact_init :: proc(g: ^gpu.Device, s: ^Solid) -> bool {
	c := &s.contact
	if c.module != nil do return c.passes[1] != nil
	c.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "contact.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = CONTACT_WGSL}})
	c.how = wgpu.DeviceCreateBuffer(g.device, &{label = "contact", usage = {.Uniform, .CopyDst}, size = size_of(How)})
	entries := [4]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, buffer = {type = .Uniform, minBindingSize = size_of(How)}},
		{binding = 1, visibility = {.Fragment}, texture = {sampleType = .Depth, viewDimension = ._2D}},
		{binding = 2, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
		{binding = 3, visibility = {.Fragment}, texture = {sampleType = .UnfilterableFloat, viewDimension = ._2D}},
	}
	c.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "contact", entryCount = len(entries), entries = &entries[0]})
	c.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "contact", bindGroupLayoutCount = 1, bindGroupLayouts = &c.bgl})
	attributes := SOLID_ATTRIBUTES
	for &kind, which in c.before do for &p, cut in kind {
		p = wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "contact things", layout = s.shadow.pl,
			vertex = {
				module = s.module, entryPoint = "vs_faces", bufferCount = 1,
				buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Solid_Vertex), attributeCount = len(attributes), attributes = &attributes[0]},
			},
			fragment = &{module = s.module, entryPoint = "fs_faces_cut" if cut == 1 else "fs_faces", targetCount = 1, targets = &wgpu.ColorTargetState{format = NORMAL_FORMAT, writeMask = wgpu.ColorWriteMaskFlags_All}},
			primitive = {topology = .TriangleList, frontFace = .CCW, cullMode = .Back if which == .Opaque else .None},
			depthStencil = &{
				format = DEPTH_FORMAT, depthWriteEnabled = .True, depthCompare = .LessEqual,
				stencilFront = {compare = .Always}, stencilBack = {compare = .Always},
			},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
		if p == nil do return false
	}
	for &p, i in c.passes {
		p = wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "contact", layout = c.pl,
			vertex = {module = c.module, entryPoint = "vs_all"},
			fragment = &{module = c.module, entryPoint = "fs_look" if i == 0 else "fs_even", targetCount = 1, targets = &wgpu.ColorTargetState{format = LOOK_FORMAT, writeMask = wgpu.ColorWriteMaskFlags_All}},
			primitive = {topology = .TriangleList},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
		if p == nil do return false
	}
	return true
}

@(private = "file")
contact_size :: proc(g: ^gpu.Device, c: ^Contact, w, h: u32) -> (anew: bool) {
	if c.w == w && c.h == h do return false
	contact_size_free(c)
	c.w, c.h = w, h
	depth_ensure(g, &c.depth, w, h)
	make :: proc(g: ^gpu.Device, format: wgpu.TextureFormat, w, h: u32) -> (t: wgpu.Texture, v: wgpu.TextureView) {
		t = wgpu.DeviceCreateTexture(g.device, &{
			label = "contact", usage = {.RenderAttachment, .TextureBinding}, dimension = ._2D,
			size = {w, h, 1}, format = format, mipLevelCount = 1, sampleCount = 1,
		})
		return t, wgpu.TextureCreateView(t, nil)
	}
	c.normals, c.faces = make(g, NORMAL_FORMAT, w, h)
	for i in 0 ..< 2 do c.textures[i], c.views[i] = make(g, LOOK_FORMAT, w, h)
	for &group, i in c.groups {
		e := [4]wgpu.BindGroupEntry{
			{binding = 0, buffer = c.how, size = size_of(How)}, {binding = 1, textureView = c.depth.view}, {binding = 2, textureView = c.faces},
			{binding = 3, textureView = c.none_view if i == 0 else c.views[0]},
		}
		group = wgpu.DeviceCreateBindGroup(g.device, &{label = "contact", layout = c.bgl, entryCount = len(e), entries = &e[0]})
	}
	return true
}

@(private = "file")
contact_size_free :: proc(c: ^Contact) {
	free :: proc(t: ^wgpu.Texture, v: ^wgpu.TextureView) {
		if v^ != nil do wgpu.TextureViewRelease(v^)
		if t^ != nil {
			wgpu.TextureDestroy(t^)
			wgpu.TextureRelease(t^)
		}
		t^, v^ = nil, nil
	}
	for &b in c.groups {
		if b != nil do wgpu.BindGroupRelease(b)
		b = nil
	}
	for i in 0 ..< 2 do free(&c.textures[i], &c.views[i])
	free(&c.normals, &c.faces)
	depth_destroy(&c.depth)
	c.w, c.h = 0, 0
}

@(private)
contact_destroy :: proc(c: ^Contact) {
	contact_size_free(c)
	for kind in c.before do for p in kind do if p != nil do wgpu.RenderPipelineRelease(p)
	for p in c.passes do if p != nil do wgpu.RenderPipelineRelease(p)
	if c.pl != nil do wgpu.PipelineLayoutRelease(c.pl)
	if c.bgl != nil do wgpu.BindGroupLayoutRelease(c.bgl)
	if c.module != nil do wgpu.ShaderModuleRelease(c.module)
	gpu.release_buffer(c.how)
	if c.none_view != nil do wgpu.TextureViewRelease(c.none_view)
	if c.none != nil {
		wgpu.TextureDestroy(c.none)
		wgpu.TextureRelease(c.none)
	}
	c^ = {}
}

// For the next solid_draw. After solid_shadow, if there is one, and before the
// scene's pass begins, with the view solid_draw will have. w, h: the pixels of that
// pass, all of it. reach: how far off a thing still takes light away, in the world's
// units. strong: 1 as it is, 0 none. share: one look for so many pixels a side.
solid_contact :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, view_proj: Mat4, w, h: u32, reach: f32 = CONTACT_REACH, strong: f32 = 1, share: u32 = 2) {
	solid_ready(g, s, view_proj)
	if len(s.items) == 0 || w == 0 || h == 0 || strong <= 0 || reach <= 0 do return
	c := &s.contact
	if !contact_init(g, s) {
		fmt.eprintln("solid: no pipeline for contact (the error is printed above)")
		return
	}
	a := max(share, 1)
	size := [2]u32{(w + a - 1) / a, (h + a - 1) / a}
	if contact_size(g, c, size.x, size.y) || s.shadow.contact != c.views[1] do shadow_contact(g, &s.shadow, &s.lamp, c.views[1])

	part := [2]f32{f32(w) / f32(size.x * a), f32(h) / f32(size.y * a)}
	onto, way := contact_onto(view_proj, part), contact_way(view_proj)
	how := How{
		onto = onto, back = linalg.inverse(onto), way = way,
		how  = {reach, linalg.length([3]f32{onto[1, 0], onto[1, 1], onto[1, 2]}) * f32(size.y) / 2, 4.5 * strong, 0},
	}
	wgpu.QueueWriteBuffer(g.queue, c.how, 0, &how, size_of(How))
	s.how.contact, s.how.way = {1 / f32(a), part.x, part.y, 0}, way
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))

	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "contact things", colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{view = c.faces, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED, loadOp = .Clear, storeOp = .Store},
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = c.depth.view, depthLoadOp = .Clear, depthStoreOp = .Store, depthClearValue = 1},
	})
	for kind, which in c.before do for p, cut in kind {
		wgpu.RenderPassEncoderSetPipeline(pass, p)
		for item, i in s.items do if item.seen && casts(item) && item.cut == (cut == 1) && item.kind == (.Opaque if which == .Opaque else .Two_Sided) do solid_draw_item(s, pass, item, i)
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
	for p, i in c.passes {
		pass = wgpu.CommandEncoderBeginRenderPass(enc, &{
			label = "contact", colorAttachmentCount = 1,
			colorAttachments = &wgpu.RenderPassColorAttachment{view = c.views[i], depthSlice = wgpu.DEPTH_SLICE_UNDEFINED, loadOp = .Clear, storeOp = .Store},
		})
		wgpu.RenderPassEncoderSetPipeline(pass, p)
		wgpu.RenderPassEncoderSetBindGroup(pass, 0, c.groups[i])
		wgpu.RenderPassEncoderDraw(pass, 3, 1, 0, 0)
		wgpu.RenderPassEncoderEnd(pass)
		wgpu.RenderPassEncoderRelease(pass)
	}
}

// The same view into a picture of which the scene's is only that part, at the top
// and the left: the last looks reach a little beyond its pixels. vs_faces does it too.
@(private)
contact_onto :: proc(view_proj: Mat4, part: [2]f32) -> (m: Mat4) {
	m = view_proj
	for k in 0 ..< 4 {
		m[0, k] = part.x * (view_proj[0, k] + view_proj[3, k]) - view_proj[3, k]
		m[1, k] = part.y * (view_proj[1, k] - view_proj[3, k]) + view_proj[3, k]
	}
	return
}

// How far off a place is, along the way the camera looks, in the world's units:
// what it is to be multiplied with. With perspective that is the clip position's w,
// without it z.
@(private)
contact_way :: proc(view_proj: Mat4) -> [4]f32 {
	row :: proc(m: Mat4, r: int) -> [4]f32 {return {m[r, 0], m[r, 1], m[r, 2], m[r, 3]}}
	way := row(view_proj, 3)
	if linalg.length(way.xyz) == 0 do way = row(view_proj, 2)
	return way / max(linalg.length(way.xyz), 1e-30)
}
