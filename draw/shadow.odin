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
// Under a veiled sky shadows have no edge, and walls more light: Sky.
//
// A capture (splats) has its own light and shadows in it. A mesh of its shape
// added as a .Stand_In is not drawn, but it shades the things, and once the
// capture is drawn over them solid_shade lays their shadows onto it:
//
//   solid_draw(g, &s, pass, view_proj, keep = true), the capture, end the pass
//   solid_shade(g, &s, enc, colour, depth)
//
// At night, or with lamps on the capture, solid_light instead: the capture is drawn
// times what that says.
//
// It needs what solid_add calls `world` to be the world: everything in one
// frame is then in the same metres, and the light comes from one side.

import "core:math"
import "core:math/linalg"

import "vendor:wgpu"

import "../gpu"

SHADOW_TEXELS :: 2048 // the map's width and height

// What the sun shines through.
Sky :: struct {
	soft:     f32, // how far a shadow's edge is spread to either side, in the world's units; 0: sharp
	veil:     f32, // 0: all of the sun's light comes from where it stands; 1: from the whole sky round it
	exposure: f32, // all that is lit comes out times this, as a camera opens up when the sun is low; 0: 1
	dim:      [3]f32, // what the night leaves of all that light, red, green and blue; 0: it is day
	lamps:    f32, // the exposure of what lamps give; 0: the same
}

// What the stand-ins stand for throws its own shadows, if one has them: a map of
// it as the sun sees it, made by whoever knows its real shape. Without a map it
// throws none, as under a closed sky.
Behind :: struct {
	map_:  wgpu.TextureView, // DEPTH_FORMAT, square; it must stay until the submit
	sun:   Mat4, // from the world onto it, depth 0 nearest the sun
	texels: u32, // a side
	texel: f32,  // how wide one is, in the world
	off:   f32,  // so far towards the sun the stand-ins look from: they are not its real shape
}

@(private)
Hidden :: enum {Two_Sided, Opaque, Stand_In}

Shadow :: struct {
	texture:   wgpu.Texture, // two maps: of the things, and of the stand-ins
	view:      wgpu.TextureView,
	maps:      [2]wgpu.TextureView,
	texels:    u32,
	behind:    wgpu.TextureView, // Behind's that is in the group, not owned; nil: none
	contact:   wgpu.TextureView, // contact.odin's, not owned
	sampler:   wgpu.Sampler, // compares, and mixes four answers
	bgl:       wgpu.BindGroupLayout,
	group:     wgpu.BindGroup,
	pl:        wgpu.PipelineLayout,
	pipelines: [2]wgpu.RenderPipeline, // [1]: cuts out what its texture does
	hidden:    [Hidden]wgpu.RenderPipeline, // depth only, as the camera sees it
	stand_in:  wgpu.RenderPipeline,
	light:     wgpu.RenderPipeline, // solid_light's
}

// What the shaders know of a whole frame.
@(private)
Frame_Params :: struct {
	sun:   Mat4,   // from the world onto the map, depth 0 nearest the sun
	texel: [4]f32, // a texel's width in the map's u and v, and in the world; w: how many of the maps there are
	how:   [4]f32, // the sky's soft; 1: the stand-ins' own are marked; its exposure, its veil
	mark:  [4]f32, // in this colour; how much nearer they count as
	things: [4]f32, // the part of the map their shadows can reach: from x and y to x and y
	own:    Mat4,   // Behind's sun
	own_how: [4]f32, // a texel's width in its u and v, and in the world; its off; 0: there is none, 1: without a map, 2: with
	eye:    [4]f32, // eye_of
	dim:    [4]f32, // the sky's; the lamps' exposure
	contact: [4]f32, // solid_contact's: looks a pixel, 0: there is none; the part of their picture that the scene's is
	way:    [4]f32, // contact_way
	lamps:  [LAMPS_MOST]Lamp_Params,
}

@(private)
shadow_init :: proc(g: ^gpu.Device, s: ^Solid, attributes: []wgpu.VertexAttribute) -> (ok: bool) {
	h := &s.shadow
	entries := [5]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, texture = {sampleType = .Depth, viewDimension = ._2DArray}},
		{binding = 1, visibility = {.Fragment}, sampler = {type = .Comparison}},
		{binding = 2, visibility = {.Fragment}, texture = {sampleType = .Depth, viewDimension = ._2D}},
		{binding = 3, visibility = {.Fragment}, texture = {sampleType = .Depth, viewDimension = ._2DArray}},
		{binding = 4, visibility = {.Fragment}, texture = {sampleType = .UnfilterableFloat, viewDimension = ._2D}},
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
	lamp_maps(g, &s.lamp, 1)
	h.contact = s.contact.none_view
	shadow_bind(g, h, &s.lamp, nil)
	return true
}

@(private)
shadow_size :: proc(g: ^gpu.Device, h: ^Shadow, texels: u32) {
	if h.texels == texels do return
	shadow_map_free(h)
	h.texels = texels
	h.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "shadow", usage = {.RenderAttachment, .TextureBinding}, dimension = ._2D,
		size = {texels, texels, 2}, format = DEPTH_FORMAT, mipLevelCount = 1, sampleCount = 1,
	})
	h.view = wgpu.TextureCreateView(h.texture, &{format = DEPTH_FORMAT, dimension = ._2DArray, mipLevelCount = 1, arrayLayerCount = 2})
	for &m, i in h.maps do m = wgpu.TextureCreateView(h.texture, &{format = DEPTH_FORMAT, dimension = ._2D, mipLevelCount = 1, baseArrayLayer = u32(i), arrayLayerCount = 1})
}

// behind: nil: none, and something else is bound that nothing asks for.
@(private)
shadow_bind :: proc(g: ^gpu.Device, h: ^Shadow, lamps: ^Lamps, behind: wgpu.TextureView) {
	if lamps.throw > 0 && lamps.texels != LAMP_TEXELS { // the first there are
		lamp_maps(g, lamps, LAMP_TEXELS)
		if h.group != nil do wgpu.BindGroupRelease(h.group)
		h.group = nil
	}
	// a map may be gone and another one be where it was, so its group is made anew
	if h.group != nil && h.behind == nil && behind == nil do return
	if h.group != nil do wgpu.BindGroupRelease(h.group)
	h.behind = behind
	e := [5]wgpu.BindGroupEntry{
		{binding = 0, textureView = h.view}, {binding = 1, sampler = h.sampler}, {binding = 2, textureView = behind if behind != nil else h.maps[1]},
		{binding = 3, textureView = lamps.view}, {binding = 4, textureView = h.contact},
	}
	h.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "shadow", layout = h.bgl, entryCount = len(e), entries = &e[0]})
}

// Another picture of contacts from now on, with all else as it is.
@(private)
shadow_contact :: proc(g: ^gpu.Device, h: ^Shadow, lamps: ^Lamps, contact: wgpu.TextureView) {
	h.contact = contact
	if h.group != nil do wgpu.BindGroupRelease(h.group)
	h.group = nil
	shadow_bind(g, h, lamps, h.behind)
}

@(private = "file")
shadow_map_free :: proc(h: ^Shadow) {
	if h.group != nil do wgpu.BindGroupRelease(h.group)
	if h.view != nil do wgpu.TextureViewRelease(h.view)
	for &m in h.maps {
		if m != nil do wgpu.TextureViewRelease(m)
		m = nil
	}
	if h.texture != nil {
		wgpu.TextureDestroy(h.texture)
		wgpu.TextureRelease(h.texture)
	}
	h.group, h.view, h.texture, h.texels, h.behind = nil, nil, nil, 0, nil
}

@(private)
shadow_destroy :: proc(h: ^Shadow) {
	shadow_map_free(h)
	for p in h.pipelines do if p != nil do wgpu.RenderPipelineRelease(p)
	for p in h.hidden do if p != nil do wgpu.RenderPipelineRelease(p)
	if h.stand_in != nil do wgpu.RenderPipelineRelease(h.stand_in)
	if h.light != nil do wgpu.RenderPipelineRelease(h.light)
	if h.pl != nil do wgpu.PipelineLayoutRelease(h.pl)
	if h.sampler != nil do wgpu.SamplerRelease(h.sampler)
	if h.bgl != nil do wgpu.BindGroupLayoutRelease(h.bgl)
	h^ = {}
}

// The shadow map of all that was added since the last solid_draw, for the next
// one. After the last solid_add and shape, before the scene's pass begins, with
// the view solid_draw will have. behind: the stand-ins' own shadows, in place of
// those of their shapes.
solid_shadow :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, view_proj: Mat4, sun: Light, sky := Sky{}, texels: u32 = SHADOW_TEXELS, behind: Maybe(Behind) = nil) {
	solid_ready(g, s, view_proj)
	exposure := sky.exposure if sky.exposure > 0 else 1
	dim := sky.dim if sky.dim != 0 else 1
	s.how.dim = {dim.r, dim.g, dim.b, sky.lamps if sky.lamps > 0 else exposure}
	fit, ok := sun_over(s, view_proj, sun.dir, texels, sky.soft)
	if !ok {
		s.how.how.z, s.how.how.w = exposure, sky.veil
		shadow_bind(g, &s.shadow, &s.lamp, nil)
		lamps_shadow(g, s, enc)
		wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))
		return
	}
	shadow_size(g, &s.shadow, texels)
	own, given := behind.?
	shadow_bind(g, &s.shadow, &s.lamp, own.map_)
	lamps_shadow(g, s, enc)
	stand_ins := false
	for item in s.items do stand_ins ||= item.kind == .Stand_In
	s.how = {
		sun = fit.sun, texel = {1 / f32(texels), 1 / f32(texels), fit.texel, 2 if stand_ins else 1},
		how = {sky.soft, 0, sky.exposure, sky.veil},
		eye = s.how.eye, dim = s.how.dim, contact = s.how.contact, way = s.how.way, lamps = s.how.lamps,
	}
	if given do s.how.own, s.how.own_how = own.sun, {1 / f32(max(own.texels, 1)), own.texel, own.off, 2 if own.map_ != nil else 1}
	from, to: [2]f32 = max(f32), min(f32)
	for item in s.items do if casts(item) && item.kind != .Stand_In {
		lo, hi := box_seen(fit.sun, item.lo, item.hi)
		from, to = linalg.min(from, lo.xy), linalg.max(to, hi.xy)
	}
	// a shadow's soft edge, and some texels for a sharp one's and for uneven ground
	edge := [2]f32{linalg.length([3]f32{fit.sun[0, 0], fit.sun[0, 1], fit.sun[0, 2]}), linalg.length([3]f32{fit.sun[1, 0], fit.sun[1, 1], fit.sun[1, 2]})} * (sky.soft + 4 * fit.texel)
	s.how.things.xy, s.how.things.zw = from - edge, to + edge
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))

	for map_ in 0 ..< (2 if stand_ins && !given else 1) {
		pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
			label = "shadow",
			depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = s.shadow.maps[map_], depthLoadOp = .Clear, depthStoreOp = .Store, depthClearValue = 1},
		})
		for cut in ([]bool{false, true}) {
			wgpu.RenderPassEncoderSetPipeline(pass, s.shadow.pipelines[1 if cut else 0])
			for item, i in s.items do if casts(item) && item.cut == cut && (item.kind == .Stand_In) == (map_ == 1) {
				lo, hi := box_seen(fit.sun, item.lo, item.hi)
				if lo.x > 1 || lo.y > 1 || hi.x < -1 || hi.y < -1 || lo.z > 1 do continue
				solid_draw_item(s, pass, item, i)
			}
		}
		wgpu.RenderPassEncoderEnd(pass)
		wgpu.RenderPassEncoderRelease(pass)
	}
}

@(private)
casts :: proc(item: Item) -> bool {return item.lit && (item.kind == .Opaque || item.kind == .Two_Sided || item.kind == .Stand_In)}

// The things' shadows onto what the stand-ins stand for, which is in `colour` by
// now, and forgets them all. A pass of its own over that; depth: any target of
// its size and of DEPTH_FORMAT, whose depths are not needed any more. In the
// same submit as solid_shadow and solid_draw (keep = true).
//
// mark: instead, the shadows the stand-ins throw on one another, times this
// colour. Where they do not lie on the capture's own, the sun is not where it
// was that day.
//
// sunk: how far a thing may be sunk into the capture, in the stand-ins' units:
// what is seen there is the capture, with the shadow on it.
solid_shade :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, colour, depth: wgpu.TextureView, mark: Maybe([3]f32) = nil, sunk: f32 = 0, keep := false) {
	defer if !keep do solid_forget(s)
	any_of :: proc(s: ^Solid, stand_in: bool) -> bool {
		for item in s.items do if casts(item) && (item.kind == .Stand_In) == stand_in do return true
		return false
	}
	if !s.ready || s.how.texel.w != 2 || !any_of(s, true) do return
	m, marked := mark.?
	if !marked && !any_of(s, false) do return
	// written before any pass of the submit runs, solid_draw's too: nothing that it
	// draws goes by these
	s.how.how.y, s.how.mark = 1 if marked else 0, {m.r, m.g, m.b, sunk}
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "shade", colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{view = colour, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED, loadOp = .Load, storeOp = .Store},
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = depth, depthLoadOp = .Clear, depthStoreOp = .Discard, depthClearValue = 1},
	})
	wgpu.RenderPassEncoderSetBindGroup(pass, 2, s.shadow.group)
	// where a thing is in front of the capture, or the capture of itself, the
	// shadow behind that is not seen
	hide(s, pass)
	wgpu.RenderPassEncoderSetPipeline(pass, s.shadow.stand_in)
	for item, i in s.items do if item.kind == .Stand_In && item.seen do solid_draw_item(s, pass, item, i)
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

// The see-through ones, smoke, flames and what glows, over a picture that others
// have drawn into since solid_draw(haze = false): before the things and what the
// stand-ins stand for, not through them. Then forgets all. A pass of its own, in
// the same submit; colour, depth, sunk: as for solid_shade.
solid_haze :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, colour, depth: wgpu.TextureView, sunk: f32 = 0) {
	defer solid_forget(s)
	any_: bool
	for item in s.items do any_ |= item.kind == .Blend
	if !s.ready || !any_ do return
	s.how.mark.w = sunk // as solid_shade and solid_light have it
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "haze", colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{view = colour, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED, loadOp = .Load, storeOp = .Store},
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = depth, depthLoadOp = .Clear, depthStoreOp = .Discard, depthClearValue = 1},
	})
	wgpu.RenderPassEncoderSetBindGroup(pass, 2, s.shadow.group)
	hide(s, pass)
	wgpu.RenderPassEncoderSetPipeline(pass, s.over)
	for item, i in s.items do if item.kind == .Blend do solid_draw_item(s, pass, item, i)
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

// The depths of the things and of the stand-ins, and nothing to see.
@(private)
hide :: proc(s: ^Solid, pass: wgpu.RenderPassEncoder) {
	for p, which in s.shadow.hidden {
		KIND := [Hidden]Solid_Kind{.Two_Sided = .Two_Sided, .Opaque = .Opaque, .Stand_In = .Stand_In}
		wgpu.RenderPassEncoderSetPipeline(pass, p)
		for item, i in s.items do if item.kind == KIND[which] && item.seen do solid_draw_item(s, pass, item, i)
	}
}

LIGHT_FORMAT :: wgpu.TextureFormat.RGBA16Float

// All the light on what the stand-ins stand for, for whoever draws it: what each
// pixel's colour is to be multiplied by, the shadows of things in it already, so
// no solid_shade comes after. After solid_shadow, before solid_draw. light: a
// target of LIGHT_FORMAT, any size, of the same view; depth: one of its size.
// sunk: as for solid_shade. Where there is no stand-in, only the night is.
solid_light :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder, light, depth: wgpu.TextureView, sunk: f32 = 0) {
	s.how.how.y, s.how.mark = 0, {1, 1, 1, sunk}
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params))
	k := s.how.dim if s.ready else 1
	for &c in k do c = math.pow(c, 1 / 2.2)
	pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
		label = "light", colorAttachmentCount = 1,
		colorAttachments = &wgpu.RenderPassColorAttachment{view = light, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED, loadOp = .Clear, storeOp = .Store, clearValue = {f64(k.r), f64(k.g), f64(k.b), 1}},
		depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = depth, depthLoadOp = .Clear, depthStoreOp = .Discard, depthClearValue = 1},
	})
	set := false
	for item, i in s.items do if item.kind == .Stand_In && item.seen {
		if !set {
			wgpu.RenderPassEncoderSetPipeline(pass, s.shadow.light)
			wgpu.RenderPassEncoderSetBindGroup(pass, 2, s.shadow.group)
		}
		set = true
		solid_draw_item(s, pass, item, i)
	}
	wgpu.RenderPassEncoderEnd(pass)
	wgpu.RenderPassEncoderRelease(pass)
}

// The pipelines of that, with the solid ones' layout.
@(private)
shade_init :: proc(g: ^gpu.Device, s: ^Solid, attributes: []wgpu.VertexAttribute) -> bool {
	attributes := attributes
	make :: proc(g: ^gpu.Device, s: ^Solid, attributes: []wgpu.VertexAttribute, place, entry: string, cull: wgpu.CullMode, shade: bool, light := false) -> wgpu.RenderPipeline {
		times := wgpu.BlendState{ // what is there, times this
			color = {operation = .Add, srcFactor = .Dst, dstFactor = .Zero},
			alpha = {operation = .Add, srcFactor = .Zero, dstFactor = .One},
		}
		return wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "shade", layout = s.pl,
			vertex = {
				module = s.module, entryPoint = place, bufferCount = 1,
				buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Solid_Vertex), attributeCount = uint(len(attributes)), attributes = raw_data(attributes)},
			},
			fragment = &{
				module = s.module, entryPoint = entry, targetCount = 1,
				targets = &wgpu.ColorTargetState{format = LIGHT_FORMAT if light else g.config.format, blend = &times if shade else nil, writeMask = wgpu.ColorWriteMaskFlags_All if shade || light else {}},
			},
			primitive = {topology = .TriangleList, frontFace = .CCW, cullMode = cull},
			depthStencil = &{
				format = DEPTH_FORMAT, depthWriteEnabled = .False if shade else .True, depthCompare = .LessEqual,
				stencilFront = {compare = .Always}, stencilBack = {compare = .Always},
			},
			multisample = {count = 1, mask = 0xFFFFFFFF},
		})
	}
	h := &s.shadow
	h.hidden = {
		.Two_Sided = make(g, s, attributes, "vs_main", "fs_hidden", .None, false),
		.Opaque    = make(g, s, attributes, "vs_main", "fs_hidden", .Back, false),
		.Stand_In  = make(g, s, attributes, "vs_stand_in", "fs_hidden", .Back, false),
	}
	h.stand_in = make(g, s, attributes, "vs_stand_in", "fs_stand_in", .Back, true)
	h.light = make(g, s, attributes, "vs_main", "fs_light", .Back, false, light = true)
	for p in h.hidden do if p == nil do return false
	return h.stand_in != nil && h.light != nil
}

// Where the map lies.
@(private)
Sun_Fit :: struct {
	sun:   Mat4,
	texel: f32, // the wider side of one, in the world
}

// Over all of a frame that is lit and seen.
@(private = "file")
sun_over :: proc(s: ^Solid, view_proj: Mat4, dir: [3]f32, texels: u32, soft: f32) -> (fit: Sun_Fit, ok: bool) {
	lo, hi: [3]f32 = max(f32), min(f32)
	for item in s.items do if item.lit && item.kind != .Lines && box_in_view(view_proj, item.lo, item.hi) {
		lo, hi = linalg.min(lo, item.lo), linalg.max(hi, item.hi)
	}
	if lo.x > hi.x do return
	fit = sun_fit(view_proj, dir, lo, hi, texels, soft) or_return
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
// not shimmer. room: as much more on every side. false: nothing of it is seen, or the sun has no direction.
@(private)
sun_fit :: proc(view_proj: Mat4, dir, lo, hi: [3]f32, texels: u32, room: f32 = 0) -> (fit: Sun_Fit, ok: bool) {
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
		wide := (to[k] - from[k] + 2 * f64(room)) * f64(texels) / f64(max(texels, 16) - 8)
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
@(private)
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
