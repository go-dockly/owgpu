package draw

// What a scene is drawn into before it reaches the window: a colour texture
// of the surface's format, which can be sampled and read back, and depth. And
// Smooth, for edges without steps.

import "vendor:wgpu"

import "../gpu"

DEPTH_FORMAT :: wgpu.TextureFormat.Depth32Float

Depth :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	w, h:    u32,
	samples: u32,
}

depth_ensure :: proc(g: ^gpu.Device, d: ^Depth, w, h: u32, samples: u32 = 1) {
	if d.texture != nil && d.w == w && d.h == h && d.samples == samples do return
	depth_destroy(d)
	d.w, d.h, d.samples = w, h, samples
	d.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "depth",
		usage = {.RenderAttachment, .TextureBinding},
		dimension = ._2D,
		size = {d.w, d.h, 1},
		format = DEPTH_FORMAT,
		mipLevelCount = 1,
		sampleCount = samples,
	})
	d.view = wgpu.TextureCreateView(d.texture, nil)
}

depth_destroy :: proc(d: ^Depth) {
	if d.view != nil do wgpu.TextureViewRelease(d.view)
	if d.texture != nil {
		wgpu.TextureDestroy(d.texture)
		wgpu.TextureRelease(d.texture)
	}
	d^ = {}
}

Target :: struct {
	color:      wgpu.Texture,
	color_view: wgpu.TextureView,
	depth:      Depth,
	w, h:       u32,
}

target_ensure :: proc(g: ^gpu.Device, t: ^Target, w, h: u32) {
	if t.color != nil && t.w == w && t.h == h do return
	target_destroy(t)
	t.w, t.h = w, h
	t.color = wgpu.DeviceCreateTexture(g.device, &{
		label = "target", usage = {.RenderAttachment, .TextureBinding, .CopySrc}, dimension = ._2D,
		size = {w, h, 1}, format = g.config.format, mipLevelCount = 1, sampleCount = 1,
	})
	t.color_view = wgpu.TextureCreateView(t.color, nil)
	depth_ensure(g, &t.depth, w, h)
}

target_destroy :: proc(t: ^Target) {
	depth_destroy(&t.depth)
	if t.color_view != nil do wgpu.TextureViewRelease(t.color_view)
	if t.color != nil {
		wgpu.TextureDestroy(t.color)
		wgpu.TextureRelease(t.color)
	}
	t^ = {}
}

SMOOTH_SAMPLES :: 4

// A pass with smooth edges: it looks at four places of every pixel, and as it ends
// the picture gets their averages.
//
//   s := solid_init(g, SMOOTH_SAMPLES)                         once
//   smooth_ensure(g, &m, w, h)                                 w, h: the picture's
//   begin a pass with smooth_colour(&m, picture) and smooth_depth(&m)
//
// The picture is an ordinary one, a window's or a Target's, and passes after that
// draw into it as ever. This takes 32 bytes a pixel besides.
Smooth :: struct {
	colour: wgpu.Texture,
	view:   wgpu.TextureView,
	depth:  Depth,
	w, h:   u32,
}

smooth_ensure :: proc(g: ^gpu.Device, m: ^Smooth, w, h: u32) {
	if m.colour != nil && m.w == w && m.h == h do return
	smooth_destroy(m)
	m.w, m.h = w, h
	m.colour = wgpu.DeviceCreateTexture(g.device, &{
		label = "smooth", usage = {.RenderAttachment}, dimension = ._2D,
		size = {w, h, 1}, format = g.config.format, mipLevelCount = 1, sampleCount = SMOOTH_SAMPLES,
	})
	m.view = wgpu.TextureCreateView(m.colour, nil)
	depth_ensure(g, &m.depth, w, h, SMOOTH_SAMPLES)
}

// background: what is there before; nil: what the pass before this one left in it,
// which has to have been told to keep it. keep: for such a one.
smooth_colour :: proc(m: ^Smooth, picture: wgpu.TextureView, background: Maybe([4]f64), keep := false) -> wgpu.RenderPassColorAttachment {
	b, clear_ := background.?
	return {
		view = m.view, resolveTarget = picture, depthSlice = wgpu.DEPTH_SLICE_UNDEFINED,
		loadOp = .Clear if clear_ else .Load, storeOp = .Store if keep else .Discard, clearValue = {b.r, b.g, b.b, b.a},
	}
}

smooth_depth :: proc(m: ^Smooth) -> wgpu.RenderPassDepthStencilAttachment {
	return {view = m.depth.view, depthLoadOp = .Clear, depthStoreOp = .Discard, depthClearValue = 1}
}

smooth_destroy :: proc(m: ^Smooth) {
	depth_destroy(&m.depth)
	if m.view != nil do wgpu.TextureViewRelease(m.view)
	if m.colour != nil {
		wgpu.TextureDestroy(m.colour)
		wgpu.TextureRelease(m.colour)
	}
	m^ = {}
}
