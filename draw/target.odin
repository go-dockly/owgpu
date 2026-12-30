package draw

// What a scene is drawn into before it reaches the window: a colour texture
// of the surface's format, which can be sampled and read back, and depth.

import "vendor:wgpu"

import "../gpu"

DEPTH_FORMAT :: wgpu.TextureFormat.Depth32Float

Depth :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	w, h:    u32,
}

depth_ensure :: proc(g: ^gpu.Device, d: ^Depth, w, h: u32) {
	if d.texture != nil && d.w == w && d.h == h do return
	depth_destroy(d)
	d.w, d.h = w, h
	d.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "depth",
		usage = {.RenderAttachment, .TextureBinding},
		dimension = ._2D,
		size = {d.w, d.h, 1},
		format = DEPTH_FORMAT,
		mipLevelCount = 1,
		sampleCount = 1,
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
