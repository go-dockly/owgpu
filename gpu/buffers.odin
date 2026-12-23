package gpu

// Small helpers every pass uses: submit, map and read back, release, and
// the 2D dispatch that folds past 65,535 workgroups.

import "vendor:wgpu"

submit_wait :: proc(g: ^Device, enc: wgpu.CommandEncoder, wait := false) {
	c := wgpu.CommandEncoderFinish(enc, nil)
	wgpu.QueueSubmit(g.queue, {c})
	wgpu.CommandBufferRelease(c)
	wgpu.CommandEncoderRelease(enc)
	if wait do wgpu.DevicePoll(g.device, true)
}

// Maps a readback buffer and waits; false if it failed.
map_wait :: proc(g: ^Device, rb: wgpu.Buffer, size: u64) -> bool {
	mapped := false
	wgpu.BufferMapAsync(rb, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = proc "c" (status: wgpu.MapAsyncStatus, message: string, ud1, ud2: rawptr) {
		(^bool)(ud1)^ = status == .Success
	}, userdata1 = &mapped})
	wgpu.DevicePoll(g.device, true)
	wgpu.InstanceProcessEvents(g.instance)
	return mapped
}

// the first len(into) rows of a buffer, read back
read_rows :: proc(g: ^Device, b: wgpu.Buffer, into: $T/[]$E) -> bool {
	size := u64(len(into) * size_of(E))
	if size == 0 do return true
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "rows readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, b, 0, rb, 0, size)
	submit_wait(g, enc)
	if !map_wait(g, rb, size) do return false
	copy(into, wgpu.BufferGetConstMappedRangeSlice(rb, 0, uint(len(into)), E))
	wgpu.BufferUnmap(rb)
	return true
}

// A texture of the surface's format (8 bits a channel), read back as RGBA rows
// from the top. It needs the usage CopySrc.
read_texture :: proc(g: ^Device, t: wgpu.Texture, w, h: u32, allocator := context.allocator) -> (pixels: [][4]u8, ok: bool) {
	stride := (w * 4 + 255) &~ 255 // a copy's rows start at multiples of 256
	size := u64(stride) * u64(h)
	if size == 0 do return nil, false
	rb := wgpu.DeviceCreateBuffer(g.device, &{label = "texture readback", usage = {.MapRead, .CopyDst}, size = size})
	defer release_buffer(rb)
	enc := wgpu.DeviceCreateCommandEncoder(g.device, nil)
	wgpu.CommandEncoderCopyTextureToBuffer(enc, &{texture = t}, &{buffer = rb, layout = {bytesPerRow = stride, rowsPerImage = h}}, &{w, h, 1})
	submit_wait(g, enc)
	if !map_wait(g, rb, size) do return nil, false
	defer wgpu.BufferUnmap(rb)
	bytes := wgpu.BufferGetConstMappedRange(rb, 0, uint(size))
	pixels = make([][4]u8, w * h, allocator)
	for y in 0 ..< h do copy(pixels[y * w:][:w], ([^][4]u8)(&bytes[y * stride])[:w])
	if g.config.format == .BGRA8Unorm || g.config.format == .BGRA8UnormSrgb do for &p in pixels do p = p.bgra
	return pixels, true
}

release_buffer :: proc(b: wgpu.Buffer) {
	if b == nil do return
	wgpu.BufferDestroy(b)
	wgpu.BufferRelease(b)
}

// Workgroups for n threads, folded into y past the 65,535 a dimension allows.
dispatch_2d :: proc(n: u32, wg: u32) -> (x, y: u32) {
	groups := (n + wg - 1) / wg
	x = min(groups, 65535)
	y = (groups + x - 1) / x if x > 0 else 0
	return
}
