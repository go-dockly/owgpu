package imgui_layer

import "core:testing"

import "../window"
import im "lib"

@(test)
every_key_has_its_own :: proc(t: ^testing.T) {
	seen: map[im.Key]window.Key
	defer delete(seen)
	for k in window.Key {
		to := key_of(k)
		testing.expectf(t, to != .None, "%v is nothing to ImGui", k)
		testing.expectf(t, to not_in seen, "%v and %v are both %v", k, seen[to], to)
		seen[to] = k
	}
	testing.expect_value(t, key_of(.Z), im.Key.Z)
	testing.expect_value(t, key_of(.NINE), im.Key._9)
}

// The library is the one the bindings are for, and takes a frame without a window or a GPU.
@(test)
library_and_bindings_agree :: proc(t: ^testing.T) {
	ctx, ok := context_make()
	if !testing.expect(t, ok) do return
	defer im.DestroyContext(ctx)
	io := im.GetIO()
	io.DisplaySize, io.DeltaTime = {640, 480}, 1.0 / 60
	style(im.GetStyle())
	im.NewFrame()
	im.SetNextWindowSize({200, 100}) // one that fits itself is hidden for its first frame
	if im.Begin("w") do im.Button("b")
	im.End()
	im.Render()
	testing.expect(t, im.GetDrawData().TotalVtxCount > 0, "nothing was drawn")
}
