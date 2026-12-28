package window

import "core:testing"

import "vendor:glfw"

// What GLFW says of ctrl+E, all of it between two frames or some of it.
@(test)
a_short_shortcut :: proc(t: ^testing.T) {
	next_frame :: proc() {
		for &k in state.keys do k.pressed, k.released = false, false
		state.with = {}
	}
	key :: proc(k: Key, action, mods: i32) {on_key(nil, i32(k), 0, action, mods)}
	defer state = {}

	// ctrl went down a frame ago, and is up before anybody looked
	key(.LEFT_CONTROL, glfw.PRESS, 0)
	next_frame()
	key(.E, glfw.PRESS, glfw.MOD_CONTROL)
	key(.E, glfw.RELEASE, glfw.MOD_CONTROL)
	key(.LEFT_CONTROL, glfw.RELEASE, glfw.MOD_CONTROL)
	testing.expect(t, pressed(.E) && ctrl_down() && cmd_down(), "it was ctrl+E")
	testing.expect(t, !shift_down() && !super_down())

	// and it is over with the frame: an E now is an E
	next_frame()
	testing.expect(t, !pressed(.E) && !ctrl_down())
	key(.E, glfw.PRESS, 0)
	testing.expect(t, pressed(.E) && !cmd_down())
}
