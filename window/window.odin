package window

// A window, its input and its frames.
//
//   g, ok := window.open("a title", 1280, 720)
//   for window.poll() {
//       if window.pressed(.A) do ...
//       f := window.frame_begin() or_continue
//       ... passes into f.enc, the last of them onto f.view
//       window.frame_end(f)
//   }
//   window.close()
//
// One window a program, so its state is the package's.
// Positions are in points; the surface has the screen's own resolution
// (f.w x f.h pixels), so lines and text are sharp on a Retina screen.
//
// A key or button that went down and up between two frames counts as down for
// one frame: a tap on a trackpad can be shorter than a frame. And shift, ctrl
// and cmd count as down for the frame of a key or button pressed with them,
// also if they are up again by then: ctrl+S is over soon, a frame may not be.

import "base:runtime"
import "core:fmt"
import "core:strings"
import "core:time"

import "vendor:glfw"
import stbi "vendor:stb/image"
import "vendor:wgpu"

import "../gpu"

// GLFW's names and codes.
Key :: enum i32 {
	SPACE = glfw.KEY_SPACE, COMMA = glfw.KEY_COMMA, MINUS = glfw.KEY_MINUS, PERIOD = glfw.KEY_PERIOD,
	ZERO = glfw.KEY_0, ONE, TWO, THREE, FOUR, FIVE, SIX, SEVEN, EIGHT, NINE,
	EQUAL = glfw.KEY_EQUAL,
	A = glfw.KEY_A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
	LEFT_BRACKET = glfw.KEY_LEFT_BRACKET, RIGHT_BRACKET = glfw.KEY_RIGHT_BRACKET,
	ESCAPE = glfw.KEY_ESCAPE, ENTER, TAB, BACKSPACE, INSERT, DELETE, RIGHT, LEFT, DOWN, UP, PAGE_UP, PAGE_DOWN, HOME, END,
	F1 = glfw.KEY_F1,
	KP_SUBTRACT = glfw.KEY_KP_SUBTRACT, KP_ADD = glfw.KEY_KP_ADD, KP_ENTER = glfw.KEY_KP_ENTER,
	LEFT_SHIFT = glfw.KEY_LEFT_SHIFT, LEFT_CONTROL, LEFT_ALT, LEFT_SUPER,
	RIGHT_SHIFT, RIGHT_CONTROL, RIGHT_ALT, RIGHT_SUPER,
}

Button :: enum i32 {
	LEFT   = glfw.MOUSE_BUTTON_LEFT,
	RIGHT  = glfw.MOUSE_BUTTON_RIGHT,
	MIDDLE = glfw.MOUSE_BUTTON_MIDDLE,
}

Cursor :: enum {
	ARROW,
	TEXT,
	HAND,
	SIDEWAYS, // to pull an edge by
	UPDOWN,
}

Options :: struct {
	vsync:   bool,
	verbose: bool, // the device's limits, the surface's format
	hidden:  bool, // no window to see, and frames into a texture only: checks, pictures (capture)
}

KEYS :: glfw.KEY_LAST + 1

@(private)
state: struct {
	handle:    glfw.WindowHandle,
	device:    gpu.Device,
	ctx:       runtime.Context,
	opts:      Options,
	size:      [2]f32, // points
	keys:      [KEYS]Held,
	buttons:   [Button]Held,
	with:      Modifiers, // held as a key or button of this frame went down
	tapped:    [dynamic]Key,
	mouse:     [2]f32,
	moved:     [2]f32,
	wheel:     [2]f32,
	cursor:    Cursor,
	cursors:   [Cursor]glfw.CursorHandle, // made when first shown
	typed:     [dynamic]rune,
	dropped:   [dynamic]string,
	last:      time.Tick,
	dt:        f32,
	fps:       f32,
	fps_from:  time.Tick,
	fps_n:     int,
	own:       wgpu.Texture, // what a hidden window's and a captured frame is drawn into
	own_size:  [2]u32,
	capture:   string,
}

@(private)
Held :: struct {
	down, pressed, released: bool,
}

@(private)
Modifiers :: struct {
	shift, ctrl, super: bool,
}

// The window and its device; what went wrong is printed. The device is the
// package's, until close.
open :: proc(title: cstring, w, h: i32, opts := Options{vsync = true}) -> (g: ^gpu.Device, ok: bool) {
	if !glfw.Init() {
		fmt.eprintln("glfw: init failed")
		return nil, false
	}
	state.ctx, state.opts = context, opts
	glfw.WindowHint(glfw.CLIENT_API, glfw.NO_API) // wgpu owns the surface, no GL context
	if opts.hidden do glfw.WindowHint(glfw.VISIBLE, glfw.FALSE)
	state.handle = glfw.CreateWindow(w, h, title, nil, nil)
	if state.handle == nil {
		fmt.eprintln("glfw: no window")
		glfw.Terminate()
		return nil, false
	}
	glfw.SetKeyCallback(state.handle, on_key)
	glfw.SetMouseButtonCallback(state.handle, proc "c" (_: glfw.WindowHandle, button, action, mods: i32) {
		if button < 0 || button > i32(max(Button)) do return
		set(&state.buttons[Button(button)], action != glfw.RELEASE)
		if action == glfw.PRESS do pressed_with(mods)
	})
	glfw.SetScrollCallback(state.handle, proc "c" (_: glfw.WindowHandle, dx, dy: f64) {
		state.wheel += {f32(dx), f32(dy)}
	})
	glfw.SetCharCallback(state.handle, proc "c" (_: glfw.WindowHandle, r: rune) {
		context = state.ctx
		append(&state.typed, r)
	})
	glfw.SetDropCallback(state.handle, proc "c" (_: glfw.WindowHandle, count: i32, paths: [^]cstring) {
		context = state.ctx
		for p in paths[:count] do append(&state.dropped, strings.clone_from_cstring(p))
	})
	fw, fh := glfw.GetFramebufferSize(state.handle)
	device_ok: bool
	state.device, device_ok = gpu.init(state.handle, {vsync = opts.vsync, verbose = opts.verbose}, fw, fh)
	if !device_ok {
		close()
		return nil, false
	}
	state.last = time.tick_now()
	state.fps_from = state.last
	measure()
	x, y := glfw.GetCursorPos(state.handle)
	state.mouse = {f32(x), f32(y)}
	return &state.device, true
}

close :: proc() {
	drop_own()
	if state.device.instance != nil do gpu.destroy(&state.device)
	if state.handle != nil do glfw.DestroyWindow(state.handle)
	glfw.Terminate() // the cursors too
	for p in state.dropped do delete(p)
	delete(state.dropped)
	delete(state.typed)
	delete(state.tapped)
	delete(state.capture)
	state = {}
}

// The next frame's input. false once the window was asked to close.
poll :: proc() -> bool {
	for &k in state.keys do k.pressed, k.released = false, false
	for &b in state.buttons do b.pressed, b.released = false, false
	state.wheel, state.with = {}, {}
	clear(&state.typed)
	for p in state.dropped do delete(p)
	clear(&state.dropped)
	glfw.PollEvents()
	for k in state.tapped do state.keys[k].pressed = true
	clear(&state.tapped)

	measure()
	x, y := glfw.GetCursorPos(state.handle)
	at := [2]f32{f32(x), f32(y)} if !state.opts.hidden else -1 // off a window nobody sees
	state.moved = at - state.mouse
	state.mouse = at
	now := time.tick_now()
	state.dt = f32(time.duration_seconds(time.tick_diff(state.last, now)))
	state.last = now
	state.fps_n += 1
	if since := time.duration_seconds(time.tick_diff(state.fps_from, now)); since >= 0.5 {
		state.fps = f32(f64(state.fps_n) / since)
		state.fps_n, state.fps_from = 0, now
	}
	return !bool(glfw.WindowShouldClose(state.handle))
}

// The window's size, and the surface's to match: a resize, or a move to a
// screen of another scale.
@(private)
measure :: proc() {
	w, h := glfw.GetWindowSize(state.handle)
	if w > 0 && h > 0 do state.size = {f32(w), f32(h)} // minimised: as it was
	fw, fh := glfw.GetFramebufferSize(state.handle)
	c := &state.device.config
	if fw > 0 && fh > 0 && (u32(fw) != c.width || u32(fh) != c.height) do gpu.resize(&state.device, fw, fh)
}

// ---- input -----------------------------------------------------------------

@(private)
set :: proc "contextless" (h: ^Held, down: bool) {
	if down && !h.down do h.pressed = true
	if !down && h.down do h.released = true
	h.down = down
}

@(private)
on_key :: proc "c" (_: glfw.WindowHandle, key, scancode, action, mods: i32) {
	if key < 0 || key >= KEYS || action == glfw.REPEAT do return
	set(&state.keys[key], action == glfw.PRESS)
	if action == glfw.PRESS do pressed_with(mods)
}

@(private)
pressed_with :: proc "contextless" (mods: i32) {
	if mods & glfw.MOD_SHIFT != 0 do state.with.shift = true
	if mods & glfw.MOD_CONTROL != 0 do state.with.ctrl = true
	if mods & glfw.MOD_SUPER != 0 do state.with.super = true
}

pressed :: proc(k: Key) -> bool {return state.keys[k].pressed}
released :: proc(k: Key) -> bool {return state.keys[k].released}
down :: proc(k: Key) -> bool {return state.keys[k].down || state.keys[k].pressed}
shift_down :: proc() -> bool {return down(.LEFT_SHIFT) || down(.RIGHT_SHIFT) || state.with.shift}
ctrl_down :: proc() -> bool {return down(.LEFT_CONTROL) || down(.RIGHT_CONTROL) || state.with.ctrl}
// ctrl, or cmd on a Mac
cmd_down :: proc() -> bool {return ctrl_down() || super_down()}
super_down :: proc() -> bool {return down(.LEFT_SUPER) || down(.RIGHT_SUPER) || state.with.super}

// Presses a key for the next frame, as if tapped.
tap :: proc(k: Key) {append(&state.tapped, k)}

button_pressed :: proc(b: Button) -> bool {return state.buttons[b].pressed}
button_released :: proc(b: Button) -> bool {return state.buttons[b].released}
button_down :: proc(b: Button) -> bool {return state.buttons[b].down || state.buttons[b].pressed}

mouse :: proc() -> [2]f32 {return state.mouse}
mouse_delta :: proc() -> [2]f32 {return state.moved}
// x: a sideways two-finger swipe
wheel :: proc() -> [2]f32 {return state.wheel}
// this frame's characters
typed :: proc() -> []rune {return state.typed[:]}
// the files dropped on the window this frame; gone with the next poll
dropped :: proc() -> []string {return state.dropped[:]}

size :: proc() -> [2]f32 {return state.size}
// pixels a point
scale :: proc() -> f32 {return f32(state.device.config.width) / max(state.size.x, 1)}
// seconds since the last frame
dt :: proc() -> f32 {return state.dt}
fps :: proc() -> f32 {return state.fps}

// How the mouse looks over the window, until it is set again.
set_cursor :: proc(c: Cursor) {
	if c == state.cursor do return
	SHAPES := [Cursor]i32{
		.ARROW = glfw.ARROW_CURSOR, .TEXT = glfw.IBEAM_CURSOR, .HAND = glfw.HAND_CURSOR,
		.SIDEWAYS = glfw.HRESIZE_CURSOR, .UPDOWN = glfw.VRESIZE_CURSOR,
	}
	if state.cursors[c] == nil do state.cursors[c] = glfw.CreateStandardCursor(SHAPES[c])
	glfw.SetCursor(state.handle, state.cursors[c])
	state.cursor = c
}

set_clipboard :: proc(text: string) {
	glfw.SetClipboardString(state.handle, strings.clone_to_cstring(text, context.temp_allocator))
}

// the clipboard's own memory, good until it changes
clipboard :: proc() -> string {return glfw.GetClipboardString(state.handle)}

// ---- frames ----------------------------------------------------------------

Frame :: struct {
	enc:     wgpu.CommandEncoder,
	view:    wgpu.TextureView, // the window's picture, in the surface's format
	w, h:    u32,              // its pixels
	texture: wgpu.Texture,
	own:     bool, // not the surface's
}

// false: nothing to draw on (the window is hidden or was just resized);
// go on with the next poll.
frame_begin :: proc() -> (f: Frame, ok: bool) {
	g := &state.device
	if state.opts.hidden || state.capture != "" {
		f.texture = own_texture()
		f.w, f.h = state.own_size.x, state.own_size.y
		f.own = true
	} else {
		st := wgpu.SurfaceGetCurrentTexture(g.surface)
		switch st.status {
		case .SuccessOptimal, .SuccessSuboptimal:
		case .Timeout, .Outdated, .Lost: // the surface changed under us: skip this frame
			if st.texture != nil do wgpu.TextureRelease(st.texture)
			gpu.resize(g, i32(g.config.width), i32(g.config.height))
			return
		case .Occluded: // nothing paces the loop now
			time.sleep(10 * time.Millisecond)
			return
		case .Error:
			fmt.panicf("wgpu: could not get the surface texture: %v", st.status)
		}
		f.texture = st.texture
		f.w, f.h = g.config.width, g.config.height
	}
	f.view = wgpu.TextureCreateView(f.texture, nil)
	f.enc = wgpu.DeviceCreateCommandEncoder(g.device, nil)
	return f, true
}

// Submits the frame and shows it, or writes the picture asked for: false, and
// printed, if that could not be written.
frame_end :: proc(f: Frame) -> bool {
	g := &state.device
	gpu.submit_wait(g, f.enc)
	wgpu.TextureViewRelease(f.view)
	if !f.own {
		wgpu.SurfacePresent(g.surface)
		wgpu.TextureRelease(f.texture)
		return true
	}
	if state.capture == "" do return true
	defer {
		delete(state.capture)
		state.capture = ""
	}
	pixels, ok := gpu.read_texture(g, f.texture, f.w, f.h)
	defer delete(pixels)
	path := strings.clone_to_cstring(state.capture, context.temp_allocator)
	if !ok || stbi.write_png(path, i32(f.w), i32(f.h), 4, raw_data(pixels), i32(f.w) * 4) == 0 {
		fmt.eprintfln("picture: cannot write %s", state.capture)
		return false
	}
	return true
}

// The next frame goes into this .png instead of the window.
capture :: proc(path: string) {
	delete(state.capture)
	state.capture = strings.clone(path)
}

@(private)
own_texture :: proc() -> wgpu.Texture {
	g := &state.device
	want := [2]u32{g.config.width, g.config.height}
	if state.own != nil && state.own_size == want do return state.own
	drop_own()
	state.own = wgpu.DeviceCreateTexture(g.device, &{
		label = "picture", usage = {.RenderAttachment, .CopySrc}, dimension = ._2D,
		size = {want.x, want.y, 1}, format = g.config.format, mipLevelCount = 1, sampleCount = 1,
	})
	state.own_size = want
	return state.own
}

@(private)
drop_own :: proc() {
	if state.own == nil do return
	wgpu.TextureDestroy(state.own)
	wgpu.TextureRelease(state.own)
	state.own = nil
}
