package imgui_layer

// Dear ImGui under a program on owgpu's window:
//
//   ui, ok := imgui.init(g)
//   for window.poll() {
//       imgui.begin(&ui)
//       if im.Begin("Things") { ... }
//       im.End()
//       if !imgui.has_mouse() do ... // the scene's
//       imgui.end(&ui, g)
//       f := window.frame_begin() or_continue
//       ... the scene's passes
//       imgui.draw_over(&ui, g, f)
//       window.frame_end(f)
//   }
//   imgui.destroy(&ui)
//
// F1 is not taken: a program that hides its panels makes none, and draws on.

import "base:runtime"
import "core:strings"

import "../draw"
import "../gpu"
import "../window"
import im "lib"

TEXT :: 15 // points, unless the program sets Style.FontSizeBase

Ui :: struct {
	ctx:  ^im.Context,
	mesh: draw.Mesh,
}

// Dark, a little see-through, in JetBrains Mono; im.GetStyle() and more fonts are the
// program's to change after it.
init :: proc(g: ^gpu.Device) -> (ui: Ui, ok: bool) {
	ui.mesh = draw.mesh_init(g) or_return
	ui.ctx = context_make() or_return
	platform := im.GetPlatformIO()
	platform.PlatformGetClipboardTextFn = proc "c" (_: ^im.Context) -> cstring {
		context = runtime.default_context()
		return strings.clone_to_cstring(window.clipboard(), context.temp_allocator)
	}
	platform.PlatformSetClipboardTextFn = proc "c" (_: ^im.Context, text: cstring) {
		context = runtime.default_context()
		window.set_clipboard(string(text))
	}
	c := im.FontConfig{RasterizerMultiply = 1, RasterizerDensity = 1, GlyphMaxAdvanceX = max(f32), ExtraSizeScale = 1}
	im.FontAtlas_AddFontFromMemoryTTF(im.GetIO().Fonts, raw_data(draw.CANVAS_TTF), i32(len(draw.CANVAS_TTF)), TEXT, &c) // the font stays where it is
	style(im.GetStyle())
	return ui, true
}

destroy :: proc(ui: ^Ui) {
	context_destroy(ui.ctx, &ui.mesh)
	draw.mesh_destroy(&ui.mesh)
	ui^ = {}
}

// The window's input to ImGui, and a frame to put widgets in.
begin :: proc(ui: ^Ui) {
	im.SetCurrentContext(ui.ctx)
	size, scale := window.size(), window.scale()
	io := im.GetIO()
	io.DisplaySize = {size.x, size.y}
	io.DisplayFramebufferScale = {scale, scale} // text is rasterised at the screen's own resolution
	io.DeltaTime = max(window.dt(), 1e-4)
	input(io)
	im.NewFrame()
}

// What was put in it, as triangles for draw_over, and the mouse as ImGui wants it to look.
end :: proc(ui: ^Ui, g: ^gpu.Device) {
	im.Render()
	mesh_fill(g, &ui.mesh, im.GetDrawData())
	#partial switch im.GetMouseCursor() {
	case .TextInput: window.set_cursor(.TEXT)
	case .Hand:      window.set_cursor(.HAND)
	case .ResizeEW:  window.set_cursor(.SIDEWAYS)
	case .ResizeNS:  window.set_cursor(.UPDOWN)
	case:            window.set_cursor(.ARROW)
	}
}

// Over what the frame holds already.
draw_over :: proc(ui: ^Ui, g: ^gpu.Device, f: window.Frame) {
	draw.mesh_draw(g, &ui.mesh, f.enc, f.view, f.w, f.h, window.size())
}

// The mouse is on a panel, or dragging what began on one: not the scene's.
has_mouse :: proc() -> bool {
	return im.GetIO().WantCaptureMouse
}

// Someone types: the keys are the field's, ESC among them.
has_keyboard :: proc() -> bool {
	return im.GetIO().WantTextInput
}

@(private)
input :: proc(io: ^im.IO) {
	// ImGuiMod_Ctrl, _Shift, _Alt, _Super; before the keys they go with
	alt := window.down(.LEFT_ALT) || window.down(.RIGHT_ALT)
	super := window.down(.LEFT_SUPER) || window.down(.RIGHT_SUPER)
	for on, i in ([]bool{window.ctrl_down(), window.shift_down(), alt, super}) do im.IO_AddKeyEvent(io, im.Key(i32(4096) << u32(i)), on)
	for k in window.Key {
		if window.pressed(k) do im.IO_AddKeyEvent(io, key_of(k), true)
		if window.released(k) do im.IO_AddKeyEvent(io, key_of(k), false)
	}
	for r in window.typed() do im.IO_AddInputCharacter(io, u32(r))

	at, wheel := window.mouse(), window.wheel()
	im.IO_AddMousePosEvent(io, at.x, at.y)
	for b, i in ([]window.Button{.LEFT, .RIGHT, .MIDDLE}) { // ImGui's order
		if window.button_pressed(b) do im.IO_AddMouseButtonEvent(io, i32(i), true)
		if window.button_released(b) do im.IO_AddMouseButtonEvent(io, i32(i), false)
	}
	if wheel != 0 do im.IO_AddMouseWheelEvent(io, wheel.x, wheel.y)
}

@(private)
key_of :: proc(k: window.Key) -> im.Key {
	switch k {
	case .A ..= .Z:       return im.Key(i32(im.Key.A) + i32(k - .A))
	case .ZERO ..= .NINE: return im.Key(i32(im.Key._0) + i32(k - .ZERO))
	case .SPACE:          return .Space
	case .COMMA:          return .Comma
	case .MINUS:          return .Minus
	case .PERIOD:         return .Period
	case .EQUAL:          return .Equal
	case .LEFT_BRACKET:   return .LeftBracket
	case .RIGHT_BRACKET:  return .RightBracket
	case .ESCAPE:         return .Escape
	case .ENTER:          return .Enter
	case .TAB:            return .Tab
	case .BACKSPACE:      return .Backspace
	case .INSERT:         return .Insert
	case .DELETE:         return .Delete
	case .RIGHT:          return .RightArrow
	case .LEFT:           return .LeftArrow
	case .DOWN:           return .DownArrow
	case .UP:             return .UpArrow
	case .PAGE_UP:        return .PageUp
	case .PAGE_DOWN:      return .PageDown
	case .HOME:           return .Home
	case .END:            return .End
	case .F1:             return .F1
	case .KP_SUBTRACT:    return .KeypadSubtract
	case .KP_ADD:         return .KeypadAdd
	case .KP_ENTER:       return .KeypadEnter
	case .LEFT_SHIFT:     return .LeftShift
	case .LEFT_CONTROL:   return .LeftCtrl
	case .LEFT_ALT:       return .LeftAlt
	case .LEFT_SUPER:     return .LeftSuper
	case .RIGHT_SHIFT:    return .RightShift
	case .RIGHT_CONTROL:  return .RightCtrl
	case .RIGHT_ALT:      return .RightAlt
	case .RIGHT_SUPER:    return .RightSuper
	}
	return .None
}

style :: proc(s: ^im.Style) {
	im.StyleColorsDark(s)
	s.FontSizeBase = TEXT
	s.WindowPadding, s.FramePadding, s.CellPadding = {8, 8}, {6, 3}, {4, 2}
	s.ItemSpacing, s.ItemInnerSpacing = {6, 4}, {6, 4}
	s.IndentSpacing = 14
	s.ScrollbarSize, s.GrabMinSize = 11, 10
	s.FrameBorderSize = 1 // or an empty checkbox is hard to see on the dark
	s.WindowRounding, s.ChildRounding, s.PopupRounding = 4, 3, 4
	s.FrameRounding, s.GrabRounding, s.ScrollbarRounding, s.SelectableRounding = 3, 3, 3, 3
	set :: proc(s: ^im.Style, c: [4]u8, which: ..im.Col) {
		for w in which do s.Colors[int(w)] = {f32(c.r) / 255, f32(c.g) / 255, f32(c.b) / 255, f32(c.a) / 255}
	}
	set(s, {222, 224, 228, 255}, .Text)
	set(s, {150, 154, 165, 255}, .TextDisabled)
	set(s, {26, 27, 32, 225}, .WindowBg)
	set(s, {30, 32, 38, 250}, .PopupBg)
	set(s, {58, 62, 74, 255}, .Border)
	set(s, {38, 41, 50, 245}, .TitleBg, .TitleBgActive, .TitleBgCollapsed)
	set(s, {36, 38, 46, 255}, .FrameBg, .ScrollbarBg)
	set(s, {44, 47, 57, 255}, .FrameBgHovered)
	set(s, {50, 54, 66, 255}, .FrameBgActive, .CheckboxSelectedBg)
	set(s, {52, 56, 68, 255}, .Button, .Header)
	set(s, {70, 76, 94, 255}, .ButtonHovered, .HeaderHovered, .ScrollbarGrab)
	set(s, {92, 100, 124, 255}, .ButtonActive, .HeaderActive, .SliderGrab, .ScrollbarGrabHovered, .ScrollbarGrabActive)
	set(s, {120, 132, 166, 255}, .SliderGrabActive)
	set(s, {150, 175, 230, 255}, .CheckMark, .InputTextCursor)
	set(s, {90, 110, 150, 255}, .TextSelectedBg)
	set(s, {52, 56, 68, 255}, .TableHeaderBg, .TableBorderLight, .TableBorderStrong, .Separator)
}
