package draw

// Drawing on the frame in points: rectangles, lines, pictures and text, for a
// program without a toolkit whose draw data goes into a Mesh as it is. A Mesh
// is what these become too.
//
// Text is JetBrains Mono, rasterised at the size it has on the screen, once a
// size. A letter starts on a whole pixel and is as wide as whole half points,
// so columns line up and nothing is blurred.

import "core:fmt"
import "core:math"
import "core:math/linalg"

import tt "vendor:stb/truetype"
import "vendor:wgpu"

import "../gpu"

CANVAS_TTF :: #load("../assets/fonts/JetBrainsMono-Regular.ttf") // OFL, assets/fonts/OFL.txt

// The characters there are, beside ASCII and Latin's letters with their marks
// (U+00A0 to U+017F: names of places and files, as Henryków). Another one
// prints as '?'.
CANVAS_RUNES :: "–—…→←↑↓≈"

@(private = "file")
Font :: struct {
	size:    f32, // points
	texture: u64,
	side:    f32, // the texture's, texels
	ascent:  f32, // pixels
	advance: f32, // points; the font is monospaced
	glyphs:  map[rune]tt.packedchar,
}

Canvas :: struct {
	using mesh: Mesh,
	g:          ^gpu.Device,
	white:      u64,
	fonts:      [dynamic]Font,
	size:       [2]f32, // points
	scale:      f32,    // pixels a point
	clip:       [4]f32, // left, top, right, bottom
}

canvas_init :: proc(g: ^gpu.Device) -> (c: Canvas, ok: bool) {
	c.mesh = mesh_init(g) or_return
	c.g = g
	c.white = mesh_texture(g, &c.mesh, 1, 1, {255, 255, 255, 255})
	return c, true
}

canvas_destroy :: proc(c: ^Canvas) {
	for f in c.fonts do delete(f.glyphs)
	delete(c.fonts)
	mesh_destroy(&c.mesh)
	c^ = {}
}

// An empty canvas for the next frame: the window's size in points, and pixels
// a point.
canvas_begin :: proc(c: ^Canvas, size: [2]f32, scale: f32) {
	mesh_clear(&c.mesh)
	if scale != c.scale { // another screen: its own letters
		for f in c.fonts {
			delete(f.glyphs)
			mesh_texture_free(&c.mesh, f.texture)
		}
		clear(&c.fonts)
	}
	c.size, c.scale = size, scale
	canvas_unclip(c)
}

// Over what the target holds.
canvas_draw :: proc(c: ^Canvas, enc: wgpu.CommandEncoder, target: wgpu.TextureView, w, h: u32) {
	mesh_draw(c.g, &c.mesh, enc, target, w, h, c.size)
}

// Only inside this from here on.
canvas_clip :: proc(c: ^Canvas, x, y, w, h: f32) {
	c.clip = {x, y, x + w, y + h}
}

canvas_unclip :: proc(c: ^Canvas) {
	c.clip = {0, 0, c.size.x, c.size.y}
}

// A quad: corners in turn, and their places in a texture (0 to 1).
@(private = "file")
quad :: proc(c: ^Canvas, texture: u64, p, uv: [4][2]f32, colour: [4]u8) {
	n := len(c.parts)
	if n == 0 || c.parts[n - 1].texture != texture || c.parts[n - 1].clip != c.clip {
		append(&c.parts, Mesh_Part{texture = texture, clip = c.clip, first = u32(len(c.indices))})
		n += 1
	}
	base := u32(len(c.vertices))
	for k in 0 ..< 4 do append(&c.vertices, Mesh_Vertex{p[k], uv[k], colour})
	append(&c.indices, base, base + 1, base + 2, base, base + 2, base + 3)
	c.parts[n - 1].count += 6
}

canvas_rect :: proc(c: ^Canvas, x, y, w, h: f32, colour: [4]u8) {
	quad(c, c.white, {{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}}, 0.5, colour)
}

canvas_line :: proc(c: ^Canvas, a, b: [2]f32, thick: f32, colour: [4]u8) {
	d := b - a
	l := linalg.length(d)
	if !(l > 0) do return
	n := [2]f32{-d.y, d.x} * (thick * 0.5 / l)
	quad(c, c.white, {a - n, b - n, b + n, a + n}, 0.5, colour)
}

// Part (left, top, right, bottom; 0 to 1) of a texture of the mesh's.
canvas_image :: proc(c: ^Canvas, texture: u64, part: [4]f32, x, y, w, h: f32, colour := [4]u8{255, 255, 255, 255}) {
	quad(c, texture, {{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}}, {{part[0], part[1]}, {part[2], part[1]}, {part[2], part[3]}, {part[0], part[3]}}, colour)
}

// size: the height of a line, points; (x, y) its top left.
canvas_text :: proc(c: ^Canvas, text: string, x, y, size: f32, colour: [4]u8) {
	f := font_of(c, size)
	if f == nil do return
	px :: proc(v, scale: f32) -> f32 {return math.floor(v * scale + 0.5)}
	left, base := x, px(y, c.scale) + px(f.ascent, 1)
	for r in text {
		g, has := f.glyphs[r]
		if !has do g = f.glyphs['?']
		if g.x1 > g.x0 && g.y1 > g.y0 {
			ax, ay := px(left, c.scale) + px(g.xoff, 1), base + px(g.yoff, 1)
			w, h := f32(g.x1 - g.x0), f32(g.y1 - g.y0)
			canvas_image(c, f.texture, {f32(g.x0), f32(g.y0), f32(g.x1), f32(g.y1)} / f.side, ax / c.scale, ay / c.scale, w / c.scale, h / c.scale, colour)
		}
		left += f.advance
	}
}

// How wide a text is, points.
canvas_measure :: proc(c: ^Canvas, text: string, size: f32) -> f32 {
	f := font_of(c, size)
	if f == nil do return 0
	n := 0
	for _ in text do n += 1
	return f32(n) * f.advance
}

// The font at a size, rasterised the first time. The pointer is good until
// another size is made.
@(private = "file")
font_of :: proc(c: ^Canvas, size: f32) -> ^Font {
	for &f in c.fonts do if f.size == size do return &f
	if c.scale <= 0 do return nil // before the first canvas_begin
	ttf := CANVAS_TTF
	info: tt.fontinfo
	if !tt.InitFont(&info, raw_data(ttf), 0) do return nil
	pixels := size * c.scale
	k := tt.ScaleForPixelHeight(&info, pixels)
	ascent, descent, gap, advance, bearing: i32
	tt.GetFontVMetrics(&info, &ascent, &descent, &gap)
	tt.GetCodepointHMetrics(&info, 'M', &advance, &bearing)

	runes := make([dynamic]rune, context.temp_allocator)
	for r in 32 ..= 126 do append(&runes, rune(r))
	for r in 0xa0 ..= 0x17f do append(&runes, rune(r))
	for r in CANVAS_RUNES do append(&runes, r)
	packed := make([]tt.packedchar, len(runes), context.temp_allocator)
	for side := i32(128); side <= 4096; side *= 2 {
		alpha := make([]u8, side * side)
		defer delete(alpha)
		pc: tt.pack_context
		if !tt.PackBegin(&pc, raw_data(alpha), side, side, 0, 1, nil) do return nil
		range := tt.pack_range{font_size = pixels, array_of_unicode_codepoints = raw_data(runes), num_chars = i32(len(runes)), chardata_for_range = raw_data(packed)}
		fits := tt.PackFontRanges(&pc, raw_data(ttf), 0, &range, 1)
		tt.PackEnd(&pc)
		if !fits do continue
		texels := make([][4]u8, side * side)
		defer delete(texels)
		for a, i in alpha do texels[i] = {255, 255, 255, a}
		f := Font{size = size, side = f32(side), ascent = f32(ascent) * k}
		f.advance = math.floor(f32(advance) * tt.ScaleForPixelHeight(&info, 2 * size)) / 2
		f.texture = mesh_texture(c.g, &c.mesh, u32(side), u32(side), ([^]u8)(raw_data(texels))[:len(texels) * 4])
		for r, i in runes do f.glyphs[r] = packed[i]
		append(&c.fonts, f)
		return &c.fonts[len(c.fonts) - 1]
	}
	fmt.eprintfln("canvas: letters of %g points do not fit a texture", size)
	return nil
}
