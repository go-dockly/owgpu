package draw

// Light from a place in the scene: a fire, a blast, a shot. It falls on what is
// lit (not FLAT), besides the sun, less the farther off, and only on what faces
// it. What stands in the way of the strongest throws a shadow.
//
//   lamp_add(&s, {at = .., light = {3, 1.5, 0.5}, wide = 0.5, reach = 12, throws = true})
//
// any time before solid_shadow, or without that before solid_draw; it lasts for
// this frame. Shadows need solid_shadow, as the sun's do: a map to each of six
// sides, into which everything within reach is drawn once more. What stands
// there still, as a street with its lamps, has its maps kept: they are drawn anew
// only once something within reach is another or somewhere else.

import "core:hash"
import "core:math"
import "core:math/linalg"
import "core:mem"
import "core:slice"

import "vendor:wgpu"

import "../gpu"

LAMPS_MOST :: 128 // that light a frame: the strongest
LAMPS_THROW :: 16 // of which so many throw shadows
LAMP_TEXELS :: 384 // the width of a map to one side

Lamp :: struct {
	at:     [3]f32,
	light:  [3]f32, // red, green and blue at the flame, as light: 1 is what the sun and the sky give together at noon
	wide:   f32,    // half as wide as what shines. So far off it is half as bright, and nothing nearer than that throws a shadow, or a flame would be in its own wick's
	reach:  f32,    // so far off there is none of it left
	throws: bool,   // a shadow, if it is one of the strongest
	way:    [3]f32, // where it shines to, of length 1, as from under a shade or out of a window; 0: all round
	edge:   f32,    // and how far to the side: the cosine from that way at which its light begins. It is whole at 0.5 more
}

@(private)
LAMP_WGSL :: `
struct Lamp {
	at: vec4<f32>,    // and its reach
	light: vec4<f32>, // and how wide it is
	how: vec4<f32>,   // the first of its six maps, or below 0; the nearest that is in them; the edge
	way: vec4<f32>,   // where it shines to, w 0: all round
}

// How far a map to one side reaches in depth, for what is m off along that way.
fn lamp_depth(m: f32, near: f32, far: f32) -> f32 { return far * (m - near) / (m * (far - near)); }

// What is seen of a lamp from so far off it. The maps are to the sides of a cube
// round it (lamp_side): the widest of the three ways says which.
fn lamp_past(l: Lamp, off: vec3<f32>) -> f32 {
	let a = abs(off);
	var axis = 0u;
	if (a.y > a.x) { axis = 1u; }
	if (a.z > max(a.x, a.y)) { axis = 2u; }
	let m = a[axis];
	if (m <= l.how.y) { return 1.0; }
	let p = vec2<f32>(off[(axis + 1u) % 3u], off[(axis + 2u) % 3u]) / m;
	let map = i32(l.how.x) + i32(axis) * 2 + select(0, 1, off[axis] < 0.0);
	return textureSampleCompareLevel(lamp_shadows, nearer, vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5), map, lamp_depth(m, l.how.y, l.at.w));
}

// The share of a lamp that gets to a place whose surface looks along n, c of it
// towards the lamp, which is along to. A flame is no point: looks from all over
// it, so an edge is the softer the farther off what throws it is.
const LAMP_LOOKS = 16;
fn lamp_seen(l: Lamp, at: vec3<f32>, n: vec3<f32>, to: vec3<f32>, far: f32, c: f32) -> f32 {
	if (l.how.x < 0.0) { return 1.0; }
	let texel = far * 2.0 / f32(textureDimensions(lamp_shadows).x);
	let from_ = at + n * (0.5 + 2.5 * sqrt(max(1.0 - c * c, 0.0))) * texel - l.at.xyz;
	let right = normalize(cross(to, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(to.y) > 0.9)));
	let up = cross(to, right);
	var sum = 0.0;
	for (var i = 0; i < LAMP_LOOKS; i++) {
		let a = f32(i) * 2.3999632;
		let part = (right * cos(a) + up * sin(a)) * sqrt((f32(i) + 0.5) / f32(LAMP_LOOKS)) * l.light.w * 0.35;
		// seen from beside its middle: as if all stood that much to the other side,
		// in the measure of how near the surface that is. Slid along the light onto
		// the surface, or one that is lit aslant would shade itself
		sum += lamp_past(l, from_ - (part - to * dot(n, part) / max(c, 0.15)) * min(far / l.at.w, 1.0));
	}
	return sum / f32(LAMP_LOOKS);
}

// How much of a lamp is left so far off it, who sees it along to.
fn lamp_left(l: Lamp, far: f32, to: vec3<f32>) -> f32 {
	var end = max(1.0 - pow(far / l.at.w, 4.0), 0.0);
	if (l.way.w > 0.0) { end *= sqrt(smoothstep(l.how.z, l.how.z + 0.5, -dot(to, l.way.xyz))); }
	return end * end * l.light.w * l.light.w / (l.light.w * l.light.w + far * far);
}
`
#assert(LAMPS_MOST == 128) // a bit each, and in Frame

@(private)
Lamp_Params :: struct {
	at:    [4]f32,
	light: [4]f32,
	how:   [4]f32,
	way:   [4]f32,
}

@(private)
Lamps :: struct {
	texture: wgpu.Texture, // six maps for each that throws
	view:    wgpu.TextureView,
	maps:    [LAMPS_THROW * 6]wgpu.TextureView,
	sides:   wgpu.Buffer, // Frame_Params as each of the maps has it
	groups:  [LAMPS_THROW * 6]wgpu.BindGroup, // the items, and those
	texels:  u32,
	many:    int, // in this frame
	throw:   int, // the first so many of them
	keeps:   [LAMPS_THROW]u64, // what is in each six maps, as a number (lamp_scene); 0: nothing
	drawn:   int, // of how many they were drawn anew, for tests
}

@(private)
LAMP_STRIDE :: (size_of(Frame_Params) + 255) / 256 * 256

lamp_add :: proc(s: ^Shapes, l: Lamp) {
	if l.reach > 0 && l.wide > 0 && max(l.light.r, l.light.g, l.light.b) > 0.002 do append(&s.lamps, l)
}

// This frame's, the strongest first, into what the shaders get; and which items
// each reaches. Of shadows solid_shadow has to know.
@(private)
lamps_ready :: proc(s: ^Solid, view_proj: Mat4) {
	h := &s.lamp
	h.many, h.throw = 0, 0
	strength :: proc(l: Lamp) -> f32 {return max(l.light.r, l.light.g, l.light.b) * l.wide * l.wide * (1 if l.throws else 0.01)}
	slice.sort_by(s.lamps[:], proc(a, b: Lamp) -> bool {return strength(a) > strength(b)})
	for l in s.lamps {
		if h.many == LAMPS_MOST do break
		if !box_in_view(view_proj, l.at - l.reach, l.at + l.reach) do continue
		s.how.lamps[h.many] = {{l.at.x, l.at.y, l.at.z, l.reach}, {l.light.r, l.light.g, l.light.b, l.wide}, {-1, min(l.wide, 0.5 * l.reach), l.edge, 0}, {l.way.x, l.way.y, l.way.z, 1 if l.way != 0 else 0}}
		if l.throws && h.throw == h.many && h.throw < LAMPS_THROW do h.throw += 1
		h.many += 1
	}
	if h.many == 0 do return
	for item, i in s.items do if item.lit || item.haze {
		mask: [4]u32
		for l, k in s.how.lamps[:h.many] do if lamp_meets(l, item) do mask[k / 32] |= 1 << u32(k % 32)
		solid_item_lamps(s, i, mask)
	}
}

@(private = "file")
lamp_meets :: proc(l: Lamp_Params, item: Item) -> bool {
	off := [3]f32{max(item.lo.x - l.at.x, l.at.x - item.hi.x, 0), max(item.lo.y - l.at.y, l.at.y - item.hi.y, 0), max(item.lo.z - l.at.z, l.at.z - item.hi.z, 0)}
	return off.x * off.x + off.y * off.y + off.z * off.z < l.at.w * l.at.w
}

// From the world onto the map to one side of a lamp: along an axis, that and the
// next two as depth, right and up. The shader has the same (lamp_past).
@(private)
lamp_side :: proc(at: [3]f32, side: int, near, far: f32) -> (m: Mat4) {
	axis, way := side / 2, f32(1) if side % 2 == 0 else -1
	m[0, (axis + 1) % 3] = 1
	m[1, (axis + 2) % 3] = 1
	m[2, axis] = way * far / (far - near)
	m[3, axis] = way
	for r in 0 ..< 4 do m[r, 3] = -(m[r, 0] * at.x + m[r, 1] * at.y + m[r, 2] * at.z)
	m[2, 3] -= far * near / (far - near)
	return
}

// A map as small as can be until there is a lamp that needs one.
@(private)
lamp_maps :: proc(g: ^gpu.Device, h: ^Lamps, texels: u32) {
	if h.texels == texels do return
	lamp_maps_free(h)
	h.texels = texels
	h.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "lamp shadows", usage = {.RenderAttachment, .TextureBinding}, dimension = ._2D,
		size = {texels, texels, len(h.maps)}, format = DEPTH_FORMAT, mipLevelCount = 1, sampleCount = 1,
	})
	h.view = wgpu.TextureCreateView(h.texture, &{format = DEPTH_FORMAT, dimension = ._2DArray, mipLevelCount = 1, arrayLayerCount = len(h.maps)})
	for &m, i in h.maps do m = wgpu.TextureCreateView(h.texture, &{format = DEPTH_FORMAT, dimension = ._2D, mipLevelCount = 1, baseArrayLayer = u32(i), arrayLayerCount = 1})
}

@(private = "file")
lamp_maps_free :: proc(h: ^Lamps) {
	for &m in h.maps {
		if m != nil do wgpu.TextureViewRelease(m)
		m = nil
	}
	if h.view != nil do wgpu.TextureViewRelease(h.view)
	if h.texture != nil {
		wgpu.TextureDestroy(h.texture)
		wgpu.TextureRelease(h.texture)
	}
	h.texture, h.view, h.texels = nil, nil, 0
	h.keeps = {}
}

// The items' buffer is in them: solid_ready calls it as that is made anew. (A new
// one can lie where the old one was, so its address does not tell.)
@(private)
lamp_groups_free :: proc(h: ^Lamps) {
	for &b in h.groups {
		if b != nil do wgpu.BindGroupRelease(b)
		b = nil
	}
}

@(private)
lamps_destroy :: proc(h: ^Lamps) {
	lamp_groups_free(h)
	lamp_maps_free(h)
	gpu.release_buffer(h.sides)
	h^ = {}
}

// The maps of those that throw shadows, and in s.how where they are. The maps
// have their size by now, for they are bound (shadow_bind).
@(private)
lamps_shadow :: proc(g: ^gpu.Device, s: ^Solid, enc: wgpu.CommandEncoder) {
	h := &s.lamp
	if h.throw == 0 do return
	if h.sides == nil do h.sides = wgpu.DeviceCreateBuffer(g.device, &{label = "lamp sides", usage = {.Uniform, .CopyDst}, size = LAMP_STRIDE * len(h.maps)})
	if h.groups[0] == nil do for &b, i in h.groups do b = solid_group(g, s, h.sides, u64(i) * LAMP_STRIDE)
	// whose maps are there already, then those of the others in the places left
	scenes: [LAMPS_THROW]u64
	taken: [LAMPS_THROW]bool
	for k in 0 ..< h.throw {
		scenes[k] = lamp_scene(s, s.how.lamps[k])
		for kept, place in h.keeps do if kept == scenes[k] && !taken[place] {
			taken[place] = true
			s.how.lamps[k].how.x = f32(place * 6)
			break
		}
	}
	h.drawn = 0
	for k in 0 ..< h.throw {
		l := &s.how.lamps[k]
		if l.how.x >= 0 do continue
		place := 0
		for taken[place] do place += 1
		taken[place], h.keeps[place] = true, scenes[k]
		l.how.x = f32(place * 6)
		h.drawn += 1
		for side in 0 ..< 6 {
			i := place * 6 + side
			sees := lamp_side(l.at.xyz, side, l.how.y, l.at.w)
			wgpu.QueueWriteBuffer(g.queue, h.sides, u64(i) * LAMP_STRIDE, &sees, size_of(sees)) // Frame_Params.sun: all that vs_sun asks for
			pass := wgpu.CommandEncoderBeginRenderPass(enc, &{
				label = "lamp shadow",
				depthStencilAttachment = &wgpu.RenderPassDepthStencilAttachment{view = h.maps[i], depthLoadOp = .Clear, depthStoreOp = .Store, depthClearValue = 1},
			})
			for cut in ([]bool{false, true}) {
				wgpu.RenderPassEncoderSetPipeline(pass, s.shadow.pipelines[1 if cut else 0])
				for item, n in s.items do if casts(item) && item.cut == cut {
					if !lamp_meets(l^, item) || !box_in_view(sees, item.lo, item.hi) do continue
					solid_draw_item(s, pass, item, n, h.groups[i])
				}
			}
			wgpu.RenderPassEncoderEnd(pass)
			wgpu.RenderPassEncoderRelease(pass)
		}
	}
}
#assert(offset_of(Frame_Params, sun) == 0)

// All that is in a lamp's six maps, as a number: where it is, and what stands
// within its reach and where. Shapes are made anew every frame, so of those the
// corners themselves.
@(private = "file")
lamp_scene :: proc(s: ^Solid, l: Lamp_Params) -> u64 {
	l := l
	mix :: proc(value: ^$T, seed: u64) -> u64 {return hash.fnv64a(mem.ptr_to_bytes(value), seed)}
	sum := mix(&l.at, 0xcbf29ce484222325)
	sum = mix(&l.how.y, sum)
	for item, i in s.items do if casts(item) && lamp_meets(l, item) {
		if item.mesh.vertices == s.shape_vb {
			for k := 0; k + 2 < len(s.opaque); k += 3 {
				a, b, c := s.opaque[k].pos, s.opaque[k + 1].pos, s.opaque[k + 2].pos
				if !lamp_meets(l, {lo = linalg.min(a, b, c), hi = linalg.max(a, b, c)}) do continue
				corners := [3][3]f32{a, b, c}
				sum = mix(&corners, sum)
			}
			continue
		}
		place, mesh, kind := solid_item_place(s, i), item.mesh, item.kind
		sum = mix(&place, sum)
		sum = mix(&mesh.vertices, sum)
		sum = mix(&mesh.count, sum)
		sum = mix(&mesh.lo, sum)
		sum = mix(&mesh.hi, sum)
		sum = mix(&kind, sum)
	}
	return max(sum, 1)
}

// What a lamp gives a surface that looks along n, without what stands between:
// as the shader has it, for whoever checks that.
lamp_falls :: proc(l: Lamp, at, n: [3]f32) -> [3]f32 {
	off := l.at - at
	far := math.sqrt(off.x * off.x + off.y * off.y + off.z * off.z)
	if far >= l.reach || far <= 0 do return 0
	end := 1 - math.pow(far / l.reach, 4)
	if l.way != 0 {
		u := clamp((-(off.x * l.way.x + off.y * l.way.y + off.z * l.way.z) / far - l.edge) / 0.5, 0, 1)
		end *= math.sqrt(u * u * (3 - 2 * u))
	}
	c := max((off.x * n.x + off.y * n.y + off.z * n.z) / far, 0)
	return l.light * (c * end * end * l.wide * l.wide / (l.wide * l.wide + far * far))
}
