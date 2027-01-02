package draw

// Solid things: triangles with a normal, a texture and a colour, lit by one
// sun, and flat shapes and lines, all with depth, so that whatever else is
// drawn into the same target can be tested against them.
//
// A mesh is uploaded once (solid_mesh) and added to a frame as often as
// wanted, each time with its own place (solid_add). What moves or is only
// there for a frame is built as shapes (shape_box and the rest). solid_draw
// draws what was added since the last one: opaque meshes, shapes, lines, then
// what is see-through. One solid_draw a submit, as its buffers are written
// once. shadow.odin lets them throw shadows, lamp.odin has fires light them,
// contact.odin takes light away where they come close to one another.

import "core:fmt"
import "core:math"
import "core:math/linalg"

import "vendor:wgpu"

import "../gpu"

SOLID_WGSL :: LAMP_WGSL + `
struct Item {
	mvp: mat4x4<f32>,
	turn: mat4x4<f32>, // normals: the inverse transpose of the mesh's place; in the fourth row, which that has no use for, how it glows by itself, and in the fourth column its fuzz
	tint: vec4<f32>,
	light: vec4<f32>,  // where the sun shines to, and in w the share of light that is everywhere; 1: flat, the colours as they are
	place: mat4x4<f32>, // the mesh's in the world
	shine: vec4<f32>,   // how rough and how metallic, times what the map says; how much its normal map's x and y count, 0: there is none
	lamps: vec4<u32>,   // a bit for each lamp that reaches it, 32 in each
}
struct Frame { // shadow.odin
	sun: mat4x4<f32>,
	texel: vec4<f32>,
	how: vec4<f32>,
	mark: vec4<f32>,
	things: vec4<f32>,
	own: mat4x4<f32>,
	own_how: vec4<f32>,
	eye: vec4<f32>, // where it is looked from; w 0: from far that way
	dim: vec4<f32>, // what the night leaves of the sun's and the sky's light; and times what the lamps' comes out
	contact: vec4<f32>, // contact.odin: looks a pixel, 0: there is none
	way: vec4<f32>,     // how far off a place is: times that
	lamps: array<Lamp, 128>,
}
@group(0) @binding(0) var<uniform> D: Item;
@group(0) @binding(1) var<uniform> F: Frame;
@group(1) @binding(0) var image: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
@group(2) @binding(0) var shadows: texture_depth_2d_array;
@group(2) @binding(1) var nearer: sampler_comparison;
@group(2) @binding(2) var own_shadows: texture_depth_2d;
@group(2) @binding(3) var lamp_shadows: texture_depth_2d_array;
@group(2) @binding(4) var contacts: texture_2d<f32>; // the share of light that is left, and how far off
@group(3) @binding(0) var shine_map: texture_2d<f32>; // rough, metal
@group(3) @binding(1) var shine_samp: sampler;
@group(3) @binding(2) var normal_map: texture_2d<f32>; // x along u, y up the image
@group(3) @binding(3) var glow_map: texture_2d<f32>;

struct V {
	@invariant @builtin(position) pos: vec4<f32>,
	@location(0) normal: vec3<f32>,
	@location(1) uv: vec2<f32>,
	@location(2) colour: vec4<f32>,
	@location(3) at: vec3<f32>, // in the world
}

fn placed(pos: vec3<f32>, normal: vec3<f32>, uv: vec2<f32>, colour: vec4<f32>) -> V {
	return V(D.mvp * vec4<f32>(pos, 1.0), (D.turn * vec4<f32>(normal, 0.0)).xyz, uv, colour, (D.place * vec4<f32>(pos, 1.0)).xyz);
}

@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) colour: vec4<f32>) -> V {
	return placed(pos, normal, uv, colour);
}

// The share of the sun that gets to a place whose surface looks along n, d of
// it towards the sun, past what is in one of the maps: nine looks round it, so
// an edge is soft over some texels. Asked from a little off the surface, as far
// as it falls away under those nine: straight on hardly, aslant nearly three
// texels. Nearer, and it would lie in its own shadow; farther, and shadows
// would come loose from what casts them.
//
// Softer, under a veiled sky: looks spread over a disc across the sun's way,
// each slid along that way onto the surface, or a slope would shade itself.
const SOFT = 64; // fewer, and a shadow seen close is so many faint ones
//
// map 0: the things; 1: what stands behind them, which may have a map of its own
// (Behind), or throw none.
fn past(map: i32, at: vec3<f32>, n: vec3<f32>, d: f32) -> f32 {
	let given = map == 1 && F.own_how.w > 0.0;
	if (given && F.own_how.w == 1.0) { return 1.0; }
	var onto = F.sun;
	var texel = F.texel.xyz;
	if (given) { onto = F.own; texel = F.own_how.xxy; }
	let start = at + n * (0.3 + 2.8 * sqrt(max(1.0 - d * d, 0.0))) * texel.z;
	var sum = 0.0;
	if (F.how.x > 0.0) {
		let turn = transpose(F.sun);
		let right = normalize(turn[0].xyz);
		let up = normalize(turn[1].xyz);
		let way = normalize(turn[2].xyz);
		for (var i = 0; i < SOFT; i++) {
			let a = f32(i) * 2.3999632;
			let off = (right * cos(a) + up * sin(a)) * sqrt((f32(i) + 0.5) / f32(SOFT)) * F.how.x;
			sum += look(map, given, (onto * vec4<f32>(start + off + way * dot(n, off) / max(d, 0.15), 1.0)).xyz, vec2<f32>(0.0));
		}
		return sum / f32(SOFT);
	}
	let p = (onto * vec4<f32>(start, 1.0)).xyz;
	for (var y = -1.0; y <= 1.0; y += 1.0) {
		for (var x = -1.0; x <= 1.0; x += 1.0) {
			sum += look(map, given, p, vec2<f32>(x, y) * texel.xy);
		}
	}
	return sum / 9.0;
}

fn look(map: i32, given: bool, p: vec3<f32>, off: vec2<f32>) -> f32 {
	if (any(abs(p.xy) > vec2<f32>(1.0)) || p.z > 1.0) { return 1.0; } // the map does not reach there
	let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5) + off;
	if (given) { return textureSampleCompareLevel(own_shadows, nearer, uv, p.z); }
	return textureSampleCompareLevel(shadows, nearer, uv, map, p.z);
}

// Past everything: things, and what stand-ins stand for, if there are any.
fn sunlit(at: vec3<f32>, n: vec3<f32>, d: f32) -> f32 {
	if (F.texel.w == 0.0) { return 1.0; }
	let things = past(0, at, n, d);
	if (F.texel.w == 1.0) { return things; }
	return min(things, past(1, at, n, d));
}

// How much of the sun's light falls on a surface whose cosine towards it is c.
// Of a veiled sky's more, for that is a whole half of all round: a wall has half
// of it before it.
fn falls(c: f32) -> f32 { return mix(max(c, 0.0), 0.5 + 0.5 * c, F.how.w); }

// How much of a shadow counts there: of the sky's little where a surface turns
// away from its middle, for the rest of it comes in from the side.
fn counts(c: f32) -> f32 { return select(1.0, smoothstep(0.0, 0.25, c), F.how.w > 0.0); }

// So much light, as a colour that is stored says it. Those are for the eye, which
// tells dark from less dark better than bright from brighter: half the light is
// not half the number but 0.73 of it. What a surface sends back is its own light
// times what falls on it, so its stored colour times this is the same.
fn stored(light: f32) -> f32 { return pow(max(light, 0.0), 1.0 / 2.2); }
fn stored3(light: vec3<f32>) -> vec3<f32> { return pow(max(light, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)); }

// The normal that a normal map gives a place whose own is n. No vertex says which
// way u and v run there: that is seen from how they and the place change from
// this pixel to the next (Mikkelsen, 2010). Mirrored images, scaled models and
// back faces come out right by themselves.
fn bent(n: vec3<f32>, at: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
	let ax = dpdx(at);
	let ay = dpdy(at);
	let ux = dpdx(uv);
	let uy = dpdy(uv);
	let raw = textureSample(normal_map, shine_samp, uv).rg;
	let fx = cross(ay, n);
	let fy = cross(n, ax);
	let way = sign(dot(ax, fx));
	let u = (fx * ux.x + fy * uy.x) * way;
	let v = (fx * ux.y + fy * uy.y) * way;
	let size = max(dot(u, u), dot(v, v));
	let lean = (u * raw.x * D.shine.z - v * raw.y * D.shine.w) * inverseSqrt(max(size, 1e-30));
	return normalize(lean + n * sqrt(max(1.0 - dot(raw, raw), 0.01)));
}

// The share of the light from everywhere that other things leave a place
// (contact.odin), at so many pixels into the picture. Of the four looks round it the
// ones that are as far off as the place count most, or a man would have the wall's
// behind him round his edges.
fn left_by_things(px: vec2<f32>, at: vec3<f32>) -> f32 {
	if (F.contact.x == 0.0) { return 1.0; }
	let p = px * F.contact.x - 0.5;
	let first = vec2<i32>(floor(p));
	let part = p - floor(p);
	let most = vec2<i32>(textureDimensions(contacts)) - 1;
	let off = dot(F.way.xyz, at) + F.way.w;
	var sum = vec2<f32>(0.0);
	for (var i = 0; i < 4; i++) {
		let k = vec2<i32>(i & 1, i >> 1);
		let there = textureLoad(contacts, clamp(first + k, vec2<i32>(0), most), 0).xy;
		let side = mix(1.0 - part, part, vec2<f32>(k));
		let w = (side.x * side.y + 0.01) / (0.01 + abs(there.y - off));
		sum += vec2<f32>(there.x * w, w);
	}
	return sum.x / sum.y;
}

// The hairs that stand on wool and felt catch light where one looks along the
// cloth: a pale edge all round, the brighter the more light falls there. round_:
// the light from everywhere, sun: the sun's, past its shadows. turns: how much the
// surface turns within the pixel, 0 to 1. Where that is a lot, the edge is thinner
// than a pixel: a man far off would have it on every fold.
fn fuzzy(n: vec3<f32>, at: vec3<f32>, fuzz: vec3<f32>, rough: f32, round_: f32, sun: f32, turns: f32) -> vec3<f32> {
	let eye = normalize(F.eye.xyz - at * F.eye.w);
	let along = 1.0 - clamp(dot(n, eye), 0.0, 1.0);
	// what shines has none: buttons, braid and leather in the same picture
	return fuzz * (along * along * along * (round_ + sun) * smoothstep(0.6, 0.95, rough) * (1.0 - turns) * (1.0 - turns));
}

// What comes back off the surface itself, not out of its colour: the sun in it,
// and the sky. light: the sun's here, past its shadows. In real light.
//
// The colours are painted to look right with none of it, so the faint sheen a dull
// surface has is in them. From half dull on it fades, and what is quite dull is as
// it was before anything shone.
// faces: how far the surface at large is turned to the sun at all. left_: what
// other things leave of the sky.
fn sheen(n: vec3<f32>, at: vec3<f32>, colour: vec3<f32>, rough: f32, metal: f32, light: f32, faces: f32, left_: f32) -> vec3<f32> {
	let eye = normalize(F.eye.xyz - at * F.eye.w);
	let sun = -D.light.xyz;
	let nv = max(dot(n, eye), 0.01);
	let gloss = 1.0 - smoothstep(0.6, 1.0, rough);
	// how much it sends back, seen straight on: paint, wood and glass little and
	// white, metal much, in its colour. That is painted dark where it is bare,
	// as it looks; as light it would be next to none, so it is taken as stored
	let bare = mix(vec3<f32>(0.04), colour, metal);

	// the sky, brighter above than what lies round about; and that which the sun
	// lights from behind a veil. Where something keeps the sun off, it mostly keeps
	// the sky off too: a seat under a roof does not mirror it
	let back = reflect(-eye, n);
	let sky = D.light.w * mix(0.3, 1.3, smoothstep(-0.3, 0.5, back.y)) * mix(0.25, 1.0, light)
	        + (1.0 - D.light.w) * F.how.w * light * (0.5 + 0.5 * dot(back, sun));
	// how much of all that gets to the eye (after Karis, 2014)
	let r = rough * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
	let k = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
	// on paint and glass only some of it: a sky that is all one grey, as here, lies
	// on black paint like milk
	var sum = (bare * (-1.04 * k + r.z) + (1.04 * k + r.w)) * sky * mix(0.5, 1.0, metal);
	if (left_ < 1.0) { sum *= left_; }

	let nl = dot(n, sun);
	if (nl > 0.0) { sum += glint(n, eye, sun, nv, nl, bare, rough) * ((1.0 - D.light.w) * (1.0 - F.how.w) * light * faces); }
	return sum * gloss;
}

// The share of a surface's tiny facets that throw a light along its way at the eye
// (GGX). Never a point: the sun is not one, and a pixel would catch it or not.
fn glint(n: vec3<f32>, eye: vec3<f32>, way: vec3<f32>, nv: f32, nl: f32, bare: vec3<f32>, rough: f32) -> vec3<f32> {
	let half = normalize(way + eye);
	let a = max(rough, 0.18) * max(rough, 0.18);
	let nh = max(dot(n, half), 0.0);
	let d = a / (nh * nh * (a * a - 1.0) + 1.0);
	let see = 0.5 / (nl * sqrt(nv * nv * (1.0 - a * a) + a * a) + nv * sqrt(nl * nl * (1.0 - a * a) + a * a));
	return (bare + (1.0 - bare) * pow(1.0 - max(dot(eye, half), 0.0), 5.0)) * (d * d * see * nl);
}

// What the lamps give a place (lamp.odin): onto its colour, and as they shine on it.
struct Lit {
	on: vec3<f32>,
	back: vec3<f32>,
}
fn lamps(at: vec3<f32>, n: vec3<f32>, flat_: vec3<f32>, colour: vec3<f32>, rough: f32, metal: f32, shines: bool) -> Lit {
	var sum = Lit(vec3<f32>(0.0), vec3<f32>(0.0));
	let eye = normalize(F.eye.xyz - at * F.eye.w);
	for (var word = 0u; word < 4u; word++) {
		for (var left = D.lamps[word]; left != 0u; left &= left - 1u) {
			let l = F.lamps[word * 32u + firstTrailingBit(left)];
			let off = l.at.xyz - at;
			let far = length(off);
			if (far >= l.at.w || far < 1e-4) { continue; }
			let to = off / far;
			let c = dot(n, to);
			let g = dot(flat_, to);
			if (c <= 0.0 || g <= 0.0) { continue; }
			let left_ = lamp_left(l, far, to);
			if (left_ <= 0.0) { continue; }
			let falls_ = l.light.rgb * (left_ * lamp_seen(l, at, flat_, to, far, g));
			sum.on += falls_ * c;
			if (shines) { sum.back += falls_ * glint(n, eye, to, max(dot(n, eye), 0.01), c, mix(vec3<f32>(0.04), colour, metal), rough); }
		}
	}
	sum.back *= 1.0 - smoothstep(0.6, 1.0, rough);
	return sum;
}

// The same for what has no surface: smoke, dust. It is lit from wherever a lamp is.
fn lamps_in(at: vec3<f32>) -> vec3<f32> {
	var sum = vec3<f32>(0.0);
	for (var word = 0u; word < 4u; word++) {
		for (var left = D.lamps[word]; left != 0u; left &= left - 1u) {
			let l = F.lamps[word * 32u + firstTrailingBit(left)];
			let off = l.at.xyz - at;
			let far = max(length(off), 1e-4);
			if (far < l.at.w) { sum += l.light.rgb * (0.5 * lamp_left(l, far, off / far)); }
		}
	}
	return sum;
}

// pane: it is seen through, and what shines on it hides what is behind.
fn shade(v: V, front: bool, pane: bool) -> vec4<f32> {
	let albedo = textureSample(image, samp, v.uv) * D.tint * v.colour;
	if (D.light.w == 1.0) { // as it is; or HAZE, which has its light from all round
		if (any(D.light.xyz != vec3<f32>(0.0)) || all(F.dim.rgb == vec3<f32>(1.0))) { return albedo; }
		// by day smoke is painted as it looks beside its fire
		return vec4<f32>(albedo.rgb * stored3(F.dim.rgb + lamps_in(v.at) * (1.0 - max(F.dim.r, max(F.dim.g, F.dim.b)))), albedo.a);
	}
	var kind = textureSample(shine_map, shine_samp, v.uv).rg * D.shine.xy;
	let dull = kind.x >= 1.0 && kind.y == 0.0;
	let side = select(-1.0, 1.0, front);
	let flat_ = v.normal / max(length(v.normal), 1e-20);
	var n = flat_ * side;
	let g = dot(n, -D.light.xyz);
	var c = g;
	var faces = 1.0;
	if (D.shine.z != 0.0) {
		n = bent(flat_, v.at, v.uv) * side;
		c = dot(n, -D.light.xyz);
		// a bolt on the side turned away from the sun does not see it, however it leans
		faces = mix(smoothstep(0.0, 0.12, g), 1.0, F.how.w);
	}
	// what a pixel cannot show of all the ways the surface turns within it makes it
	// rougher from there, or it would glitter (Tokuyoshi and Kaplanyan, 2019)
	let nx = dpdx(n);
	let ny = dpdy(n);
	let within = min(0.5 * (dot(nx, nx) + dot(ny, ny)), 0.18);
	let wool = kind.x;
	let turns = min(sqrt(within / 0.02), 1.0);
	kind.x = pow(min(kind.x * kind.x * kind.x * kind.x + within, 1.0), 0.25);

	// shadows go by the surface at large: they know nothing of its bolts
	var d = falls(c) * faces;
	var past_all = 1.0;
	if (g > 0.0 && D.light.w < 1.0) {
		past_all = mix(1.0, sunlit(v.at, flat_ * side, g), counts(g));
		d *= past_all;
	}
	// in the shade too relief shows, for it is brighter above than below. Only as far
	// as it leans from the surface at large, which is lit as if it had none
	var round = D.light.w * (1.0 + 0.7 * (n.y - flat_.y * side));
	var left_ = 1.0;
	if (F.contact.x > 0.0 && !pane) { // and where other things are close there is less of it
		left_ = left_by_things(v.pos.xy, v.at);
		round *= left_;
		d *= mix(1.0, left_, F.how.w); // a veiled sun's comes from all over the sky too
	}
	let light = round + (1.0 - D.light.w) * d;
	let open = select(1.0, F.how.z, F.how.z > 0.0);
	let lamps_there = any(D.lamps != vec4<u32>(0u));
	var glow = vec3<f32>(D.turn[0].w, D.turn[1].w, D.turn[2].w);
	let glows = any(glow > vec3<f32>(0.0));
	let fuzz = D.turn[3].xyz;
	let fuzzes = any(fuzz > vec3<f32>(0.0));
	if (dull && !lamps_there && !glows && !fuzzes && all(F.dim.rgb == vec3<f32>(1.0))) { return vec4<f32>(albedo.rgb * stored(light * open), albedo.a); }
	if (glows) { glow *= pow(textureSample(glow_map, shine_samp, v.uv).rgb, vec3<f32>(2.2)); }
	let day = open * F.dim.rgb;
	let colour = clamp(albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
	var lit = Lit(vec3<f32>(0.0), vec3<f32>(0.0));
	if (lamps_there) { lit = lamps(v.at, n, flat_ * side, colour, kind.x, kind.y, !dull); }
	let on = light * day + lit.on * F.dim.w;
	if (dull && !glows && !fuzzes) { return vec4<f32>(albedo.rgb * stored3(on), albedo.a); }
	let own = pow(max(albedo.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)) * on * (1.0 - 0.5 * kind.y);
	var back = lit.back * F.dim.w + glow;
	if (!dull) { back += sheen(n, v.at, colour, kind.x, kind.y, past_all, faces, left_) * day; }
	if (fuzzes) { back += fuzzy(n, v.at, fuzz, wool, round, (1.0 - D.light.w) * d, turns) * day + lit.on * F.dim.w * fuzzy(n, v.at, fuzz, wool, 1.0, 0.0, turns); }
	var a = albedo.a;
	var sum = own + back;
	if (pane) {
		a = a + (1.0 - a) * min(max(back.r, max(back.g, back.b)), 1.0);
		sum = (own * albedo.a + back) / max(a, 1e-4);
	}
	return vec4<f32>(stored3(sum), a);
}

@fragment
fn fs_main(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> { return shade(v, front, true); }

// what is cut out of a texture (grilles, leaves) is not there, and the rest is
// opaque: a target read for its coverage counts it as solid
@fragment
fn fs_cut(v: V, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
	let c = shade(v, front, false);
	if (c.a < 0.5) { discard; }
	return vec4<f32>(c.rgb, 1.0);
}

// A stand-in counts as a little nearer than it is (F.mark.w, along its normals):
// wheels sink into a captured street, and what is seen there is the street.
@vertex
fn vs_stand_in(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) colour: vec4<f32>) -> V {
	var v = placed(pos, normal, uv, colour);
	let near = D.mvp * vec4<f32>(pos + normal * F.mark.w, 1.0);
	v.pos.z = near.z / near.w * v.pos.w;
	return v;
}

// Onto what a stand-in stands for: what is left of its light, once the things
// stand in it. The sun was in that picture already, and so are the shadows of
// what is in it: there nothing gets darker. Or those shadows as they should be,
// in a colour, to hold against the picture's own.
@fragment
fn fs_stand_in(v: V) -> @location(0) vec4<f32> {
	let n = v.normal / max(length(v.normal), 1e-20);
	let c = dot(n, -D.light.xyz);
	if (F.how.y == 0.0) { // most of a capture is nowhere near
		let p = (F.sun * vec4<f32>(v.at, 1.0)).xy;
		if (any(p < F.things.xy) || any(p > F.things.zw)) { return vec4<f32>(1.0); }
	}
	var own = 0.0;
	// off its own surface as far as that may be uneven, which is as far as things
	// may be sunk into it; and with a map of its own, off what that shape misses
	if (c > 0.0) { own = past(1, v.at + n * F.mark.w - D.light.xyz * F.own_how.z, n, c); }
	if (F.how.y > 0.0) { return vec4<f32>(mix(F.mark.rgb, vec3<f32>(1.0), own), 1.0); }
	if (own == 0.0) { return vec4<f32>(1.0); }
	let sun = (1.0 - D.light.w) * falls(c);
	let both = min(own, past(0, v.at, n, c));
	return vec4<f32>(vec3<f32>(stored((D.light.w + sun * mix(1.0, both, counts(c))) / (D.light.w + sun * mix(1.0, own, counts(c))))), 1.0);
}

// All the light there is on what a stand-in stands for, as its colour is to be
// multiplied by: what the night leaves of the light it was captured in, less the
// shadows of things, and the lamps'. For whoever draws the capture (solid_light).
// It is not the capture's real shape, so a lamp is not taken at its word where its
// light would only graze.
@fragment
fn fs_light(v: V) -> @location(0) vec4<f32> {
	let n = v.normal / max(length(v.normal), 1e-20);
	let c = dot(n, -D.light.xyz);
	var day = 1.0;
	if (F.texel.w == 2.0 && c > 0.0) {
		let own = past(1, v.at + n * F.mark.w - D.light.xyz * F.own_how.z, n, c);
		if (own > 0.0) {
			let sun = (1.0 - D.light.w) * falls(c);
			let both = min(own, past(0, v.at, n, c));
			day = (D.light.w + sun * mix(1.0, both, counts(c))) / (D.light.w + sun * mix(1.0, own, counts(c)));
		}
	}
	var sum = F.dim.rgb * day;
	for (var word = 0u; word < 4u; word++) {
		for (var left = D.lamps[word]; left != 0u; left &= left - 1u) {
			let l = F.lamps[word * 32u + firstTrailingBit(left)];
			let off = l.at.xyz - v.at;
			let far = max(length(off), 1e-4);
			let to = off / far;
			let g = dot(n, to);
			let onto = smoothstep(-0.05, 0.2, g) * (0.3 + 0.7 * max(g, 0.0));
			if (far >= l.at.w || onto <= 0.0) { continue; }
			let left_ = lamp_left(l, far, to);
			if (left_ > 0.0) { sum += l.light.rgb * (onto * left_ * lamp_seen(l, v.at + n * F.mark.w, n, to, far, max(g, 0.2))); }
		}
	}
	return vec4<f32>(stored3(sum), 1.0);
}

// in the way of that, and not drawn
@fragment
fn fs_hidden(v: V) -> @location(0) vec4<f32> {
	if (textureSample(image, samp, v.uv).a * D.tint.a * v.colour.a < 0.5) { discard; }
	return vec4<f32>(0.0);
}

// as the sun sees it, for the shadow map: only depth
struct S {
	@builtin(position) pos: vec4<f32>,
	@location(0) uv: vec2<f32>,
	@location(1) alpha: f32,
}

@vertex
fn vs_sun(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) colour: vec4<f32>) -> S {
	return S(F.sun * D.place * vec4<f32>(pos, 1.0), uv, colour.a * D.tint.a);
}

@fragment
fn fs_sun(v: S) {
	if (textureSample(image, samp, v.uv).a * v.alpha < 0.5) { discard; }
}

// as the camera sees it, for contact.odin: which way it looks, and depth
struct T {
	@builtin(position) pos: vec4<f32>,
	@location(0) uv: vec2<f32>,
	@location(1) alpha: f32,
	@location(2) normal: vec3<f32>,
}

@vertex
fn vs_faces(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) colour: vec4<f32>) -> T {
	var at = D.mvp * vec4<f32>(pos, 1.0);
	// the looks may reach a little beyond the scene's picture
	at.x = F.contact.y * (at.x + at.w) - at.w;
	at.y = F.contact.z * (at.y - at.w) + at.w;
	return T(at, uv, colour.a * D.tint.a, (D.turn * vec4<f32>(normal, 0.0)).xyz);
}

fn way(v: T, front: bool) -> vec4<f32> {
	return vec4<f32>(v.normal / max(length(v.normal), 1e-20) * select(-0.5, 0.5, front) + 0.5, 1.0);
}

@fragment
fn fs_faces(v: T, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> { return way(v, front); }

@fragment
fn fs_faces_cut(v: T, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
	if (textureSample(image, samp, v.uv).a * v.alpha < 0.5) { discard; }
	return way(v, front);
}
`

Solid_Vertex :: struct {
	pos:    [3]f32,
	normal: [3]f32,
	uv:     [2]f32,
	colour: [4]u8, // straight alpha
}
#assert(size_of(Solid_Vertex) == 36)

@(private)
SOLID_ATTRIBUTES :: [4]wgpu.VertexAttribute{
	{format = .Float32x3, offset = u64(offset_of(Solid_Vertex, pos)), shaderLocation = 0},
	{format = .Float32x3, offset = u64(offset_of(Solid_Vertex, normal)), shaderLocation = 1},
	{format = .Float32x2, offset = u64(offset_of(Solid_Vertex, uv)), shaderLocation = 2},
	{format = .Unorm8x4, offset = u64(offset_of(Solid_Vertex, colour)), shaderLocation = 3},
}

Solid_Kind :: enum {
	Opaque,    // its back faces are not drawn
	Two_Sided,
	Blend,     // see-through, nor are its: tests its depth, writes none
	Lines,
	Stand_In,  // not drawn: the shape of what is there already, a capture with its own light in it. It shades the things, and solid_shade lays their shadows on it
}

Solid_Mesh :: struct {
	vertices: wgpu.Buffer,
	indices:  wgpu.Buffer, // nil: every three vertices a triangle
	count:    u32,         // of indices, or vertices
	lo, hi:   [3]f32,      // the box round it
}

Solid_Texture :: struct {
	texture: wgpu.Texture,
	view:    wgpu.TextureView,
	group:   wgpu.BindGroup,
	cut:     bool, // part of it is not there (fs_cut)
}

// The sun: where it shines to (any length), and the share of light that comes
// from everywhere. Of light, not of what is stored: in the shade a colour is
// ambient^(1/2.2) of itself.
Light :: struct {
	dir:     [3]f32,
	ambient: f32,
}

FLAT :: Light{{0, -1, 0}, 1} // no shading: the colours as they are
HAZE :: Light{0, 1} // the same by day, but dark at night and lit by lamps from any side: smoke, dust, thin lines

// How a surface throws light back, apart from its colour.
Shine :: struct {
	rough: f32, // 0 a mirror, 1 quite dull
	metal: f32, // 0 or 1
	bump:  [2]f32, // how much the normal map's x and y count; y less than 0: it goes down the image
	maps:  ^Solid_Surface, // times those; nil: all of it the same, and even
	glow:  [3]f32, // light of its own, as Lamp.light has it; times the map's. It lights nothing else
}

DULL :: Shine{1, 0, 0, nil, 0}

// The maps of a material that are no colours, together. Not theirs: they have to
// stay as long as this.
Solid_Surface :: struct {
	group:  wgpu.BindGroup,
	uneven: bool, // it has a normal map
	fuzz:   [3]f32, // the light that hairs standing on it catch where one looks along it, as on wool; 0: it has none
}

@(private)
Item :: struct {
	kind:    Solid_Kind,
	mesh:    Solid_Mesh,
	texture: wgpu.BindGroup,
	shine:   wgpu.BindGroup,
	first:   u32,    // vertex; for the shapes, which share a buffer
	cut:     bool,   // its texture has holes
	lit:     bool,   // not FLAT
	haze:    bool,   // HAZE
	lo, hi:  [3]f32, // the box round it, in the world
	seen:    bool,   // that is in the picture, some of it
}

@(private = "file")
Item_Params :: struct {
	mvp:   matrix[4, 4]f32,
	turn:  matrix[4, 4]f32,
	tint:  [4]f32,
	light: [4]f32,
	place: matrix[4, 4]f32,
	shine: [4]f32,
	lamps: [4]u32, // a bit for each of the frame's that reaches it
}

SOLID_STRIDE :: 256 // WebGPU's largest minUniformBufferOffsetAlignment
#assert(size_of(Item_Params) <= SOLID_STRIDE)

Shapes :: struct {
	opaque: [dynamic]Solid_Vertex, // triangles
	blend:  [dynamic]Solid_Vertex, // triangles
	haze:   [dynamic]Solid_Vertex, // the same of what is no sign: HAZE
	lines:  [dynamic]Solid_Vertex, // pairs
	signs:  [dynamic]Solid_Vertex, // triangles
	sign:   bool, // while set, what is opaque goes to the signs: marks, sparks and the like, which are not there, so no light falls on them and they cast no shadow
	lamps:  [dynamic]Lamp, // lamp.odin
}

Solid :: struct {
	using shapes: Shapes, // this frame's
	light:        Light,  // on its opaque shapes; FLAT unless set
	module:       wgpu.ShaderModule,
	bgl:          [2]wgpu.BindGroupLayout, // the item and the frame; its texture
	pl:           wgpu.PipelineLayout,
	pipelines:    [Solid_Kind]wgpu.RenderPipeline,
	sampler:      wgpu.Sampler,
	white:        Solid_Texture,
	surfaces:     wgpu.BindGroupLayout, // Solid_Surface's
	even:         Solid_Surface, // of what has none
	smooth:       wgpu.Sampler, // for those: near by not the texels as they are, or a bolt has steps
	slanted:      wgpu.Sampler, // the same, and sharp where a surface is seen aslant: for a texture that asks for it
	uniforms:     wgpu.Buffer, // of the items
	room:         int, // items the uniforms hold
	group:        wgpu.BindGroup,
	frame:        wgpu.Buffer, // Frame_Params
	how:          Frame_Params, // what is in it, of a frame with shadows
	shadow:       Shadow,
	lamp:         Lamps,
	contact:      Contact,
	over:         wgpu.RenderPipeline, // solid_haze's: into a picture with one place a pixel
	ready:        bool, // the items are on the GPU, shapes among them
	shape_vb:     wgpu.Buffer,
	shape_bytes:  u64,
	items:        [dynamic]Item,
	params:       [dynamic][SOLID_STRIDE]u8,
}

// samples: how many places of a pixel solid_draw's pass looks at, 1 or 4. With 4
// edges are smooth; that pass then has to be drawn into a Smooth (target.odin), and
// whatever else draws into it has to have as many. All other passes stay as they are.
solid_init :: proc(g: ^gpu.Device, samples: u32 = 1) -> (s: Solid, ok: bool) {
	assert(samples == 1 || samples == 4, "WebGPU has one sample or four")
	s.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "solid.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = SOLID_WGSL}})
	params := [2]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Vertex, .Fragment}, buffer = {type = .Uniform, hasDynamicOffset = true, minBindingSize = size_of(Item_Params)}},
		{binding = 1, visibility = {.Vertex, .Fragment}, buffer = {type = .Uniform, minBindingSize = size_of(Frame_Params)}},
	}
	s.bgl[0] = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "solid", entryCount = len(params), entries = &params[0]})
	texture := [2]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
		{binding = 1, visibility = {.Fragment}, sampler = {type = .Filtering}},
	}
	s.bgl[1] = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "solid texture", entryCount = len(texture), entries = &texture[0]})
	s.light = FLAT
	s.frame = wgpu.DeviceCreateBuffer(g.device, &{label = "solid frame", usage = {.Uniform, .CopyDst}, size = size_of(Frame_Params)})
	attributes := SOLID_ATTRIBUTES
	contact_none(g, &s.contact)
	if !shadow_init(g, &s, attributes[:]) {
		fmt.eprintln("solid: no pipeline for shadows (the error is printed above)")
		return s, false
	}
	maps := [4]wgpu.BindGroupLayoutEntry{
		{binding = 0, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
		{binding = 1, visibility = {.Fragment}, sampler = {type = .Filtering}},
		{binding = 2, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
		{binding = 3, visibility = {.Fragment}, texture = {sampleType = .Float, viewDimension = ._2D}},
	}
	s.surfaces = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "solid surface", entryCount = len(maps), entries = &maps[0]})
	layouts := [4]wgpu.BindGroupLayout{s.bgl[0], s.bgl[1], s.shadow.bgl, s.surfaces}
	s.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "solid", bindGroupLayoutCount = len(layouts), bindGroupLayouts = &layouts[0]})
	if !shade_init(g, &s, attributes[:]) {
		fmt.eprintln("solid: no pipeline for stand-ins (the error is printed above)")
		return s, false
	}
	over := wgpu.BlendState{
		color = {operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha},
		alpha = {operation = .Add, srcFactor = .One, dstFactor = .OneMinusSrcAlpha},
	}
	make :: proc(g: ^gpu.Device, s: ^Solid, kind: Solid_Kind, samples: u32, over: ^wgpu.BlendState) -> wgpu.RenderPipeline {
		attributes := SOLID_ATTRIBUTES
		see_through := kind == .Blend || kind == .Lines
		return wgpu.DeviceCreateRenderPipeline(g.device, &{
			label = "solid", layout = s.pl,
			vertex = {
				module = s.module, entryPoint = "vs_main", bufferCount = 1,
				buffers = &wgpu.VertexBufferLayout{stepMode = .Vertex, arrayStride = size_of(Solid_Vertex), attributeCount = len(attributes), attributes = &attributes[0]},
			},
			fragment = &{
				module = s.module, entryPoint = "fs_main" if see_through else "fs_cut", targetCount = 1,
				targets = &wgpu.ColorTargetState{format = g.config.format, blend = over if see_through else nil, writeMask = wgpu.ColorWriteMaskFlags_All},
			},
			primitive = {topology = .LineList if kind == .Lines else .TriangleList, frontFace = .CCW, cullMode = .Back if kind == .Opaque || kind == .Blend else .None},
			depthStencil = &{
				format = DEPTH_FORMAT, depthWriteEnabled = .False if kind == .Blend else .True, depthCompare = .LessEqual,
				stencilFront = {compare = .Always}, stencilBack = {compare = .Always},
			},
			multisample = {count = samples, mask = 0xFFFFFFFF},
		})
	}
	for &p, kind in s.pipelines do if kind != .Stand_In { // shadow.odin has that
		p = make(g, &s, kind, samples, &over)
		if p == nil {
			fmt.eprintln("solid: no pipeline (the error is printed above)")
			return s, false
		}
	}
	s.over = make(g, &s, .Blend, 1, &over)
	if s.over == nil {
		fmt.eprintln("solid: no pipeline for haze (the error is printed above)")
		return s, false
	}
	// repeated; near by the texels as they are, from afar their averages
	// (solid_mips), so that a pixel covering many shows what they come to and
	// not the one it happens to hit
	s.sampler = wgpu.DeviceCreateSampler(g.device, &{
		label = "solid", addressModeU = .Repeat, addressModeV = .Repeat,
		minFilter = .Linear, mipmapFilter = .Linear, lodMaxClamp = 32, maxAnisotropy = 1,
	})
	s.white = solid_texture(g, &s, 1, 1, {{255, 255, 255, 255}})
	s.smooth = wgpu.DeviceCreateSampler(g.device, &{
		label = "solid surface", addressModeU = .Repeat, addressModeV = .Repeat,
		magFilter = .Linear, minFilter = .Linear, mipmapFilter = .Linear, lodMaxClamp = 32, maxAnisotropy = 1,
	})
	s.slanted = wgpu.DeviceCreateSampler(g.device, &{
		label = "solid slanted", addressModeU = .Repeat, addressModeV = .Repeat,
		magFilter = .Linear, minFilter = .Linear, mipmapFilter = .Linear, lodMaxClamp = 32, maxAnisotropy = 8,
	})
	s.even = solid_surface(g, &s, nil, nil)
	return s, true
}

solid_destroy :: proc(s: ^Solid) {
	shapes_destroy(&s.shapes)
	delete(s.items)
	delete(s.params)
	solid_surface_free(&s.even)
	if s.smooth != nil do wgpu.SamplerRelease(s.smooth)
	if s.slanted != nil do wgpu.SamplerRelease(s.slanted)
	if s.surfaces != nil do wgpu.BindGroupLayoutRelease(s.surfaces)
	solid_texture_free(&s.white)
	gpu.release_buffer(s.shape_vb)
	gpu.release_buffer(s.uniforms)
	gpu.release_buffer(s.frame)
	shadow_destroy(&s.shadow)
	lamps_destroy(&s.lamp)
	contact_destroy(&s.contact)
	if s.over != nil do wgpu.RenderPipelineRelease(s.over)
	if s.group != nil do wgpu.BindGroupRelease(s.group)
	if s.sampler != nil do wgpu.SamplerRelease(s.sampler)
	for p in s.pipelines do if p != nil do wgpu.RenderPipelineRelease(p)
	if s.pl != nil do wgpu.PipelineLayoutRelease(s.pl)
	for l in s.bgl do if l != nil do wgpu.BindGroupLayoutRelease(l)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	s^ = {}
}

// Without indices every three vertices are a triangle, or every two a line.
solid_mesh :: proc(g: ^gpu.Device, vertices: []Solid_Vertex, indices: []u32 = nil) -> (m: Solid_Mesh) {
	if len(vertices) == 0 do return
	upload :: proc(g: ^gpu.Device, usage: wgpu.BufferUsageFlags, data: rawptr, bytes: int) -> wgpu.Buffer {
		b := wgpu.DeviceCreateBuffer(g.device, &{label = "solid mesh", usage = usage, size = u64(bytes)})
		wgpu.QueueWriteBuffer(g.queue, b, 0, data, uint(bytes))
		return b
	}
	m.vertices = upload(g, {.Vertex, .CopyDst}, raw_data(vertices), len(vertices) * size_of(Solid_Vertex))
	m.count = u32(len(vertices))
	m.lo, m.hi = box_round(vertices)
	if len(indices) > 0 {
		m.indices = upload(g, {.Index, .CopyDst}, raw_data(indices), len(indices) * 4)
		m.count = u32(len(indices))
	}
	return
}

@(private = "file")
box_round :: proc(vertices: []Solid_Vertex) -> (lo, hi: [3]f32) {
	lo, hi = max(f32), min(f32)
	for v in vertices do lo, hi = linalg.min(lo, v.pos), linalg.max(hi, v.pos)
	return
}

// Triangles as meshes of so large a square each, seen from above: of a wide one all
// is drawn wherever one looks, and lit by every lamp that reaches some of it.
// solid_mesh_free each; the list is allocated.
solid_pieces :: proc(g: ^gpu.Device, vertices: []Solid_Vertex, side: f32, allocator := context.allocator) -> []Solid_Mesh {
	at: map[[2]i32]int
	defer delete(at)
	parts: [dynamic][dynamic]Solid_Vertex
	defer {
		for p in parts do delete(p)
		delete(parts)
	}
	for k := 0; k + 2 < len(vertices); k += 3 {
		c := (vertices[k].pos + vertices[k + 1].pos + vertices[k + 2].pos) / 3
		key := [2]i32{i32(math.floor(c.x / side)), i32(math.floor(c.z / side))}
		which, has := at[key]
		if !has {
			which = len(parts)
			at[key] = which
			append(&parts, [dynamic]Solid_Vertex{})
		}
		append(&parts[which], ..vertices[k:k + 3])
	}
	out := make([]Solid_Mesh, len(parts), allocator)
	for p, i in parts do out[i] = solid_mesh(g, p[:])
	return out
}

solid_mesh_free :: proc(m: ^Solid_Mesh) {
	gpu.release_buffer(m.vertices)
	gpu.release_buffer(m.indices)
	m^ = {}
}

// A texture's next smaller size.
Mip :: struct {
	w, h:   u32,
	texels: [][4]u8,
}

// A texture halved again and again down to 1 x 1, each texel the average of
// those under it: of their light, so fine patterns get no darker, and by their
// alpha, so what is cut out lends no colour to its edges. Where alpha is all
// or nothing (grilles, leaves) every size keeps the share that is there, which
// plain averages thin out until fs_cut drops it all.
solid_mips :: proc(w, h: u32, texels: [][4]u8, allocator := context.allocator) -> []Mip {
	out := make([dynamic]Mip, allocator)
	there, between := 0, 0
	for t in texels[:w * h] {
		if t.a >= 128 do there += 1
		if t.a > 8 && t.a < 247 do between += 1
	}
	cut := there < int(w * h) && between * 10 < int(w * h)

	from := Mip{w, h, texels}
	for from.w > 1 || from.h > 1 {
		to := Mip{w = max(from.w / 2, 1), h = max(from.h / 2, 1)}
		to.texels = make([][4]u8, to.w * to.h, allocator)
		for y in 0 ..< to.h do for x in 0 ..< to.w {
			// two by two, three where a side is odd
			light: [3]f32
			alpha, n: f32
			for fy in y * from.h / to.h ..< (y + 1) * from.h / to.h do for fx in x * from.w / to.w ..< (x + 1) * from.w / to.w {
				t := from.texels[fy * from.w + fx]
				a := f32(t.a)
				c := [3]f32{f32(t.r), f32(t.g), f32(t.b)}
				light += c * c * a // near enough to undoing sRGB's curve
				alpha += a
				n += 1
			}
			if alpha > 0 do light /= alpha
			for c, i in light do to.texels[y * to.w + x][i] = u8(math.sqrt(c) + 0.5)
			to.texels[y * to.w + x].a = u8(alpha / n + 0.5)
		}
		append(&out, to)
		from = to
	}
	if cut do for m in out do keep_share(m.texels, f32(there) / f32(w * h))
	return out[:]
}

// Alphas scaled so that this share of them is half or more.
@(private = "file")
keep_share :: proc(texels: [][4]u8, share: f32) {
	count: [256]int
	for t in texels do count[t.a] += 1
	want := max(int(share * f32(len(texels)) + 0.5), 1 if share > 0 else 0)
	least, have := 255, count[255]
	for ; least > 1 && have < want; have += count[least] do least -= 1
	// many have the same: without those, if that is nearer
	if before := have - count[least]; before > 0 && want - before < have - want do least += 1
	for &t in texels do t.a = u8(min(int(t.a) * 128 / least, 255))
}

solid_mips_free :: proc(mips: []Mip) {
	for m in mips do delete(m.texels)
	delete(mips)
}

// What a model's map says of its roughness, in green, and of its metal, in blue
// (glTF's), for a solid_surface. Those are no colours: from afar their plain averages.
solid_shine :: proc(g: ^gpu.Device, s: ^Solid, w, h: u32, texels: [][4]u8) -> (t: Solid_Texture) {
	assert(len(texels) >= int(w * h))
	now := make([][2]u8, w * h)
	defer delete(now)
	for c, i in texels[:w * h] do now[i] = c.gb
	return two_channels(g, s, "solid shine", .RG8Unorm, w, h, now, shine_halve)
}

// A normal map, for a solid_surface: red leans along u, green up the image, and
// blue is what is left of a length of 1, so it is not kept.
solid_normal :: proc(g: ^gpu.Device, s: ^Solid, w, h: u32, texels: [][4]u8) -> (t: Solid_Texture) {
	assert(len(texels) >= int(w * h))
	now := make([][2]i8, w * h)
	defer delete(now)
	for c, i in texels[:w * h] do now[i] = {i8(int(c.r) - 128) if c.r > 0 else -127, i8(int(c.g) - 128) if c.g > 0 else -127}
	return two_channels(g, s, "solid normal", .RG8Snorm, w, h, now, normal_halve)
}

@(private = "file")
two_channels :: proc(g: ^gpu.Device, s: ^Solid, label: string, format: wgpu.TextureFormat, w, h: u32, texels: [][2]$T, halve: proc(_: [][2]T, _: [2]u32) -> [2]u32) -> (t: Solid_Texture) {
	levels := u32(1)
	for k := max(w, h); k > 1; k /= 2 do levels += 1
	t.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = label, usage = {.TextureBinding, .CopyDst}, dimension = ._2D,
		size = {w, h, 1}, format = format, mipLevelCount = levels, sampleCount = 1,
	})
	at := [2]u32{w, h}
	for level in 0 ..< levels {
		wgpu.QueueWriteTexture(g.queue, &{texture = t.texture, mipLevel = level}, raw_data(texels), uint(at.x * at.y * 2), &{bytesPerRow = at.x * 2, rowsPerImage = at.y}, &{at.x, at.y, 1})
		at = halve(texels, at)
	}
	texture_group(g, s, &t)
	return
}

// Halved in place: the ways added up, and made 1 long again.
@(private)
normal_halve :: proc(texels: [][2]i8, size: [2]u32) -> [2]u32 {
	to := [2]u32{max(size.x / 2, 1), max(size.y / 2, 1)}
	for y in 0 ..< to.y do for x in 0 ..< to.x {
		sum: [3]f32
		for fy in y * size.y / to.y ..< (y + 1) * size.y / to.y do for fx in x * size.x / to.x ..< (x + 1) * size.x / to.x {
			n := linalg.array_cast(texels[fy * size.x + fx], f32) / 127
			sum += {n.x, n.y, math.sqrt(max(1 - n.x * n.x - n.y * n.y, 0))}
		}
		n := linalg.normalize0(sum) * 127
		texels[y * to.x + x] = {i8(math.round(n.x)), i8(math.round(n.y))}
	}
	return to
}

// shine: solid_shine's, normal: solid_normal's, glow: solid_texture's; nil or empty: none.
// fuzz: as Solid_Surface has it; for dark wool some 0.1. It can be changed any time.
solid_surface :: proc(g: ^gpu.Device, s: ^Solid, shine, normal: ^Solid_Texture, glow: ^Solid_Texture = nil, fuzz := [3]f32{}) -> (m: Solid_Surface) {
	m.fuzz = fuzz
	m.uneven = normal != nil && normal.view != nil
	e := [4]wgpu.BindGroupEntry{
		{binding = 0, textureView = shine.view if shine != nil && shine.view != nil else s.white.view},
		{binding = 1, sampler = s.smooth},
		{binding = 2, textureView = normal.view if m.uneven else s.white.view},
		{binding = 3, textureView = glow.view if glow != nil && glow.view != nil else s.white.view},
	}
	m.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "solid surface", layout = s.surfaces, entryCount = len(e), entries = &e[0]})
	return
}

solid_surface_free :: proc(m: ^Solid_Surface) {
	if m.group != nil do wgpu.BindGroupRelease(m.group)
	m^ = {}
}

// Halved in place, each the average of those under it; its new size.
@(private)
shine_halve :: proc(texels: [][2]u8, size: [2]u32) -> [2]u32 {
	to := [2]u32{max(size.x / 2, 1), max(size.y / 2, 1)}
	for y in 0 ..< to.y do for x in 0 ..< to.x {
		sum: [2]u32
		n: u32
		for fy in y * size.y / to.y ..< (y + 1) * size.y / to.y do for fx in x * size.x / to.x ..< (x + 1) * size.x / to.x {
			sum += linalg.array_cast(texels[fy * size.x + fx], u32)
			n += 1
		}
		texels[y * to.x + x] = linalg.array_cast((sum + n / 2) / n, u8)
	}
	return to
}

@(private = "file")
texture_group :: proc(g: ^gpu.Device, s: ^Solid, t: ^Solid_Texture, smooth := false) {
	t.view = wgpu.TextureCreateView(t.texture, nil)
	e := [2]wgpu.BindGroupEntry{{binding = 0, textureView = t.view}, {binding = 1, sampler = s.slanted if smooth else s.sampler}}
	t.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "solid texture", layout = s.bgl[1], entryCount = len(e), entries = &e[0]})
}

// w x h texels, straight alpha. smooth: near by not the texels as they are but what
// lies between them, and sharp where it is seen aslant: for cloth, faces, photographs;
// not for what was drawn texel by texel.
solid_texture :: proc(g: ^gpu.Device, s: ^Solid, w, h: u32, texels: [][4]u8, smooth := false) -> (t: Solid_Texture) {
	assert(len(texels) >= int(w * h))
	for c in texels[:w * h] do if c.a < 128 {
		t.cut = true
		break
	}
	mips := solid_mips(w, h, texels)
	defer solid_mips_free(mips)
	t.texture = wgpu.DeviceCreateTexture(g.device, &{
		label = "solid", usage = {.TextureBinding, .CopyDst}, dimension = ._2D,
		size = {w, h, 1}, format = .RGBA8Unorm, mipLevelCount = u32(len(mips) + 1), sampleCount = 1,
	})
	write :: proc(g: ^gpu.Device, t: wgpu.Texture, level: int, m: Mip) {
		wgpu.QueueWriteTexture(g.queue, &{texture = t, mipLevel = u32(level)}, raw_data(m.texels), uint(m.w * m.h * 4), &{bytesPerRow = m.w * 4, rowsPerImage = m.h}, &{m.w, m.h, 1})
	}
	write(g, t.texture, 0, {w, h, texels})
	for m, i in mips do write(g, t.texture, i + 1, m)
	texture_group(g, s, &t, smooth)
	return
}

solid_texture_free :: proc(t: ^Solid_Texture) {
	if t.group != nil do wgpu.BindGroupRelease(t.group)
	if t.view != nil do wgpu.TextureViewRelease(t.view)
	if t.texture != nil {
		wgpu.TextureDestroy(t.texture)
		wgpu.TextureRelease(t.texture)
	}
	t^ = {}
}

// A mesh into this frame. world: its place; tint: times its colours; texture
// nil: none.
solid_add :: proc(s: ^Solid, m: Solid_Mesh, view_proj, world: Mat4, kind := Solid_Kind.Opaque, light := FLAT, tint := [4]f32{1, 1, 1, 1}, texture: ^Solid_Texture = nil, shine := DULL) {
	if m.count == 0 do return
	mapped := shine.maps != nil && shine.maps.group != nil
	shine := shine
	if !mapped || !shine.maps.uneven do shine.bump = 0
	textured := texture != nil && texture.group != nil
	add_item(s, {
		kind = kind, mesh = m, texture = texture.group if textured else s.white.group,
		shine = shine.maps.group if mapped else s.even.group,
		cut = textured && texture.cut || tint.a < 1,
	}, view_proj, world, light, tint, shine, shine.maps.fuzz if mapped else 0)
}

@(private = "file")
add_item :: proc(s: ^Solid, item: Item, view_proj, world: Mat4, light: Light, tint: [4]f32, shine := DULL, fuzz := [3]f32{}) {
	item := item
	item.lit = light.ambient < 1
	item.haze = light == HAZE
	item.lo, item.hi = box_seen(world, item.mesh.lo, item.mesh.hi)
	item.seen = box_in_view(view_proj, item.lo, item.hi)
	d := linalg.normalize0(light.dir)
	params := Item_Params{
		mvp   = view_proj * world,
		turn  = linalg.transpose(linalg.inverse(world)),
		tint  = tint,
		light = {d.x, d.y, d.z, light.ambient},
		place = world,
		shine = {shine.rough, shine.metal, shine.bump.x, shine.bump.y},
	}
	for c, i in shine.glow do params.turn[3, i] = c
	for c, i in fuzz do params.turn[i, 3] = c // times a normal's w, which is 0
	slot: [SOLID_STRIDE]u8
	(^Item_Params)(&slot)^ = params
	append(&s.items, item)
	append(&s.params, slot)
}

// The shapes made items of, and all items onto the GPU, once a frame.
@(private)
solid_ready :: proc(g: ^gpu.Device, s: ^Solid, view_proj: Mat4) {
	if s.ready do return
	s.ready = true
	// the shapes: one buffer, a part a kind
	total := len(s.opaque) + len(s.signs) + len(s.haze) + len(s.blend) + len(s.lines)
	if total > 0 {
		bytes := u64(total * size_of(Solid_Vertex))
		if bytes > s.shape_bytes {
			gpu.release_buffer(s.shape_vb)
			s.shape_bytes = max(bytes * 3 / 2, 64 * 1024) / 4 * 4
			s.shape_vb = wgpu.DeviceCreateBuffer(g.device, &{label = "solid shapes", usage = {.Vertex, .CopyDst}, size = s.shape_bytes})
		}
		first := 0
		part :: proc(g: ^gpu.Device, s: ^Solid, kind: Solid_Kind, v: []Solid_Vertex, first: ^int, view_proj: Mat4, light := FLAT) {
			if len(v) == 0 do return
			wgpu.QueueWriteBuffer(g.queue, s.shape_vb, u64(first^ * size_of(Solid_Vertex)), raw_data(v), uint(len(v) * size_of(Solid_Vertex)))
			lo, hi := box_round(v)
			add_item(s, {kind = kind, mesh = {vertices = s.shape_vb, count = u32(len(v)), lo = lo, hi = hi}, texture = s.white.group, shine = s.even.group, first = u32(first^)}, view_proj, 1, light, 1)
			first^ += len(v)
		}
		part(g, s, .Two_Sided, s.opaque[:], &first, view_proj, s.light)
		part(g, s, .Two_Sided, s.signs[:], &first, view_proj)
		part(g, s, .Lines, s.lines[:], &first, view_proj)
		part(g, s, .Blend, s.haze[:], &first, view_proj, HAZE)
		part(g, s, .Blend, s.blend[:], &first, view_proj)
	}
	if len(s.items) == 0 do return

	if len(s.items) > s.room {
		gpu.release_buffer(s.uniforms)
		if s.group != nil do wgpu.BindGroupRelease(s.group)
		lamp_groups_free(&s.lamp)
		s.room = max(len(s.items) * 3 / 2, 64)
		s.uniforms = wgpu.DeviceCreateBuffer(g.device, &{label = "solid uniforms", usage = {.Uniform, .CopyDst}, size = u64(s.room) * SOLID_STRIDE})
		s.group = solid_group(g, s, s.frame, 0)
	}
	s.how = {eye = eye_of(view_proj), dim = 1}
	lamps_ready(s, view_proj)
	wgpu.QueueWriteBuffer(g.queue, s.uniforms, 0, raw_data(s.params), uint(len(s.params) * SOLID_STRIDE))
	wgpu.QueueWriteBuffer(g.queue, s.frame, 0, &s.how, size_of(Frame_Params)) // no shadows, unless solid_shadow says so next
}

// The items and what a frame has: s.frame, or as a lamp sees it.
@(private)
solid_group :: proc(g: ^gpu.Device, s: ^Solid, frame: wgpu.Buffer, offset: u64) -> wgpu.BindGroup {
	e := [2]wgpu.BindGroupEntry{{binding = 0, buffer = s.uniforms, size = size_of(Item_Params)}, {binding = 1, buffer = frame, offset = offset, size = size_of(Frame_Params)}}
	return wgpu.DeviceCreateBindGroup(g.device, &{label = "solid", layout = s.bgl[0], entryCount = len(e), entries = &e[0]})
}

@(private)
solid_item_lamps :: proc(s: ^Solid, i: int, mask: [4]u32) {(^Item_Params)(&s.params[i]).lamps = mask}

@(private)
solid_item_place :: proc(s: ^Solid, i: int) -> Mat4 {return (^Item_Params)(&s.params[i]).place}

// Where a camera looks from, w 1; or if that is endlessly far, as without
// perspective, the way there, w 0. It is what falls on the middle of the picture
// and has no depth, whatever that is multiplied with.
eye_of :: proc(view_proj: Mat4) -> [4]f32 {
	row :: proc(m: Mat4, r: int) -> [4]f64 {return {f64(m[r, 0]), f64(m[r, 1]), f64(m[r, 2]), f64(m[r, 3])}}
	x, y, w := row(view_proj, 0), row(view_proj, 1), row(view_proj, 3)
	minor :: proc(a, b, c: [4]f64, i, j, k: int) -> f64 {
		return a[i] * (b[j] * c[k] - b[k] * c[j]) - a[j] * (b[i] * c[k] - b[k] * c[i]) + a[k] * (b[i] * c[j] - b[j] * c[i])
	}
	p := [3]f64{minor(x, y, w, 1, 2, 3), -minor(x, y, w, 0, 2, 3), minor(x, y, w, 0, 1, 3)}
	at := -minor(x, y, w, 0, 1, 2)
	far := linalg.length(w.xyz) == 0
	if !far do p /= at
	else {
		p = linalg.normalize0(p)
		if linalg.dot(row(view_proj, 2).xyz, p) > 0 do p = -p // depth grows away from it
	}
	return {f32(p.x), f32(p.y), f32(p.z), 0 if far else 1}
}

// Item i, with the pipeline that is set. frame: solid_group's; nil: the scene's.
@(private)
solid_draw_item :: proc(s: ^Solid, pass: wgpu.RenderPassEncoder, item: Item, i: int, frame: wgpu.BindGroup = nil) {
	wgpu.RenderPassEncoderSetBindGroup(pass, 0, frame if frame != nil else s.group, {u32(i) * SOLID_STRIDE})
	wgpu.RenderPassEncoderSetBindGroup(pass, 1, item.texture)
	wgpu.RenderPassEncoderSetBindGroup(pass, 3, item.shine)
	wgpu.RenderPassEncoderSetVertexBuffer(pass, 0, item.mesh.vertices, 0, wgpu.WHOLE_SIZE)
	if item.mesh.indices != nil {
		wgpu.RenderPassEncoderSetIndexBuffer(pass, item.mesh.indices, .Uint32, 0, wgpu.WHOLE_SIZE)
		wgpu.RenderPassEncoderDrawIndexed(pass, item.mesh.count, 1, 0, 0, 0)
	} else {
		wgpu.RenderPassEncoderDraw(pass, item.mesh.count, 1, item.first, 0)
	}
}

// Everything added since the last time, into a pass whose depth target is of
// DEPTH_FORMAT, and forgets it. keep: not yet, a solid_shade or solid_haze comes
// after. haze: what is see-through too; not, when solid_haze draws it.
solid_draw :: proc(g: ^gpu.Device, s: ^Solid, pass: wgpu.RenderPassEncoder, view_proj: Mat4, keep := false, haze := true) {
	solid_ready(g, s, view_proj)
	defer if !keep do solid_forget(s)
	for kind in ([]Solid_Kind{.Opaque, .Two_Sided, .Lines, .Blend}) {
		if kind == .Blend && !haze do break
		set := false
		for item, i in s.items do if item.kind == kind && item.seen {
			if !set {
				wgpu.RenderPassEncoderSetPipeline(pass, s.pipelines[kind])
				wgpu.RenderPassEncoderSetBindGroup(pass, 2, s.shadow.group)
			}
			set = true
			solid_draw_item(s, pass, item, i)
		}
	}
}

@(private)
solid_forget :: proc(s: ^Solid) {
	clear(&s.opaque)
	clear(&s.signs)
	clear(&s.blend)
	clear(&s.haze)
	clear(&s.lines)
	clear(&s.lamps)
	clear(&s.items)
	clear(&s.params)
	s.sign, s.ready = false, false
}

// ---------------------------------------------------------------------------
// Shapes, in world space, in one flat colour; see-through ones apart. A
// Shapes can also be filled once and made a mesh of (solid_mesh).
// ---------------------------------------------------------------------------

shapes_destroy :: proc(s: ^Shapes) {
	delete(s.opaque)
	delete(s.blend)
	delete(s.haze)
	delete(s.lines)
	delete(s.signs)
	delete(s.lamps)
	s^ = {}
}

shape_triangle :: proc(s: ^Shapes, a, b, c: [3]f32, colour: [4]u8) {
	n := linalg.normalize0(linalg.cross(b - a, c - a))
	to := (&s.blend if s.sign else &s.haze) if colour.a < 255 else &s.signs if s.sign else &s.opaque
	append(to, Solid_Vertex{pos = a, normal = n, colour = colour}, Solid_Vertex{pos = b, normal = n, colour = colour}, Solid_Vertex{pos = c, normal = n, colour = colour})
}

// a b c d in turn round it
shape_quad :: proc(s: ^Shapes, a, b, c, d: [3]f32, colour: [4]u8) {
	shape_triangle(s, a, b, c, colour)
	shape_triangle(s, a, c, d, colour)
}

shape_line :: proc(s: ^Shapes, a, b: [3]f32, colour: [4]u8) {
	append(&s.lines, Solid_Vertex{pos = a, colour = colour}, Solid_Vertex{pos = b, colour = colour})
}

@(private = "file")
box_corner :: proc(centre, size: [3]f32, k: int) -> [3]f32 {
	return centre + size * 0.5 * {1 if k & 1 != 0 else -1, 1 if k & 2 != 0 else -1, 1 if k & 4 != 0 else -1}
}

shape_box :: proc(s: ^Shapes, centre, size: [3]f32, colour: [4]u8) {
	FACES :: [6][4]int{{1, 3, 7, 5}, {0, 4, 6, 2}, {2, 6, 7, 3}, {0, 1, 5, 4}, {4, 5, 7, 6}, {0, 2, 3, 1}} // counter-clockwise from outside
	for f in FACES do shape_quad(s, box_corner(centre, size, f[0]), box_corner(centre, size, f[1]), box_corner(centre, size, f[2]), box_corner(centre, size, f[3]), colour)
}

shape_box_edges :: proc(s: ^Shapes, centre, size: [3]f32, colour: [4]u8) {
	for a in 0 ..< 8 do for bit in ([3]int{1, 2, 4}) do if a & bit == 0 do shape_line(s, box_corner(centre, size, a), box_corner(centre, size, a | bit), colour)
}

// A tube from a to b, closed at both ends.
shape_cylinder :: proc(s: ^Shapes, a, b: [3]f32, radius: f32, sides: int, colour: [4]u8) {
	u, v, ok := across(b - a)
	if !ok do return
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		shape_quad(s, a + p, a + q, b + q, b + p, colour)
		shape_triangle(s, b, b + p, b + q, colour)
		shape_triangle(s, a, a + q, a + p, colour)
	}
}

shape_sphere :: proc(s: ^Shapes, centre: [3]f32, radius: f32, colour: [4]u8, rings := 12, sides := 16) {
	u, v := [3]f32{1, 0, 0}, [3]f32{0, 0, -1}
	for r in 0 ..< rings do band(s, centre, centre, {0, 1, 0}, u, v, radius, -0.5 + f32(r) / f32(rings), -0.5 + f32(r + 1) / f32(rings), sides, colour)
}

// A tube from a to b with round ends beyond them.
shape_capsule :: proc(s: ^Shapes, a, b: [3]f32, radius: f32, colour: [4]u8, rings := 6, sides := 12) {
	u, v, ok := across(b - a)
	if !ok {
		shape_sphere(s, a, radius, colour)
		return
	}
	axis := linalg.normalize(b - a)
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		shape_quad(s, a + p, a + q, b + q, b + p, colour)
	}
	for r in 0 ..< rings {
		lo, hi := f32(r) / f32(2 * rings), f32(r + 1) / f32(2 * rings)
		band(s, b, b, axis, u, v, radius, lo, hi, sides, colour)
		band(s, a, a, axis, u, v, radius, -hi, -lo, sides, colour)
	}
}

// Two axes across `along`, so that (u, v, along) is right-handed.
@(private = "file")
across :: proc(along: [3]f32) -> (u, v: [3]f32, ok: bool) {
	l := linalg.length(along)
	if !(l > 1e-20) do return
	d := along / l
	u = linalg.normalize(linalg.cross([3]f32{0, 0, 1} if abs(d.z) < 0.9 else [3]f32{1, 0, 0}, d))
	return u, linalg.cross(d, u), true
}

@(private = "file")
round :: proc(u, v: [3]f32, radius: f32, i, sides: int) -> [3]f32 {
	sn, cs := math.sincos(2 * math.PI * f32(i % sides) / f32(sides))
	return (u * cs + v * sn) * radius
}

// The part of a sphere between two latitudes, in half turns (-0.5 to 0.5).
@(private = "file")
band :: proc(s: ^Shapes, lo_centre, hi_centre, axis, u, v: [3]f32, radius, lo, hi: f32, sides: int, colour: [4]u8) {
	sl, cl := math.sincos(lo * math.PI)
	sh, ch := math.sincos(hi * math.PI)
	for i in 0 ..< sides {
		p, q := round(u, v, radius, i, sides), round(u, v, radius, i + 1, sides)
		a, b := lo_centre + p * cl + axis * sl * radius, lo_centre + q * cl + axis * sl * radius
		c, d := hi_centre + q * ch + axis * sh * radius, hi_centre + p * ch + axis * sh * radius
		if lo > -0.5 do shape_triangle(s, a, b, c, colour) // at a pole one of the two has no area
		else do shape_triangle(s, a, c, d, colour)
		if lo > -0.5 && hi < 0.5 do shape_triangle(s, a, c, d, colour)
	}
}
