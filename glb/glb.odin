package glb

// .glb and .gltf models as plain triangles, without a window or a GPU.
//
// load: every mesh of every node, moved to where its node stands, so a model
// is one piece in metres, at rest. For what never moves in itself: a crate, a
// parked car.
//
// load(path, apart = true): every mesh in its own node's space, with the nodes
// (nodes.odin) and the clips that move them. For machines, whose parts are
// stiff and turn on each other: a train, a gun. Characters bend, and are the
// sandbox's.
//
// Of the materials the base colour is read, how rough and how metallic they are,
// each a factor and a texture, their normal maps, and how they glow.
// Colours are taken as they are stored, as the splats' are. Skins and morph targets are left at rest.

import "core:encoding/base64"
import "core:fmt"
import "core:math/linalg"
import "core:os"
import "core:path/filepath"
import "core:strings"

import "vendor:cgltf"
import stbi "vendor:stb/image"

Vertex :: struct {
	pos:    [3]f32,
	normal: [3]f32,
	uv:     [2]f32,
	colour: [4]u8,
}

// Triangles of one material.
Part :: struct {
	vertices: []Vertex,
	indices:  []u32,
	material: int,
	node:     int, // into nodes, whose space it is in; 0 and the model's if not apart
}

Material :: struct {
	colour: [4]f32, // times the image's, if there is one
	image:  int,    // into images; -1: none
	rough:  f32,    // 0 a mirror, 1 dull; times the green of `shine`
	metal:  f32,    // 0 or 1, and between them where a texel has both; times its blue
	shine:  int,    // into images; -1: none
	normal: int,    // into images; -1: none. Red leans along u, green up the image, against v
	bump:   [2]f32, // how much of its red and green counts; the green less than 0 where the model's own tangents say it leans down the image
	glow:   [3]f32, // light of its own, not as it is stored; times the image's
	glows:  int,    // into images, a colour as it is stored; -1: none
}

// Of a part without a material, or one that says nothing of it.
DULL :: Material{1, -1, 1, 0, -1, -1, 0, 0, -1}

Image :: struct {
	w, h:   int,
	texels: [][4]u8, // rows from the top, straight alpha
}

Model :: struct {
	parts:     []Part,
	materials: []Material, // the first is for parts without one
	images:    []Image,
	lo, hi:    [3]f32, // bounds, at rest
	nodes:     []Node, // apart only
	clips:     []Clip, // apart only
}

is_path :: proc(path: string) -> bool {
	lower := strings.to_lower(path, context.temp_allocator)
	return strings.has_suffix(lower, ".glb") || strings.has_suffix(lower, ".gltf")
}

// err is "" if it loaded; it is temp allocated. An image that cannot be read
// is left out and said, the rest of the model still loads.
load :: proc(path: string, apart := false) -> (m: Model, err: string) {
	if !os.is_file(path) || !is_path(path) do return {}, "not a .glb / .gltf file"
	cpath := strings.clone_to_cstring(path, context.temp_allocator)
	data, res := cgltf.parse_file({}, cpath)
	if res != .success do return {}, fmt.tprintf("not a glTF that can be read (%v)", res)
	defer cgltf.free(data)
	if res = cgltf.load_buffers({}, data, cpath); res != .success do return {}, fmt.tprintf("its buffers cannot be read (%v)", res)
	if res = cgltf.validate(data); res != .success do return {}, fmt.tprintf("damaged (%v)", res)

	m.images = make([]Image, len(data.images))
	used := make([]bool, len(data.images), context.temp_allocator) // by something that is read
	for &mat in data.materials {
		pbr := &mat.pbr_metallic_roughness
		for t in ([]^cgltf.texture{pbr.base_color_texture.texture, pbr.metallic_roughness_texture.texture, mat.normal_texture.texture, mat.emissive_texture.texture}) do if t != nil && t.image_ != nil do used[cgltf.image_index(data, t.image_)] = true
	}
	for &im, i in data.images {
		if !used[i] do continue
		read: bool
		m.images[i], read = load_image(&im, filepath.dir(path))
		if !read do fmt.eprintfln("model %s: image %d cannot be read, drawn without it", path, i)
	}
	m.materials = make([]Material, len(data.materials) + 1)
	m.materials[0] = DULL
	for &mat, i in data.materials {
		out := DULL
		image_of :: proc(m: Model, data: ^cgltf.data, t: ^cgltf.texture) -> int {
			if t == nil || t.image_ == nil do return -1
			k := int(cgltf.image_index(data, t.image_))
			return k if len(m.images[k].texels) > 0 else -1
		}
		if out.normal = image_of(m, data, mat.normal_texture.texture); out.normal >= 0 do out.bump = mat.normal_texture.scale
		if out.glow = mat.emissive_factor; out.glow != 0 {
			out.glows = image_of(m, data, mat.emissive_texture.texture)
			if mat.has_emissive_strength do out.glow *= mat.emissive_strength.emissive_strength
		}
		if mat.has_pbr_metallic_roughness {
			pbr := &mat.pbr_metallic_roughness
			out.colour = pbr.base_color_factor
			out.image = image_of(m, data, pbr.base_color_texture.texture)
			out.shine = image_of(m, data, pbr.metallic_roughness_texture.texture)
			out.rough, out.metal = pbr.roughness_factor, pbr.metallic_factor
			// glTF takes 1 for a factor that is left out, meaning the texture's. With
			// none to say otherwise that is a colour somebody forgot to say more of,
			// and not chrome
			if out.shine < 0 && out.metal == 1 do out.metal = 0
		}
		m.materials[i + 1] = out
	}

	parts := make([dynamic]Part)
	for &node, ni in data.nodes {
		if node.mesh == nil do continue
		world: Mat4 = 1
		if !apart do cgltf.node_transform_world(&node, raw_data(&world))
		for &prim in node.mesh.primitives {
			if prim.type != .triangles do continue
			material, uv_set := 0, 0
			if prim.material != nil {
				material = int(cgltf.material_index(data, prim.material)) + 1
				uv_set = int(prim.material.pbr_metallic_roughness.base_color_texture.texcoord)
			}
			if p, ok := load_part(&prim, world, material, uv_set); ok {
				if apart do p.node = ni
				if mat := &m.materials[material]; mat.bump.y > 0 && green_down(&prim, p) do mat.bump.y = -mat.bump.y
				append(&parts, p)
			}
		}
	}
	m.parts = parts[:]
	if len(parts) == 0 {
		destroy(&m)
		return {}, "no triangles in it"
	}
	if apart {
		m.nodes = load_nodes(data)
		m.clips = load_clips(data)
	}
	m.lo, m.hi = max(f32), min(f32)
	places := rest(m, context.temp_allocator)
	for p in m.parts do for v in p.vertices {
		at := v.pos
		if apart do at = (places[p.node] * [4]f32{at.x, at.y, at.z, 1}).xyz
		m.lo, m.hi = linalg.min(m.lo, at), linalg.max(m.hi, at)
	}
	return m, ""
}

destroy :: proc(m: ^Model) {
	for p in m.parts {
		delete(p.vertices)
		delete(p.indices)
	}
	for im in m.images do delete(im.texels)
	destroy_nodes(m)
	delete(m.parts)
	delete(m.materials)
	delete(m.images)
	m^ = {}
}

@(private)
load_part :: proc(prim: ^cgltf.primitive, world: matrix[4, 4]f32, material, uv_set: int) -> (p: Part, ok: bool) {
	pos := cgltf.find_accessor(prim, .position, 0)
	if pos == nil || pos.count == 0 do return
	normal := cgltf.find_accessor(prim, .normal, 0)
	uv := cgltf.find_accessor(prim, .texcoord, i32(uv_set))
	colour := cgltf.find_accessor(prim, .color, 0)

	p.material = material
	p.vertices = make([]Vertex, pos.count)
	turn := linalg.transpose(linalg.inverse(world)) // normals stay square to a scaled surface
	for &v, i in p.vertices {
		q := [4]f32{0, 0, 0, 1}
		_ = cgltf.accessor_read_float(pos, uint(i), raw_data(&q), 3)
		v.pos = (world * q).xyz
		if normal != nil {
			n: [4]f32
			_ = cgltf.accessor_read_float(normal, uint(i), raw_data(&n), 3)
			v.normal = linalg.normalize0((turn * n).xyz)
		}
		if uv != nil do _ = cgltf.accessor_read_float(uv, uint(i), raw_data(&v.uv), 2)
		c := [4]f32{1, 1, 1, 1}
		if colour != nil do _ = cgltf.accessor_read_float(colour, uint(i), raw_data(&c), 4 if colour.type == .vec4 else 3)
		for ch in 0 ..< 4 do v.colour[ch] = u8(clamp(c[ch], 0, 1) * 255 + 0.5)
	}
	if prim.indices != nil {
		p.indices = make([]u32, prim.indices.count)
		for &k, i in p.indices do k = u32(cgltf.accessor_read_index(prim.indices, uint(i)))
	} else {
		p.indices = make([]u32, pos.count)
		for &k, i in p.indices do k = u32(i)
	}
	whole := len(p.indices) / 3 * 3
	for k in p.indices do if int(k) >= len(p.vertices) do whole = 0
	if whole == 0 {
		delete(p.vertices)
		delete(p.indices)
		return {}, false
	}

	if normal == nil { // each triangle flat, with its own corners, as glTF asks
		flat := make([]Vertex, whole)
		for t := 0; t < whole; t += 3 {
			for k in 0 ..< 3 do flat[t + k] = p.vertices[p.indices[t + k]]
			n := linalg.normalize0(linalg.cross(flat[t + 1].pos - flat[t].pos, flat[t + 2].pos - flat[t].pos))
			for k in 0 ..< 3 do flat[t + k].normal = n
		}
		delete(p.vertices)
		delete(p.indices)
		p.vertices = flat
		p.indices = make([]u32, whole)
		for &k, i in p.indices do k = u32(i)
	}
	return p, true
}

// Whether a part's own tangents have its normal map's green lean along v, which
// goes down the image. glTF means it to go up, but leaves it to the tangents, and
// not every exporter heeds that. false if it has none.
@(private)
green_down :: proc(prim: ^cgltf.primitive, p: Part) -> bool {
	tangent := cgltf.find_accessor(prim, .tangent, 0)
	if tangent == nil || int(tangent.count) != len(p.vertices) do return false
	down := 0
	step := max(len(p.indices) / 3 / 1000, 1) * 3
	for i := 0; i + 2 < len(p.indices); i += step {
		a, b, c := p.vertices[p.indices[i]], p.vertices[p.indices[i + 1]], p.vertices[p.indices[i + 2]]
		// from in front, u to the right: with w 1 the third axis, N x T, is up there.
		// And so is v, where the image is not mirrored: its triangles go round the
		// same way as those of the surface
		t: [4]f32
		_ = cgltf.accessor_read_float(tangent, uint(p.indices[i]), raw_data(&t), 4)
		u, v := b.uv - a.uv, c.uv - a.uv
		area := u.x * v.y - u.y * v.x
		face := linalg.dot(linalg.cross(b.pos - a.pos, c.pos - a.pos), a.normal)
		if area == 0 || face == 0 || t.w == 0 do continue
		down += 1 if (area > 0) == (face > 0) == (t.w > 0) else -1
	}
	return down > 0
}

// From inside the file, a data: address or a file beside it.
@(private)
load_image :: proc(im: ^cgltf.image, dir: string) -> (out: Image, ok: bool) {
	bytes: []u8
	uri := string(im.uri)
	switch {
	case im.buffer_view != nil:
		bytes = cgltf.buffer_view_data(im.buffer_view)[:im.buffer_view.size]
	case strings.has_prefix(uri, "data:"):
		comma := strings.index(uri, ";base64,")
		if comma < 0 do return
		derr: base64.Error
		bytes, derr = base64.decode(uri[comma + len(";base64,"):], allocator = context.temp_allocator)
		if derr != nil do return
	case len(uri) > 0:
		name := strings.clone_to_cstring(uri, context.temp_allocator)
		n := cgltf.decode_uri(([^]u8)(name))
		path, _ := filepath.join({dir, string(([^]u8)(name)[:n])}, context.temp_allocator)
		rerr: os.Error
		bytes, rerr = os.read_entire_file(path, context.temp_allocator)
		if rerr != nil do return
	case:
		return
	}
	w, h, channels: i32
	px := stbi.load_from_memory(raw_data(bytes), i32(len(bytes)), &w, &h, &channels, 4)
	if px == nil do return
	defer stbi.image_free(px)
	out.w, out.h = int(w), int(h)
	out.texels = make([][4]u8, out.w * out.h)
	copy(out.texels, ([^][4]u8)(px)[:len(out.texels)])
	return out, true
}
