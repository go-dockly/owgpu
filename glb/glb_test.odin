package glb

// odin test glb
//
// testdata/car.glb is made by testdata/car_glb.py, which says what is in it.

import "core:math/linalg"
import "core:os"
import "core:strings"
import "core:testing"

CAR :: #directory + "../testdata/car.glb"

@(private = "file")
near :: proc(a, b: [3]f32) -> bool {
	return linalg.length(a - b) < 1e-3
}

@(test)
nodes_stand_where_the_file_puts_them :: proc(t: ^testing.T) {
	m, err := load(CAR)
	testing.expect_value(t, err, "")
	defer destroy(&m)
	testing.expect_value(t, len(m.parts), 7) // body, cabin, grille, four wheels
	// the wheels, squares turned by 45 degrees, stand on y = 0 and are the widest
	testing.expect(t, near(m.lo, {-0.925, 0, -2}), "low corner")
	testing.expect(t, near(m.hi, {0.925, 1.6, 2.1}), "high corner")
}

@(test)
materials_and_images :: proc(t: ^testing.T) {
	m, _ := load(CAR)
	defer destroy(&m)
	testing.expect_value(t, len(m.materials), 5) // the four, after the one for parts without
	testing.expect_value(t, m.materials[0], DULL)
	body, wheel := m.materials[m.parts[0].material], m.materials[2]
	testing.expect_value(t, body.image, 0)
	testing.expect_value(t, wheel.image, -1)
	testing.expect_value(t, wheel.shine, -1)
	testing.expect(t, wheel.metal < 1, "nobody said chrome")
	testing.expect(t, linalg.length(wheel.colour - {0.12, 0.12, 0.14, 1}) < 1e-6)
	testing.expect_value(t, m.images[0].w, 32)
	testing.expect_value(t, m.images[0].texels[0], [4]u8{150, 30, 30, 255})
	testing.expect_value(t, m.images[0].texels[12 * 32], [4]u8{230, 220, 190, 255})
	testing.expect_value(t, m.images[1].texels[0].a, 0) // the grille's gaps
}

// Every triangle's normals agree with its winding: the right wheels' turned
// with their nodes, the left ones' made, as their mesh has none.
@(test)
normals_follow_the_triangles :: proc(t: ^testing.T) {
	m, _ := load(CAR)
	defer destroy(&m)
	for p, k in m.parts {
		for i := 0; i < len(p.indices); i += 3 {
			a, b, c := p.vertices[p.indices[i]], p.vertices[p.indices[i + 1]], p.vertices[p.indices[i + 2]]
			n := linalg.normalize(linalg.cross(b.pos - a.pos, c.pos - a.pos))
			if !near(a.normal, n) || !near(b.normal, n) || !near(c.normal, n) {
				testing.expectf(t, false, "part %d, triangle %d: %v for %v", k, i / 3, a.normal, n)
				return
			}
		}
	}
}

// One triangle in three materials: rough and metal from a map, as plain factors,
// and not said at all, which is no chrome. The first glows too.
@(test)
how_a_surface_shines :: proc(t: ^testing.T) {
	TEXT :: `{"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
	"meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}, {"attributes": {"POSITION": 0}, "material": 1}, {"attributes": {"POSITION": 0}, "material": 2}]}],
	"materials": [{"emissiveFactor": [0.5, 0, 0.25], "emissiveTexture": {"index": 0}, "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 2}}, "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}, "roughnessFactor": 0.5}},
	{"pbrMetallicRoughness": {"metallicFactor": 0.25, "roughnessFactor": 0.75}}, {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}],
	"textures": [{"source": 0}],
	"images": [{"uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4XmP43+AAAARBAcD1FHggAAAAAElFTkSuQmCC"}],
	"accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]}],
	"bufferViews": [{"buffer": 0, "byteLength": 36}],
	"buffers": [{"byteLength": 36, "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]}`
	path := "glb_test_shine.gltf"
	_ = os.write_entire_file(path, transmute([]u8)string(TEXT))
	defer os.remove(path)
	m, err := load(path)
	testing.expect_value(t, err, "")
	if err != "" do return
	defer destroy(&m)
	mapped, plain, unsaid := m.materials[1], m.materials[2], m.materials[3]
	testing.expect_value(t, [3]f32{mapped.rough, mapped.metal, f32(mapped.shine)}, [3]f32{0.5, 1, 0})
	testing.expect_value(t, m.images[0].texels[0], [4]u8{255, 128, 64, 255})
	testing.expect_value(t, [3]f32{plain.rough, plain.metal, f32(plain.shine)}, [3]f32{0.75, 0.25, -1})
	testing.expect_value(t, [3]f32{unsaid.rough, unsaid.metal, f32(unsaid.shine)}, [3]f32{1, 0, -1})
	testing.expect_value(t, mapped.glow, [3]f32{1, 0, 0.5})
	testing.expect_value(t, [2]int{mapped.glows, plain.glows}, [2]int{0, -1})
	testing.expect_value(t, plain.glow, [3]f32{})
}

// Green goes up the image, unless the tangents a model brings say otherwise: here
// a square seen from in front, its image upright, with the third axis up and down.
@(test)
which_way_green_leans :: proc(t: ^testing.T) {
	HEAD :: `{"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
	"meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}, "indices": 4, "material": 0}]}],
	"materials": [{"normalTexture": {"index": 0, "scale": 0.5}}], "textures": [{"source": 0}],
	"images": [{"uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4XmP43+AAAARBAcD1FHggAAAAAElFTkSuQmCC"}],
	"accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
	{"bufferView": 0, "byteOffset": 48, "componentType": 5126, "count": 4, "type": "VEC3"}, {"bufferView": 0, "byteOffset": 96, "componentType": 5126, "count": 4, "type": "VEC2"},
	{"bufferView": 0, "byteOffset": 128, "componentType": 5126, "count": 4, "type": "VEC4"}, {"bufferView": 0, "byteOffset": 192, "componentType": 5123, "count": 6, "type": "SCALAR"}],
	"bufferViews": [{"buffer": 0, "byteLength": 204}], "buffers": [{"byteLength": 204, "uri": "data:application/octet-stream;base64,`
	UP :: "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAgD8AAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAgD8AAIA/AACAPwAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AACAPwAAAAAAAAAAAACAPwAAgD8AAAAAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAIA/AAABAAIAAAACAAMA"
	DOWN :: "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAACAPwAAgD8AAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAgD8AAIA/AACAPwAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIC/AACAPwAAAAAAAAAAAACAvwAAgD8AAAAAAAAAAAAAgL8AAIA/AAAAAAAAAAAAAIC/AAABAAIAAAACAAMA"
	for data, i in ([]string{UP, DOWN}) {
		path := "glb_test_green.gltf"
		text := strings.concatenate({HEAD, data, `"}]}`}, context.temp_allocator)
		_ = os.write_entire_file(path, transmute([]u8)text)
		defer os.remove(path)
		m, err := load(path)
		testing.expect_value(t, err, "")
		if err != "" do return
		defer destroy(&m)
		testing.expect_value(t, m.materials[1].normal, 0)
		testing.expect_value(t, m.materials[1].bump, [2]f32{0.5, 0.5 if i == 0 else -0.5})
	}
}

@(test)
what_is_no_model_is_said :: proc(t: ^testing.T) {
	for path in ([]string{"nowhere.glb", #file}) {
		_, err := load(path)
		testing.expect(t, err != "", path)
	}
	// cut short
	whole, _ := os.read_entire_file(CAR, context.temp_allocator)
	cut := "glb_test_cut.glb"
	_ = os.write_entire_file(cut, whole[:len(whole) / 2])
	defer os.remove(cut)
	_, err := load(cut)
	testing.expect(t, err != "", "a file cut short")
}
