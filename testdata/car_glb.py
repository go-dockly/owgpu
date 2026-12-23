# A made-up car for the checks and the tests: python3 testdata/car_glb.py OUT.glb
# Small, but with what a real GLB has: nested nodes with a turn and a scale, a
# texture, plain colours, indices of 16 and 32 bits, wheels with normals and
# without, and an alpha-cut grille. 4 m long, wheels at y = 0, front at +z.
import io, json, struct, sys
import numpy as np
from PIL import Image

binary, views, accessors, meshes, nodes = bytearray(), [], [], [], []

def view(data):
    while len(binary) % 4:
        binary.append(0)
    views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
    binary.extend(data)
    return len(views) - 1

def accessor(a, kind, component, bounds=False):
    acc = {"bufferView": view(a.tobytes()), "componentType": component, "count": len(a), "type": kind}
    if bounds:
        acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
    accessors.append(acc)
    return len(accessors) - 1

def box(size, material, normals=True, wide=False):
    p, n, t, idx = [], [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
            c = np.eye(3)[axis] * sign
            if sign < 0:
                u, v = v, u
            first = len(p)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p.append((c + a * u + b * v) * 0.5 * np.array(size))
                n.append(c)
                t.append(((a + 1) / 2, (b + 1) / 2))
            idx += [first, first + 1, first + 2, first, first + 2, first + 3]
    attributes = {"POSITION": accessor(np.array(p, "<f4"), "VEC3", 5126, True), "TEXCOORD_0": accessor(np.array(t, "<f4"), "VEC2", 5126)}
    if normals:
        attributes["NORMAL"] = accessor(np.array(n, "<f4"), "VEC3", 5126)
    indices = accessor(np.array(idx, "<u4" if wide else "<u2"), "SCALAR", 5125 if wide else 5123)
    meshes.append({"primitives": [{"attributes": attributes, "indices": indices, "material": material}]})
    return len(meshes) - 1

def png(pixels):
    f = io.BytesIO()
    Image.fromarray(pixels).save(f, "PNG")
    return view(f.getvalue())

paint = np.zeros((32, 32, 4), "u1")
paint[:] = (150, 30, 30, 255)
paint[12:16] = (230, 220, 190, 255)
grille = np.zeros((16, 16, 4), "u1")
grille[:] = (40, 40, 44, 255)
grille[::4] = 0
images = [{"bufferView": png(paint), "mimeType": "image/png"}, {"bufferView": png(grille), "mimeType": "image/png"}]
materials = [
    {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
    {"pbrMetallicRoughness": {"baseColorFactor": [0.12, 0.12, 0.14, 1]}},
    {"pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}, "alphaMode": "MASK"},
    {"pbrMetallicRoughness": {"baseColorFactor": [0.35, 0.5, 0.6, 1]}},
]
body = box((1.7, 0.6, 4), 0)
cabin = box((1.5, 0.6, 2), 3, wide=True)
wheels = {-0.8: box((1, 1, 1), 1, normals=False), 0.8: box((1, 1, 1), 1)}
front = box((1.2, 0.35, 0.1), 2)
nodes.append({"mesh": body, "translation": [0, 0.7, 0], "children": [1, 2]})
nodes.append({"mesh": cabin, "translation": [0, 0.6, -0.2]})
nodes.append({"mesh": front, "translation": [0, 0, 2.05]})
for x in (-0.8, 0.8):
    for z in (-1.3, 1.3):
        s = 0.7 / 2 ** 0.5  # a square turned by 45 degrees stands 0.7 high
        nodes.append({"mesh": wheels[x], "translation": [x, 0.35, z], "rotation": [0.3826834, 0, 0, 0.9238795], "scale": [0.25, s, s]})
gltf = {
    "asset": {"version": "2.0", "generator": "sandtable testdata/car_glb.py"},
    "scene": 0, "scenes": [{"nodes": [0, 3, 4, 5, 6]}], "nodes": nodes, "meshes": meshes,
    "materials": materials, "textures": [{"source": 0}, {"source": 1}], "images": images,
    "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
}
while len(binary) % 4:
    binary.append(0)
gltf["buffers"][0]["byteLength"] = len(binary)
text = json.dumps(gltf).encode()
text += b" " * (-len(text) % 4)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary)))
    f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
    f.write(struct.pack("<II", len(binary), 0x004E4942) + bytes(binary))
