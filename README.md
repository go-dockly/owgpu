# owgpu

What our Odin programs on WebGPU (`vendor:wgpu`) have in common: a device, a window and basic drawing. It knows nothing of the programs that use it.

| Package | What |
|---|---|
| `gpu/` | the device and surface; submit, read back a buffer or a texture |
| `window/` | a GLFW window, its keyboard and mouse, its frames; a hidden one for pictures and checks |
| `glb/` | `.glb` models as triangles, without a GPU: in one piece, or `apart`, with their nodes and the clips that move them |
| `imgui/` | Dear ImGui on `window/` and `draw/mesh.odin`: `window.odin` begins with how. Its bindings are `imgui/lib/`; `imgui/build.sh` builds the library they want, once |
| `draw/` | lit meshes, how they shine (rough, metal), the pale edge of wool and their normal maps, their textures averaged from afar, what glows by itself, and flat shapes with depth (`solid.odin`), the sun's shadows on them and on a capture they stand in, by night too (`shadow.odin`), lamps, fires and flashes that light what is round them, with shadows (`lamp.odin`), less light where things come close to one another (`contact.odin`), lines, rectangles and text in points (`canvas.odin`), a UI toolkit's triangles (`mesh.odin`), render targets, one of them for smooth edges (`target.odin`), cameras |

Used by [osplat](https://github.com/go-dockly/osplat) (`gpu/`, `draw/mesh.odin`), [commandos](https://github.com/go-dockly/commandos), [sandtable](https://github.com/go-dockly/sandtable) and [sandbox](https://github.com/go-dockly/sandbox).

## Use

Check it out beside the program and import it by path:

```
dev/
  owgpu/
  commandos/     import "../owgpu/window"
```

`window/window.odin` begins with the loop a program needs.

Four things are off until a program asks for them, and without them every picture is as it was:

| What | How |
|---|---|
| smooth edges, four places a pixel | `solid_init(g, SMOOTH_SAMPLES)`, and the scene's pass into a `Smooth` (`draw/target.odin`). Whatever else draws into that pass needs as many |
| shade where things touch | `solid_contact` after `solid_shadow` (`draw/contact.odin`). It draws the things once more. Stand-ins neither give nor take any |
| textures smooth near by and sharp aslant | `solid_texture(.., smooth = true)`, for each that wants it |
| the pale edge of wool | `solid_surface(.., fuzz = {0.18, 0.2, 0.18})`, for a material |

## Toolchain

- **Odin** `dev-2026-11:9a699168` with wgpu-native **v29.0.1.1**; any other release panics with "wgpu-native version mismatch". The release zips have no top folder, and Odin looks under `vendor/wgpu/lib/<release name>/`:
  ```
  cd "$(odin root)/vendor/wgpu/lib"
  for v in release debug; do
    curl -fLO https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-macos-aarch64-$v.zip
    unzip -oq wgpu-macos-aarch64-$v.zip -d wgpu-macos-aarch64-$v && rm wgpu-macos-aarch64-$v.zip
  done
  ```
- **GLFW**: `brew install glfw`.
- **cgltf**, for `glb/` (commandos, sandtable) and sandbox, does not come built: `sh "$(odin root)/vendor/cgltf/src/build_cgltf.sh"`, once.
- **Dear ImGui**, for `imgui/` (sandbox): `imgui/build.sh`, once; it wants git, python3 and a C++ compiler.
- **Linux**: build Odin at the same commit (`llvm-18-dev`), the `wgpu-linux-x86_64-*` zips, `bash build_stb.sh` in `vendor/stb/src`; without a GPU, Mesa's lavapipe under Xvfb.

`.github/actions/setup` does the Linux part in CI, for the programs' too.

## Test

```
for p in gpu window draw glb imgui; do odin check $p -no-entry-point -vet -strict-style; done
odin test window
odin test draw
odin test glb
odin test imgui
```

The font in `assets/fonts` is JetBrains Mono, under the OFL beside it.
