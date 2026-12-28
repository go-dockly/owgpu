package imgui_layer

// Dear ImGui on owgpu. This file needs no window: a context, and what ImGui drew as
// triangles in a draw.Mesh (draw/mesh.odin), so none of ImGui's own backends is used
// and wgpu-native's version is no concern of its. window.odin is the rest for a program
// on owgpu's window: input in, a frame, the pass.
//
// The widgets are the bindings', lib/ (imgui/build.sh builds the library they want):
//
//   import "../owgpu/imgui"
//   import im "../owgpu/imgui/lib"

import "core:fmt"
import "core:mem"

import "../draw"
import "../gpu"
import im "lib"

// A context, or false if the library isn't the one the bindings are for. Fonts are the
// caller's to add; textures are made as ImGui asks for them.
context_make :: proc() -> (ctx: ^im.Context, ok: bool) {
	if !im.DebugCheckVersionAndDataLayout(im.VERSION, size_of(im.IO), size_of(im.Style), size_of(im.Vec2), size_of(im.Vec4), size_of(im.DrawVert), size_of(im.DrawIdx)) {
		fmt.eprintfln("imgui: the library is Dear ImGui %s, the bindings want %s: run owgpu's imgui/build.sh", im.GetVersion(), im.VERSION)
		return nil, false
	}
	ctx = im.CreateContext()
	io := im.GetIO()
	io.IniFilename = nil // no imgui.ini beside people's files
	io.LogFilename = nil
	io.BackendFlags += {.RendererHasVtxOffset, .RendererHasTextures}
	return ctx, true
}

context_destroy :: proc(ctx: ^im.Context, m: ^draw.Mesh) {
	if ctx == nil do return
	im.SetCurrentContext(ctx)
	textures := im.GetPlatformIO().Textures
	for t in textures.Data[:textures.Size] do texture_free(m, t)
	im.DestroyContext(ctx)
}

// What ImGui drew (GetDrawData, after Render) as the mesh's picture, in place of its last.
mesh_fill :: proc(g: ^gpu.Device, m: ^draw.Mesh, d: ^im.DrawData) {
	if d.Textures != nil do for t in d.Textures.Data[:d.Textures.Size] do texture_sync(g, m, t)
	draw.mesh_clear(m)
	at := [2]f32{d.DisplayPos.x, d.DisplayPos.y}
	for list in d.CmdLists.Data[:d.CmdLists.Size] {
		base := u32(len(m.vertices))
		for v in list.VtxBuffer.Data[:list.VtxBuffer.Size] {
			append(&m.vertices, draw.Mesh_Vertex{{v.pos.x - at.x, v.pos.y - at.y}, {v.uv.x, v.uv.y}, transmute([4]u8)v.col}) // ImGui packs R first in memory
		}
		for &cmd in list.CmdBuffer.Data[:list.CmdBuffer.Size] {
			if cmd.UserCallback != nil do continue // render state is the mesh's own
			first := u32(len(m.indices))
			for i in list.IdxBuffer.Data[cmd.IdxOffset:][:cmd.ElemCount] do append(&m.indices, base + cmd.VtxOffset + u32(i))
			c := cmd.ClipRect
			append(&m.parts, draw.Mesh_Part{
				texture = u64(im.DrawCmd_GetTexID(&cmd)), clip = {c.x - at.x, c.y - at.y, c.z - at.x, c.w - at.y}, first = first, count = cmd.ElemCount,
			})
		}
	}
}

// Fonts are rasterised as they are needed (ImGui 1.92): the atlas asks to be made,
// written to in places, and replaced when it grows.
@(private)
texture_sync :: proc(g: ^gpu.Device, m: ^draw.Mesh, t: ^im.TextureData) {
	#partial switch t.Status {
	case .WantCreate:
		assert(t.Format == .RGBA32)
		w, h := u32(t.Width), u32(t.Height)
		id := draw.mesh_texture(g, m, w, h, mem.byte_slice(t.Pixels, int(w * h * 4)))
		im.TextureData_SetTexID(t, im.TextureID(id))
		im.TextureData_SetStatus(t, .OK)
	case .WantUpdates:
		stride := u32(t.Width) * 4
		all := mem.byte_slice(t.Pixels, int(stride) * int(t.Height))
		for r in t.Updates.Data[:t.Updates.Size] {
			from := int(r.y) * int(stride) + int(r.x) * 4
			draw.mesh_texture_write(g, m, u64(t.TexID), u32(r.x), u32(r.y), u32(r.w), u32(r.h), all[from:], stride)
		}
		im.TextureData_SetStatus(t, .OK)
	case .WantDestroy:
		if t.UnusedFrames > 0 do texture_free(m, t)
	}
}

@(private)
texture_free :: proc(m: ^draw.Mesh, t: ^im.TextureData) {
	if t.TexID != 0 do draw.mesh_texture_free(m, u64(t.TexID))
	im.TextureData_SetTexID(t, 0)
	im.TextureData_SetStatus(t, .Destroyed)
}
