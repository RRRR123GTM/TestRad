# Providentia V5 — DirectX 12 SM 5.1 Port (NVIDIA GTX 1080+)

Full 1-to-1 native C++17 / DirectX 12 port of Providentia V5 Radiance Cascades, targeting `D3D_FEATURE_LEVEL_12_0` and Shader Model 5.1 (Pascal / GTX 1080 and newer GPUs).

## Feature Parity with WebGPU
- **Interactive Dear ImGui UI**: Top-left live telemetry HUD, Top-right mode switch (`Fly Look` / `Move (M)` / `Hide Panel` / `Hide HUD (H)`), full `Scene & Lighting` inspector drawer, and bottom timeline bar.
- **Radiance GI Modes**: `Live`, `Every N Frames` (`1..30`), and **`Baked`** multi-bounce GI (`1x / 8x / 12x / 24x` passes, automatic `STALE` detection, and `Re-Bake Lighting (B)`), plus editable `Radiance Volume` (`Fit Room`, `2.5x Out`, Origin/Size sliders) and `Debug Cascade Bounds (G)`.
- **Full `.gltf` / `.glb` & `.obj` Import**: Static, multi-primitive, hierarchical **skinned meshes** with `LINEAR`/`STEP`/`CUBICSPLINE` skeletal animation clips, per-mesh clip/speed/pose scrubbing, $O(N)$ bottom-up BVH refitting, and Windows WIC decoding of embedded PBR textures (`Albedo`, `Metallic/Roughness`, `Normal`, `Emissive`). Supports both the `Upload Mesh` button and drag-and-drop onto the viewport.
- **Viewport Picking, Gizmos & Dragging (`Move (M)` mode)**: Projective 2D light handles and selected mesh reticles, direct click-and-drag translation on meshes, lights, and room walls with `View / X / Y / Z` axis constraints and mouse-wheel depth control.
- **Hybrid BVH Raytracing + Rasterizer-Only Mode**: SAH BVH + TLAS over visible meshes, or `Rasterizer Only (Keep GI)` with dynamic per-light perspective/cubemap/ortho hardware shadow maps.
- **Post & Atmosphere**: Half-res SSAO with `SSAO Intensity` slider, Volumetric single-scattering (`Moody Rays` / `Subtle Haze` presets), PBR shading with clearcoat & mirror reflections, Temporal AA, ACES Filmic tonemapping, and **PNG screenshot export**.

## Build Instructions (Windows 10/11 + Visual Studio 2022)
CMake automatically fetches **Dear ImGui v1.90.8** (or uses `dx12/third_party/imgui` if provided offline):

```powershell
cd dx12
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\ProvidentiaDX12.exe
```

Requirements:
- Windows 10/11 SDK (`d3d12`, `dxgi`, `d3dcompiler`, `windowscodecs`, `comdlg32`, `shell32`, `ole32`)
- C++17 toolchain (MSVC 2022) and CMake 3.20+
- DirectX 12 GPU supporting `D3D_FEATURE_LEVEL_12_0` (tested for NVIDIA GTX 1080 Pascal architecture)

## Controls & Shortcuts
| Key / Action | Function |
|---|---|
| `WASD` + `Space`/`E` / `Shift`/`Q` | 6-DOF Fly Camera |
| Right-Mouse Drag | Rotate Camera (works in both Look and Move modes) |
| Left-Mouse Click / Drag (`Move` mode) | Pick & drag meshes, light gizmos, or room walls (`View / X / Y / Z` axis) |
| Mouse Wheel | Adjust drag depth while dragging, or camera fly speed |
| `M` | Toggle `Fly Look` / `Move` cursor mode |
| `1`..`5` | Switch Scenes (`Studio Room`, `Swarm`, `Color Bleed`, `Apertures`, `Neon Pulse`) |
| `P` | Pause / Resume animation |
| `Left` / `Right` Arrow | Scrub global animation time `-0.5s` / `+0.5s` |
| `B` | Switch to Baked mode / Trigger multi-bounce Radiance bake |
| `Tab` | Toggle `Free-Fly` / `Shadertoy Orbit` camera |
| `R` | Reset Camera (`Shift+R` toggles Rasterizer-Only mode) |
| `H` | Toggle HUD visibility |
| `G` | Toggle Cascade Bounds debug overlay |
| `F1`..`F4` | Quality Preset (`Low` / `Medium` / `High` / `Ultra`) |
| `Ctrl+O` or Drag & Drop | Load `.obj`, `.glb`, or `.gltf` mesh |
