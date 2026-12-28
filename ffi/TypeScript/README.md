# quick-3d TypeScript / WASM Declarations

Typed declarations in [`quick3d.d.ts`](quick3d.d.ts) describe the browser WebGPU/WASM API emitted by `wasm-bindgen`:

- **`WasmSceneViewer`** (`examples-wasm/src/scene.rs`, built with `--example wasm_scene --no-default-features --features webgpu,wasm-export`)
- **`BackendCapabilities` / `BackendCapabilitiesJson`**, **`RenderStats` / `WasmFrameStatsJson`**, **`WebGpuBackendPreference`**, **`WebGpuConfig`**, **`TonemapMode`**, **`PostPassName`**, and **`WebGpuRendererContract`** (mirroring `src/renderer/wasm.rs` and `src/backend/webgpu/mod.rs`)
- **`describeScene` / `start`** (`examples-wasm/src/lib.rs`, built with `--example wasm_triangle --no-default-features --features wasm-export`)
- **`BackendKindCode`** (`0 = Auto`, `1 = Vulkan`, `2 = Metal`, `3 = WebGpu`), matching `quick3d.h`

## Building the WebGPU WASM bundle

```sh
cargo build --example wasm_scene --release --target wasm32-unknown-unknown \
    --no-default-features --features webgpu,wasm-export
wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_scene.wasm \
    --target web --out-dir examples-wasm/web/pkg-scene
```

## Example usage

```ts
import init, {
  WasmSceneViewer,
  type BackendCapabilitiesJson,
  type WasmFrameStatsJson,
} from "./pkg-scene/wasm_scene";

await init();
const canvas = document.getElementById("viewport") as HTMLCanvasElement;
const viewer = await WasmSceneViewer.create(canvas, false);

const caps = JSON.parse(viewer.capabilitiesJson()) as BackendCapabilitiesJson;
if (!caps.compute) {
  console.warn("Running on downlevel fallback:", viewer.featureReport());
}

const stats = JSON.parse(viewer.renderFrame(1 / 60)) as WasmFrameStatsJson;
console.log(`${stats.backend} (${stats.adapter}): ${stats.draw_calls} draws`);
```
