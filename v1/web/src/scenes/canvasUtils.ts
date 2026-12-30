import * as THREE from "three";

/**
 * Create a crisp high-DPI CanvasTexture (or safe 1x1 DataTexture when running under Node tests).
 */
export function createHiDpiCanvasTexture(
  width: number,
  height: number,
  draw: (ctx: CanvasRenderingContext2D, w: number, h: number) => void,
): THREE.Texture {
  if (typeof document === "undefined") {
    const tex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    tex.needsUpdate = true;
    return tex;
  }

  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, width, height);
    draw(ctx, width, height);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Dispose a cache of shared materials and any attached Texture maps.
 */
export function disposeSharedMaterialMap(
  materials: Map<string, THREE.Material>,
): void {
  for (const mat of materials.values()) {
    const rec = mat as unknown as Record<string, unknown>;
    for (const val of Object.values(rec)) {
      if (val instanceof THREE.Texture) {
        val.dispose();
      }
    }
    mat.dispose();
  }
  materials.clear();
}
