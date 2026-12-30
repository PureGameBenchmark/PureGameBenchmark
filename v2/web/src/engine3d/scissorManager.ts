import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { CameraPreset, GameSceneRenderer } from "../scenes/registry.ts";
import { createSceneRenderer } from "../scenes/registry.ts";
import type { Snapshot } from "../types.ts";

export interface ManagedPane {
  id: string;
  overlayEl: HTMLElement;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  rendererImpl: GameSceneRenderer | null;
  gameId: string | null;
  defaultPreset: CameraPreset;
  baseDistance: number;
}

export interface PaneDescriptor {
  id: string;
  overlayEl: HTMLElement;
  initialSnapshot?: Snapshot | null;
}

const DEFAULT_PRESET: CameraPreset = {
  position: [0, 6, 10],
  target: [0, 0, 0],
  fov: 45,
};

function presetsDiffer(a: CameraPreset, b: CameraPreset): boolean {
  const eps = 1e-3;
  for (let i = 0; i < 3; i++) {
    if (
      Math.abs(a.position[i] - b.position[i]) > eps ||
      Math.abs(a.target[i] - b.target[i]) > eps
    ) {
      return true;
    }
  }
  return (
    Math.abs((a.fov ?? 45) - (b.fov ?? 45)) > eps ||
    Math.abs((a.maxPolarAngle ?? Math.PI * 0.495) - (b.maxPolarAngle ?? Math.PI * 0.495)) > eps
  );
}

/**
 * Manages a single shared WebGLRenderer rendering 1..3 independent
 * THREE.Scene + PerspectiveCamera viewports using setViewport + setScissor.
 * Each pane binds its own OrbitControls strictly to its own overlay DOM <div>.
 */
export class ScissorManager {
  private containerEl: HTMLElement;
  private canvas: HTMLCanvasElement;
  private glRenderer: THREE.WebGLRenderer | null = null;
  private panes: ManagedPane[] = [];
  private resizeObserver: ResizeObserver;
  private rafId: number | null = null;
  private lastTimeMs = 0;
  private syncCamera = false;
  private isPropagatingSync = false;
  private onFrameTick?: (dtSec: number) => void;
  private webglError = false;
  private tempSpherical = new THREE.Spherical();
  private tempOffset = new THREE.Vector3();

  constructor(containerEl: HTMLElement, onFrameTick?: (dtSec: number) => void) {
    this.containerEl = containerEl;
    this.onFrameTick = onFrameTick;

    this.canvas = document.createElement("canvas");
    this.canvas.className = "scissor-webgl-canvas";
    this.canvas.setAttribute("aria-hidden", "true");
    this.containerEl.prepend(this.canvas);

    try {
      this.glRenderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
      this.glRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.glRenderer.shadowMap.enabled = true;
      this.glRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
      this.glRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.glRenderer.toneMappingExposure = 1.08;
      this.glRenderer.setClearColor(0x090f1d, 1);
    } catch {
      this.webglError = true;
      this.glRenderer = null;
      this.canvas.style.display = "none";
    }

    this.resizeObserver = new ResizeObserver(() => {
      this.syncRendererSize();
    });
    this.resizeObserver.observe(this.containerEl);
    window.addEventListener("resize", this.handleWindowResize);

    this.syncRendererSize();
    this.startLoop();
  }

  private handleWindowResize = (): void => {
    this.syncRendererSize();
  };

  isWebGLAvailable(): boolean {
    return !this.webglError && this.glRenderer !== null;
  }

  setSyncCamera(enabled: boolean): void {
    this.syncCamera = enabled;
  }

  getSyncCamera(): boolean {
    return this.syncCamera;
  }

  /**
   * Replace active panes (1..3). Each pane receives its own Scene, Camera, and OrbitControls
   * attached strictly to `desc.overlayEl` (never to the shared <canvas>).
   */
  setPanes(descriptors: readonly PaneDescriptor[]): void {
    this.clearPanes();

    for (const desc of descriptors) {
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 250);
      camera.position.set(...DEFAULT_PRESET.position);

      const controls = new OrbitControls(camera, desc.overlayEl);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.minDistance = 2.0;
      controls.maxDistance = 110.0;
      controls.maxPolarAngle = Math.PI * 0.495;
      controls.target.set(...DEFAULT_PRESET.target);
      controls.update();

      const pane: ManagedPane = {
        id: desc.id,
        overlayEl: desc.overlayEl,
        scene,
        camera,
        controls,
        rendererImpl: null,
        gameId: null,
        defaultPreset: { ...DEFAULT_PRESET },
        baseDistance: new THREE.Vector3(...DEFAULT_PRESET.position).distanceTo(
          new THREE.Vector3(...DEFAULT_PRESET.target),
        ),
      };

      controls.addEventListener("change", () => {
        if (!this.syncCamera || this.isPropagatingSync) {
          return;
        }
        this.propagateCameraFrom(pane);
      });

      this.resizeObserver.observe(desc.overlayEl);
      this.panes.push(pane);

      if (desc.initialSnapshot) {
        this.updatePaneSnapshot(desc.id, desc.initialSnapshot, 0);
      }
    }

    this.syncRendererSize();
  }

  getPane(paneId: string): ManagedPane | undefined {
    return this.panes.find((p) => p.id === paneId);
  }

  updatePaneSnapshot(paneId: string, snapshot: Snapshot | null, animateMs = 180): void {
    const pane = this.getPane(paneId);
    if (!pane || !snapshot) {
      return;
    }

    if (pane.gameId !== snapshot.game_id || !pane.rendererImpl) {
      if (pane.rendererImpl) {
        pane.rendererImpl.dispose();
      }
      this.disposeSceneLights(pane.scene);
      pane.scene.clear();
      const impl = createSceneRenderer(snapshot.game_id);
      impl.init(pane.scene, snapshot);
      pane.rendererImpl = impl;
      pane.gameId = snapshot.game_id;

      const preset = impl.getCameraPreset?.(snapshot) ?? DEFAULT_PRESET;
      this.applyCameraPreset(pane, preset);
    } else if (pane.rendererImpl.getCameraPreset) {
      const nextPreset = pane.rendererImpl.getCameraPreset(snapshot);
      if (presetsDiffer(pane.defaultPreset, nextPreset)) {
        if (animateMs <= 0) {
          this.applyCameraPreset(pane, nextPreset);
        } else {
          pane.defaultPreset = {
            position: [...nextPreset.position],
            target: [...nextPreset.target],
            fov: nextPreset.fov ?? 45,
            maxPolarAngle: nextPreset.maxPolarAngle ?? Math.PI * 0.495,
          };
        }
      }
    }

    pane.rendererImpl.applySnapshot(snapshot, animateMs);
  }

  resetCameras(): void {
    this.isPropagatingSync = true;
    try {
      for (const pane of this.panes) {
        this.applyCameraPreset(pane, pane.defaultPreset);
      }
    } finally {
      this.isPropagatingSync = false;
    }
  }

  private applyCameraPreset(pane: ManagedPane, preset: CameraPreset): void {
    pane.defaultPreset = {
      position: [...preset.position],
      target: [...preset.target],
      fov: preset.fov ?? 45,
      maxPolarAngle: preset.maxPolarAngle ?? Math.PI * 0.495,
    };
    pane.camera.fov = pane.defaultPreset.fov ?? 45;
    pane.controls.maxPolarAngle = pane.defaultPreset.maxPolarAngle ?? Math.PI * 0.495;
    pane.camera.position.set(...preset.position);
    pane.controls.target.set(...preset.target);
    pane.baseDistance = Math.max(
      1,
      pane.camera.position.distanceTo(pane.controls.target),
    );
    pane.camera.updateProjectionMatrix();
    pane.controls.update();
  }

  private propagateCameraFrom(source: ManagedPane): void {
    this.isPropagatingSync = true;
    try {
      this.tempOffset.subVectors(source.camera.position, source.controls.target);
      this.tempSpherical.setFromVector3(this.tempOffset);
      const ratio = this.tempSpherical.radius / Math.max(1, source.baseDistance);

      for (const other of this.panes) {
        if (other === source) {
          continue;
        }
        const scaledSpherical = new THREE.Spherical(
          Math.max(2, ratio * other.baseDistance),
          this.tempSpherical.phi,
          this.tempSpherical.theta,
        );
        this.tempOffset.setFromSpherical(scaledSpherical);
        other.camera.position.copy(other.controls.target).add(this.tempOffset);
        other.camera.lookAt(other.controls.target);
        other.controls.update();
      }
    } finally {
      this.isPropagatingSync = false;
    }
  }

  private syncRendererSize(): void {
    if (!this.glRenderer) {
      return;
    }
    const rect = this.containerEl.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    this.glRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.glRenderer.setSize(width, height, false);
  }

  private startLoop(): void {
    this.lastTimeMs = performance.now();
    const tick = (nowMs: number): void => {
      const dtSec = Math.min(0.1, Math.max(0, (nowMs - this.lastTimeMs) / 1000));
      this.lastTimeMs = nowMs;

      if (this.onFrameTick) {
        this.onFrameTick(dtSec);
      }
      this.renderFrame(dtSec);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private renderFrame(dtSec: number): void {
    if (!this.glRenderer) {
      return;
    }
    const canvasRect = this.canvas.getBoundingClientRect();
    if (canvasRect.width <= 0 || canvasRect.height <= 0) {
      return;
    }

    this.glRenderer.setScissorTest(false);
    this.glRenderer.clear(true, true, true);
    this.glRenderer.setScissorTest(true);

    for (const pane of this.panes) {
      pane.controls.update();
      pane.rendererImpl?.update(dtSec);

      const rect = pane.overlayEl.getBoundingClientRect();
      if (rect.width <= 1 || rect.height <= 1) {
        continue;
      }

      // Skip panes completely scrolled off the shared canvas
      if (
        rect.bottom <= canvasRect.top ||
        rect.top >= canvasRect.bottom ||
        rect.right <= canvasRect.left ||
        rect.left >= canvasRect.right
      ) {
        continue;
      }

      const left = rect.left - canvasRect.left;
      const top = rect.top - canvasRect.top;
      const width = rect.width;
      const height = rect.height;
      // WebGL viewport/scissor Y originates at bottom-left
      const bottom = canvasRect.height - (top + height);

      const nextAspect = width / height;
      if (Math.abs(pane.camera.aspect - nextAspect) > 1e-4) {
        pane.camera.aspect = nextAspect;
        pane.camera.updateProjectionMatrix();
      }

      this.glRenderer.setViewport(left, bottom, width, height);
      this.glRenderer.setScissor(left, bottom, width, height);
      this.glRenderer.clearDepth();
      this.glRenderer.render(pane.scene, pane.camera);
    }
  }

  private disposeSceneLights(scene: THREE.Scene): void {
    scene.traverse((obj) => {
      const maybeLight = obj as THREE.Object3D & {
        shadow?: { map?: { dispose?: () => void } | null; dispose?: () => void };
      };
      if (maybeLight.shadow) {
        maybeLight.shadow.map?.dispose?.();
        maybeLight.shadow.dispose?.();
      }
    });
  }

  private clearPanes(): void {
    for (const pane of this.panes) {
      this.resizeObserver.unobserve(pane.overlayEl);
      pane.controls.dispose();
      pane.rendererImpl?.dispose();
      this.disposeSceneLights(pane.scene);
      pane.scene.clear();
    }
    this.panes = [];
  }

  dispose(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.clearPanes();
    this.resizeObserver.disconnect();
    window.removeEventListener("resize", this.handleWindowResize);
    if (this.glRenderer) {
      this.glRenderer.dispose();
      this.glRenderer = null;
    }
    this.canvas.remove();
  }
}
