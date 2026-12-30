import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeOutCubic,
  lerp,
  orientCylinderBetween,
  setupStudioLighting,
} from "../engine3d/primitives.ts";
import {
  createHiDpiCanvasTexture,
  disposeSharedMaterialMap,
} from "./canvasUtils.ts";
import {
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

export interface BridgesIslandState {
  id: number;
  r: number;
  c: number;
  target: number;
  current: number;
  component: number;
}

export interface BridgesEdgeState {
  r1: number;
  c1: number;
  r2: number;
  c2: number;
  count: number;
}

export interface BridgesState {
  rows: number;
  cols: number;
  islands: BridgesIslandState[];
  bridges: BridgesEdgeState[];
}

interface BridgesMeta {
  satisfied?: number;
  total_islands?: number;
  components?: number;
  total_steps?: number;
  solved?: boolean;
}

interface BridgesHint {
  type?: string;
  r1?: number;
  c1?: number;
  r2?: number;
  c2?: number;
  count?: number;
  prev_count?: number;
}

interface IslandVisual {
  id: number;
  r: number;
  c: number;
  target: number;
  badgeMesh: THREE.Mesh;
  ringMat: THREE.MeshStandardMaterial;
  islandBodyMat: THREE.MeshStandardMaterial;
}

interface BridgeBeamVisual {
  key: string;
  group: THREE.Group;
  count: number;
  isNew: boolean;
  beamMat: THREE.MeshStandardMaterial;
}

const COMPONENT_HUES: number[] = [
  0x38bdf8, // Sky Cyan
  0xf472b6, // Coral Pink
  0xfacc15, // Sun Gold
  0xa78bfa, // Violet
  0x2dd4bf, // Teal
  0xfb923c, // Amber Coral
  0x60a5fa, // Cobalt Blue
  0xa3e635, // Lime
];

const ISLAND_TOP_Y = 0.24;
const BRIDGE_Y = 0.16;

export function buildBridgesSignature(st: BridgesState): string {
  const islands = [...(st.islands ?? [])]
    .sort((a, b) => a.r - b.r || a.c - b.c)
    .map((isl) => `${isl.r},${isl.c}:${isl.target}`)
    .join(";");
  return `${st.rows || 7}x${st.cols || 7}|${islands}`;
}

function edgeKey(r1: number, c1: number, r2: number, c2: number): string {
  return `${r1},${c1}-${r2},${c2}`;
}

export class BridgesSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private islandsGroup = new THREE.Group();
  private bridgesGroup = new THREE.Group();

  private waterMesh: THREE.Mesh | null = null;
  private islandVisuals = new Map<number, IslandVisual>();
  private bridgeVisuals = new Map<string, BridgeBeamVisual>();
  private prevBridgeCounts = new Map<string, number>();

  private rows = 7;
  private cols = 7;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private reefGeom: THREE.BufferGeometry | null = null;
  private islandGeom: THREE.BufferGeometry | null = null;
  private ringGeom: THREE.BufferGeometry | null = null;
  private digitDiscGeom: THREE.BufferGeometry | null = null;
  private unitBeamGeom: THREE.BufferGeometry | null = null;
  private unitCableGeom: THREE.BufferGeometry | null = null;
  private pierPostGeom: THREE.BufferGeometry | null = null;

  private reefMat: THREE.MeshStandardMaterial | null = null;
  private steelCableMat: THREE.MeshStandardMaterial | null = null;
  private digitMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as BridgesState;
    const span = Math.max(7, st.rows || 7, st.cols || 7);
    setupStudioLighting(scene, {
      backgroundHex: 0x071426,
      fogHex: 0x071426,
      fogNear: 28,
      fogFar: 88,
      keyPosition: [span * 0.9, span * 1.4, span * 1.0],
      shadowExtent: span * 0.85,
    });

    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.islandsGroup);
    this.root.add(this.bridgesGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as BridgesState;
    const span = Math.max(6, st.rows || 7, st.cols || 7);
    return {
      position: [0, span * 1.15 + 0.8, span * 0.88 + 0.6],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.reefGeom = new THREE.CylinderGeometry(0.41, 0.48, 0.18, 22);
    this.reefGeom.userData.shared = true;

    this.islandGeom = new THREE.CylinderGeometry(0.35, 0.4, 0.24, 24);
    this.islandGeom.userData.shared = true;

    this.ringGeom = new THREE.TorusGeometry(0.44, 0.026, 10, 28);
    this.ringGeom.rotateX(Math.PI / 2);
    this.ringGeom.userData.shared = true;

    this.digitDiscGeom = new THREE.PlaneGeometry(0.54, 0.54);
    this.digitDiscGeom.userData.shared = true;

    this.unitBeamGeom = new THREE.BoxGeometry(1, 0.075, 0.14);
    this.unitBeamGeom.userData.shared = true;

    this.unitCableGeom = new THREE.CylinderGeometry(1, 1, 1, 10);
    this.unitCableGeom.userData.shared = true;

    this.pierPostGeom = new THREE.CylinderGeometry(0.032, 0.038, 0.22, 10);
    this.pierPostGeom.userData.shared = true;

    this.reefMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.86,
      metalness: 0.08,
    });
    this.reefMat.userData.shared = true;

    this.steelCableMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.28,
      metalness: 0.78,
    });
    this.steelCableMat.userData.shared = true;
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private getDegreeDigitMaterial(
    target: number,
    status: "normal" | "satisfied" | "over" | "solved",
  ): THREE.MeshStandardMaterial {
    const key = `${target}:${status}`;
    const existing = this.digitMaterials.get(key);
    if (existing) return existing;

    let bg = "rgba(241, 232, 212, 0.92)";
    let fg = "#1e293b";
    let border = "#94a3b8";
    let emissive = 0x000000;
    let emissiveInt = 0;

    if (status === "solved" || status === "satisfied") {
      bg = "rgba(6, 78, 59, 0.95)";
      fg = "#6ee7b7";
      border = "#10b981";
      emissive = 0x10b981;
      emissiveInt = status === "solved" ? 0.65 : 0.48;
    } else if (status === "over") {
      bg = "rgba(127, 29, 29, 0.95)";
      fg = "#fecaca";
      border = "#ef4444";
      emissive = 0xef4444;
      emissiveInt = 0.65;
    }

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, 54, 0, Math.PI * 2);
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.lineWidth = 7;
      ctx.strokeStyle = border;
      ctx.stroke();

      ctx.fillStyle = fg;
      ctx.font = "800 68px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(target), w / 2, h / 2 + 2);
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive,
      emissiveMap: emissive ? tex : null,
      emissiveIntensity: emissiveInt,
      transparent: true,
      roughness: 0.3,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.digitMaterials.set(key, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.islandsGroup);
    this.islandsGroup.clear();
    disposeObject3D(this.bridgesGroup);
    this.bridgesGroup.clear();

    this.waterMesh = null;
    this.islandVisuals.clear();
    this.bridgeVisuals.clear();
    this.prevBridgeCounts.clear();

    const st = snapshot.state as unknown as BridgesState;
    this.rows = Math.max(2, st.rows || 7);
    this.cols = Math.max(2, st.cols || 7);
    this.boardSignature = buildBridgesSignature(st);

    const oceanW = this.cols + 1.8;
    const oceanD = this.rows + 1.8;

    // Deep abyssal seabed base
    const seabed = new THREE.Mesh(
      createRoundedBoxGeometry(oceanW + 0.36, 0.24, oceanD + 0.36, 0.2, 2),
      new THREE.MeshStandardMaterial({
        color: 0x061d34,
        roughness: 0.85,
        metalness: 0.14,
      }),
    );
    seabed.position.y = -0.22;
    seabed.receiveShadow = true;
    this.staticGroup.add(seabed);

    // Translucent deep cerulean ocean surface
    const waterMat = new THREE.MeshPhysicalMaterial({
      color: 0x0284c7,
      emissive: 0x0c4a6e,
      emissiveIntensity: 0.32,
      roughness: 0.16,
      metalness: 0.08,
      clearcoat: 0.85,
      clearcoatRoughness: 0.14,
      transparent: true,
      opacity: 0.78,
    });
    this.waterMesh = new THREE.Mesh(
      createRoundedBoxGeometry(oceanW, 0.12, oceanD, 0.14, 2),
      waterMat,
    );
    this.waterMesh.position.y = -0.06;
    this.waterMesh.receiveShadow = true;
    this.staticGroup.add(this.waterMesh);

    // Subtle nautical grid lines below water surface
    const gridHelper = new THREE.GridHelper(
      Math.max(this.rows, this.cols),
      Math.max(this.rows, this.cols),
      0x0ea5e9,
      0x075985,
    );
    gridHelper.position.y = -0.02;
    const gMat = gridHelper.material as THREE.Material;
    gMat.transparent = true;
    gMat.opacity = 0.22;
    this.staticGroup.add(gridHelper);

    // Build sculpted 3D sandy/stone islands
    for (const isl of st.islands ?? []) {
      const [wx, wz] = this.gridToWorld(isl.r, isl.c);
      const grp = new THREE.Group();
      grp.position.set(wx, 0, wz);

      const reef = new THREE.Mesh(this.reefGeom!, this.reefMat!);
      reef.position.y = 0.02;
      reef.receiveShadow = true;
      grp.add(reef);

      const islandBodyMat = new THREE.MeshStandardMaterial({
        color: 0xd6c3a5,
        roughness: 0.65,
        metalness: 0.05,
      });
      const islandBody = new THREE.Mesh(this.islandGeom!, islandBodyMat);
      islandBody.position.y = 0.12;
      islandBody.castShadow = true;
      islandBody.receiveShadow = true;
      grp.add(islandBody);

      const ringMat = new THREE.MeshStandardMaterial({
        color: 0x475569,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: 0.3,
        metalness: 0.35,
      });
      const ring = new THREE.Mesh(this.ringGeom!, ringMat);
      ring.position.y = 0.02;
      grp.add(ring);

      const badgeMesh = new THREE.Mesh(
        this.digitDiscGeom!,
        this.getDegreeDigitMaterial(isl.target, "normal"),
      );
      badgeMesh.rotation.x = -Math.PI / 2;
      badgeMesh.position.y = ISLAND_TOP_Y + 0.008;
      grp.add(badgeMesh);

      this.islandsGroup.add(grp);
      this.islandVisuals.set(isl.id, {
        id: isl.id,
        r: isl.r,
        c: isl.c,
        target: isl.target,
        badgeMesh,
        ringMat,
        islandBodyMat,
      });
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as BridgesState;
    const meta = (snapshot.meta ?? {}) as BridgesMeta;
    const hint = (snapshot.anim_hint ?? {}) as BridgesHint;

    this.solved = Boolean(meta.solved);

    const nextSig = buildBridgesSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.islandVisuals.size === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const snapInstant = boardRebuilt || animateMs <= 0 || hint.type === "idle";

    // Update island degree badges & component halo rings
    for (const isl of st.islands ?? []) {
      const iv = this.islandVisuals.get(isl.id);
      if (!iv) continue;

      let status: "normal" | "satisfied" | "over" | "solved" = "normal";
      if (this.solved) {
        status = "solved";
      } else if (isl.current > isl.target) {
        status = "over";
      } else if (isl.current === isl.target) {
        status = "satisfied";
      }
      iv.badgeMesh.material = this.getDegreeDigitMaterial(isl.target, status);

      if (this.solved) {
        iv.ringMat.color.setHex(0x10b981);
        iv.ringMat.emissive.setHex(0x34d399);
        iv.ringMat.emissiveIntensity = 0.8;
        iv.islandBodyMat.color.setHex(0xe2e8f0);
      } else if (isl.current > isl.target) {
        iv.ringMat.color.setHex(0xef4444);
        iv.ringMat.emissive.setHex(0xef4444);
        iv.ringMat.emissiveIntensity = 0.85;
        iv.islandBodyMat.color.setHex(0xfca5a5);
      } else if (isl.current > 0) {
        const compColor = COMPONENT_HUES[isl.component % COMPONENT_HUES.length];
        iv.ringMat.color.setHex(compColor);
        iv.ringMat.emissive.setHex(compColor);
        iv.ringMat.emissiveIntensity = isl.current === isl.target ? 0.62 : 0.4;
        iv.islandBodyMat.color.setHex(0xd6c3a5);
      } else {
        iv.ringMat.color.setHex(0x475569);
        iv.ringMat.emissive.setHex(0x000000);
        iv.ringMat.emissiveIntensity = 0;
        iv.islandBodyMat.color.setHex(0xd6c3a5);
      }
    }

    // Rebuild active bridge spans cleanly
    disposeObject3D(this.bridgesGroup);
    this.bridgesGroup.clear();
    this.bridgeVisuals.clear();

    const nextCounts = new Map<string, number>();
    for (const br of st.bridges ?? []) {
      const k = edgeKey(br.r1, br.c1, br.r2, br.c2);
      nextCounts.set(k, br.count);
      const prev = this.prevBridgeCounts.get(k) ?? 0;
      const isNew = !snapInstant && br.count > prev;
      const vis = this.createBridgeVisual(br, isNew);
      this.bridgesGroup.add(vis.group);
      this.bridgeVisuals.set(k, vis);
    }
    this.prevBridgeCounts = nextCounts;

    this.animElapsed = 0;
    this.animDuration = !snapInstant && animateMs > 0 ? Math.max(0.08, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private createBridgeVisual(
    br: BridgesEdgeState,
    isNew: boolean,
  ): BridgeBeamVisual {
    const [x1, z1] = this.gridToWorld(br.r1, br.c1);
    const [x2, z2] = this.gridToWorld(br.r2, br.c2);
    const isHorizontal = br.r1 === br.r2;
    const spanDist = Math.hypot(x2 - x1, z2 - z1);
    const beamLen = Math.max(0.24, spanDist - 0.56);

    const group = new THREE.Group();
    group.position.set((x1 + x2) * 0.5, BRIDGE_Y, (z1 + z2) * 0.5);
    if (!isHorizontal) {
      group.rotation.y = Math.PI / 2;
    }

    const beamMat = new THREE.MeshStandardMaterial({
      color: this.solved ? 0x10b981 : isNew ? 0x38bdf8 : 0xc28e5c,
      emissive: this.solved ? 0x059669 : isNew ? 0x0284c7 : 0x000000,
      emissiveIntensity: this.solved ? 0.35 : isNew ? 0.45 : 0,
      roughness: 0.42,
      metalness: 0.16,
    });

    const offsets = br.count >= 2 ? [-0.13, 0.13] : [0];
    for (const offZ of offsets) {
      // Timber plank deck
      const deck = new THREE.Mesh(this.unitBeamGeom!, beamMat);
      deck.position.set(0, 0, offZ);
      deck.scale.set(beamLen, 1, 1);
      deck.castShadow = true;
      deck.receiveShadow = true;
      group.add(deck);

      // End support piers & steel suspension rail
      const halfL = beamLen * 0.44;
      const postA = new THREE.Mesh(this.pierPostGeom!, this.steelCableMat!);
      postA.position.set(-halfL, 0.06, offZ);
      group.add(postA);

      const postB = new THREE.Mesh(this.pierPostGeom!, this.steelCableMat!);
      postB.position.set(halfL, 0.06, offZ);
      group.add(postB);

      const rail = new THREE.Mesh(this.unitCableGeom!, this.steelCableMat!);
      orientCylinderBetween(
        rail,
        new THREE.Vector3(-halfL, 0.15, offZ),
        new THREE.Vector3(halfL, 0.15, offZ),
        0.02,
      );
      group.add(rail);
    }

    return {
      key: edgeKey(br.r1, br.c1, br.r2, br.c2),
      group,
      count: br.count,
      isNew,
      beamMat,
    };
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);
    for (const vis of this.bridgeVisuals.values()) {
      if (vis.isNew && t < 1) {
        const sx = lerp(0.08, 1.0, eased);
        vis.group.scale.set(sx, lerp(0.5, 1.0, eased), 1);
        vis.group.position.y = lerp(BRIDGE_Y + 0.18, BRIDGE_Y, eased);
      } else {
        vis.group.scale.set(1, 1, 1);
        vis.group.position.y = BRIDGE_Y;
      }
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncAnimation(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.waterMesh) {
      this.waterMesh.position.y = -0.06 + Math.sin(this.clockSec * 1.4) * 0.012;
    }

    if (this.solved) {
      const shimmer = 0.25 + 0.25 * Math.sin(this.clockSec * 3.8);
      for (const vis of this.bridgeVisuals.values()) {
        vis.beamMat.emissiveIntensity = shimmer;
      }
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.reefGeom?.dispose();
    this.islandGeom?.dispose();
    this.ringGeom?.dispose();
    this.digitDiscGeom?.dispose();
    this.unitBeamGeom?.dispose();
    this.unitCableGeom?.dispose();
    this.pierPostGeom?.dispose();

    this.reefMat?.dispose();
    this.steelCableMat?.dispose();

    this.reefGeom = null;
    this.islandGeom = null;
    this.ringGeom = null;
    this.digitDiscGeom = null;
    this.unitBeamGeom = null;
    this.unitCableGeom = null;
    this.pierPostGeom = null;
    this.reefMat = null;
    this.steelCableMat = null;
    this.waterMesh = null;

    disposeSharedMaterialMap(this.digitMaterials);
    this.islandVisuals.clear();
    this.bridgeVisuals.clear();
  }
}

registerScene("bridges", () => new BridgesSceneRenderer());
