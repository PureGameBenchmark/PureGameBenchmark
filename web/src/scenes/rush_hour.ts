import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeOutCubic,
  lerp,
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

interface RushHourVehicleState {
  id: string;
  r: number;
  c: number;
  length: number;
  orient: "H" | "V" | string;
}

interface RushHourState {
  rows: number;
  cols: number;
  exit_row: number;
  vehicles: RushHourVehicleState[];
}

interface RushHourMeta {
  total_steps?: number;
  solved?: boolean;
}

interface RushHourMoveHint {
  id?: string;
  from?: [number, number];
  to?: [number, number];
}

interface RushHourHint {
  type?: string;
  moves?: RushHourMoveHint[];
  piece?: string;
  from?: [number, number];
  to?: [number, number];
}

interface VehicleVisual {
  id: string;
  orient: string;
  length: number;
  baseY: number;
  group: THREE.Group;
  fromX: number;
  fromZ: number;
  toX: number;
  toZ: number;
}

const DECK_TOP_Y = 0.06;

const BLOCK_PALETTE: readonly { body: number; cabin: number; text: string }[] = [
  { body: 0x0284c7, cabin: 0x0c4a6e, text: "#f0f9ff" }, // sky blue
  { body: 0x0d9488, cabin: 0x134e4a, text: "#f0fdfa" }, // teal
  { body: 0xd97706, cabin: 0x78350f, text: "#fffbeb" }, // amber
  { body: 0x7c3aed, cabin: 0x3b0764, text: "#f5f3ff" }, // violet
  { body: 0x65a30d, cabin: 0x365314, text: "#f7fee7" }, // lime
  { body: 0x475569, cabin: 0x1e293b, text: "#f8fafc" }, // steel slate
  { body: 0x0891b2, cabin: 0x164e63, text: "#ecfeff" }, // cyan
  { body: 0xea580c, cabin: 0x7c2d12, text: "#fff7ed" }, // orange
  { body: 0x4f46e5, cabin: 0x1e1b4b, text: "#eef2ff" }, // indigo
  { body: 0xca8a04, cabin: 0x713f12, text: "#fefce8" }, // ochre
  { body: 0x059669, cabin: 0x064e3b, text: "#ecfdf5" }, // emerald
  { body: 0x9333ea, cabin: 0x3b0764, text: "#faf5ff" }, // purple
];

export function buildRushHourSignature(st: RushHourState): string {
  const vehicles = [...(st.vehicles ?? [])]
    .sort((a, b) => a.id.localeCompare(b.id))
    .map((v) => `${v.id}:${v.orient}:${v.length}`)
    .join(";");
  return `${st.rows || 8}x${st.cols || 8}:e${st.exit_row ?? 3}|${vehicles}`;
}

function vehicleDimensions(v: RushHourVehicleState): [number, number] {
  return v.orient === "H" ? [v.length, 1] : [1, v.length];
}

function vehicleWorldXZ(
  r: number,
  c: number,
  h: number,
  w: number,
  rows: number,
  cols: number,
): [number, number] {
  const x = c + (w - 1) * 0.5 - (cols - 1) * 0.5;
  const z = r + (h - 1) * 0.5 - (rows - 1) * 0.5;
  return [x, z];
}

function pickPalette(v: RushHourVehicleState): {
  body: number;
  cabin: number;
  text: string;
  metalness: number;
  roughness: number;
  height: number;
} {
  if (v.id === "X") {
    return {
      body: 0xdc2626,
      cabin: 0x7f1d1d,
      text: "#fef08a",
      metalness: 0.36,
      roughness: 0.2,
      height: 0.48,
    };
  }
  const idx = Math.abs(v.id.charCodeAt(0) - 65) % BLOCK_PALETTE.length;
  const entry = BLOCK_PALETTE[idx];
  return {
    body: entry.body,
    cabin: entry.cabin,
    text: entry.text,
    metalness: v.length === 3 ? 0.14 : 0.22,
    roughness: v.length === 3 ? 0.48 : 0.34,
    height: v.length === 3 ? 0.54 : 0.42,
  };
}

export class RushHourSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private vehiclesGroup = new THREE.Group();
  private vehicles = new Map<string, VehicleVisual>();
  private exitStripMat: THREE.MeshStandardMaterial | null = null;
  private gateBeaconMat: THREE.MeshStandardMaterial | null = null;

  private rows = 8;
  private cols = 8;
  private exitRow = 3;
  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private labelMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [10, 16, 10],
      shadowExtent: 9,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.vehiclesGroup);

    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = (snapshot.state ?? {}) as Partial<RushHourState>;
    const rows = st.rows || 8;
    const cols = st.cols || 8;
    const span = Math.max(rows, cols);
    return {
      position: [span * 0.26, span * 1.18, span * 0.92],
      target: [0.35, 0, -0.1],
      fov: 40,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private getIdBadgeMaterial(id: string, colorHex: string): THREE.MeshStandardMaterial {
    const key = `${id}:${colorHex}`;
    const existing = this.labelMaterials.get(key);
    if (existing) return existing;

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = "rgba(15, 23, 42, 0.58)";
      ctx.beginPath();
      ctx.arc(w / 2, h / 2, w * 0.4, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = colorHex;
      ctx.font = "800 72px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(id, w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.35,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.labelMaterials.set(key, mat);
    return mat;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.vehiclesGroup);
    this.vehiclesGroup.clear();
    this.vehicles.clear();
    this.exitStripMat = null;
    this.gateBeaconMat = null;

    const st = snapshot.state as unknown as RushHourState;
    this.rows = st.rows || 8;
    this.cols = st.cols || 8;
    this.exitRow = typeof st.exit_row === "number" ? st.exit_row : 3;
    this.boardSignature = buildRushHourSignature(st);

    const halfW = this.cols * 0.5;
    const halfD = this.rows * 0.5;

    // Dark asphalt deck bed
    const bedGeom = createRoundedBoxGeometry(this.cols + 0.2, 0.16, this.rows + 0.2, 0.06, 2);
    const bedMat = new THREE.MeshStandardMaterial({
      color: 0x161f2e,
      roughness: 0.86,
      metalness: 0.05,
    });
    const bed = new THREE.Mesh(bedGeom, bedMat);
    bed.position.y = -0.02;
    bed.receiveShadow = true;
    this.staticGroup.add(bed);

    // 8x8 asphalt lot cell pads + subtle exit-lane highlight
    const padGeom = createRoundedBoxGeometry(0.92, 0.02, 0.92, 0.025, 1);
    const padMatA = new THREE.MeshStandardMaterial({ color: 0x202b3d, roughness: 0.9 });
    const padMatB = new THREE.MeshStandardMaterial({ color: 0x1c2636, roughness: 0.9 });
    const laneMat = new THREE.MeshStandardMaterial({ color: 0x2a3142, roughness: 0.82 });
    const dashGeom = new THREE.BoxGeometry(0.32, 0.012, 0.06);
    const dashMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0x92400e,
      emissiveIntensity: 0.25,
      roughness: 0.5,
    });

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [wx, wz] = vehicleWorldXZ(r, c, 1, 1, this.rows, this.cols);
        const isExitLane = r === this.exitRow;
        const pad = new THREE.Mesh(
          padGeom,
          isExitLane ? laneMat : (r + c) % 2 === 0 ? padMatA : padMatB,
        );
        pad.position.set(wx, DECK_TOP_Y - 0.005, wz);
        pad.receiveShadow = true;
        this.staticGroup.add(pad);

        if (isExitLane) {
          const dash = new THREE.Mesh(dashGeom, dashMat);
          dash.position.set(wx, DECK_TOP_Y + 0.006, wz);
          this.staticGroup.add(dash);
        }
      }
    }

    // Raised concrete/slate perimeter curb border (east side open at exitRow)
    const curbMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.62,
      metalness: 0.14,
    });
    const curbH = 0.44;
    const curbT = 0.32;

    const nsGeom = createRoundedBoxGeometry(this.cols + curbT * 2, curbH, curbT, 0.04, 2);
    for (const sign of [-1, 1]) {
      const rail = new THREE.Mesh(nsGeom, curbMat);
      rail.position.set(0, curbH * 0.5 - 0.06, sign * (halfD + curbT * 0.5));
      rail.castShadow = true;
      rail.receiveShadow = true;
      this.staticGroup.add(rail);
    }

    const westRail = new THREE.Mesh(
      createRoundedBoxGeometry(curbT, curbH, this.rows + curbT * 2, 0.04, 2),
      curbMat,
    );
    westRail.position.set(-(halfW + curbT * 0.5), curbH * 0.5 - 0.06, 0);
    westRail.castShadow = true;
    westRail.receiveShadow = true;
    this.staticGroup.add(westRail);

    // East wall segments above and below the exit lane
    const northSegRows = this.exitRow;
    const southSegRows = this.rows - this.exitRow - 1;
    const eastX = halfW + curbT * 0.5;
    if (northSegRows > 0) {
      const northSeg = new THREE.Mesh(
        createRoundedBoxGeometry(curbT, curbH, northSegRows + curbT, 0.04, 2),
        curbMat,
      );
      northSeg.position.set(
        eastX,
        curbH * 0.5 - 0.06,
        -halfD + northSegRows * 0.5 - curbT * 0.5,
      );
      northSeg.castShadow = true;
      northSeg.receiveShadow = true;
      this.staticGroup.add(northSeg);
    }
    if (southSegRows > 0) {
      const southSeg = new THREE.Mesh(
        createRoundedBoxGeometry(curbT, curbH, southSegRows + curbT, 0.04, 2),
        curbMat,
      );
      southSeg.position.set(
        eastX,
        curbH * 0.5 - 0.06,
        halfD - southSegRows * 0.5 + curbT * 0.5,
      );
      southSeg.castShadow = true;
      southSeg.receiveShadow = true;
      this.staticGroup.add(southSeg);
    }

    // Illuminated east-edge exit gate framing exitRow
    const [, exitZ] = vehicleWorldXZ(this.exitRow, this.cols - 1, 1, 1, this.rows, this.cols);
    this.exitStripMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.72,
      roughness: 0.25,
      metalness: 0.35,
    });
    const threshold = new THREE.Mesh(
      createRoundedBoxGeometry(0.46, 0.045, 0.96, 0.02, 1),
      this.exitStripMat,
    );
    threshold.position.set(halfW + 0.22, DECK_TOP_Y - 0.012, exitZ);
    this.staticGroup.add(threshold);

    const pillarMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.38,
      metalness: 0.52,
    });
    const pillarGeom = createRoundedBoxGeometry(0.24, 1.15, 0.14, 0.03, 1);
    for (const sign of [-1, 1]) {
      const pillar = new THREE.Mesh(pillarGeom, pillarMat);
      pillar.position.set(halfW + 0.22, 0.52, exitZ + sign * 0.52);
      pillar.castShadow = true;
      this.staticGroup.add(pillar);
    }
    const crossbar = new THREE.Mesh(
      createRoundedBoxGeometry(0.26, 0.18, 1.24, 0.03, 1),
      pillarMat,
    );
    crossbar.position.set(halfW + 0.22, 1.08, exitZ);
    crossbar.castShadow = true;
    this.staticGroup.add(crossbar);

    this.gateBeaconMat = new THREE.MeshStandardMaterial({
      color: 0xfbbf24,
      emissive: 0xf59e0b,
      emissiveIntensity: 0.9,
      roughness: 0.2,
    });
    const beacon = new THREE.Mesh(
      createRoundedBoxGeometry(0.3, 0.09, 0.92, 0.02, 1),
      this.gateBeaconMat,
    );
    beacon.position.set(halfW + 0.22, 1.08, exitZ);
    this.staticGroup.add(beacon);

    // Axis-locked vehicles
    for (const v of st.vehicles ?? []) {
      const palette = pickPalette(v);
      const [w, h] = vehicleDimensions(v);
      const bw = w - 0.14;
      const bd = h - 0.14;
      const bh = palette.height;

      const group = new THREE.Group();
      group.name = `vehicle-${v.id}`;

      // Lower body chassis
      const bodyGeom = createRoundedBoxGeometry(bw, bh * 0.62, bd, 0.07, 2);
      const bodyMat = new THREE.MeshStandardMaterial({
        color: palette.body,
        roughness: palette.roughness,
        metalness: palette.metalness,
      });
      const bodyMesh = new THREE.Mesh(bodyGeom, bodyMat);
      bodyMesh.position.y = -bh * 0.19;
      bodyMesh.castShadow = true;
      bodyMesh.receiveShadow = true;
      group.add(bodyMesh);

      // Raised cabin canopy
      const cabW = v.orient === "H" ? bw * 0.66 : bw * 0.84;
      const cabD = v.orient === "H" ? bd * 0.84 : bd * 0.66;
      const cabH = bh * 0.44;
      const cabGeom = createRoundedBoxGeometry(cabW, cabH, cabD, 0.06, 2);
      const cabMat = new THREE.MeshStandardMaterial({
        color: palette.cabin,
        roughness: 0.28,
        metalness: 0.35,
      });
      const cabMesh = new THREE.Mesh(cabGeom, cabMat);
      cabMesh.position.y = bh * 0.24;
      cabMesh.castShadow = true;
      group.add(cabMesh);

      // Crisp top ID badge
      const badgeSize = Math.min(cabW, cabD) * 0.84;
      const badge = new THREE.Mesh(
        new THREE.PlaneGeometry(badgeSize, badgeSize),
        this.getIdBadgeMaterial(v.id, palette.text),
      );
      badge.rotation.x = -Math.PI / 2;
      badge.position.y = bh * 0.46 + 0.012;
      group.add(badge);

      // Headlight trim strip on target piece 'X' facing the east exit
      if (v.id === "X") {
        const lampGeom = new THREE.BoxGeometry(0.05, 0.08, bd * 0.68);
        const lampMat = new THREE.MeshStandardMaterial({
          color: 0xfef08a,
          emissive: 0xfacc15,
          emissiveIntensity: 0.95,
          roughness: 0.15,
        });
        const lamps = new THREE.Mesh(lampGeom, lampMat);
        lamps.position.set(bw * 0.5 - 0.01, -bh * 0.14, 0);
        group.add(lamps);
      }

      const [wx, wz] = vehicleWorldXZ(v.r, v.c, h, w, this.rows, this.cols);
      const baseY = DECK_TOP_Y + bh * 0.5;
      group.position.set(wx, baseY, wz);
      this.vehiclesGroup.add(group);

      this.vehicles.set(v.id, {
        id: v.id,
        orient: v.orient,
        length: v.length,
        baseY,
        group,
        fromX: wx,
        fromZ: wz,
        toX: wx,
        toZ: wz,
      });
    }
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as RushHourState;
    const meta = (snapshot.meta ?? {}) as RushHourMeta;
    const hint = (snapshot.anim_hint ?? {}) as RushHourHint;

    this.solved = Boolean(meta.solved) || hint.type === "solved";
    const nextSig = buildRushHourSignature(st);
    const boardRebuilt = nextSig !== this.boardSignature || this.vehicles.size === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const moveFromMap = new Map<string, [number, number]>();
    if (Array.isArray(hint.moves)) {
      for (const m of hint.moves) {
        if (m.id && Array.isArray(m.from) && m.from.length === 2) {
          moveFromMap.set(m.id, m.from);
        }
      }
    } else if (hint.piece && Array.isArray(hint.from) && hint.from.length === 2) {
      moveFromMap.set(hint.piece, hint.from);
    }

    const safeAnimMs = Number.isFinite(animateMs) ? animateMs : 0;
    const snapInstant = boardRebuilt || safeAnimMs <= 0 || hint.type === "idle";
    for (const v of st.vehicles ?? []) {
      const vv = this.vehicles.get(v.id);
      if (!vv) continue;
      const [w, h] = vehicleDimensions(v);
      const [wx, wz] = vehicleWorldXZ(v.r, v.c, h, w, this.rows, this.cols);
      const explicitFrom = moveFromMap.get(v.id);
      if (snapInstant) {
        vv.fromX = wx;
        vv.fromZ = wz;
      } else if (explicitFrom) {
        const [fx, fz] = vehicleWorldXZ(
          explicitFrom[0],
          explicitFrom[1],
          h,
          w,
          this.rows,
          this.cols,
        );
        vv.fromX = fx;
        vv.fromZ = fz;
      } else {
        vv.fromX = vv.group.position.x;
        vv.fromZ = vv.group.position.z;
      }
      vv.toX = wx;
      vv.toZ = wz;
    }

    this.animElapsed = 0;
    this.animDuration = snapInstant ? 0 : Math.max(0.05, safeAnimMs / 1000);
    if (this.animDuration === 0) {
      this.syncVehicles(1);
    }
  }

  private syncVehicles(t: number): void {
    const eased = easeOutCubic(t);
    for (const vv of this.vehicles.values()) {
      vv.group.position.x = lerp(vv.fromX, vv.toX, eased);
      vv.group.position.z = lerp(vv.fromZ, vv.toZ, eased);
    }
  }

  update(dt: number): void {
    const safeDt = Number.isFinite(dt) && dt > 0 ? dt : 0;
    this.clockSec += safeDt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + safeDt);
      this.syncVehicles(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    const pulse = this.solved
      ? 0.9 + 0.4 * Math.sin(this.clockSec * 5.2)
      : 0.55 + 0.2 * Math.sin(this.clockSec * 2.4);
    if (this.exitStripMat) {
      this.exitStripMat.color.setHex(this.solved ? 0x10b981 : 0xf59e0b);
      this.exitStripMat.emissive.setHex(this.solved ? 0x34d399 : 0xf59e0b);
      this.exitStripMat.emissiveIntensity = pulse;
    }
    if (this.gateBeaconMat) {
      this.gateBeaconMat.color.setHex(this.solved ? 0x34d399 : 0xfbbf24);
      this.gateBeaconMat.emissive.setHex(this.solved ? 0x10b981 : 0xf59e0b);
      this.gateBeaconMat.emissiveIntensity = pulse + 0.15;
    }

    const target = this.vehicles.get("X");
    if (target) {
      target.group.position.y = this.solved
        ? target.baseY + Math.abs(Math.sin(this.clockSec * 4.5)) * 0.08
        : target.baseY;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    disposeSharedMaterialMap(this.labelMaterials);
    this.vehicles.clear();
    this.exitStripMat = null;
    this.gateBeaconMat = null;
  }
}

registerScene("rush_hour", () => new RushHourSceneRenderer());
