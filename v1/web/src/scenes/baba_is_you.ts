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

export interface BabaObject {
  kind: "entity" | "word";
  name: string;
  role?: "noun" | "is" | "prop";
  r: number;
  c: number;
}

interface BabaState {
  rows: number;
  cols: number;
  objects: BabaObject[];
  active_rules: string[][];
  you_count: number;
}

interface BabaEffectEvent {
  r: number;
  c: number;
  from?: string;
  to?: string;
  a?: string;
  b?: string;
  name?: string;
}

interface BabaHint {
  type?: string;
  direction?: string;
  blocked?: boolean;
  reason?: string;
  transformed?: BabaEffectEvent[];
  consumed?: BabaEffectEvent[];
  defeated?: BabaEffectEvent[];
}

interface FxRing {
  mesh: THREE.Mesh;
  mat: THREE.MeshBasicMaterial;
  age: number;
  duration: number;
}

interface VisualEntry {
  group: THREE.Group;
  rimMat?: THREE.MeshStandardMaterial;
  fromX: number;
  fromY: number;
  fromZ: number;
  toX: number;
  toY: number;
  toZ: number;
  baseScale: number;
  kind: "entity" | "word";
  name: string;
  r: number;
  c: number;
  isActiveWord: boolean;
}

const NOUN_COLOR = "#38bdf8";
const IS_COLOR = "#f8fafc";
const PROP_COLOR = "#fbbf24";

function cellKey(r: number, c: number): string {
  return `${r},${c}`;
}

export function buildBabaBoardSignature(st: BabaState): string {
  return `${st.rows}x${st.cols}`;
}

function findActiveWordCoords(objects: BabaObject[], rows: number, cols: number): Set<string> {
  const wordsAt = new Map<string, BabaObject[]>();
  for (const obj of objects) {
    if (obj.kind !== "word") continue;
    const k = cellKey(obj.r, obj.c);
    let arr = wordsAt.get(k);
    if (!arr) {
      arr = [];
      wordsAt.set(k, arr);
    }
    arr.push(obj);
  }
  const active = new Set<string>();
  const scanTriple = (r0: number, c0: number, dr: number, dc: number): void => {
    const aList = wordsAt.get(cellKey(r0, c0));
    const bList = wordsAt.get(cellKey(r0 + dr, c0 + dc));
    const cList = wordsAt.get(cellKey(r0 + dr * 2, c0 + dc * 2));
    if (!aList || !bList || !cList) return;
    const hasNoun = aList.some((w) => w.role === "noun");
    const hasIs = bList.some((w) => w.role === "is" && w.name === "IS");
    const hasTarget = cList.some((w) => w.role === "prop" || w.role === "noun");
    if (hasNoun && hasIs && hasTarget) {
      active.add(cellKey(r0, c0));
      active.add(cellKey(r0 + dr, c0 + dc));
      active.add(cellKey(r0 + dr * 2, c0 + dc * 2));
    }
  };
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (c + 2 < cols) scanTriple(r, c, 0, 1);
      if (r + 2 < rows) scanTriple(r, c, 1, 0);
    }
  }
  return active;
}

function wordAccentHex(role?: string): string {
  if (role === "is") return IS_COLOR;
  if (role === "prop") return PROP_COLOR;
  return NOUN_COLOR;
}

function wordBaseHex(role?: string): number {
  if (role === "is") return 0x334155;
  if (role === "prop") return 0x422006;
  return 0x0c4a6e;
}

function wordRimHex(role?: string): number {
  if (role === "is") return 0xe2e8f0;
  if (role === "prop") return 0xfbbf24;
  return 0x38bdf8;
}

export class BabaIsYouSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private boardGroup = new THREE.Group();
  private dynamicGroup = new THREE.Group();
  private fxGroup = new THREE.Group();

  private rows = 0;
  private cols = 0;
  private boardSignature = "";
  private visuals: VisualEntry[] = [];
  private fxRings: FxRing[] = [];
  private wordMatCache = new Map<string, THREE.Material>();

  private sharedWordTileGeom: THREE.BufferGeometry | null = null;
  private sharedWordRimGeom: THREE.BufferGeometry | null = null;
  private sharedWordTopGeom: THREE.BufferGeometry | null = null;
  private sharedWallGeom: THREE.BufferGeometry | null = null;
  private sharedRockGeom: THREE.BufferGeometry | null = null;
  private sharedLavaGeom: THREE.BufferGeometry | null = null;
  private sharedFxRingGeom: THREE.BufferGeometry | null = null;

  private sharedWallMat: THREE.MeshStandardMaterial | null = null;
  private sharedRockMat: THREE.MeshStandardMaterial | null = null;
  private sharedLavaMat: THREE.MeshStandardMaterial | null = null;
  private sharedAgentMat: THREE.MeshStandardMaterial | null = null;
  private sharedEyeMat: THREE.MeshStandardMaterial | null = null;
  private sharedKeyMat: THREE.MeshStandardMaterial | null = null;
  private sharedDoorMat: THREE.MeshStandardMaterial | null = null;
  private sharedDoorTrimMat: THREE.MeshStandardMaterial | null = null;
  private sharedFlagPoleMat: THREE.MeshStandardMaterial | null = null;
  private sharedFlagClothMat: THREE.MeshStandardMaterial | null = null;

  private animElapsed = 0;
  private animDuration = 0;
  private isSolved = false;
  private softLockFlash = 0;
  private restartFlash = 0;
  private clockSec = 0;
  private bumpDir = new THREE.Vector2(0, 0);
  private isBlocked = false;
  private youNouns = new Set<string>();
  private winNouns = new Set<string>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [10, 18, 12],
      shadowExtent: 14,
    });
    scene.add(this.root);
    this.root.add(this.boardGroup);
    this.root.add(this.dynamicGroup);
    this.root.add(this.fxGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot.state as unknown as BabaState);
    this.applySnapshot(snapshot, 0);
  }

  private initSharedAssets(): void {
    this.sharedWordTileGeom = createRoundedBoxGeometry(0.84, 0.24, 0.84, 0.04, 2);
    this.sharedWordTileGeom.userData.shared = true;
    this.sharedWordRimGeom = createRoundedBoxGeometry(0.9, 0.14, 0.9, 0.04, 2);
    this.sharedWordRimGeom.userData.shared = true;
    this.sharedWordTopGeom = new THREE.PlaneGeometry(0.76, 0.76);
    this.sharedWordTopGeom.userData.shared = true;

    this.sharedWallGeom = createRoundedBoxGeometry(0.88, 0.56, 0.88, 0.05, 2);
    this.sharedWallGeom.userData.shared = true;
    this.sharedRockGeom = new THREE.DodecahedronGeometry(0.32, 0);
    this.sharedRockGeom.userData.shared = true;
    this.sharedLavaGeom = createRoundedBoxGeometry(0.92, 0.14, 0.92, 0.03, 1);
    this.sharedLavaGeom.userData.shared = true;
    this.sharedFxRingGeom = new THREE.RingGeometry(0.28, 0.44, 24);
    this.sharedFxRingGeom.userData.shared = true;

    const tag = <T extends THREE.Material>(m: T): T => {
      m.userData.shared = true;
      return m;
    };
    this.sharedWallMat = tag(new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.72, metalness: 0.12 }));
    this.sharedRockMat = tag(new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.82, metalness: 0.08 }));
    this.sharedLavaMat = tag(new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0xdc2626, emissiveIntensity: 0.65, roughness: 0.35 }));
    this.sharedAgentMat = tag(new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.32, metalness: 0.05 }));
    this.sharedEyeMat = tag(new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4 }));
    this.sharedKeyMat = tag(new THREE.MeshStandardMaterial({ color: 0xfacc15, emissive: 0xca8a04, emissiveIntensity: 0.25, roughness: 0.25, metalness: 0.78 }));
    this.sharedDoorMat = tag(new THREE.MeshStandardMaterial({ color: 0x92400e, roughness: 0.55, metalness: 0.35 }));
    this.sharedDoorTrimMat = tag(new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.32, metalness: 0.65 }));
    this.sharedFlagPoleMat = tag(new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35, metalness: 0.7 }));
    this.sharedFlagClothMat = tag(new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x059669, emissiveIntensity: 0.35, roughness: 0.45 }));
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as BabaState;
    const rows = Math.max(5, st.rows || 8);
    const cols = Math.max(5, st.cols || 10);
    const span = Math.max(rows, cols);
    return {
      position: [0, span * 1.56, span * 1.22],
      target: [0, 0, 0],
      fov: 42,
      maxPolarAngle: Math.PI * 0.47,
    };
  }

  private gridToWorld(r: number, c: number): [number, number] {
    return [c - (this.cols - 1) / 2, r - (this.rows - 1) / 2];
  }

  private rebuildBoard(st: BabaState): void {
    const sig = buildBabaBoardSignature(st);
    if (sig === this.boardSignature) return;
    this.boardSignature = sig;
    this.rows = Math.max(3, st.rows || 8);
    this.cols = Math.max(3, st.cols || 10);

    disposeObject3D(this.boardGroup);
    this.boardGroup.clear();

    const baseW = this.cols + 0.55;
    const baseD = this.rows + 0.55;
    const plinth = new THREE.Mesh(
      createRoundedBoxGeometry(baseW, 0.36, baseD, 0.08, 2),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.8, metalness: 0.2 }),
    );
    plinth.position.y = -0.22;
    plinth.receiveShadow = true;
    this.boardGroup.add(plinth);

    const tileA = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.78 });
    const tileB = new THREE.MeshStandardMaterial({ color: 0x172033, roughness: 0.78 });
    const tileGeom = new THREE.BoxGeometry(0.96, 0.06, 0.96);
    tileGeom.userData.shared = true;
    tileA.userData.shared = true;
    tileB.userData.shared = true;

    for (let r = 0; r < this.rows; r++) {
      for (let c = 0; c < this.cols; c++) {
        const [x, z] = this.gridToWorld(r, c);
        const tile = new THREE.Mesh(tileGeom, (r + c) % 2 === 0 ? tileA : tileB);
        tile.position.set(x, -0.02, z);
        tile.receiveShadow = true;
        this.boardGroup.add(tile);
      }
    }
    // Tag one tile's geometry/materials non-shared? No, dispose directly in dispose() via boardGroup traversal:
    // keep them owned by boardGroup cleanly by marking userData.shared = false on last mesh would be fragile;
    // instead create a tiny helper wrapper group? Simpler: just let each rebuild dispose shared copies via local list.
    tileGeom.userData.shared = false;
    tileA.userData.shared = false;
    tileB.userData.shared = false;
  }

  private getWordLabelMaterial(name: string, role: string, active: boolean): THREE.MeshStandardMaterial {
    const key = `${role}:${name}:${active ? 1 : 0}`;
    const existing = this.wordMatCache.get(key) as THREE.MeshStandardMaterial | undefined;
    if (existing) return existing;

    const accent = wordAccentHex(role);
    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = role === "is" ? "#1e293b" : role === "prop" ? "#3b1d06" : "#082f49";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = active ? "#fef08a" : accent;
      ctx.lineWidth = active ? 8 : 5;
      ctx.strokeRect(6, 6, w - 12, h - 12);
      ctx.fillStyle = accent;
      const fontSize = name.length >= 6 ? 24 : name.length >= 5 ? 28 : name.length >= 4 ? 32 : 42;
      ctx.font = `bold ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(name, w / 2, h / 2 + 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      emissive: new THREE.Color(active ? wordRimHex(role) : 0x000000),
      emissiveIntensity: active ? 0.35 : 0.0,
      roughness: 0.42,
      metalness: 0.1,
    });
    mat.userData.shared = true;
    this.wordMatCache.set(key, mat);
    return mat;
  }

  private buildWordVisual(obj: BabaObject, active: boolean): { group: THREE.Group; rimMat: THREE.MeshStandardMaterial } {
    const g = new THREE.Group();
    const role = obj.role ?? "noun";

    const bodyMat = new THREE.MeshStandardMaterial({
      color: wordBaseHex(role),
      roughness: 0.42,
      metalness: 0.16,
      emissive: active ? wordRimHex(role) : 0x000000,
      emissiveIntensity: active ? 0.25 : 0.0,
    });
    const tile = new THREE.Mesh(this.sharedWordTileGeom!, bodyMat);
    tile.position.y = 0.16;
    tile.castShadow = true;
    tile.receiveShadow = true;
    g.add(tile);

    const rimMat = new THREE.MeshStandardMaterial({
      color: active ? wordRimHex(role) : 0x334155,
      emissive: active ? wordRimHex(role) : 0x000000,
      emissiveIntensity: active ? 0.95 : 0.0,
      roughness: 0.28,
      metalness: 0.25,
    });
    const rim = new THREE.Mesh(this.sharedWordRimGeom!, rimMat);
    rim.position.y = 0.08;
    g.add(rim);

    const label = new THREE.Mesh(
      this.sharedWordTopGeom!,
      this.getWordLabelMaterial(obj.name, role, active),
    );
    label.rotation.x = -Math.PI / 2;
    label.position.y = 0.292;
    g.add(label);

    return { group: g, rimMat };
  }

  private buildEntityVisual(name: string): THREE.Group {
    const g = new THREE.Group();
    switch (name) {
      case "AGENT": {
        const body = new THREE.Mesh(
          new THREE.CylinderGeometry(0.22, 0.28, 0.44, 16),
          this.sharedAgentMat!,
        );
        body.position.y = 0.24;
        body.castShadow = true;
        g.add(body);
        const head = new THREE.Mesh(new THREE.SphereGeometry(0.2, 16, 12), this.sharedAgentMat!);
        head.position.y = 0.52;
        head.castShadow = true;
        g.add(head);
        const eyeL = new THREE.Mesh(new THREE.SphereGeometry(0.04, 10, 8), this.sharedEyeMat!);
        eyeL.position.set(-0.075, 0.55, 0.17);
        const eyeR = new THREE.Mesh(new THREE.SphereGeometry(0.04, 10, 8), this.sharedEyeMat!);
        eyeR.position.set(0.075, 0.55, 0.17);
        g.add(eyeL, eyeR);
        break;
      }
      case "WALL": {
        const m = new THREE.Mesh(this.sharedWallGeom!, this.sharedWallMat!);
        m.position.y = 0.29;
        m.castShadow = true;
        m.receiveShadow = true;
        g.add(m);
        break;
      }
      case "ROCK": {
        const m = new THREE.Mesh(this.sharedRockGeom!, this.sharedRockMat!);
        m.position.y = 0.3;
        m.scale.set(1.08, 0.85, 1.0);
        m.castShadow = true;
        m.receiveShadow = true;
        g.add(m);
        break;
      }
      case "KEY": {
        const bow = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.045, 10, 16), this.sharedKeyMat!);
        bow.rotation.x = Math.PI / 2;
        bow.position.set(-0.14, 0.28, 0);
        bow.castShadow = true;
        const shaft = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.07, 0.08), this.sharedKeyMat!);
        shaft.position.set(0.14, 0.28, 0);
        shaft.castShadow = true;
        const tooth = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.07, 0.14), this.sharedKeyMat!);
        tooth.position.set(0.24, 0.28, 0.09);
        g.add(bow, shaft, tooth);
        break;
      }
      case "DOOR": {
        const frame = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.72, 0.24), this.sharedDoorTrimMat!);
        frame.position.y = 0.37;
        frame.castShadow = true;
        const panel = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.58, 0.28), this.sharedDoorMat!);
        panel.position.y = 0.35;
        panel.castShadow = true;
        g.add(frame, panel);
        break;
      }
      case "FLAG": {
        const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.045, 0.76, 10), this.sharedFlagPoleMat!);
        pole.position.set(-0.18, 0.39, 0);
        pole.castShadow = true;
        const cloth = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.28, 0.06), this.sharedFlagClothMat!);
        cloth.position.set(0.06, 0.6, 0);
        cloth.castShadow = true;
        g.add(pole, cloth);
        break;
      }
      case "LAVA": {
        const slab = new THREE.Mesh(this.sharedLavaGeom!, this.sharedLavaMat!);
        slab.position.y = 0.08;
        slab.receiveShadow = true;
        g.add(slab);
        break;
      }
      default: {
        const fallback = new THREE.Mesh(this.sharedRockGeom!, this.sharedRockMat!);
        fallback.position.y = 0.28;
        g.add(fallback);
        break;
      }
    }
    return g;
  }

  private spawnFxRing(r: number, c: number, colorHex: number): void {
    const mat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(this.sharedFxRingGeom!, mat);
    const [x, z] = this.gridToWorld(r, c);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, 0.36, z);
    this.fxGroup.add(mesh);
    this.fxRings.push({ mesh, mat, age: 0, duration: 0.5 });
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as BabaState;
    const hint = (snapshot.anim_hint ?? {}) as unknown as BabaHint;
    const meta = (snapshot.meta ?? {}) as { solved?: boolean };

    this.rebuildBoard(st);
    this.isSolved = Boolean(meta.solved || hint.type === "solved");
    this.isBlocked = Boolean(hint.blocked);
    this.youNouns.clear();
    this.winNouns.clear();
    for (const rule of Array.isArray(st.active_rules) ? st.active_rules : []) {
      if (rule.length === 3 && rule[1] === "IS") {
        if (rule[2] === "YOU") this.youNouns.add(rule[0]);
        if (rule[2] === "WIN") this.winNouns.add(rule[0]);
      }
    }
    this.bumpDir.set(0, 0);
    if (this.isBlocked && hint.direction) {
      switch (hint.direction.toUpperCase()) {
        case "R": this.bumpDir.set(0.2, 0); break;
        case "L": this.bumpDir.set(-0.2, 0); break;
        case "D": this.bumpDir.set(0, 0.2); break;
        case "U": this.bumpDir.set(0, -0.2); break;
      }
    }

    if (hint.type === "soft_lock") this.softLockFlash = 0.65;
    if (hint.type === "restart") this.restartFlash = 0.5;
    for (const ev of hint.transformed ?? []) this.spawnFxRing(ev.r, ev.c, 0x38bdf8);
    for (const ev of hint.consumed ?? []) this.spawnFxRing(ev.r, ev.c, 0xfbbf24);
    for (const ev of hint.defeated ?? []) this.spawnFxRing(ev.r, ev.c, 0xef4444);

    // Record previous positions keyed by (kind, name) for simple nearest-match interpolation.
    const prevPool = this.visuals.map((v) => ({
      kind: v.kind,
      name: v.name,
      x: v.group.position.x,
      y: v.group.position.y,
      z: v.group.position.z,
      used: false,
    }));

    disposeObject3D(this.dynamicGroup);
    this.dynamicGroup.clear();
    this.visuals = [];

    const objects = Array.isArray(st.objects) ? st.objects : [];
    const activeWords = findActiveWordCoords(objects, this.rows, this.cols);

    // Group objects by cell for clean stacked-object visual offset.
    const byCell = new Map<string, BabaObject[]>();
    for (const obj of objects) {
      const k = cellKey(obj.r, obj.c);
      let arr = byCell.get(k);
      if (!arr) {
        arr = [];
        byCell.set(k, arr);
      }
      arr.push(obj);
    }

    for (const [k, cellObjs] of byCell.entries()) {
      const count = cellObjs.length;
      const wordActive = activeWords.has(k);
      for (let i = 0; i < count; i++) {
        const obj = cellObjs[i];
        const [bx, bz] = this.gridToWorld(obj.r, obj.c);
        const angle = count > 1 ? (i / count) * Math.PI * 2 : 0;
        const radius = count > 1 ? 0.16 : 0;
        const tx = bx + Math.cos(angle) * radius;
        const tz = bz + Math.sin(angle) * radius;
        const ty = count > 1 ? i * 0.08 : 0;
        const baseScale = count > 1 ? 0.78 : 1.0;

        let group: THREE.Group;
        let rimMat: THREE.MeshStandardMaterial | undefined;
        let isActiveWord = false;
        if (obj.kind === "word") {
          isActiveWord = wordActive;
          const built = this.buildWordVisual(obj, isActiveWord);
          group = built.group;
          rimMat = built.rimMat;
        } else {
          group = this.buildEntityVisual(obj.name);
        }

        // Find nearest prior object with matching (kind, name) for smooth step interpolation.
        let fx = tx;
        let fy = ty;
        let fz = tz;
        if (animateMs > 0 && hint.type !== "restart" && hint.type !== "soft_lock") {
          let bestIdx = -1;
          let bestDist = Infinity;
          for (let p = 0; p < prevPool.length; p++) {
            const cand = prevPool[p];
            if (cand.used || cand.kind !== obj.kind || cand.name !== obj.name) continue;
            const d = Math.hypot(cand.x - tx, cand.z - tz);
            if (d < bestDist && d <= 2.2) {
              bestDist = d;
              bestIdx = p;
            }
          }
          if (bestIdx >= 0) {
            const matched = prevPool[bestIdx];
            matched.used = true;
            fx = matched.x;
            fy = matched.y;
            fz = matched.z;
          }
        }

        group.position.set(fx, fy, fz);
        group.scale.setScalar(baseScale);
        this.dynamicGroup.add(group);
        this.visuals.push({
          group,
          rimMat,
          fromX: fx,
          fromY: fy,
          fromZ: fz,
          toX: tx,
          toY: ty,
          toZ: tz,
          baseScale,
          kind: obj.kind,
          name: obj.name,
          r: obj.r,
          c: obj.c,
          isActiveWord,
        });
      }
    }

    this.animElapsed = 0;
    this.animDuration = Math.max(0, animateMs / 1000);
    if (this.animDuration === 0) {
      this.syncVisuals(1);
    }
  }

  private syncVisuals(t: number): void {
    const eased = easeOutCubic(t);
    const bump = this.isBlocked && t < 1 ? Math.sin(t * Math.PI) : 0;
    for (const v of this.visuals) {
      let bx = 0;
      let bz = 0;
      if (bump > 0 && v.kind === "entity" && this.youNouns.has(v.name)) {
        bx = this.bumpDir.x * bump;
        bz = this.bumpDir.y * bump;
      }
      v.group.position.set(
        lerp(v.fromX, v.toX, eased) + bx,
        lerp(v.fromY, v.toY, eased),
        lerp(v.fromZ, v.toZ, eased) + bz,
      );
      v.group.scale.setScalar(v.baseScale);
    }
  }

  update(dt: number): void {
    const safeDt = Number.isFinite(dt) && dt > 0 ? Math.min(dt, 0.25) : 0;
    this.clockSec += safeDt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + safeDt);
      this.syncVisuals(this.animElapsed / this.animDuration);
    } else if (this.animDuration > 0) {
      this.syncVisuals(1);
      this.animDuration = 0;
    }

    if (this.softLockFlash > 0) this.softLockFlash = Math.max(0, this.softLockFlash - safeDt);
    if (this.restartFlash > 0) this.restartFlash = Math.max(0, this.restartFlash - safeDt);

    const pulse = 0.78 + 0.28 * Math.sin(this.clockSec * 3.6);
    for (const v of this.visuals) {
      if (v.isActiveWord && v.rimMat) {
        v.rimMat.emissiveIntensity = pulse;
      }
      if (this.isSolved && v.kind === "entity" && this.winNouns.has(v.name)) {
        v.group.position.y = v.toY + Math.abs(Math.sin(this.clockSec * 5.0)) * 0.14;
      } else if (this.softLockFlash > 0 && v.kind === "entity") {
        v.group.position.y = v.toY + Math.sin(this.softLockFlash * 24) * 0.04;
      } else if (this.restartFlash > 0) {
        v.group.position.y = v.toY + this.restartFlash * 0.12;
      }
    }

    // Advance and prune transient FX rings.
    const aliveFx: FxRing[] = [];
    for (const ring of this.fxRings) {
      ring.age += safeDt;
      if (ring.age >= ring.duration) {
        this.fxGroup.remove(ring.mesh);
        ring.mat.dispose();
        continue;
      }
      const p = ring.age / ring.duration;
      ring.mesh.scale.setScalar(1 + p * 0.9);
      ring.mat.opacity = (1 - p) * 0.9;
      aliveFx.push(ring);
    }
    this.fxRings = aliveFx;
  }

  dispose(): void {
    disposeObject3D(this.root);
    disposeSharedMaterialMap(this.wordMatCache);
    this.root.clear();
    this.boardGroup.clear();
    this.dynamicGroup.clear();
    this.fxGroup.clear();

    const geoms = [
      this.sharedWordTileGeom,
      this.sharedWordRimGeom,
      this.sharedWordTopGeom,
      this.sharedWallGeom,
      this.sharedRockGeom,
      this.sharedLavaGeom,
      this.sharedFxRingGeom,
    ];
    for (const g of geoms) g?.dispose();
    this.sharedWordTileGeom = null;
    this.sharedWordRimGeom = null;
    this.sharedWordTopGeom = null;
    this.sharedWallGeom = null;
    this.sharedRockGeom = null;
    this.sharedLavaGeom = null;
    this.sharedFxRingGeom = null;

    const mats = [
      this.sharedWallMat,
      this.sharedRockMat,
      this.sharedLavaMat,
      this.sharedAgentMat,
      this.sharedEyeMat,
      this.sharedKeyMat,
      this.sharedDoorMat,
      this.sharedDoorTrimMat,
      this.sharedFlagPoleMat,
      this.sharedFlagClothMat,
    ];
    for (const m of mats) m?.dispose();
    this.sharedWallMat = null;
    this.sharedRockMat = null;
    this.sharedLavaMat = null;
    this.sharedAgentMat = null;
    this.sharedEyeMat = null;
    this.sharedKeyMat = null;
    this.sharedDoorMat = null;
    this.sharedDoorTrimMat = null;
    this.sharedFlagPoleMat = null;
    this.sharedFlagClothMat = null;

    this.visuals = [];
    this.fxRings = [];
    this.youNouns.clear();
    this.winNouns.clear();
    this.boardSignature = "";
  }
}

registerScene("baba_is_you", () => new BabaIsYouSceneRenderer());
