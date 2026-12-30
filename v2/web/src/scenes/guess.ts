import * as THREE from "three";
import {
  clamp,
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

export interface GuessHistoryEntry {
  row: number;
  code: string[];
  black: number;
  white: number;
}

export interface GuessState {
  length: number;
  colors: string[];
  allow_duplicates: boolean;
  max_guesses: number;
  history: GuessHistoryEntry[];
  secret_code?: string[];
}

interface GuessMeta {
  guesses_used?: number;
  remaining_guesses?: number;
  total_steps?: number;
  solved?: boolean;
  failed?: boolean;
}

interface GuessHint {
  type?: string;
  row?: number;
  code?: string[];
  black?: number;
  white?: number;
  solved?: boolean;
  failed?: boolean;
}

interface RowVisual {
  row: number;
  pegsGroup: THREE.Group;
  pinsGroup: THREE.Group;
  pegMeshes: THREE.Group[];
  pinMeshes: THREE.Mesh[];
  isNew: boolean;
}

const COLOR_HEX_MAP: Record<string, number> = {
  R: 0xef4444, // Crimson Red
  G: 0x22c55e, // Emerald Green
  B: 0x3b82f6, // Cobalt Blue
  Y: 0xfacc15, // Canary Yellow
  O: 0xf97316, // Tangerine Orange
  P: 0xa855f7, // Royal Purple
  C: 0x06b6d4, // Electric Cyan
  W: 0xf8fafc, // Pearl White
};

const ROW_STEP_Z = 0.86;
const PEG_STEP_X = 0.78;
const DECK_TOP_Y = 0.11;

export function buildGuessSignature(st: GuessState): string {
  const colorsSig = (st.colors ?? []).join(",");
  return `l:${st.length || 4}|g:${st.max_guesses || 10}|d:${st.allow_duplicates ? 1 : 0}|c:${colorsSig}`;
}

export class GuessSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private rackPivot = new THREE.Group();
  private staticGroup = new THREE.Group();
  private rowsGroup = new THREE.Group();
  private secretPegsGroup = new THREE.Group();

  private rowVisuals: RowVisual[] = [];
  private shieldGroup: THREE.Group | null = null;
  private shieldMat: THREE.MeshStandardMaterial | null = null;
  private shieldBasePos = new THREE.Vector3(0, 0.36, 0);
  private shieldFromOpen = 0;
  private shieldToOpen = 0;
  private prevShieldRevealed = false;

  private length = 4;
  private maxGuesses = 10;
  private boardSignature = "";
  private prevHistoryLen = 0;
  private solved = false;
  private failed = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  // Shared geometries & materials (userData.shared = true)
  private socketRingGeom: THREE.BufferGeometry | null = null;
  private pegSphereGeom: THREE.BufferGeometry | null = null;
  private pegStemGeom: THREE.BufferGeometry | null = null;
  private pinCollarGeom: THREE.BufferGeometry | null = null;
  private pinHeadGeom: THREE.BufferGeometry | null = null;
  private rowBadgeGeom: THREE.BufferGeometry | null = null;
  private shieldQuestionGeom: THREE.BufferGeometry | null = null;

  private socketRingMat: THREE.MeshStandardMaterial | null = null;
  private pinBlackMat: THREE.MeshStandardMaterial | null = null;
  private pinWhiteMat: THREE.MeshStandardMaterial | null = null;
  private pinCollarMat: THREE.MeshStandardMaterial | null = null;
  private pegMaterials = new Map<string, THREE.MeshPhysicalMaterial>();
  private rowBadgeMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private shieldQuestionMat: THREE.MeshStandardMaterial | null = null;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    const st = snapshot.state as unknown as GuessState;
    const span = Math.max(8, (st.max_guesses || 10) * 0.95);
    setupStudioLighting(scene, {
      backgroundHex: 0x0d0b10,
      keyPosition: [span * 0.85, span * 1.3, span * 0.95],
      shadowExtent: span * 0.85,
    });

    this.rackPivot.rotation.x = 0.14;
    scene.add(this.root);
    this.root.add(this.rackPivot);
    this.rackPivot.add(this.staticGroup);
    this.rackPivot.add(this.rowsGroup);
    this.rackPivot.add(this.secretPegsGroup);

    this.initSharedAssets();
    this.rebuildBoard(snapshot);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as GuessState;
    const len = st.length || 4;
    const rows = st.max_guesses || 10;
    const span = Math.max(len * 1.15 + 2.5, rows * 0.96 + 1.5);
    return {
      position: [0, span * 0.92 + 0.5, span * 0.95 + 0.6],
      target: [0, 0.25, -0.35],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private initSharedAssets(): void {
    this.socketRingGeom = new THREE.TorusGeometry(0.22, 0.03, 10, 22);
    this.socketRingGeom.rotateX(Math.PI / 2);
    this.socketRingGeom.userData.shared = true;

    this.pegSphereGeom = new THREE.SphereGeometry(0.22, 20, 16);
    this.pegSphereGeom.userData.shared = true;

    this.pegStemGeom = new THREE.CylinderGeometry(0.09, 0.1, 0.16, 12);
    this.pegStemGeom.userData.shared = true;

    this.pinCollarGeom = new THREE.TorusGeometry(0.085, 0.018, 8, 16);
    this.pinCollarGeom.rotateX(Math.PI / 2);
    this.pinCollarGeom.userData.shared = true;

    this.pinHeadGeom = new THREE.SphereGeometry(0.078, 14, 12);
    this.pinHeadGeom.userData.shared = true;

    this.rowBadgeGeom = new THREE.PlaneGeometry(0.48, 0.48);
    this.rowBadgeGeom.userData.shared = true;

    this.shieldQuestionGeom = new THREE.PlaneGeometry(0.56, 0.56);
    this.shieldQuestionGeom.userData.shared = true;

    this.socketRingMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.32,
      metalness: 0.72,
    });
    this.socketRingMat.userData.shared = true;

    this.pinBlackMat = new THREE.MeshPhysicalMaterial({
      color: 0x090d16,
      roughness: 0.12,
      metalness: 0.2,
      clearcoat: 0.9,
      clearcoatRoughness: 0.08,
    });
    this.pinBlackMat.userData.shared = true;

    this.pinWhiteMat = new THREE.MeshPhysicalMaterial({
      color: 0xf8fafc,
      emissive: 0xe2e8f0,
      emissiveIntensity: 0.18,
      roughness: 0.14,
      metalness: 0.05,
      clearcoat: 0.85,
      clearcoatRoughness: 0.1,
    });
    this.pinWhiteMat.userData.shared = true;

    this.pinCollarMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.24,
      metalness: 0.82,
    });
    this.pinCollarMat.userData.shared = true;

    const qTex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = "#fbbf24";
      ctx.font = "800 84px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("?", w / 2, h / 2 + 4);
    });
    this.shieldQuestionMat = new THREE.MeshStandardMaterial({
      map: qTex,
      emissive: 0xf59e0b,
      emissiveMap: qTex,
      emissiveIntensity: 0.45,
      transparent: true,
      roughness: 0.25,
      depthWrite: false,
    });
    this.shieldQuestionMat.userData.shared = true;
  }

  private getPegMaterial(colorCode: string): THREE.MeshPhysicalMaterial {
    const existing = this.pegMaterials.get(colorCode);
    if (existing) return existing;
    const hex = COLOR_HEX_MAP[colorCode] ?? 0x94a3b8;
    const mat = new THREE.MeshPhysicalMaterial({
      color: hex,
      emissive: hex,
      emissiveIntensity: 0.08,
      roughness: 0.14,
      metalness: 0.05,
      clearcoat: 0.92,
      clearcoatRoughness: 0.08,
    });
    mat.userData.shared = true;
    this.pegMaterials.set(colorCode, mat);
    return mat;
  }

  private getRowBadgeMaterial(rowNum: number): THREE.MeshStandardMaterial {
    const key = String(rowNum);
    const existing = this.rowBadgeMaterials.get(key);
    if (existing) return existing;
    const tex = createHiDpiCanvasTexture(96, 96, (ctx, w, h) => {
      ctx.fillStyle = "#d6b88d";
      ctx.font = "700 44px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(rowNum), w / 2, h / 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.45,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.rowBadgeMaterials.set(key, mat);
    return mat;
  }

  private pegX(colIdx: number): number {
    return (colIdx - (this.length - 1) * 0.5) * PEG_STEP_X - 0.55;
  }

  private rowZ(rowNum: number): number {
    // Row 1 at front (+Z), row maxGuesses near secret chamber (-Z)
    return ((this.maxGuesses + 1) * 0.5 - rowNum) * ROW_STEP_Z + 0.6;
  }

  private secretZ(): number {
    return this.rowZ(this.maxGuesses) - 1.28;
  }

  private feedbackOriginX(): number {
    return this.pegX(this.length - 1) + 0.95;
  }

  private rebuildBoard(snapshot: Snapshot): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    disposeObject3D(this.rowsGroup);
    this.rowsGroup.clear();
    disposeObject3D(this.secretPegsGroup);
    this.secretPegsGroup.clear();

    this.rowVisuals = [];
    this.shieldGroup = null;
    this.shieldMat = null;
    this.prevHistoryLen = 0;
    this.prevShieldRevealed = false;
    this.shieldFromOpen = 0;
    this.shieldToOpen = 0;

    const st = snapshot.state as unknown as GuessState;
    this.length = Math.max(2, st.length || 4);
    this.maxGuesses = Math.max(1, st.max_guesses || 10);
    this.boardSignature = buildGuessSignature(st);

    const feedbackCols = Math.ceil(this.length / 2);
    const rackWidth = this.length * PEG_STEP_X + feedbackCols * 0.34 + 2.1;
    const rackDepth = (this.maxGuesses + 2.2) * ROW_STEP_Z + 0.9;

    // Dark walnut decoding rack base
    const walnutMat = new THREE.MeshStandardMaterial({
      color: 0x3b2114,
      roughness: 0.5,
      metalness: 0.08,
    });
    const rackBase = new THREE.Mesh(
      createRoundedBoxGeometry(rackWidth, 0.26, rackDepth, 0.14, 2),
      walnutMat,
    );
    rackBase.position.set(0, -0.02, 0);
    rackBase.receiveShadow = true;
    rackBase.castShadow = true;
    this.staticGroup.add(rackBase);

    // Recessed felt/espresso inner board deck
    const deck = new THREE.Mesh(
      createRoundedBoxGeometry(rackWidth - 0.36, 0.06, rackDepth - 0.38, 0.08, 1),
      new THREE.MeshStandardMaterial({
        color: 0x1e110a,
        roughness: 0.78,
      }),
    );
    deck.position.set(0, DECK_TOP_Y - 0.02, 0.02);
    deck.receiveShadow = true;
    this.staticGroup.add(deck);

    // Build all 1..maxGuesses rows of sockets & feedback sockets
    const leftBadgeX = this.pegX(0) - 0.66;
    const fbStartX = this.feedbackOriginX();

    for (let rowNum = 1; rowNum <= this.maxGuesses; rowNum++) {
      const rz = this.rowZ(rowNum);

      const badge = new THREE.Mesh(
        this.rowBadgeGeom!,
        this.getRowBadgeMaterial(rowNum),
      );
      badge.rotation.x = -Math.PI / 2;
      badge.position.set(leftBadgeX, DECK_TOP_Y + 0.015, rz);
      this.staticGroup.add(badge);

      for (let c = 0; c < this.length; c++) {
        const ring = new THREE.Mesh(this.socketRingGeom!, this.socketRingMat!);
        ring.position.set(this.pegX(c), DECK_TOP_Y + 0.015, rz);
        this.staticGroup.add(ring);
      }

      // 2-row feedback mini-sockets on right
      for (let i = 0; i < this.length; i++) {
        const fRow = Math.floor(i / feedbackCols);
        const fCol = i % feedbackCols;
        const fx = fbStartX + fCol * 0.28;
        const fz = rz + (fRow === 0 ? -0.14 : 0.14);
        const collar = new THREE.Mesh(this.pinCollarGeom!, this.pinCollarMat!);
        collar.position.set(fx, DECK_TOP_Y + 0.015, fz);
        this.staticGroup.add(collar);
      }

      const pegsGroup = new THREE.Group();
      const pinsGroup = new THREE.Group();
      this.rowsGroup.add(pegsGroup);
      this.rowsGroup.add(pinsGroup);
      this.rowVisuals.push({
        row: rowNum,
        pegsGroup,
        pinsGroup,
        pegMeshes: [],
        pinMeshes: [],
        isNew: false,
      });
    }

    // Hooded secret-code chamber at back (-Z)
    const sz = this.secretZ();
    const chamberW = this.length * PEG_STEP_X + 0.6;
    const chamberX = (this.pegX(0) + this.pegX(this.length - 1)) * 0.5;

    const chamberWall = new THREE.Mesh(
      createRoundedBoxGeometry(chamberW + 0.2, 0.34, 0.96, 0.06, 2),
      new THREE.MeshStandardMaterial({
        color: 0x26140c,
        roughness: 0.45,
        metalness: 0.18,
      }),
    );
    chamberWall.position.set(chamberX, DECK_TOP_Y + 0.12, sz);
    chamberWall.castShadow = true;
    chamberWall.receiveShadow = true;
    this.staticGroup.add(chamberWall);

    for (let c = 0; c < this.length; c++) {
      const ring = new THREE.Mesh(this.socketRingGeom!, this.socketRingMat!);
      ring.position.set(this.pegX(c), DECK_TOP_Y + 0.295, sz);
      this.staticGroup.add(ring);
    }

    // Retractable privacy hood over secret sockets
    this.shieldGroup = new THREE.Group();
    this.shieldBasePos.set(chamberX, DECK_TOP_Y + 0.44, sz);
    this.shieldGroup.position.copy(this.shieldBasePos);

    this.shieldMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      emissive: 0x000000,
      emissiveIntensity: 0,
      roughness: 0.28,
      metalness: 0.62,
      transparent: true,
      opacity: 0.96,
    });
    const hoodMesh = new THREE.Mesh(
      createRoundedBoxGeometry(chamberW + 0.12, 0.3, 0.92, 0.06, 2),
      this.shieldMat,
    );
    hoodMesh.castShadow = true;
    this.shieldGroup.add(hoodMesh);

    const trimMesh = new THREE.Mesh(
      createRoundedBoxGeometry(chamberW + 0.18, 0.05, 0.98, 0.02, 1),
      this.socketRingMat!,
    );
    trimMesh.position.y = -0.14;
    this.shieldGroup.add(trimMesh);

    const qPlane = new THREE.Mesh(
      this.shieldQuestionGeom!,
      this.shieldQuestionMat!,
    );
    qPlane.rotation.x = -Math.PI / 2;
    qPlane.position.y = 0.16;
    this.shieldGroup.add(qPlane);

    this.staticGroup.add(this.shieldGroup);
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as GuessState;
    const meta = (snapshot.meta ?? {}) as GuessMeta;
    const hint = (snapshot.anim_hint ?? {}) as GuessHint;

    this.solved = Boolean(meta.solved);
    this.failed = Boolean(meta.failed);

    const nextSig = buildGuessSignature(st);
    const boardRebuilt =
      nextSig !== this.boardSignature || this.rowVisuals.length === 0;
    if (boardRebuilt) {
      this.rebuildBoard(snapshot);
    }

    const history = st.history ?? [];
    const isCrossLevelReset =
      boardRebuilt || animateMs <= 0 || history.length < this.prevHistoryLen;

    // Populate guess rows from history
    const byRow = new Map<number, GuessHistoryEntry>();
    for (const rec of history) {
      byRow.set(rec.row, rec);
    }

    const feedbackCols = Math.ceil(this.length / 2);
    const fbStartX = this.feedbackOriginX();

    for (const rv of this.rowVisuals) {
      const rec = byRow.get(rv.row);
      const hadPegs = rv.pegMeshes.length > 0;

      disposeObject3D(rv.pegsGroup);
      rv.pegsGroup.clear();
      disposeObject3D(rv.pinsGroup);
      rv.pinsGroup.clear();
      rv.pegMeshes = [];
      rv.pinMeshes = [];

      if (!rec) {
        rv.isNew = false;
        continue;
      }

      rv.isNew =
        !isCrossLevelReset &&
        (!hadPegs || (hint.type === "guess" && hint.row === rv.row));

      const rz = this.rowZ(rv.row);

      rec.code.forEach((colorCode, c) => {
        const pegGrp = new THREE.Group();
        pegGrp.position.set(this.pegX(c), DECK_TOP_Y + 0.22, rz);

        const stem = new THREE.Mesh(
          this.pegStemGeom!,
          this.getPegMaterial(colorCode),
        );
        stem.position.y = -0.12;
        pegGrp.add(stem);

        const sphere = new THREE.Mesh(
          this.pegSphereGeom!,
          this.getPegMaterial(colorCode),
        );
        sphere.castShadow = true;
        sphere.receiveShadow = true;
        pegGrp.add(sphere);

        rv.pegsGroup.add(pegGrp);
        rv.pegMeshes.push(pegGrp);
      });

      const totalPins = Math.min(this.length, rec.black + rec.white);
      for (let i = 0; i < totalPins; i++) {
        const fRow = Math.floor(i / feedbackCols);
        const fCol = i % feedbackCols;
        const fx = fbStartX + fCol * 0.28;
        const fz = rz + (fRow === 0 ? -0.14 : 0.14);
        const isBlack = i < rec.black;
        const pin = new THREE.Mesh(
          this.pinHeadGeom!,
          isBlack ? this.pinBlackMat! : this.pinWhiteMat!,
        );
        pin.position.set(fx, DECK_TOP_Y + 0.085, fz);
        pin.castShadow = true;
        rv.pinsGroup.add(pin);
        rv.pinMeshes.push(pin);
      }
    }

    this.prevHistoryLen = history.length;

    // Secret chamber pegs + hood state (strictly gated by st.secret_code!)
    disposeObject3D(this.secretPegsGroup);
    this.secretPegsGroup.clear();

    const secretRevealed = Array.isArray(st.secret_code) && st.secret_code.length > 0;
    if (secretRevealed && st.secret_code) {
      const sz = this.secretZ();
      st.secret_code.forEach((colorCode, c) => {
        const pegGrp = new THREE.Group();
        pegGrp.position.set(this.pegX(c), DECK_TOP_Y + 0.49, sz);

        const stem = new THREE.Mesh(
          this.pegStemGeom!,
          this.getPegMaterial(colorCode),
        );
        stem.position.y = -0.12;
        pegGrp.add(stem);

        const sphere = new THREE.Mesh(
          this.pegSphereGeom!,
          this.getPegMaterial(colorCode),
        );
        sphere.castShadow = true;
        pegGrp.add(sphere);

        this.secretPegsGroup.add(pegGrp);
      });
    }

    if (animateMs <= 0 || boardRebuilt) {
      this.shieldFromOpen = secretRevealed ? 1 : 0;
    } else {
      this.shieldFromOpen = this.prevShieldRevealed ? 1 : 0;
    }
    this.shieldToOpen = secretRevealed ? 1 : 0;
    this.prevShieldRevealed = secretRevealed;

    if (!this.failed && this.shieldMat) {
      this.shieldMat.emissive.setHex(0x000000);
      this.shieldMat.emissiveIntensity = 0;
    }

    this.animElapsed = 0;
    this.animDuration = !isCrossLevelReset && animateMs > 0 ? Math.max(0.08, animateMs / 1000) : 0;
    if (this.animDuration === 0) {
      this.syncAnimation(1);
    } else {
      this.syncAnimation(0);
    }
  }

  private syncAnimation(t: number): void {
    const eased = easeOutCubic(t);

    for (const rv of this.rowVisuals) {
      if (rv.isNew && t < 1) {
        const n = Math.max(1, rv.pegMeshes.length);
        rv.pegMeshes.forEach((peg, idx) => {
          const delay = (idx / n) * 0.35;
          const localT = clamp((t - delay) / (1 - delay + 1e-4), 0, 1);
          const le = easeOutCubic(localT);
          peg.position.y = lerp(DECK_TOP_Y + 0.72, DECK_TOP_Y + 0.22, le);
          const s = lerp(0.25, 1.0, le);
          peg.scale.set(s, s, s);
        });
        const pinT = clamp((t - 0.35) / 0.65, 0, 1);
        const pe = easeOutCubic(pinT);
        rv.pinMeshes.forEach((pin) => {
          const s = lerp(0.05, 1.0, pe);
          pin.scale.set(s, s, s);
        });
      } else {
        rv.pegMeshes.forEach((peg) => {
          peg.position.y = DECK_TOP_Y + 0.22;
          peg.scale.set(1, 1, 1);
        });
        rv.pinMeshes.forEach((pin) => {
          pin.scale.set(1, 1, 1);
        });
      }
    }

    if (this.shieldGroup && this.shieldMat) {
      const openFrac = lerp(this.shieldFromOpen, this.shieldToOpen, eased);
      this.shieldGroup.visible = openFrac < 0.99;
      this.shieldGroup.position.set(
        this.shieldBasePos.x,
        this.shieldBasePos.y + openFrac * 0.42,
        this.shieldBasePos.z - openFrac * 0.55,
      );
      this.shieldGroup.rotation.x = -openFrac * (Math.PI * 0.38);
      this.shieldMat.opacity = clamp(0.96 * (1 - openFrac), 0, 0.96);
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

    if (this.solved && this.secretPegsGroup.children.length > 0) {
      this.secretPegsGroup.children.forEach((peg, idx) => {
        peg.position.y =
          DECK_TOP_Y + 0.49 + Math.max(0, Math.sin(this.clockSec * 4.2 - idx * 0.5) * 0.06);
      });
    } else if (this.failed && this.shieldMat && this.shieldGroup?.visible) {
      this.shieldMat.emissive.setHex(0x991b1b);
      this.shieldMat.emissiveIntensity = 0.2 + 0.15 * Math.sin(this.clockSec * 4.5);
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();

    this.socketRingGeom?.dispose();
    this.pegSphereGeom?.dispose();
    this.pegStemGeom?.dispose();
    this.pinCollarGeom?.dispose();
    this.pinHeadGeom?.dispose();
    this.rowBadgeGeom?.dispose();
    this.shieldQuestionGeom?.dispose();

    this.socketRingMat?.dispose();
    this.pinBlackMat?.dispose();
    this.pinWhiteMat?.dispose();
    this.pinCollarMat?.dispose();
    if (this.shieldQuestionMat) {
      this.shieldQuestionMat.map?.dispose();
      this.shieldQuestionMat.dispose();
    }

    this.socketRingGeom = null;
    this.pegSphereGeom = null;
    this.pegStemGeom = null;
    this.pinCollarGeom = null;
    this.pinHeadGeom = null;
    this.rowBadgeGeom = null;
    this.shieldQuestionGeom = null;
    this.socketRingMat = null;
    this.pinBlackMat = null;
    this.pinWhiteMat = null;
    this.pinCollarMat = null;
    this.shieldQuestionMat = null;
    this.shieldGroup = null;
    this.shieldMat = null;

    disposeSharedMaterialMap(this.pegMaterials);
    disposeSharedMaterialMap(this.rowBadgeMaterials);
    this.rowVisuals = [];
  }
}

registerScene("guess", () => new GuessSceneRenderer());
