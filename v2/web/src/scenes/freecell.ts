import * as THREE from "three";
import {
  createRoundedBoxGeometry,
  disposeObject3D,
  easeInOutCubic,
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

interface FreeCellState {
  max_rank: number;
  freecells: (string | null)[];
  foundations: string[][];
  columns: string[][];
}

interface FreeCellMeta {
  foundation_count?: number;
  total_cards?: number;
  total_steps?: number;
  solved?: boolean;
}

interface FreeCellHint {
  type?: string;
  cards?: string[];
  src?: string;
  dst?: string;
}

interface CardTargetPose {
  x: number;
  y: number;
  z: number;
  arcOrder: number;
}

interface CardVisual {
  code: string;
  group: THREE.Group;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  arcHeight: number;
}

const COL_STEP_X = 1.18;
const TOP_ROW_Z = -3.05;
const COL_START_Z = -1.25;
const CARD_W = 0.90;
const CARD_H = 0.028;
const CARD_D = 1.28;

export function buildFreeCellSignature(st: FreeCellState): string {
  return `r:${st.max_rank || 13}|cols:${st.columns?.length ?? 8}`;
}

function slotX(idx0to7: number): number {
  return (idx0to7 - 3.5) * COL_STEP_X;
}

function parseCardCode(code: string): { rank: string; suitChar: string; isRed: boolean } {
  const suitChar = code.slice(-1).toUpperCase();
  const rank = code.slice(0, -1).toUpperCase();
  return {
    rank,
    suitChar,
    isRed: suitChar === "H" || suitChar === "D",
  };
}

/**
 * Draw crisp pure-code Canvas 2D playing-card suit vectors without relying on OS/emoji fonts.
 */
function drawSuitVector(
  ctx: CanvasRenderingContext2D,
  suitChar: string,
  cx: number,
  cy: number,
  size: number,
): void {
  const r = size * 0.5;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.beginPath();

  if (suitChar === "D") {
    ctx.moveTo(0, -r);
    ctx.lineTo(r * 0.78, 0);
    ctx.lineTo(0, r);
    ctx.lineTo(-r * 0.78, 0);
    ctx.closePath();
    ctx.fill();
  } else if (suitChar === "H") {
    ctx.moveTo(0, r * 0.92);
    ctx.bezierCurveTo(-r * 1.15, r * 0.2, -r * 1.12, -r * 0.85, -r * 0.46, -r * 0.88);
    ctx.bezierCurveTo(-r * 0.14, -r * 0.9, 0, -r * 0.56, 0, -r * 0.36);
    ctx.bezierCurveTo(0, -r * 0.56, r * 0.14, -r * 0.9, r * 0.46, -r * 0.88);
    ctx.bezierCurveTo(r * 1.12, -r * 0.85, r * 1.15, r * 0.2, 0, r * 0.92);
    ctx.closePath();
    ctx.fill();
  } else if (suitChar === "S") {
    ctx.moveTo(0, -r * 0.95);
    ctx.bezierCurveTo(r * 1.08, -r * 0.12, r * 1.05, r * 0.68, r * 0.42, r * 0.62);
    ctx.bezierCurveTo(r * 0.18, r * 0.6, r * 0.08, r * 0.45, r * 0.06, r * 0.34);
    ctx.lineTo(r * 0.3, r * 0.95);
    ctx.lineTo(-r * 0.3, r * 0.95);
    ctx.lineTo(-r * 0.06, r * 0.34);
    ctx.bezierCurveTo(-r * 0.08, r * 0.45, -r * 0.18, r * 0.6, -r * 0.42, r * 0.62);
    ctx.bezierCurveTo(-r * 1.05, r * 0.68, -r * 1.08, -r * 0.12, 0, -r * 0.95);
    ctx.closePath();
    ctx.fill();
  } else if (suitChar === "C") {
    const lobeR = r * 0.4;
    ctx.arc(0, -r * 0.44, lobeR, 0, Math.PI * 2);
    ctx.arc(-r * 0.46, r * 0.14, lobeR, 0, Math.PI * 2);
    ctx.arc(r * 0.46, r * 0.14, lobeR, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(0, -r * 0.08);
    ctx.lineTo(r * 0.3, r * 0.95);
    ctx.lineTo(-r * 0.3, r * 0.95);
    ctx.closePath();
    ctx.fill();
  } else {
    ctx.font = `700 ${Math.round(size)}px ui-sans-serif, system-ui, -apple-system, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(suitChar, 0, 0);
  }

  ctx.restore();
}

export class FreeCellSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private staticGroup = new THREE.Group();
  private cardsGroup = new THREE.Group();
  private cards = new Map<string, CardVisual>();
  private foundationFrames: THREE.MeshStandardMaterial[] = [];

  private boardSignature = "";
  private solved = false;
  private animElapsed = 0;
  private animDuration = 0;
  private clockSec = 0;

  private cardBodyGeom: THREE.BufferGeometry | null = null;
  private cardFaceGeom: THREE.BufferGeometry | null = null;
  private cardSideMat: THREE.MeshStandardMaterial | null = null;
  private cardFaceMaterials = new Map<string, THREE.MeshStandardMaterial>();
  private labelMaterials = new Map<string, THREE.MeshStandardMaterial>();

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    setupStudioLighting(scene, {
      backgroundHex: 0x0b1220,
      keyPosition: [9, 17, 12],
      shadowExtent: 9,
    });
    scene.add(this.root);
    this.root.add(this.staticGroup);
    this.root.add(this.cardsGroup);

    this.cardBodyGeom = createRoundedBoxGeometry(CARD_W, CARD_H, CARD_D, 0.045, 2);
    this.cardBodyGeom.userData.shared = true;

    this.cardFaceGeom = new THREE.PlaneGeometry(CARD_W - 0.04, CARD_D - 0.04);
    this.cardFaceGeom.userData.shared = true;

    this.cardSideMat = new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      roughness: 0.36,
      metalness: 0.04,
    });
    this.cardSideMat.userData.shared = true;

    this.buildTable();
    this.boardSignature = buildFreeCellSignature(snapshot.state as unknown as FreeCellState);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(_snapshot: Snapshot): CameraPreset {
    return {
      position: [0, 11.4, 8.8],
      target: [0, 0, 0.3],
      fov: 42,
      maxPolarAngle: Math.PI * 0.46,
    };
  }

  private getSlotLabelMaterial(text: string, colorHex: string): THREE.MeshStandardMaterial {
    const key = `${text}:${colorHex}`;
    const existing = this.labelMaterials.get(key);
    if (existing) return existing;

    const tex = createHiDpiCanvasTexture(128, 128, (ctx, w, h) => {
      ctx.fillStyle = colorHex;
      ctx.font = "700 44px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(text, w / 2, h / 2);
    });
    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      transparent: true,
      roughness: 0.5,
      depthWrite: false,
    });
    mat.userData.shared = true;
    this.labelMaterials.set(key, mat);
    return mat;
  }

  private getCardFaceMaterial(code: string): THREE.MeshStandardMaterial {
    const existing = this.cardFaceMaterials.get(code);
    if (existing) return existing;

    const { rank, suitChar, isRed } = parseCardCode(code);
    const fg = isRed ? "#dc2626" : "#0f172a";
    const tex = createHiDpiCanvasTexture(256, 358, (ctx, w, h) => {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, w, h);

      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 6;
      ctx.strokeRect(6, 6, w - 12, h - 12);

      // Top-left & top-right corner strip so cascaded buried cards stay clearly readable
      ctx.fillStyle = fg;
      ctx.font = "800 54px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(rank, 20, 16);

      drawSuitVector(ctx, suitChar, w - 44, 42, 46);

      // Center large suit emblem
      drawSuitVector(ctx, suitChar, w / 2, h / 2 + 12, 114);

      // Bottom-right rank + suit
      ctx.font = "700 38px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(rank, w - 54, h - 16);
      drawSuitVector(ctx, suitChar, w - 32, h - 36, 30);
    });

    const mat = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.42,
      metalness: 0.02,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    mat.userData.shared = true;
    this.cardFaceMaterials.set(code, mat);
    return mat;
  }

  private buildTable(): void {
    disposeObject3D(this.staticGroup);
    this.staticGroup.clear();
    this.foundationFrames = [];

    // Mahogany poker table rim
    const rimGeom = createRoundedBoxGeometry(11.4, 0.44, 10.2, 0.24, 3);
    const rimMat = new THREE.MeshStandardMaterial({
      color: 0x4a2210,
      roughness: 0.46,
      metalness: 0.08,
    });
    const rim = new THREE.Mesh(rimGeom, rimMat);
    rim.position.set(0, -0.2, 0.35);
    rim.receiveShadow = true;
    this.staticGroup.add(rim);

    // Emerald felt playing surface
    const feltGeom = createRoundedBoxGeometry(10.5, 0.14, 9.3, 0.14, 2);
    const feltMat = new THREE.MeshStandardMaterial({
      color: 0x0f5132,
      roughness: 0.92,
      metalness: 0.02,
    });
    const felt = new THREE.Mesh(feltGeom, feltMat);
    felt.position.set(0, 0.01, 0.35);
    felt.receiveShadow = true;
    this.staticGroup.add(felt);

    const padGeom = createRoundedBoxGeometry(0.98, 0.04, 1.36, 0.06, 2);
    const labelGeom = new THREE.PlaneGeometry(0.65, 0.65);

    // 4 Free Cell trays (F0..F3)
    const freeTrayMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.5,
      metalness: 0.35,
    });
    const freeRimMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.3,
      metalness: 0.65,
    });
    const frameBoxGeom = createRoundedBoxGeometry(1.04, 0.03, 1.42, 0.06, 2);

    for (let i = 0; i < 4; i++) {
      const x = slotX(i);
      const frame = new THREE.Mesh(frameBoxGeom, freeRimMat);
      frame.position.set(x, 0.085, TOP_ROW_Z);
      this.staticGroup.add(frame);

      const pad = new THREE.Mesh(padGeom, freeTrayMat);
      pad.position.set(x, 0.095, TOP_ROW_Z);
      pad.receiveShadow = true;
      this.staticGroup.add(pad);

      const lbl = new THREE.Mesh(labelGeom, this.getSlotLabelMaterial(`F${i}`, "#cbd5e1"));
      lbl.rotation.x = -Math.PI / 2;
      lbl.position.set(x, 0.118, TOP_ROW_Z);
      this.staticGroup.add(lbl);
    }

    // 4 Gold-framed Foundation pads (H0..H3)
    const foundPadMat = new THREE.MeshStandardMaterial({
      color: 0x064e3b,
      roughness: 0.65,
      metalness: 0.15,
    });
    for (let i = 0; i < 4; i++) {
      const x = slotX(4 + i);
      const goldMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        emissive: 0xd97706,
        emissiveIntensity: 0.15,
        roughness: 0.26,
        metalness: 0.72,
      });
      this.foundationFrames.push(goldMat);

      const frame = new THREE.Mesh(frameBoxGeom, goldMat);
      frame.position.set(x, 0.085, TOP_ROW_Z);
      this.staticGroup.add(frame);

      const pad = new THREE.Mesh(padGeom, foundPadMat);
      pad.position.set(x, 0.095, TOP_ROW_Z);
      pad.receiveShadow = true;
      this.staticGroup.add(pad);

      const lbl = new THREE.Mesh(labelGeom, this.getSlotLabelMaterial(`H${i}`, "#fde68a"));
      lbl.rotation.x = -Math.PI / 2;
      lbl.position.set(x, 0.118, TOP_ROW_Z);
      this.staticGroup.add(lbl);
    }

    // 8 Column header markers (C0..C7)
    const colPadMat = new THREE.MeshStandardMaterial({
      color: 0x0a3d26,
      roughness: 0.85,
    });
    for (let c = 0; c < 8; c++) {
      const x = slotX(c);
      const pad = new THREE.Mesh(padGeom, colPadMat);
      pad.position.set(x, 0.075, COL_START_Z);
      pad.receiveShadow = true;
      this.staticGroup.add(pad);

      const lbl = new THREE.Mesh(labelGeom, this.getSlotLabelMaterial(`C${c}`, "#6ee7b7"));
      lbl.rotation.x = -Math.PI / 2;
      lbl.position.set(x, 0.098, COL_START_Z);
      this.staticGroup.add(lbl);
    }
  }

  private getOrCreateCard(code: string, pose: CardTargetPose): CardVisual {
    const existing = this.cards.get(code);
    if (existing) return existing;

    const group = new THREE.Group();
    const body = new THREE.Mesh(this.cardBodyGeom!, this.cardSideMat!);
    body.castShadow = true;
    body.receiveShadow = true;
    group.add(body);

    const face = new THREE.Mesh(this.cardFaceGeom!, this.getCardFaceMaterial(code));
    face.rotation.x = -Math.PI / 2;
    face.position.y = CARD_H * 0.5 + 0.003;
    group.add(face);

    group.position.set(pose.x, pose.y, pose.z);
    this.cardsGroup.add(group);

    const cv: CardVisual = {
      code,
      group,
      fromPos: new THREE.Vector3(pose.x, pose.y, pose.z),
      toPos: new THREE.Vector3(pose.x, pose.y, pose.z),
      arcHeight: 0,
    };
    this.cards.set(code, cv);
    return cv;
  }

  private computeTargetPoses(st: FreeCellState, hint: FreeCellHint): Map<string, CardTargetPose> {
    const poses = new Map<string, CardTargetPose>();
    const hintedCards = Array.isArray(hint.cards) ? hint.cards : [];
    const hintOrder = new Map<string, number>();
    hintedCards.forEach((c, idx) => hintOrder.set(c, idx + 1));

    // Freecells F0..F3
    (st.freecells ?? []).forEach((code, idx) => {
      if (!code) return;
      poses.set(code, {
        x: slotX(idx),
        y: 0.132,
        z: TOP_ROW_Z,
        arcOrder: hintOrder.get(code) ?? 0,
      });
    });

    // Foundations H0..H3
    (st.foundations ?? []).forEach((pile, idx) => {
      (pile ?? []).forEach((code, depth) => {
        poses.set(code, {
          x: slotX(4 + idx),
          y: 0.132 + depth * 0.012,
          z: TOP_ROW_Z,
          arcOrder: hintOrder.get(code) ?? 0,
        });
      });
    });

    // Tableau columns C0..C7
    (st.columns ?? []).forEach((col, cIdx) => {
      const len = col?.length ?? 0;
      const zStep = Math.min(0.45, 5.1 / Math.max(1, len));
      (col ?? []).forEach((code, depth) => {
        poses.set(code, {
          x: slotX(cIdx),
          y: 0.115 + depth * 0.036,
          z: COL_START_Z + depth * zStep,
          arcOrder: hintOrder.get(code) ?? 0,
        });
      });
    });

    return poses;
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as FreeCellState;
    const meta = (snapshot.meta ?? {}) as FreeCellMeta;
    const hint = (snapshot.anim_hint ?? {}) as FreeCellHint;

    this.solved = Boolean(meta.solved);
    const nextSig = buildFreeCellSignature(st);
    const sigChanged = nextSig !== this.boardSignature;
    this.boardSignature = nextSig;

    const targetPoses = this.computeTargetPoses(st, hint);

    // Detect cross-level deal switches even within identical max_rank
    let dealChanged = sigChanged || this.cards.size === 0;
    if (!dealChanged) {
      for (const code of this.cards.keys()) {
        if (!targetPoses.has(code)) {
          dealChanged = true;
          break;
        }
      }
    }
    if (!dealChanged) {
      for (const code of targetPoses.keys()) {
        if (!this.cards.has(code)) {
          dealChanged = true;
          break;
        }
      }
    }

    // Remove cards absent from current deal
    for (const [code, cv] of Array.from(this.cards.entries())) {
      if (!targetPoses.has(code)) {
        this.cardsGroup.remove(cv.group);
        disposeObject3D(cv.group);
        this.cards.delete(code);
      }
    }

    const snapInstant = dealChanged || animateMs <= 0;
    for (const [code, pose] of targetPoses.entries()) {
      const cv = this.getOrCreateCard(code, pose);
      if (snapInstant) {
        cv.fromPos.set(pose.x, pose.y, pose.z);
        cv.toPos.set(pose.x, pose.y, pose.z);
        cv.arcHeight = 0;
        cv.group.position.copy(cv.toPos);
      } else {
        cv.fromPos.copy(cv.group.position);
        cv.toPos.set(pose.x, pose.y, pose.z);
        const dist = cv.fromPos.distanceTo(cv.toPos);
        cv.arcHeight =
          dist > 0.05
            ? pose.arcOrder > 0
              ? 0.72 + (pose.arcOrder - 1) * 0.08
              : 0.35
            : 0;
      }
    }

    this.animElapsed = 0;
    this.animDuration = snapInstant ? 0 : Math.max(0.08, animateMs / 1000);
    if (this.animDuration === 0) {
      this.syncCards(1);
    }
  }

  private syncCards(t: number): void {
    const eased = easeInOutCubic(t);
    const arcFactor = Math.sin(t * Math.PI);
    for (const cv of this.cards.values()) {
      const x = lerp(cv.fromPos.x, cv.toPos.x, eased);
      const z = lerp(cv.fromPos.z, cv.toPos.z, eased);
      const y = lerp(cv.fromPos.y, cv.toPos.y, eased) + arcFactor * cv.arcHeight;
      cv.group.position.set(x, y, z);
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      this.syncCards(this.animElapsed / this.animDuration);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    for (const mat of this.foundationFrames) {
      mat.emissiveIntensity = this.solved
        ? 0.45 + 0.35 * Math.sin(this.clockSec * 4.0)
        : 0.15;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.cardBodyGeom?.dispose();
    this.cardFaceGeom?.dispose();
    this.cardSideMat?.dispose();
    this.cardBodyGeom = null;
    this.cardFaceGeom = null;
    this.cardSideMat = null;
    disposeSharedMaterialMap(this.cardFaceMaterials);
    disposeSharedMaterialMap(this.labelMaterials);
    this.cards.clear();
    this.foundationFrames = [];
  }
}

registerScene("freecell", () => new FreeCellSceneRenderer());
