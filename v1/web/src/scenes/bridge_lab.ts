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
  registerScene,
  type CameraPreset,
  type GameSceneRenderer,
} from "./registryBase.ts";
import type { Snapshot } from "../types.ts";

interface BridgeNode {
  id: string;
  x_m: number;
  y_m: number;
  role: "deck" | "anchor" | "added" | string;
  leaf: string | null;
}

interface BridgeMember {
  id: string;
  a: string;
  b: string;
  profile: string;
  stress_ratio: number;
  leaf: string | null;
  is_hydraulic?: boolean;
}

interface BridgeKeepout {
  id: string;
  label: string;
  kind: "no_build" | "boat" | string;
  minX_m: number;
  maxX_m: number;
  minY_m: number;
  maxY_m: number;
}

interface BridgeVehicle {
  front_m: number;
  axle_xs: number[];
}

interface BridgeDock {
  id: string;
  x_m: number;
  y_m: number;
}

interface BridgeState {
  kind: string;
  span_m: number;
  deck_y: number;
  water_y: number;
  budget: number;
  nodes: BridgeNode[];
  fixed_members: BridgeMember[];
  submitted_members: BridgeMember[];
  supports: { node: string; x: boolean; y: boolean; leaf: string | null }[];
  anchors: { id: string; x_m: number; y_m: number; leaf: string | null }[];
  keepout_rects: BridgeKeepout[];
  build_bounds: { minX_m: number; maxX_m: number; minY_m: number; maxY_m: number };
  vehicle_positions: BridgeVehicle[];
  leaf_angles: Record<string, number>;
  docks: BridgeDock[];
  passed: boolean;
  valid: boolean;
  cost: number;
  first_failure?: {
    limit?: { kind?: string; id?: string; ratio?: number };
    front_m?: number;
  } | null;
}

interface BridgeHint {
  type?: string;
  phase?: string;
  front_m?: number | null;
  max_ratio?: number;
  worst_id?: string | null;
}

const HALF_Z = 0.85;

export function isBridgeMemberFailure(
  member: Pick<BridgeMember, "id" | "stress_ratio">,
  state: Pick<BridgeState, "passed" | "first_failure">,
  hint?: Pick<BridgeHint, "type">,
): boolean {
  if (member.stress_ratio > 1.0 + 1e-6) {
    return true;
  }
  const isFailedAttempt = !state.passed || hint?.type === "fail";
  const failedId = state.first_failure?.limit?.id;
  return Boolean(isFailedAttempt && failedId && member.id === failedId);
}

export function buildBridgeEnvSignature(st: BridgeState): string {
  const bb = st.build_bounds;
  const bbSig = bb
    ? `${bb.minX_m},${bb.maxX_m},${bb.minY_m},${bb.maxY_m}`
    : "none";
  const keepoutsSig = (st.keepout_rects || [])
    .map((k) => `${k.id}:${k.kind}:${k.minX_m},${k.maxX_m},${k.minY_m},${k.maxY_m}`)
    .join(";");
  const docksSig = (st.docks || [])
    .map((d) => `${d.id}:${d.x_m},${d.y_m}`)
    .join(";");
  const cx = bb ? (bb.minX_m + bb.maxX_m) * 0.5 : (st.span_m || 12) * 0.5;
  return `${st.kind}|${st.span_m}|${st.deck_y}|${st.water_y}|${cx}|bb:${bbSig}|k:${keepoutsSig}|d:${docksSig}`;
}

function stressColorHex(ratio: number, isSweepOrVerdict: boolean, isWorst: boolean): number {
  if (isWorst || ratio > 1.0 + 1e-6) {
    return 0xef4444; // Critical Crimson
  }
  if (!isSweepOrVerdict && ratio <= 1e-6) {
    return 0x60a5fa; // Structural Steel-Blue in idle/build
  }
  if (ratio > 0.85) {
    return 0xf97316; // High Orange
  }
  if (ratio > 0.5) {
    return 0xeab308; // Amber Yellow
  }
  return 0x22c55e; // Healthy Emerald Green
}

function profileRadius(profile: string, isFixed: boolean, isHydraulic: boolean): number {
  if (isHydraulic) return 0.13;
  switch (profile.toUpperCase()) {
    case "C":
      return isFixed ? 0.11 : 0.1;
    case "H":
      return 0.095;
    case "P":
      return 0.11;
    case "L":
    default:
      return 0.065;
  }
}

export class BridgeLabSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private envGroup = new THREE.Group();
  private dynamicGroup = new THREE.Group();
  private waterMesh: THREE.Mesh | null = null;

  private unitCylinder = new THREE.CylinderGeometry(1, 1, 1, 12);
  private nodeGeom = new THREE.SphereGeometry(0.16, 14, 12);
  private wheelGeom = new THREE.CylinderGeometry(0.32, 0.32, 0.24, 16);
  private deckBoxGeom = new THREE.BoxGeometry(1, 0.16, HALF_Z * 2.15);

  private centerX = 6;
  private spanM = 12;
  private waterY = -4;
  private envSignature = "";
  private topoSignature = "";

  private prevNodePos = new Map<string, [number, number]>();
  private curNodePos = new Map<string, [number, number]>();
  private lastSnapshot: Snapshot | null = null;
  private animElapsed = 0;
  private animDuration = 0;
  private hasNodeMotion = false;
  private clockSec = 0;

  init(scene: THREE.Scene, snapshot: Snapshot): void {
    this.unitCylinder.userData.shared = true;
    this.nodeGeom.userData.shared = true;
    this.wheelGeom.userData.shared = true;
    this.deckBoxGeom.userData.shared = true;

    const st = snapshot.state as unknown as BridgeState;
    this.spanM = Math.max(6, st.span_m || 12);
    this.centerX = this.computeCenterX(st);

    setupStudioLighting(scene, {
      backgroundHex: 0x09111f,
      fogHex: 0x09111f,
      fogNear: 32,
      fogFar: 95,
      keyPosition: [14, 22, 18],
      shadowExtent: Math.max(16, this.spanM * 0.9),
    });

    scene.add(this.root);
    this.root.add(this.envGroup);
    this.root.add(this.dynamicGroup);

    this.rebuildEnvironment(st);
    this.applySnapshot(snapshot, 0);
  }

  getCameraPreset(snapshot: Snapshot): CameraPreset {
    const st = snapshot.state as unknown as BridgeState;
    const span = Math.max(8, st.span_m || 12);
    const dist = span * 1.15;
    return {
      position: [dist * 0.18, span * 0.28 + 2.5, dist],
      target: [0, (st.deck_y ?? 0) * 0.5, 0],
      fov: 44,
      maxPolarAngle: Math.PI * 0.62,
    };
  }

  private computeCenterX(st: BridgeState): number {
    if (st.nodes && st.nodes.length > 0) {
      let minX = Infinity;
      let maxX = -Infinity;
      for (const n of st.nodes) {
        minX = Math.min(minX, n.x_m);
        maxX = Math.max(maxX, n.x_m);
      }
      if (Number.isFinite(minX) && Number.isFinite(maxX)) {
        return (minX + maxX) * 0.5;
      }
    }
    return (st.span_m || 12) * 0.5;
  }

  private toWorldX(xM: number): number {
    return xM - this.centerX;
  }

  private rebuildEnvironment(st: BridgeState): boolean {
    const sig = buildBridgeEnvSignature(st);
    if (sig === this.envSignature) {
      return false;
    }
    this.envSignature = sig;

    disposeObject3D(this.envGroup);
    this.envGroup.clear();
    this.waterMesh = null;

    this.spanM = Math.max(6, st.span_m || 12);
    this.centerX = this.computeCenterX(st);
    this.waterY = Number.isFinite(st.water_y) ? st.water_y : -4;

    const minBankX = st.build_bounds?.minX_m ?? 0;
    const maxBankX = st.build_bounds?.maxX_m ?? this.spanM;
    const leftEdgeWorld = this.toWorldX(minBankX);
    const rightEdgeWorld = this.toWorldX(maxBankX);
    const deckY = st.deck_y ?? 0;
    const bankHeight = Math.max(6, deckY - this.waterY + 4);

    // Left & right canyon rocky banks
    const bankMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.9,
      metalness: 0.05,
    });
    const roadApronMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.78,
    });

    const bankWidth = 14;
    const bankGeom = createRoundedBoxGeometry(bankWidth, bankHeight, 7.5, 0.25, 2);

    const leftBank = new THREE.Mesh(bankGeom, bankMat);
    leftBank.position.set(leftEdgeWorld - bankWidth / 2 + 0.15, deckY - bankHeight / 2, 0);
    leftBank.receiveShadow = true;
    this.envGroup.add(leftBank);

    const rightBank = new THREE.Mesh(bankGeom, bankMat);
    rightBank.position.set(rightEdgeWorld + bankWidth / 2 - 0.15, deckY - bankHeight / 2, 0);
    rightBank.receiveShadow = true;
    this.envGroup.add(rightBank);

    // Approach roadway aprons on left/right cliffs
    const apronGeom = new THREE.BoxGeometry(bankWidth, 0.18, HALF_Z * 2.2);
    const leftApron = new THREE.Mesh(apronGeom, roadApronMat);
    leftApron.position.set(leftEdgeWorld - bankWidth / 2 + 0.15, deckY + 0.04, 0);
    leftApron.receiveShadow = true;
    this.envGroup.add(leftApron);

    const rightApron = new THREE.Mesh(apronGeom, roadApronMat);
    rightApron.position.set(rightEdgeWorld + bankWidth / 2 - 0.15, deckY + 0.04, 0);
    rightApron.receiveShadow = true;
    this.envGroup.add(rightApron);

    // Canyon riverbed floor
    const bedGeom = new THREE.PlaneGeometry(this.spanM + 40, 22);
    const bedMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.95,
    });
    const bed = new THREE.Mesh(bedGeom, bedMat);
    bed.rotation.x = -Math.PI / 2;
    bed.position.set(0, this.waterY - 2.2, 0);
    this.envGroup.add(bed);

    // Translucent water plane
    const waterGeom = new THREE.PlaneGeometry(this.spanM + 36, 18, 24, 12);
    const waterMat = new THREE.MeshPhysicalMaterial({
      color: 0x0284c7,
      emissive: 0x075985,
      emissiveIntensity: 0.28,
      roughness: 0.18,
      metalness: 0.1,
      transparent: true,
      opacity: 0.56,
    });
    const water = new THREE.Mesh(waterGeom, waterMat);
    water.rotation.x = -Math.PI / 2;
    water.position.set(0, this.waterY, 0);
    this.envGroup.add(water);
    this.waterMesh = water;

    // Keepout zones & ship corridors as subtle wireframe + translucent volumes
    for (const rect of st.keepout_rects || []) {
      const w = Math.max(0.2, rect.maxX_m - rect.minX_m);
      const h = Math.max(0.2, rect.maxY_m - rect.minY_m);
      const cx = this.toWorldX((rect.minX_m + rect.maxX_m) * 0.5);
      const cy = (rect.minY_m + rect.maxY_m) * 0.5;
      const isBoat = rect.kind === "boat";
      const color = isBoat ? 0x06b6d4 : 0xf59e0b;

      const boxGeom = new THREE.BoxGeometry(w, h, HALF_Z * 2.5);
      const boxMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: isBoat ? 0.08 : 0.1,
        depthWrite: false,
      });
      const fill = new THREE.Mesh(boxGeom, boxMat);
      fill.position.set(cx, cy, 0);
      this.envGroup.add(fill);

      const edges = new THREE.EdgesGeometry(boxGeom);
      const lineMat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: 0.55,
      });
      const wire = new THREE.LineSegments(edges, lineMat);
      wire.position.set(cx, cy, 0);
      this.envGroup.add(wire);
    }

    // Elevated docks (cargo-lift / three-docks)
    for (const dock of st.docks || []) {
      const dx = this.toWorldX(dock.x_m);
      const dy = dock.y_m;
      const platGeom = createRoundedBoxGeometry(2.6, 0.28, HALF_Z * 2.6, 0.06, 2);
      const platMat = new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x059669,
        emissiveIntensity: 0.35,
        roughness: 0.35,
      });
      const plat = new THREE.Mesh(platGeom, platMat);
      plat.position.set(dx + 1.1, dy - 0.14, 0);
      plat.castShadow = true;
      plat.receiveShadow = true;
      this.envGroup.add(plat);
    }
    return true;
  }

  applySnapshot(snapshot: Snapshot, animateMs: number): void {
    const st = snapshot.state as unknown as BridgeState;
    const hint = (snapshot.anim_hint ?? {}) as BridgeHint;
    const envChanged = this.rebuildEnvironment(st);
    const nextTopo = (st.nodes || [])
      .map((n) => `${n.id}:${n.role}:${n.leaf ?? ""}`)
      .join("|");
    const resetInterpolation =
      envChanged ||
      hint.type === "idle" ||
      nextTopo !== this.topoSignature ||
      animateMs <= 0;
    this.topoSignature = nextTopo;

    this.prevNodePos = resetInterpolation ? new Map() : new Map(this.curNodePos);
    const nextMap = new Map<string, [number, number]>();
    for (const n of st.nodes || []) {
      nextMap.set(n.id, [n.x_m, n.y_m]);
    }
    this.curNodePos = nextMap;
    this.lastSnapshot = snapshot;

    this.hasNodeMotion = false;
    if (!resetInterpolation && animateMs > 0 && this.prevNodePos.size > 0) {
      for (const [id, pos] of nextMap.entries()) {
        const prev = this.prevNodePos.get(id);
        if (prev && (Math.abs(prev[0] - pos[0]) > 1e-3 || Math.abs(prev[1] - pos[1]) > 1e-3)) {
          this.hasNodeMotion = true;
          break;
        }
      }
    }

    this.animElapsed = 0;
    this.animDuration = this.hasNodeMotion ? Math.max(0, animateMs / 1000) : 0;
    this.rebuildDynamicGeometry(snapshot, this.animDuration === 0 ? 1 : 0);
  }

  private getInterpolatedNode(id: string, t: number): [number, number] | null {
    const cur = this.curNodePos.get(id);
    if (!cur) return null;
    const prev = this.prevNodePos.get(id);
    if (!prev || t >= 1) return cur;
    return [lerp(prev[0], cur[0], t), lerp(prev[1], cur[1], t)];
  }

  private rebuildDynamicGeometry(snapshot: Snapshot, t: number): void {
    disposeObject3D(this.dynamicGroup);
    this.dynamicGroup.clear();

    const st = snapshot.state as unknown as BridgeState;
    const hint = (snapshot.anim_hint ?? {}) as BridgeHint;
    const isSweepOrVerdict =
      hint.phase === "sweep" ||
      hint.phase === "verdict" ||
      hint.type === "load_sweep" ||
      hint.type === "pass" ||
      hint.type === "fail";

    const nodeWorldPos = new Map<string, [number, number]>();
    for (const n of st.nodes || []) {
      const pos = this.getInterpolatedNode(n.id, t);
      if (pos) nodeWorldPos.set(n.id, pos);
    }

    // Joints / nodes
    const deckNodeMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.4, metalness: 0.4 });
    const addedNodeMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.35, metalness: 0.4 });
    const anchorMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.4, metalness: 0.5 });

    for (const n of st.nodes || []) {
      const p = nodeWorldPos.get(n.id);
      if (!p) continue;
      const wx = this.toWorldX(p[0]);
      const wy = p[1];
      const mat =
        n.role === "anchor" ? anchorMat : n.role === "added" ? addedNodeMat : deckNodeMat;
      for (const zSign of [-1, 1]) {
        const joint = new THREE.Mesh(this.nodeGeom, mat);
        joint.position.set(wx, wy, zSign * HALF_Z);
        joint.castShadow = true;
        this.dynamicGroup.add(joint);
      }
      // Transverse tie rod connecting front/back truss planes
      const tie = new THREE.Mesh(
        this.unitCylinder,
        new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.6, metalness: 0.35 }),
      );
      orientCylinderBetween(
        tie,
        new THREE.Vector3(wx, wy, -HALF_Z),
        new THREE.Vector3(wx, wy, HALF_Z),
        0.055,
      );
      this.dynamicGroup.add(tie);
    }

    // Support pedestals
    const supMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.5, metalness: 0.35 });
    for (const sp of st.supports || []) {
      const p = nodeWorldPos.get(sp.node);
      if (!p) continue;
      const wx = this.toWorldX(p[0]);
      const wy = p[1];
      for (const zSign of [-1, 1]) {
        const cone = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.48, sp.x && sp.y ? 4 : 16), supMat);
        cone.position.set(wx, wy - 0.26, zSign * HALF_Z);
        this.dynamicGroup.add(cone);
      }
    }

    // Fixed deck chord members + asphalt deck surface panels
    const deckNodeIds = new Set(
      (st.nodes || []).filter((n) => n.role === "deck").map((n) => n.id),
    );
    const roadMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.8,
      metalness: 0.1,
    });

    const renderMember = (m: BridgeMember, isFixed: boolean): void => {
      const pa = nodeWorldPos.get(m.a);
      const pb = nodeWorldPos.get(m.b);
      if (!pa || !pb) return;

      const ax = this.toWorldX(pa[0]);
      const ay = pa[1];
      const bx = this.toWorldX(pb[0]);
      const by = pb[1];

      const isWorst = isBridgeMemberFailure(m, st, hint);
      const colorHex = m.is_hydraulic
        ? isWorst
          ? 0xef4444
          : 0xf59e0b
        : stressColorHex(m.stress_ratio, isSweepOrVerdict, isWorst);

      const mat = new THREE.MeshStandardMaterial({
        color: colorHex,
        emissive: isWorst ? 0xef4444 : 0x000000,
        emissiveIntensity: isWorst ? 0.55 : 0,
        roughness: m.is_hydraulic ? 0.22 : 0.45,
        metalness: m.is_hydraulic ? 0.72 : 0.35,
      });

      const rad = profileRadius(m.profile, isFixed, Boolean(m.is_hydraulic));
      for (const zSign of [-1, 1]) {
        const beam = new THREE.Mesh(this.unitCylinder, mat);
        orientCylinderBetween(
          beam,
          new THREE.Vector3(ax, ay, zSign * HALF_Z),
          new THREE.Vector3(bx, by, zSign * HALF_Z),
          rad,
        );
        beam.castShadow = true;
        this.dynamicGroup.add(beam);
      }

      // Add dark asphalt deck slab along fixed deck chords
      if (isFixed && deckNodeIds.has(m.a) && deckNodeIds.has(m.b)) {
        const dx = bx - ax;
        const dy = by - ay;
        const len = Math.hypot(dx, dy);
        if (len > 1e-4) {
          const deck = new THREE.Mesh(this.deckBoxGeom, roadMat);
          deck.position.set((ax + bx) * 0.5, (ay + by) * 0.5 + 0.04, 0);
          deck.rotation.z = Math.atan2(dy, dx);
          deck.scale.set(len, 1, 1);
          deck.receiveShadow = true;
          this.dynamicGroup.add(deck);
        }
      }
    };

    for (const m of st.fixed_members || []) {
      renderMember(m, true);
    }
    for (const m of st.submitted_members || []) {
      renderMember(m, false);
    }

    // Vehicles riding on top of active deck segments
    const deckSegments: { x0: number; y0: number; x1: number; y1: number }[] = [];
    for (const m of st.fixed_members || []) {
      if (!deckNodeIds.has(m.a) || !deckNodeIds.has(m.b)) continue;
      const pa = nodeWorldPos.get(m.a);
      const pb = nodeWorldPos.get(m.b);
      if (!pa || !pb) continue;
      const [x0, y0] = pa[0] <= pb[0] ? pa : pb;
      const [x1, y1] = pa[0] <= pb[0] ? pb : pa;
      deckSegments.push({ x0, y0, x1, y1 });
    }

    const sampleDeckY = (xm: number): number => {
      for (const seg of deckSegments) {
        if (xm >= seg.x0 - 0.15 && xm <= seg.x1 + 0.15 && seg.x1 - seg.x0 > 1e-4) {
          const frac = Math.max(0, Math.min(1, (xm - seg.x0) / (seg.x1 - seg.x0)));
          return lerp(seg.y0, seg.y1, frac);
        }
      }
      return st.deck_y ?? 0;
    };

    const truckBodyMat = new THREE.MeshStandardMaterial({
      color: 0xf43f5e,
      roughness: 0.35,
      metalness: 0.25,
    });
    const cabMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.3,
      metalness: 0.3,
    });
    const tireMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.85,
    });

    for (const veh of st.vehicle_positions || []) {
      const axles = veh.axle_xs && veh.axle_xs.length > 0 ? veh.axle_xs : [veh.front_m];
      const maxAx = Math.max(...axles);
      const minAx = Math.min(...axles);
      const yMax = sampleDeckY(maxAx);
      const yMin = sampleDeckY(minAx);

      const cxWorld = this.toWorldX((maxAx + minAx) * 0.5);
      const cyWorld = (yMax + yMin) * 0.5;
      const slope =
        Math.abs(maxAx - minAx) > 0.1 ? Math.atan2(yMax - yMin, maxAx - minAx) : 0;

      const truckGroup = new THREE.Group();
      truckGroup.position.set(cxWorld, cyWorld + 0.12, 0);
      truckGroup.rotation.z = slope;

      const chassisLen = Math.max(2.1, maxAx - minAx + 1.0);
      const cargo = new THREE.Mesh(
        createRoundedBoxGeometry(chassisLen * 0.72, 0.82, 1.1, 0.06, 2),
        truckBodyMat,
      );
      cargo.position.set(-chassisLen * 0.14, 0.74, 0);
      cargo.castShadow = true;
      truckGroup.add(cargo);

      const cab = new THREE.Mesh(
        createRoundedBoxGeometry(chassisLen * 0.32, 0.72, 1.04, 0.06, 2),
        cabMat,
      );
      cab.position.set(chassisLen * 0.36, 0.68, 0);
      cab.castShadow = true;
      truckGroup.add(cab);

      const midAx = (maxAx + minAx) * 0.5;
      for (const ax of axles) {
        const localX = ax - midAx;
        for (const zSign of [-1, 1]) {
          const wheel = new THREE.Mesh(this.wheelGeom, tireMat);
          wheel.rotation.x = Math.PI / 2;
          wheel.position.set(localX, 0.32, zSign * 0.52);
          truckGroup.add(wheel);
        }
      }

      this.dynamicGroup.add(truckGroup);
    }
  }

  update(dt: number): void {
    this.clockSec += dt;

    if (this.lastSnapshot && this.animDuration > 0 && this.animElapsed < this.animDuration) {
      this.animElapsed = Math.min(this.animDuration, this.animElapsed + dt);
      const t = easeOutCubic(this.animElapsed / this.animDuration);
      this.rebuildDynamicGeometry(this.lastSnapshot, t);
      if (this.animElapsed >= this.animDuration) {
        this.animDuration = 0;
      }
    }

    if (this.waterMesh) {
      this.waterMesh.position.y = this.waterY + Math.sin(this.clockSec * 1.4) * 0.04;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.unitCylinder.dispose();
    this.nodeGeom.dispose();
    this.wheelGeom.dispose();
    this.deckBoxGeom.dispose();
    this.prevNodePos.clear();
    this.curNodePos.clear();
    this.lastSnapshot = null;
  }
}

registerScene("bridge_lab", () => new BridgeLabSceneRenderer());
