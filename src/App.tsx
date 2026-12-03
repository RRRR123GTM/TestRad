import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Box,
  Circle,
  Crosshair,
  Eye,
  EyeOff,
  Flame,
  Home,
  Layers,
  Lightbulb,
  Maximize2,
  Minus,
  MousePointer,
  Move,
  Pause,
  PenTool,
  Play,
  Plus,
  Power,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
  User,
  Wind,
} from 'lucide-react';
import { buildMeshBvh, refitSkinnedMeshBvh } from './engine/bvh';
import { Camera, Vec3 } from './engine/camera';
import { parseGltfOrGlb } from './engine/gltfParser';
import {
  buildHousePreset,
  buildWallSegmentMeshes,
  carveWallOpening,
  computeHouseRadianceBounds,
  createGroundYardMesh,
  extractWallFootprints,
  HousePresetId,
  snapFloorPoint,
  WallOpeningType,
} from './engine/houseBuilder';
import { parseObj } from './engine/objParser';
import { LightingMode, Renderer, renderSnapshotBlob } from './engine/renderer';
import {
  createDefaultSceneMeshes,
  hasTriangleBvh,
  raycastMeshes,
  raycastRoomWalls,
  RoomWallId,
  SceneMesh,
} from './engine/sceneMeshes';
import { createProceduralSkinnedRig } from './engine/skinnedRig';
import { evaluateSkinPose } from './engine/skinning';
import { NUM_SCENES, SCENES } from './engine/scenes';
import {
  createDefaultIblState,
  createDefaultRadianceVolume,
  createDefaultRoomWalls,
  createDefaultVolumetricState,
  DebugProbeMode,
  GiMethod,
  IblPreset,
  IblState,
  QUALITY_CONFIGS,
  QualityPreset,
  RadianceVolumeState,
  RoomWallsState,
  VolumetricState,
} from './engine/uniforms';
import {
  decodeImageBlobToRgba512,
  IBL_TEXTURE_PRESETS,
  PROJECTOR_PRESETS,
} from './engine/pbrTextures';
import {
  directionToYawPitch,
  lightDirection,
  LightType,
  SceneLight,
} from './engine/lights';

interface WebGpuState {
  device: GPUDevice;
  context: GPUCanvasContext;
  renderer: Renderer;
  targetFormat: GPUTextureFormat;
  useSrgbView: boolean;
}

type CursorMode = 'look' | 'move' | 'drawWall';
type DragAxis = 'view' | 'x' | 'y' | 'z';

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-8) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

interface ProjectedLightGizmo {
  id: string;
  name: string;
  type: LightType;
  color: string;
  enabled: boolean;
  selected: boolean;
  pos: { x: number; y: number };
  tip: { x: number; y: number } | null;
}

function getEffectiveCameraBasis(
  cam: Camera,
  shadertoyCam: boolean,
  animTime: number,
  roomScale = 1.0,
): { pos: Vec3; right: Vec3; up: Vec3; forward: Vec3 } {
  if (!shadertoyCam) {
    const [right, up, forward] = cam.basis();
    return { pos: cam.pos, right, up, forward };
  }
  const S = Math.max(0.25, roomScale);
  const ICYCLETIME = 1 / 5;
  const CYCLETIME_OFFSET = 1.0;
  const nt = CYCLETIME_OFFSET + animTime * ICYCLETIME;
  const cycleTime = (nt - CYCLETIME_OFFSET) * 2.0;
  const pos: Vec3 = [
    0.5 * S,
    0.2 * S,
    (0.2 + (Math.cos(cycleTime) * 0.5 + 0.5) * 0.6) * S,
  ];
  const sunA = nt * 2.4;
  const target: Vec3 = [
    (Math.sin(sunA) * 0.5 + 0.5) * S,
    0.1 * S,
    (Math.cos(sunA) * 0.5 + 0.5) * S,
  ];
  const forward = normalize3([
    target[0] - pos[0],
    target[1] - pos[1],
    target[2] - pos[2],
  ]);
  const right = normalize3(cross3(forward, [0, 1, 0]));
  const up = normalize3(cross3(right, forward));
  return { pos, right, up, forward };
}

function screenPixelToRay(
  clientX: number,
  clientY: number,
  canvas: HTMLCanvasElement,
  camState: { pos: Vec3; right: Vec3; up: Vec3; forward: Vec3 },
): { origin: Vec3; dir: Vec3 } {
  const rect = canvas.getBoundingClientRect();
  const px = clientX - rect.left;
  const py = clientY - rect.top;
  const w = Math.max(1, rect.width);
  const h = Math.max(1, rect.height);
  const fragX = px;
  const fragY = h - py;
  const aspect = w / h;
  const ndcX = ((fragX / w) * 2 - 1) * aspect;
  const ndcY = (fragY / h) * 2 - 1;
  const dir = normalize3([
    ndcX * camState.right[0] + ndcY * camState.up[0] + camState.forward[0],
    ndcX * camState.right[1] + ndcY * camState.up[1] + camState.forward[1],
    ndcX * camState.right[2] + ndcY * camState.up[2] + camState.forward[2],
  ]);
  return { origin: camState.pos, dir };
}

function projectWorldToScreen(
  worldPos: Vec3,
  camState: { pos: Vec3; right: Vec3; up: Vec3; forward: Vec3 },
  width: number,
  height: number,
): { x: number; y: number } | null {
  const v: Vec3 = [
    worldPos[0] - camState.pos[0],
    worldPos[1] - camState.pos[1],
    worldPos[2] - camState.pos[2],
  ];
  const z = dot3(v, camState.forward);
  if (z <= 0.02) return null;
  const x = dot3(v, camState.right);
  const y = dot3(v, camState.up);
  const aspect = width / Math.max(1, height);
  const sx = ((x / (z * aspect)) * 0.5 + 0.5) * width;
  const sy = (1 - ((y / z) * 0.5 + 0.5)) * height;
  if (sx < -40 || sx > width + 40 || sy < -40 || sy > height + 40) return null;
  return { x: sx, y: sy };
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const iblInputRef = useRef<HTMLInputElement | null>(null);
  const goboInputRef = useRef<HTMLInputElement | null>(null);
  const goboTargetLightIdRef = useRef<string | null>(null);
  const gpuRef = useRef<WebGpuState | null>(null);

  const cameraRef = useRef<Camera>(new Camera());
  const keysRef = useRef<Set<string>>(new Set());
  const pointerLockedRef = useRef(false);

  const sceneRef = useRef<number>(0);
  const animTimeRef = useRef<number>(0);
  const pausedRef = useRef<boolean>(false);
  const shadertoyCamRef = useRef<boolean>(false);

  const meshesRef = useRef<SceneMesh[]>(createDefaultSceneMeshes());
  const meshesDirtyRef = useRef<boolean>(true);
  const skinRefitDirtyIdsRef = useRef<Set<string>>(new Set());
  const selectedMeshIdRef = useRef<string | null>('builtin-sphere');

  const lightsRef = useRef<SceneLight[]>([]);
  const lightsDirtyRef = useRef<boolean>(true);
  const selectedLightIdRef = useRef<string | null>(null);
  const activeTargetKindRef = useRef<'mesh' | 'light' | 'wall'>('mesh');

  const roomScaleRef = useRef<number>(1.0);
  const showRoomRef = useRef<boolean>(true);
  const studioMaskRef = useRef<number>(0);
  const flySpeedRef = useRef<number>(1.0);
  const qualityRef = useRef<QualityPreset>('medium');
  const wallsRef = useRef<RoomWallsState>(createDefaultRoomWalls());
  const radVolumeRef = useRef<RadianceVolumeState>(
    createDefaultRadianceVolume(wallsRef.current, roomScaleRef.current),
  );
  const radVolumeCustomRef = useRef<boolean>(false);
  const selectedWallIdRef = useRef<RoomWallId | null>(null);
  const resizeCanvasRef = useRef<(() => void) | null>(null);

  const lightingModeRef = useRef<LightingMode>('live');
  const giMethodRef = useRef<GiMethod>('default');
  const intervalNRef = useRef<number>(4);
  const bakePassesRef = useRef<number>(12);
  const pendingBakePassesRef = useRef<number>(0);

  const cursorModeRef = useRef<CursorMode>('look');
  const dragAxisRef = useRef<DragAxis>('view');
  const dragStateRef = useRef<{
    type: 'none' | 'camera' | 'mesh' | 'light' | 'wall';
    targetId: string;
    planeOrigin: Vec3;
    planeNormal: Vec3;
    offset: Vec3;
    startPos: Vec3;
    wallAxis: 0 | 1 | 2;
    startWallVal: number;
  }>({
    type: 'none',
    targetId: '',
    planeOrigin: [0, 0, 0],
    planeNormal: [0, 0, 1],
    offset: [0, 0, 0],
    startPos: [0, 0, 0],
    wallAxis: 0,
    startWallVal: 0,
  });

  const [scene, setScene] = useState<number>(0);
  const [activeHouseName, setActiveHouseName] = useState<string | null>(null);
  const [paused, setPaused] = useState<boolean>(false);
  const [shadertoyCam, setShadertoyCam] = useState<boolean>(false);
  const [hudText, setHudText] = useState<string>('-- FPS  --.- MS');
  const [timeDisplay, setTimeDisplay] = useState<number>(0);
  const [showControls, setShowControls] = useState<boolean>(true);
  const [showInspector, setShowInspector] = useState<boolean>(true);
  const [pointerLocked, setPointerLocked] = useState<boolean>(false);
  const [capturing, setCapturing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState<boolean>(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  const [meshes, setMeshes] = useState<SceneMesh[]>(() => meshesRef.current);
  const [selectedMeshId, setSelectedMeshId] = useState<string | null>('builtin-sphere');
  const [lights, setLights] = useState<SceneLight[]>([]);
  const [selectedLightId, setSelectedLightId] = useState<string | null>(null);
  const [roomScale, setRoomScale] = useState<number>(1.0);
  const [showRoom, setShowRoom] = useState<boolean>(true);
  const [studioMask, setStudioMask] = useState<number>(0);
  const [flySpeed, setFlySpeed] = useState<number>(1.0);
  const [quality, setQuality] = useState<QualityPreset>('medium');
  const [walls, setWalls] = useState<RoomWallsState>(() => wallsRef.current);
  const [radVolume, setRadVolume] = useState<RadianceVolumeState>(() => radVolumeRef.current);
  const [selectedWallId, setSelectedWallId] = useState<RoomWallId | null>(null);
  const showCascadeBoundsRef = useRef<boolean>(false);
  const [showCascadeBounds, setShowCascadeBounds] = useState<boolean>(false);
  const showProbeGridRef = useRef<boolean>(false);
  const [showProbeGrid, setShowProbeGrid] = useState<boolean>(false);
  const debugProbeModeRef = useRef<DebugProbeMode>('sh');
  const [debugProbeMode, setDebugProbeMode] = useState<DebugProbeMode>('sh');
  const debugProbeScaleRef = useRef<number>(1.0);
  const [debugProbeScale, setDebugProbeScale] = useState<number>(1.0);
  const debugProbeHideInvalidRef = useRef<boolean>(false);
  const [debugProbeHideInvalid, setDebugProbeHideInvalid] = useState<boolean>(false);
  const taaEnabledRef = useRef<boolean>(true);
  const [taaEnabled, setTaaEnabled] = useState<boolean>(true);
  const softShadowsRef = useRef<boolean>(true);
  const [softShadows, setSoftShadows] = useState<boolean>(true);
  const ssaoEnabledRef = useRef<boolean>(true);
  const [ssaoEnabled, setSsaoEnabled] = useState<boolean>(true);
  const ssaoIntensityRef = useRef<number>(0.75);
  const [ssaoIntensity, setSsaoIntensity] = useState<number>(0.75);
  const rasterOnlyRef = useRef<boolean>(false);
  const [rasterOnly, setRasterOnly] = useState<boolean>(false);
  const shadowResRef = useRef<number>(512);
  const [shadowResolution, setShadowResolution] = useState<number>(512);
  const iblRef = useRef<IblState>(createDefaultIblState());
  const [ibl, setIbl] = useState<IblState>(() => iblRef.current);
  const [customIblTexId, setCustomIblTexId] = useState<number | null>(null);
  const [customIblName, setCustomIblName] = useState<string>('');
  const volumetricRef = useRef<VolumetricState>(createDefaultVolumetricState());
  const [volumetric, setVolumetric] = useState<VolumetricState>(() => volumetricRef.current);

  const updateVolumetric = useCallback((patch: Partial<VolumetricState>) => {
    const next = { ...volumetricRef.current, ...patch };
    volumetricRef.current = next;
    setVolumetric(next);
  }, []);

  const updateIbl = useCallback((patch: Partial<IblState>) => {
    const next = { ...iblRef.current, ...patch };
    iblRef.current = next;
    setIbl(next);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const changeShadowResolution = useCallback((res: number) => {
    shadowResRef.current = res;
    setShadowResolution(res);
  }, []);

  const updateStudioMask = useCallback((nextMask: number) => {
    const clamped = nextMask & 0x7f;
    studioMaskRef.current = clamped;
    setStudioMask(clamped);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const [lightingMode, setLightingMode] = useState<LightingMode>('live');
  const [giMethod, setGiMethod] = useState<GiMethod>('default');
  const [intervalN, setIntervalN] = useState<number>(4);
  const [bakePasses, setBakePasses] = useState<number>(12);
  const [bakeStale, setBakeStale] = useState<boolean>(false);
  const [cursorMode, setCursorMode] = useState<CursorMode>('look');
  const [dragAxis, setDragAxis] = useState<DragAxis>('view');
  const [hoveringMesh, setHoveringMesh] = useState<boolean>(false);
  const [reticlePos, setReticlePos] = useState<{ x: number; y: number } | null>(null);
  const [lightGizmos, setLightGizmos] = useState<ProjectedLightGizmo[]>([]);

  // Sims-style House Builder state
  const wallOpeningRef = useRef<WallOpeningType>('solid');
  const [wallOpening, setWallOpening] = useState<WallOpeningType>('solid');
  const wallHeightRef = useRef<number>(0.86);
  const [wallHeight, setWallHeight] = useState<number>(0.86);
  const wallThickRef = useRef<number>(0.065);
  const [wallThick, setWallThick] = useState<number>(0.065);
  const wallSnapRef = useRef<number>(0.1);
  const [wallSnap, setWallSnap] = useState<number>(0.1);
  const wallColorRef = useRef<string>('#e7e0d2');
  const [wallColor, setWallColor] = useState<string>('#e7e0d2');
  const wallChainOriginRef = useRef<[number, number] | null>(null);
  const wallChainStartRef = useRef<[number, number] | null>(null);
  const [wallChainStart, setWallChainStart] = useState<[number, number] | null>(null);
  const wallPreviewPtRef = useRef<[number, number] | null>(null);
  const [wallPreviewPt, setWallPreviewPt] = useState<[number, number] | null>(null);
  const wallPreviewSnapEndRef = useRef<boolean>(false);
  const [wallGhostOverlay, setWallGhostOverlay] = useState<{
    p0b: { x: number; y: number } | null;
    p0t: { x: number; y: number } | null;
    p1b: { x: number; y: number } | null;
    p1t: { x: number; y: number } | null;
    snapped: boolean;
    length: number;
  } | null>(null);
  const [camPlanPose, setCamPlanPose] = useState<{ x: number; z: number; yaw: number }>({
    x: 0.5,
    z: 0.8,
    yaw: 2.674,
  });

  const clampScenePos = useCallback((p: Vec3): Vec3 => {
    const S = Math.max(0.25, roomScaleRef.current);
    const rv = radVolumeRef.current;
    const w = wallsRef.current;
    const minX = Math.min((w.xMin - 2.0) * S, rv.origin[0] - rv.size[0] * 0.5 - 1.0 * S, -8 * S);
    const maxX = Math.max((w.xMax + 2.0) * S, rv.origin[0] + rv.size[0] * 0.5 + 1.0 * S, 9 * S);
    const minY = Math.min((w.yMin - 1.5) * S, rv.origin[1] - rv.size[1] * 0.5 - 0.5 * S, -4 * S);
    const maxY = Math.max((w.yMax + 2.0) * S, rv.origin[1] + rv.size[1] * 0.5 + 1.0 * S, 6 * S);
    const minZ = Math.min((w.zMin - 2.0) * S, rv.origin[2] - rv.size[2] * 0.5 - 1.0 * S, -8 * S);
    const maxZ = Math.max((w.zMax + 2.0) * S, rv.origin[2] + rv.size[2] * 0.5 + 1.0 * S, 9 * S);
    return [
      Math.max(minX, Math.min(maxX, p[0])),
      Math.max(minY, Math.min(maxY, p[1])),
      Math.max(minZ, Math.min(maxZ, p[2])),
    ];
  }, []);

  const commitMeshes = useCallback((next: SceneMesh[], affectsRadiance = true) => {
    meshesRef.current = next;
    meshesDirtyRef.current = true;
    setMeshes(next);
    if (affectsRadiance && lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const updateMesh = useCallback(
    (id: string, patch: Partial<SceneMesh>, affectsRadiance = true) => {
      const next = meshesRef.current.map((m) => (m.id === id ? { ...m, ...patch } : m));
      commitMeshes(next, affectsRadiance);
    },
    [commitMeshes],
  );

  const commitLights = useCallback((next: SceneLight[], affectsRadiance = true) => {
    lightsRef.current = next;
    lightsDirtyRef.current = true;
    setLights(next);
    if (affectsRadiance && lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const updateLight = useCallback(
    (id: string, patch: Partial<SceneLight>, affectsRadiance = true) => {
      const next = lightsRef.current.map((l) => (l.id === id ? { ...l, ...patch } : l));
      commitLights(next, affectsRadiance);
    },
    [commitLights],
  );

  const selectScene = useCallback((next: number) => {
    const clamped = Math.max(0, Math.min(NUM_SCENES - 1, next));
    sceneRef.current = clamped;
    setScene(clamped);
    setActiveHouseName(null);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const togglePause = useCallback(() => {
    pausedRef.current = !pausedRef.current;
    setPaused(pausedRef.current);
  }, []);

  const toggleCameraMode = useCallback(() => {
    shadertoyCamRef.current = !shadertoyCamRef.current;
    setShadertoyCam(shadertoyCamRef.current);
  }, []);

  const resetCamera = useCallback(() => {
    cameraRef.current.reset();
    const S = roomScaleRef.current;
    cameraRef.current.pos = [
      cameraRef.current.pos[0] * S,
      cameraRef.current.pos[1] * S,
      cameraRef.current.pos[2] * S,
    ];
  }, []);

  const changeRoomScale = useCallback(
    (nextScale: number) => {
      const clamped = Math.max(0.5, Math.min(10.0, nextScale));
      const prev = Math.max(0.25, roomScaleRef.current);
      const ratio = clamped / prev;

      roomScaleRef.current = clamped;
      setRoomScale(clamped);

      cameraRef.current.pos = [
        cameraRef.current.pos[0] * ratio,
        cameraRef.current.pos[1] * ratio,
        cameraRef.current.pos[2] * ratio,
      ];

      const rv = radVolumeRef.current;
      const scaledRv: RadianceVolumeState = {
        origin: [rv.origin[0] * ratio, rv.origin[1] * ratio, rv.origin[2] * ratio],
        size: [rv.size[0] * ratio, rv.size[1] * ratio, rv.size[2] * ratio],
      };
      radVolumeRef.current = scaledRv;
      setRadVolume(scaledRv);

      const scaledMeshes = meshesRef.current.map((m) => ({
        ...m,
        pos: [m.pos[0] * ratio, m.pos[1] * ratio, m.pos[2] * ratio] as Vec3,
        scale: m.scale * ratio,
      }));
      commitMeshes(scaledMeshes, true);

      if (lightsRef.current.length > 0) {
        const scaledLights = lightsRef.current.map((l) => {
          if (l.type === 'directional') return l;
          return {
            ...l,
            pos: [l.pos[0] * ratio, l.pos[1] * ratio, l.pos[2] * ratio] as Vec3,
            range: l.range * ratio,
            width: l.width * ratio,
            height: l.height * ratio,
            radius: l.radius * ratio,
            tubeRadius: l.tubeRadius * ratio,
            intensity: l.intensity * Math.pow(ratio, 1.35),
          };
        });
        commitLights(scaledLights, true);
      } else if (lightingModeRef.current === 'baked') {
        setBakeStale(true);
      }
    },
    [commitLights, commitMeshes],
  );

  const toggleShowRoom = useCallback((next?: boolean) => {
    const val = next ?? !showRoomRef.current;
    showRoomRef.current = val;
    setShowRoom(val);
    if (val) {
      setActiveHouseName(null);
    }
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const changeQuality = useCallback((next: QualityPreset) => {
    qualityRef.current = next;
    setQuality(next);
    resizeCanvasRef.current?.();
  }, []);

  const updateWall = useCallback((wallId: RoomWallId, rawVal: number) => {
    const prev = wallsRef.current;
    const next: RoomWallsState = { ...prev };
    switch (wallId) {
      case 'xMin':
        next.xMin = Math.max(-0.8, Math.min(prev.xMax - 0.15, rawVal));
        break;
      case 'xMax':
        next.xMax = Math.max(prev.xMin + 0.15, Math.min(2.0, rawVal));
        break;
      case 'yMin':
        next.yMin = Math.max(-0.5, Math.min(prev.yMax - 0.12, rawVal));
        break;
      case 'yMax':
        next.yMax = Math.max(prev.yMin + 0.12, Math.min(1.5, rawVal));
        break;
      case 'zMin':
        next.zMin = Math.max(-0.8, Math.min(prev.zMax - 0.16, rawVal));
        next.interiorZ = Math.max(next.zMin + 0.08, Math.min(next.zMax - 0.08, next.interiorZ));
        break;
      case 'zMax':
        next.zMax = Math.max(prev.zMin + 0.16, Math.min(2.0, rawVal));
        next.interiorZ = Math.max(next.zMin + 0.08, Math.min(next.zMax - 0.08, next.interiorZ));
        break;
      case 'interiorZ':
        next.interiorZ = Math.max(prev.zMin + 0.08, Math.min(prev.zMax - 0.08, rawVal));
        break;
    }
    wallsRef.current = next;
    setWalls(next);
    if (!radVolumeCustomRef.current) {
      const fitted = createDefaultRadianceVolume(next, roomScaleRef.current);
      radVolumeRef.current = fitted;
      setRadVolume(fitted);
    }
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const resetWalls = useCallback(() => {
    const def = createDefaultRoomWalls();
    wallsRef.current = def;
    setWalls(def);
    studioMaskRef.current = 0;
    setStudioMask(0);
    const hasConverted = meshesRef.current.some((m) => m.id.startsWith('studio-conv-'));
    if (hasConverted) {
      commitMeshes(
        meshesRef.current.filter((m) => !m.id.startsWith('studio-conv-')),
        true,
      );
    }
    if (!radVolumeCustomRef.current) {
      const fitted = createDefaultRadianceVolume(def, roomScaleRef.current);
      radVolumeRef.current = fitted;
      setRadVolume(fitted);
    }
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, [commitMeshes]);

  const updateRadVolumeOrigin = useCallback((axis: 0 | 1 | 2, val: number) => {
    radVolumeCustomRef.current = true;
    const prev = radVolumeRef.current;
    const nextOrigin: [number, number, number] = [...prev.origin] as [number, number, number];
    nextOrigin[axis] = val;
    const next: RadianceVolumeState = { ...prev, origin: nextOrigin };
    radVolumeRef.current = next;
    setRadVolume(next);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const updateRadVolumeSize = useCallback((axis: 0 | 1 | 2, val: number) => {
    radVolumeCustomRef.current = true;
    const S = Math.max(0.25, roomScaleRef.current);
    const prev = radVolumeRef.current;
    const nextSize: [number, number, number] = [...prev.size] as [number, number, number];
    nextSize[axis] = Math.max(0.1 * S, val);
    const next: RadianceVolumeState = { ...prev, size: nextSize };
    radVolumeRef.current = next;
    setRadVolume(next);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const fitRadVolumeToRoom = useCallback(() => {
    radVolumeCustomRef.current = false;
    const fitted = createDefaultRadianceVolume(wallsRef.current, roomScaleRef.current);
    radVolumeRef.current = fitted;
    setRadVolume(fitted);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const expandRadVolumeAroundRoom = useCallback((mult = 2.5) => {
    radVolumeCustomRef.current = true;
    const S = Math.max(0.25, roomScaleRef.current);
    const w = wallsRef.current;
    const wx = Math.max(0.1, w.xMax - w.xMin);
    const wy = Math.max(0.08, w.yMax - w.yMin);
    const wz = Math.max(0.1, w.zMax - w.zMin);
    const next: RadianceVolumeState = {
      origin: [
        ((w.xMin + w.xMax) * 0.5) * S,
        ((w.yMin + w.yMax) * 0.5) * S,
        ((w.zMin + w.zMax) * 0.5) * S,
      ],
      size: [wx * mult * S, wy * mult * S, wz * mult * S],
    };
    radVolumeRef.current = next;
    setRadVolume(next);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const scrubTime = useCallback((delta: number) => {
    animTimeRef.current += delta;
    setTimeDisplay(animTimeRef.current);
    if (lightingModeRef.current === 'baked') {
      setBakeStale(true);
    }
  }, []);

  const triggerBake = useCallback((passes?: number) => {
    gpuRef.current?.renderer.invalidateCascades();
    pendingBakePassesRef.current = passes ?? bakePassesRef.current;
    setBakeStale(false);
  }, []);

  const changeLightingMode = useCallback((mode: LightingMode) => {
    lightingModeRef.current = mode;
    setLightingMode(mode);
    if (mode === 'baked') {
      pendingBakePassesRef.current = bakePassesRef.current;
      setBakeStale(false);
    }
  }, []);

  const changeGiMethod = useCallback((method: GiMethod) => {
    giMethodRef.current = method;
    setGiMethod(method);
    gpuRef.current?.renderer.invalidateCascades();
    if (lightingModeRef.current === 'baked') {
      pendingBakePassesRef.current = bakePassesRef.current;
      setBakeStale(false);
    }
  }, []);

  const toggleCursorMode = useCallback((forceMode?: CursorMode) => {
    const next: CursorMode = forceMode ?? (cursorModeRef.current === 'look' ? 'move' : 'look');
    cursorModeRef.current = next;
    setCursorMode(next);
    if (next !== 'drawWall') {
      wallChainOriginRef.current = null;
      wallChainStartRef.current = null;
      wallPreviewPtRef.current = null;
      setWallChainStart(null);
      setWallPreviewPt(null);
      setWallGhostOverlay(null);
    }
    if (next !== 'look' && document.pointerLockElement) {
      document.exitPointerLock();
    }
  }, []);

  const toggleCascadeBounds = useCallback(() => {
    const next = !showCascadeBoundsRef.current;
    showCascadeBoundsRef.current = next;
    setShowCascadeBounds(next);
  }, []);

  const toggleProbeGrid = useCallback(() => {
    const next = !showProbeGridRef.current;
    showProbeGridRef.current = next;
    setShowProbeGrid(next);
  }, []);

  const changeDebugProbeMode = useCallback((mode: DebugProbeMode) => {
    debugProbeModeRef.current = mode;
    setDebugProbeMode(mode);
  }, []);

  const changeDebugProbeScale = useCallback((scale: number) => {
    debugProbeScaleRef.current = scale;
    setDebugProbeScale(scale);
  }, []);

  const toggleDebugProbeHideInvalid = useCallback(() => {
    const next = !debugProbeHideInvalidRef.current;
    debugProbeHideInvalidRef.current = next;
    setDebugProbeHideInvalid(next);
  }, []);

  const computeMeshSpawnPos = useCallback((heightBias = 0): Vec3 => {
    const S = Math.max(0.25, roomScaleRef.current);
    const camState = getEffectiveCameraBasis(
      cameraRef.current,
      shadertoyCamRef.current,
      animTimeRef.current,
      S,
    );
    const rawX = camState.pos[0] + camState.forward[0] * (0.35 * S);
    const rawY = camState.pos[1] + camState.forward[1] * (0.35 * S) + heightBias * S;
    const rawZ = camState.pos[2] + camState.forward[2] * (0.35 * S);
    return [rawX, rawY, rawZ];
  }, []);

  const handleMeshFiles = useCallback(
    async (files: FileList | File[]) => {
      const fileArr = Array.from(files).filter((f) => {
        const lower = f.name.toLowerCase();
        return lower.endsWith('.obj') || lower.endsWith('.glb') || lower.endsWith('.gltf');
      });
      if (fileArr.length === 0) {
        setUploadStatus('Please select a .obj, .glb, or .gltf mesh file.');
        return;
      }

      const added: SceneMesh[] = [];
      const S = Math.max(0.25, roomScaleRef.current);
      const spawnPos = computeMeshSpawnPos(0);

      for (const file of fileArr) {
        const lower = file.name.toLowerCase();
        try {
          if (lower.endsWith('.obj')) {
            const text = await file.text();
            const parsed = parseObj(text, file.name);
            const bvhData = buildMeshBvh(parsed);
            const id = `obj-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
            added.push({
              id,
              name: parsed.name,
              kind: 'obj',
              pos: [...spawnPos],
              scale: 0.22 * S,
              rotY: 0,
              color: '#e6e8f0',
              emissive: false,
              emissiveIntensity: 4.0,
              mirror: false,
              excludeFromRadiance: false,
              visible: true,
              triangleCount: parsed.triangleCount,
              bvhData,
              metallic: 0.0,
              roughness: 0.78,
              clearcoat: 0.0,
              ior: 1.5,
              albedoTexId: -1,
              mrTexId: -1,
              normalTexId: -1,
              emissiveTexId: -1,
            });
            setUploadStatus(
              `Loaded ${parsed.name} (${parsed.triangleCount.toLocaleString()} tris, BVH built)`,
            );
          } else {
            const buf = await file.arrayBuffer();
            const gltfScene = await parseGltfOrGlb(buf, file.name);
            const gpu = gpuRef.current;
            const registeredTexIds = gltfScene.textures.map((t) =>
              gpu ? gpu.renderer.registerPbrTexture(gpu.device, t.rgba512) : -1,
            );

            let totalTris = 0;
            let skinnedCount = 0;
            for (let pi = 0; pi < gltfScene.primitives.length; pi++) {
              const prim = gltfScene.primitives[pi];
              const bvhData = buildMeshBvh(prim.mesh, prim.skinData);
              if (prim.skinData) {
                const initPose = evaluateSkinPose(prim.skinData, 0, 0);
                bvhData.poseJointMeshMatrices = initPose.jointMeshMatrices;
                if (prim.skinData.animations.length > 0) {
                  refitSkinnedMeshBvh(bvhData, initPose.skinMatrices);
                }
                skinnedCount++;
              }
              totalTris += prim.mesh.triangleCount;

              const id = `gltf-${Date.now()}-${pi}-${Math.random().toString(36).slice(2, 6)}`;
              const isSkinned = Boolean(prim.skinData);
              added.push({
                id,
                name: prim.name,
                kind: isSkinned ? 'skinned' : 'gltf',
                pos: [...spawnPos],
                scale: 0.28 * S,
                rotY: 0,
                color: prim.baseColorHex,
                emissive: prim.emissive,
                emissiveIntensity: prim.emissiveIntensity,
                mirror: false,
                excludeFromRadiance: false,
                visible: true,
                triangleCount: prim.mesh.triangleCount,
                bvhData,
                metallic: prim.metallic,
                roughness: prim.roughness,
                clearcoat: prim.clearcoat,
                ior: 1.5,
                albedoTexId: prim.albedoTexIndex >= 0 ? (registeredTexIds[prim.albedoTexIndex] ?? -1) : -1,
                mrTexId: prim.mrTexIndex >= 0 ? (registeredTexIds[prim.mrTexIndex] ?? -1) : -1,
                normalTexId: prim.normalTexIndex >= 0 ? (registeredTexIds[prim.normalTexIndex] ?? -1) : -1,
                emissiveTexId: prim.emissiveTexIndex >= 0 ? (registeredTexIds[prim.emissiveTexIndex] ?? -1) : -1,
                animPlaying: Boolean(prim.skinData && prim.skinData.animations.length > 0),
                animClipIndex: 0,
                animSpeed: 1.0,
                animLocalTime: 0,
                capsuleShadows: false,
                capsuleShadowSoftness: 1.0,
              });
            }

            setUploadStatus(
              `Loaded ${gltfScene.name} (${gltfScene.primitives.length} part${
                gltfScene.primitives.length > 1 ? 's' : ''
              }, ${totalTris.toLocaleString()} tris${
                skinnedCount > 0 ? `, ${skinnedCount} skinned` : ''
              }${gltfScene.textures.length > 0 ? `, ${gltfScene.textures.length} tex` : ''})`,
            );
          }
        } catch (err) {
          setUploadStatus(err instanceof Error ? err.message : 'Failed to parse mesh file');
        }
      }

      if (added.length > 0) {
        const next = [...meshesRef.current, ...added];
        const lastId = added[added.length - 1].id;
        selectedMeshIdRef.current = lastId;
        activeTargetKindRef.current = 'mesh';
        setSelectedMeshId(lastId);
        commitMeshes(next, true);
        toggleCursorMode('move');
        setShowInspector(true);
      }
    },
    [commitMeshes, computeMeshSpawnPos, toggleCursorMode],
  );

  const handleIblImageFile = useCallback(
    async (file: File) => {
      const gpu = gpuRef.current;
      if (!gpu) return;
      try {
        const rgba = await decodeImageBlobToRgba512(file);
        const texId = gpu.renderer.registerPbrTexture(gpu.device, rgba);
        setCustomIblTexId(texId);
        setCustomIblName(file.name);
        updateIbl({ enabled: true, preset: 'custom', texId });
        setUploadStatus(`Loaded IBL environment: ${file.name}`);
      } catch (err) {
        setUploadStatus(err instanceof Error ? err.message : 'Failed to load IBL image');
      }
    },
    [updateIbl],
  );

  const handleGoboImageFile = useCallback(
    async (file: File, lightId: string) => {
      const gpu = gpuRef.current;
      if (!gpu) return;
      try {
        const rgba = await decodeImageBlobToRgba512(file);
        const texId = gpu.renderer.registerPbrTexture(gpu.device, rgba);
        updateLight(lightId, { projectorTexId: texId, projectorName: file.name }, true);
        setUploadStatus(`Loaded light texture: ${file.name}`);
      } catch (err) {
        setUploadStatus(err instanceof Error ? err.message : 'Failed to load light texture');
      }
    },
    [updateLight],
  );

  const addSkinnedRig = useCallback(() => {
    const S = Math.max(0.25, roomScaleRef.current);
    const rig = createProceduralSkinnedRig();
    const bvhData = buildMeshBvh(rig.mesh, rig.skinData);
    const initPose = evaluateSkinPose(rig.skinData, 0, 0);
    bvhData.poseJointMeshMatrices = initPose.jointMeshMatrices;
    refitSkinnedMeshBvh(bvhData, initPose.skinMatrices);

    const rigCount = meshesRef.current.filter((m) => m.kind === 'skinned').length + 1;
    const spawn = computeMeshSpawnPos(-0.04);
    const scale = 0.34 * S;
    if (showRoomRef.current) {
      const floorY = wallsRef.current.yMin * S;
      spawn[1] = Math.max(floorY + scale * 0.52, spawn[1]);
    }

    const id = `skinned-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const mesh: SceneMesh = {
      id,
      name: rigCount > 1 ? `${rig.name} ${rigCount}` : rig.name,
      kind: 'skinned',
      pos: spawn,
      scale,
      rotY: Math.PI,
      color: rig.baseColorHex,
      emissive: false,
      emissiveIntensity: 4.0,
      mirror: false,
      excludeFromRadiance: false,
      visible: true,
      triangleCount: rig.mesh.triangleCount,
      bvhData,
      metallic: rig.metallic,
      roughness: rig.roughness,
      clearcoat: rig.clearcoat,
      ior: 1.5,
      albedoTexId: -1,
      mrTexId: -1,
      normalTexId: -1,
      emissiveTexId: -1,
      animPlaying: true,
      animClipIndex: 0,
      animSpeed: 1.0,
      animLocalTime: 0,
      capsuleShadows: false,
      capsuleShadowSoftness: 1.0,
    };

    const next = [...meshesRef.current, mesh];
    selectedMeshIdRef.current = id;
    activeTargetKindRef.current = 'mesh';
    setSelectedMeshId(id);
    commitMeshes(next, true);
    toggleCursorMode('move');
    setShowInspector(true);
  }, [commitMeshes, computeMeshSpawnPos, toggleCursorMode]);

  const addStandaloneWall = useCallback(() => {
    const S = Math.max(0.25, roomScaleRef.current);
    const w = wallsRef.current;
    const inStudio = showRoomRef.current;
    const camState = getEffectiveCameraBasis(
      cameraRef.current,
      shadertoyCamRef.current,
      animTimeRef.current,
      S,
    );
    const studioH = Math.max(0.08 * S, (w.yMax - w.yMin) * S);
    const floorY = inStudio ? w.yMin * S : 0;
    const wallH = inStudio ? studioH : wallHeightRef.current * S;
    const thick = Math.max(0.03 * S, wallThickRef.current * S);
    const spanW = inStudio ? Math.max(0.2 * S, (w.xMax - w.xMin) * S * 0.55) : 0.55 * S;

    const fwdXZLen = Math.hypot(camState.forward[0], camState.forward[2]);
    const fx = fwdXZLen > 1e-4 ? camState.forward[0] / fwdXZLen : 0;
    const fz = fwdXZLen > 1e-4 ? camState.forward[2] / fwdXZLen : 1;
    let sx = camState.pos[0] + fx * (0.38 * S);
    let sz = camState.pos[2] + fz * (0.38 * S);
    if (inStudio) {
      const pad = 0.08 * S;
      sx = Math.max(w.xMin * S + pad, Math.min(w.xMax * S - pad, sx));
      sz = Math.max(w.zMin * S + pad, Math.min(w.zMax * S - pad, sz));
    }

    const wallCount = meshesRef.current.filter((m) => m.kind === 'wall').length + 1;
    const id = `wall-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const newWall: SceneMesh = {
      id,
      name: `Studio Wall ${wallCount}`,
      kind: 'wall',
      pos: [sx, floorY + wallH * 0.5, sz],
      scale: 1.0,
      dims: [spanW, wallH, thick],
      rotY: Math.atan2(-fx, fz),
      color: inStudio ? '#e5e5e5' : wallColorRef.current,
      emissive: false,
      emissiveIntensity: 4.0,
      mirror: false,
      excludeFromRadiance: false,
      visible: true,
      triangleCount: 0,
      metallic: 0.0,
      roughness: 0.9,
      clearcoat: 0.0,
      ior: 1.5,
      albedoTexId: -1,
      mrTexId: -1,
      normalTexId: -1,
      emissiveTexId: -1,
    };

    const next = [...meshesRef.current, newWall];
    selectedMeshIdRef.current = id;
    activeTargetKindRef.current = 'mesh';
    setSelectedMeshId(id);
    commitMeshes(next, true);
    toggleCursorMode('move');
    setShowInspector(true);
  }, [commitMeshes, toggleCursorMode]);

  const convertStudioSurface = useCallback(
    (wallId: RoomWallId, openInspector = true) => {
      const bitMap: Record<RoomWallId, number> = {
        yMin: 0,
        yMax: 1,
        xMin: 2,
        xMax: 3,
        zMin: 4,
        zMax: 5,
        interiorZ: 6,
      };
      const bitIdx = bitMap[wallId];
      const bit = 1 << bitIdx;
      const S = Math.max(0.25, roomScaleRef.current);
      const w = wallsRef.current;
      const x0 = w.xMin * S;
      const x1 = w.xMax * S;
      const y0 = w.yMin * S;
      const y1 = w.yMax * S;
      const z0 = w.zMin * S;
      const z1 = w.zMax * S;
      const wsX = Math.max(0.1 * S, x1 - x0);
      const wsY = Math.max(0.08 * S, y1 - y0);
      const wsZ = Math.max(0.1 * S, z1 - z0);
      const t = Math.max(0.04 * S, wallThickRef.current * S);

      const sc = Math.round(sceneRef.current);
      const linToHex = (r: number, g: number, b: number) => {
        const toByte = (v: number) =>
          Math.max(0, Math.min(255, Math.round(Math.pow(Math.max(0, Math.min(1, v)), 1 / 2.2) * 255)));
        return (
          '#' +
          [toByte(r), toByte(g), toByte(b)]
            .map((c) => c.toString(16).padStart(2, '0'))
            .join('')
        );
      };
      let colRgb: [number, number, number] = [0.9, 0.9, 0.9];
      let isEmissive = false;
      if (sc === 1) {
        colRgb = [0.55, 0.55, 0.55];
      } else if (sc === 2) {
        if (bitIdx === 1) {
          colRgb = [1.0, 0.77, 0.5];
          isEmissive = true;
        } else if (bitIdx === 2) {
          colRgb = [0.95, 0.04, 0.04];
        } else if (bitIdx === 3) {
          colRgb = [0.04, 0.9, 0.1];
        } else if (bitIdx === 4) {
          colRgb = [0.06, 0.16, 1.0];
        } else {
          colRgb = [0.55, 0.55, 0.55];
        }
      } else if (sc === 3) {
        if (bitIdx === 4) {
          colRgb = [0.85, 0.75, 0.95];
          isEmissive = true;
        } else {
          colRgb = [0.4, 0.4, 0.4];
        }
      } else if (sc === 4) {
        colRgb = [0.18, 0.18, 0.18];
      } else {
        if (bitIdx === 2) colRgb = [0.9, 0.1, 0.1];
        else if (bitIdx === 3) colRgb = [0.05, 0.95, 0.1];
        else if (bitIdx === 6) colRgb = [0.99, 0.99, 0.99];
        else colRgb = [0.9, 0.9, 0.9];
      }

      let pos: Vec3 = [0, 0, 0];
      let dims: Vec3 = [wsX, wsY, t];
      let rotY = 0;
      let label = 'Studio Wall';

      switch (wallId) {
        case 'yMin':
          label = 'Studio Floor (Y-)';
          pos = [(x0 + x1) * 0.5, y0 - t * 0.5, (z0 + z1) * 0.5];
          dims = [wsX + t * 2, t, wsZ + t * 2];
          break;
        case 'yMax':
          label = 'Studio Ceiling (Y+)';
          pos = [(x0 + x1) * 0.5, y1 + t * 0.5, (z0 + z1) * 0.5];
          dims = [wsX + t * 2, t, wsZ + t * 2];
          break;
        case 'xMin':
          label = 'Studio Left Wall (X-)';
          pos = [x0 - t * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5];
          dims = [wsZ, wsY, t];
          rotY = Math.PI * 0.5;
          break;
        case 'xMax':
          label = 'Studio Right Wall (X+)';
          pos = [x1 + t * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5];
          dims = [wsZ, wsY, t];
          rotY = Math.PI * 0.5;
          break;
        case 'zMin':
          label = 'Studio Back Wall (Z-)';
          pos = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, z0 - t * 0.5];
          dims = [wsX, wsY, t];
          break;
        case 'zMax':
          label = 'Studio Front Wall (Z+)';
          pos = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, z1 + t * 0.5];
          dims = [wsX, wsY, t];
          break;
        case 'interiorZ':
          label = 'Studio Arch Wall (Z)';
          pos = [(x0 + x1) * 0.5, (y0 + y1) * 0.5, w.interiorZ * S];
          dims = [wsX, wsY, Math.min(t, 0.06 * S)];
          break;
      }

      const id = `studio-conv-${wallId}-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`;
      const mesh: SceneMesh = {
        id,
        name: label,
        kind: 'wall',
        pos,
        scale: 1.0,
        dims,
        rotY,
        color: linToHex(colRgb[0], colRgb[1], colRgb[2]),
        emissive: isEmissive,
        emissiveIntensity: 3.0,
        mirror: false,
        excludeFromRadiance: false,
        visible: true,
        triangleCount: 0,
        metallic: 0.0,
        roughness: 0.9,
        clearcoat: 0.0,
        ior: 1.5,
        albedoTexId: -1,
        mrTexId: -1,
        normalTexId: -1,
        emissiveTexId: -1,
      };

      const nextMask = (studioMaskRef.current | bit) & 0x7f;
      studioMaskRef.current = nextMask;
      setStudioMask(nextMask);

      const next = [...meshesRef.current, mesh];
      selectedMeshIdRef.current = id;
      activeTargetKindRef.current = 'mesh';
      setSelectedMeshId(id);
      commitMeshes(next, true);
      if (openInspector) {
        toggleCursorMode('move');
        setShowInspector(true);
      }
    },
    [commitMeshes, toggleCursorMode],
  );

  const convertAllStudioSurfaces = useCallback(() => {
    const order: RoomWallId[] = ['yMin', 'yMax', 'xMin', 'xMax', 'zMin', 'zMax', 'interiorZ'];
    for (let i = 0; i < order.length; i++) {
      if ((studioMaskRef.current & (1 << i)) === 0) {
        convertStudioSurface(order[i], i === order.length - 1);
      }
    }
  }, [convertStudioSurface]);

  const fitRadVolumeToHouse = useCallback(() => {
    const S = Math.max(0.25, roomScaleRef.current);
    const rv = computeHouseRadianceBounds(meshesRef.current, S);
    radVolumeCustomRef.current = true;
    radVolumeRef.current = rv;
    setRadVolume(rv);
    if (lightingModeRef.current === 'baked') {
      pendingBakePassesRef.current = bakePassesRef.current;
      setBakeStale(false);
    }
  }, []);

  const applyHousePreset = useCallback(
    (preset: HousePresetId) => {
      const S = Math.max(0.25, roomScaleRef.current);
      const res = buildHousePreset(preset, S);
      showRoomRef.current = false;
      setShowRoom(false);
      setActiveHouseName(res.name);

      // Preserve non-house user meshes (like imported/skinned meshes) above floor, replacing old house-* parts
      const preserved = meshesRef.current.filter(
        (m) =>
          !m.id.startsWith('house-') &&
          m.id !== 'builtin-sphere' &&
          m.id !== 'builtin-box',
      );
      const nextMeshes = [...res.meshes, ...preserved];
      const firstSelect = nextMeshes.find((m) => m.id !== 'house-ground')?.id ?? null;
      selectedMeshIdRef.current = firstSelect;
      setSelectedMeshId(firstSelect);
      commitMeshes(nextMeshes, true);

      commitLights(res.lights, true);
      selectedLightIdRef.current = res.lights[0]?.id ?? null;
      setSelectedLightId(res.lights[0]?.id ?? null);

      radVolumeCustomRef.current = true;
      radVolumeRef.current = res.radianceVolume;
      setRadVolume(res.radianceVolume);

      shadertoyCamRef.current = false;
      setShadertoyCam(false);
      cameraRef.current.pos = [...res.cameraPos];
      const dx = res.cameraTarget[0] - res.cameraPos[0];
      const dy = res.cameraTarget[1] - res.cameraPos[1];
      const dz = res.cameraTarget[2] - res.cameraPos[2];
      const aim = directionToYawPitch([dx, dy, dz]);
      cameraRef.current.yaw = aim.yaw;
      cameraRef.current.pitch = aim.pitch;

      wallChainOriginRef.current = null;
      wallChainStartRef.current = null;
      wallPreviewPtRef.current = null;
      setWallChainStart(null);
      setWallPreviewPt(null);
      setUploadStatus(`Loaded ${res.name} (Open World)`);
      if (lightingModeRef.current === 'baked') {
        pendingBakePassesRef.current = bakePassesRef.current;
        setBakeStale(false);
      }
    },
    [commitLights, commitMeshes],
  );

  const clearHouseParts = useCallback(() => {
    const remaining = meshesRef.current.filter((m) => !m.id.startsWith('house-'));
    commitMeshes(remaining, true);
    const remainingLights = lightsRef.current.filter((l) => !l.id.startsWith('house-'));
    commitLights(remainingLights, true);
    setActiveHouseName(null);
    wallChainOriginRef.current = null;
    wallChainStartRef.current = null;
    setWallChainStart(null);
    if (lightingModeRef.current === 'baked') {
      pendingBakePassesRef.current = bakePassesRef.current;
      setBakeStale(false);
    }
  }, [commitLights, commitMeshes]);

  const addHouseGroundYard = useCallback(() => {
    const S = Math.max(0.25, roomScaleRef.current);
    showRoomRef.current = false;
    setShowRoom(false);
    const filtered = meshesRef.current.filter((m) => m.id !== 'house-ground');
    const yard = createGroundYardMesh(S, [0, 0]);
    commitMeshes([yard, ...filtered], true);
  }, [commitMeshes]);

  const addRoofOverHouse = useCallback(() => {
    const S = Math.max(0.25, roomScaleRef.current);
    const houseWalls = meshesRef.current.filter(
      (m) =>
        m.visible &&
        m.kind === 'wall' &&
        m.id !== 'house-ground' &&
        !m.id.startsWith('house-corner-') &&
        m.id !== 'house-rug' &&
        m.id !== 'house-pillar' &&
        !m.name.toLowerCase().includes('roof') &&
        !m.name.toLowerCase().includes('ceiling'),
    );
    if (houseWalls.length === 0) return;
    let minX = Infinity, minZ = Infinity, maxX = -Infinity, maxZ = -Infinity, maxY = 0.86 * S;
    for (const m of houseWalls) {
      const s = Math.max(m.scale, 1e-4);
      const d = m.dims ?? [1, 0.7, 0.1];
      const cosR = Math.abs(Math.cos(m.rotY));
      const sinR = Math.abs(Math.sin(m.rotY));
      const hx = d[0] * 0.5 * s * cosR + d[2] * 0.5 * s * sinR;
      const hz = d[0] * 0.5 * s * sinR + d[2] * 0.5 * s * cosR;
      minX = Math.min(minX, m.pos[0] - hx);
      maxX = Math.max(maxX, m.pos[0] + hx);
      minZ = Math.min(minZ, m.pos[2] - hz);
      maxZ = Math.max(maxZ, m.pos[2] + hz);
      maxY = Math.max(maxY, m.pos[1] + d[1] * 0.5 * s);
    }
    const pad = 0.16 * S;
    const roof: SceneMesh = {
      id: `house-roof-${Date.now()}`,
      name: 'House Roof',
      kind: 'wall',
      pos: [(minX + maxX) * 0.5, maxY + 0.025 * S, (minZ + maxZ) * 0.5],
      scale: 1.0,
      dims: [maxX - minX + pad * 2, 0.05 * S, maxZ - minZ + pad * 2],
      rotY: 0,
      color: '#464a52',
      emissive: false,
      emissiveIntensity: 3.0,
      mirror: false,
      excludeFromRadiance: false,
      visible: true,
      triangleCount: 0,
      metallic: 0.0,
      roughness: 0.72,
      clearcoat: 0.0,
      ior: 1.5,
      albedoTexId: -1,
      mrTexId: -1,
      normalTexId: -1,
      emissiveTexId: -1,
    };
    commitMeshes([...meshesRef.current, roof], true);
  }, [commitMeshes]);

  const carveSelectedWall = useCallback(
    (wallId: string, opening: WallOpeningType) => {
      const target = meshesRef.current.find((m) => m.id === wallId);
      if (!target || target.kind !== 'wall') return;
      const [updated] = carveWallOpening(target, opening);
      const next = meshesRef.current.map((m) => (m.id === wallId ? updated : m));
      commitMeshes(next, !target.excludeFromRadiance);
    },
    [commitMeshes],
  );

  const deleteMesh = useCallback(
    (id: string) => {
      const next = meshesRef.current.filter((m) => m.id !== id);
      if (selectedMeshIdRef.current === id) {
        const fallback = next[0]?.id ?? null;
        selectedMeshIdRef.current = fallback;
        setSelectedMeshId(fallback);
      }
      commitMeshes(next, true);
    },
    [commitMeshes],
  );

  const resetBuiltinMesh = useCallback(
    (id: string) => {
      const defaults = createDefaultSceneMeshes();
      const def = defaults.find((d) => d.id === id);
      if (!def) return;
      const S = roomScaleRef.current;
      updateMesh(id, {
        ...def,
        pos: [def.pos[0] * S, def.pos[1] * S, def.pos[2] * S],
        scale: def.scale * S,
      });
    },
    [updateMesh],
  );

  const addLight = useCallback(
    (type: LightType) => {
      const S = Math.max(0.25, roomScaleRef.current);
      const camState = getEffectiveCameraBasis(
        cameraRef.current,
        shadertoyCamRef.current,
        animTimeRef.current,
        S,
      );
      const rawPos: Vec3 = [
        camState.pos[0] + camState.forward[0] * (0.28 * S),
        camState.pos[1] + camState.forward[1] * (0.28 * S) + 0.06 * S,
        camState.pos[2] + camState.forward[2] * (0.28 * S),
      ];
      const pos: Vec3 = showRoomRef.current
        ? [
            Math.max(0.08 * S, Math.min(0.92 * S, rawPos[0])),
            Math.max(0.08 * S, Math.min(0.46 * S, rawPos[1])),
            Math.max(0.08 * S, Math.min(0.92 * S, rawPos[2])),
          ]
        : rawPos;

      const aimDir = normalize3([
        camState.forward[0],
        camState.forward[1] - 0.25,
        camState.forward[2],
      ]);
      const { yaw, pitch: aimedPitch } = directionToYawPitch(
        type === 'directional' ? camState.forward : aimDir,
      );
      const pitch = type === 'torus' ? -0.85 : aimedPitch;
      const countOfType = lightsRef.current.filter((l) => l.type === type).length + 1;
      const prefix =
        type === 'spot'
          ? 'Spot'
          : type === 'point'
            ? 'Point'
            : type === 'directional'
              ? 'Directional'
              : type === 'rect'
                ? 'Rect'
                : type === 'torus'
                  ? 'Torus'
                  : 'Tube';
      const id = `${type}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

      const defaultColor =
        type === 'directional'
          ? '#fff4e0'
          : type === 'point'
            ? '#fff0d6'
            : type === 'rect'
              ? '#f4f7ff'
              : type === 'torus'
                ? '#d8f3ff'
                : type === 'tube'
                  ? '#ffd8ec'
                  : '#ffe4c4';
      const baseIntensity =
        type === 'point'
          ? 1.4
          : type === 'rect'
            ? 2.2
            : type === 'torus'
              ? 2.0
              : type === 'tube'
                ? 1.8
                : 1.6;

      const newLight: SceneLight = {
        id,
        name: `${prefix} ${countOfType}`,
        type,
        pos,
        yaw,
        pitch,
        color: defaultColor,
        intensity:
          type === 'directional'
            ? 1.8
            : Number((baseIntensity * Math.pow(S, 1.35)).toFixed(2)),
        innerAngleDeg: 18,
        outerAngleDeg: 36,
        range: Number(((type === 'point' ? 1.6 : 1.8) * S).toFixed(2)),
        width: Number(((type === 'tube' ? 0.36 : 0.28) * S).toFixed(3)),
        height: Number((0.18 * S).toFixed(3)),
        radius: Number((0.13 * S).toFixed(3)),
        tubeRadius: Number(
          ((type === 'point' || type === 'spot' ? 0.025 : type === 'torus' ? 0.018 : 0.016) * S).toFixed(3),
        ),
        twoSided: type === 'rect',
        showFixture:
          type === 'point' || type === 'rect' || type === 'torus' || type === 'tube',
        castShadows: true,
        enabled: true,
      };

      const next = [...lightsRef.current, newLight];
      selectedLightIdRef.current = id;
      activeTargetKindRef.current = 'light';
      setSelectedLightId(id);
      commitLights(next, true);
      if (type !== 'directional') {
        toggleCursorMode('move');
      }
      setShowInspector(true);
    },
    [commitLights, toggleCursorMode],
  );

  const deleteLight = useCallback(
    (id: string) => {
      const next = lightsRef.current.filter((l) => l.id !== id);
      if (selectedLightIdRef.current === id) {
        const fallback = next[0]?.id ?? null;
        selectedLightIdRef.current = fallback;
        setSelectedLightId(fallback);
      }
      commitLights(next, true);
    },
    [commitLights],
  );

  const aimLightFromCamera = useCallback(
    (id: string) => {
      const light = lightsRef.current.find((l) => l.id === id);
      if (!light) return;
      const S = Math.max(0.25, roomScaleRef.current);
      const camState = getEffectiveCameraBasis(
        cameraRef.current,
        shadertoyCamRef.current,
        animTimeRef.current,
        S,
      );
      const { yaw, pitch } = directionToYawPitch(camState.forward);
      if (light.type === 'directional') {
        updateLight(id, { yaw, pitch }, true);
        return;
      }
      const pos = clampScenePos([
        camState.pos[0] + camState.forward[0] * (0.05 * S),
        camState.pos[1] + camState.forward[1] * (0.05 * S),
        camState.pos[2] + camState.forward[2] * (0.05 * S),
      ]);
      if (light.type === 'point') {
        updateLight(id, { pos }, true);
      } else {
        updateLight(id, { pos, yaw, pitch }, true);
      }
    },
    [clampScenePos, updateLight],
  );

  const aimLightAtSelectedMesh = useCallback(
    (id: string) => {
      const light = lightsRef.current.find((l) => l.id === id);
      const mesh = meshesRef.current.find((m) => m.id === selectedMeshIdRef.current);
      if (!light || !mesh) return;
      const S = Math.max(0.25, roomScaleRef.current);
      const origin =
        light.type === 'directional'
          ? getEffectiveCameraBasis(
              cameraRef.current,
              shadertoyCamRef.current,
              animTimeRef.current,
              S,
            ).pos
          : light.pos;
      const dir: Vec3 = [
        mesh.pos[0] - origin[0],
        mesh.pos[1] - origin[1],
        mesh.pos[2] - origin[2],
      ];
      const { yaw, pitch } = directionToYawPitch(dir);
      updateLight(id, { yaw, pitch }, true);
    },
    [updateLight],
  );

  const handleScreenshot = useCallback(async () => {
    const gpu = gpuRef.current;
    if (!gpu || capturing) return;
    setCapturing(true);
    try {
      const blob = await renderSnapshotBlob(
        gpu.device,
        cameraRef.current,
        meshesRef.current,
        lightsRef.current,
        1280,
        720,
        animTimeRef.current,
        shadertoyCamRef.current ? 1.0 : 0.0,
        sceneRef.current,
        roomScaleRef.current,
        showRoomRef.current,
        qualityRef.current,
        wallsRef.current,
        60,
        gpu.renderer.pbrTextures.getLayers(),
        radVolumeRef.current,
        volumetricRef.current,
        ssaoEnabledRef.current,
        ssaoIntensityRef.current,
        rasterOnlyRef.current,
        iblRef.current,
        shadowResRef.current,
        studioMaskRef.current,
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `providentia-scene-${sceneRef.current}-${SCENES[sceneRef.current].name.toLowerCase().replace(/\s+/g, '-')}.png`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      console.error('Screenshot failed:', err);
    } finally {
      setCapturing(false);
    }
  }, [capturing]);

  useEffect(() => {
    const info = SCENES[scene];
    document.title = `Providentia V5 Radiance Cascades — Scene ${scene + 1}: ${info.name}`;
  }, [scene]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    let rafId = 0;

    const init = async () => {
      if (!('gpu' in navigator) || !navigator.gpu) {
        setErrorMsg(
          'WebGPU is not available in this browser. Enable WebGPU (Chrome/Edge 113+, Safari 26+, or Firefox Nightly) to run the Radiance Cascades WGSL shaders.',
        );
        return;
      }

      const adapter =
        (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
        (await navigator.gpu.requestAdapter());

      if (!adapter) {
        setErrorMsg('No compatible WebGPU GPU adapter was found.');
        return;
      }

      let device: GPUDevice;
      try {
        const maxStorage = Math.min(
          adapter.limits.maxStorageBufferBindingSize,
          512 * 1024 * 1024,
        );
        const maxBuf = Math.min(
          adapter.limits.maxBufferSize,
          512 * 1024 * 1024,
        );
        device = await adapter.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: maxStorage,
            maxBufferSize: maxBuf,
          },
        });
      } catch {
        device = await adapter.requestDevice();
      }
      if (cancelled) {
        device.destroy();
        return;
      }

      device.lost.then((info) => {
        if (!cancelled && info.reason !== 'destroyed') {
          setErrorMsg(`WebGPU device lost: ${info.message || info.reason}`);
        }
      });

      const context = canvas.getContext('webgpu');
      if (!context) {
        setErrorMsg('Failed to acquire a WebGPU canvas context.');
        return;
      }

      const preferredFormat = navigator.gpu.getPreferredCanvasFormat();
      let targetFormat: GPUTextureFormat = preferredFormat;
      let useSrgbView = false;
      let manualSrgbEncode = true;

      if (preferredFormat === 'bgra8unorm' || preferredFormat === 'rgba8unorm') {
        const srgbCandidate = `${preferredFormat}-srgb` as GPUTextureFormat;
        try {
          context.configure({
            device,
            format: preferredFormat,
            viewFormats: [srgbCandidate],
            alphaMode: 'opaque',
          });
          targetFormat = srgbCandidate;
          useSrgbView = true;
          manualSrgbEncode = false;
        } catch {
          context.configure({
            device,
            format: preferredFormat,
            alphaMode: 'opaque',
          });
        }
      } else {
        context.configure({
          device,
          format: preferredFormat,
          alphaMode: 'opaque',
        });
      }

      const renderer = await Renderer.create(device, targetFormat, manualSrgbEncode);
      if (cancelled) {
        renderer.destroy();
        device.destroy();
        return;
      }

      gpuRef.current = {
        device,
        context,
        renderer,
        targetFormat,
        useSrgbView,
      };
      meshesDirtyRef.current = true;
      lightsDirtyRef.current = true;

      const syncCanvasSize = () => {
        const qCfg = QUALITY_CONFIGS[qualityRef.current];
        const dpr = Math.min(window.devicePixelRatio || 1, qCfg.maxDpr) * qCfg.renderScale;
        const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
        const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
      };
      resizeCanvasRef.current = syncCanvasSize;

      syncCanvasSize();
      const resizeObserver = new ResizeObserver(syncCanvasSize);
      resizeObserver.observe(canvas);

      let lastTime = performance.now();
      let hudAccum = 0;
      let hudFrames = 0;
      let prevTimeForBake = animTimeRef.current;

      const frame = (now: number) => {
        if (cancelled) return;
        const elapsed = Math.max(0, (now - lastTime) / 1000);
        lastTime = now;
        const dt = Math.min(elapsed, 0.1);

        if (!pausedRef.current) {
          animTimeRef.current += dt;
        }
        if (keysRef.current.has('ArrowRight')) {
          animTimeRef.current += dt * 2.0;
        }
        if (keysRef.current.has('ArrowLeft')) {
          animTimeRef.current -= dt * 2.0;
        }

        cameraRef.current.move(
          keysRef.current,
          dt,
          flySpeedRef.current * Math.max(1.0, roomScaleRef.current),
        );

        // Advance skeletal animations (LBS + bottom-up BVH refit + partial GPU slice upload)
        const dirtySkinIds = new Set<string>();
        if (skinRefitDirtyIdsRef.current.size > 0) {
          for (const id of skinRefitDirtyIdsRef.current) dirtySkinIds.add(id);
          skinRefitDirtyIdsRef.current.clear();
        }
        for (const m of meshesRef.current) {
          const skin = m.bvhData?.skinnedSource;
          if (!skin || !m.bvhData) continue;
          const playing = !pausedRef.current && Boolean(m.animPlaying);
          if (playing && skin.animations.length > 0) {
            m.animLocalTime = (m.animLocalTime ?? 0) + dt * (m.animSpeed ?? 1.0);
            dirtySkinIds.add(m.id);
          }
          if (dirtySkinIds.has(m.id)) {
            const pose = evaluateSkinPose(
              skin,
              m.animClipIndex ?? 0,
              m.animLocalTime ?? 0,
            );
            m.bvhData.poseJointMeshMatrices = pose.jointMeshMatrices;
            refitSkinnedMeshBvh(m.bvhData, pose.skinMatrices);
          }
        }

        const state = gpuRef.current;
        if (state && canvas.width > 0 && canvas.height > 0) {
          if (meshesDirtyRef.current) {
            state.renderer.syncSceneMeshes(state.device, meshesRef.current);
            meshesDirtyRef.current = false;
            if (dirtySkinIds.size > 0) {
              state.renderer.syncSkinnedMeshSlices(state.device, meshesRef.current, dirtySkinIds);
            }
          } else if (dirtySkinIds.size > 0) {
            state.renderer.syncSkinnedMeshSlices(state.device, meshesRef.current, dirtySkinIds);
          }
          if (lightsDirtyRef.current) {
            state.renderer.syncLights(state.device, lightsRef.current);
            lightsDirtyRef.current = false;
          }

          const selectedIdx = selectedMeshIdRef.current
            ? meshesRef.current.findIndex((m) => m.id === selectedMeshIdRef.current)
            : -1;

          const passesToBake = pendingBakePassesRef.current;
          pendingBakePassesRef.current = 0;

          const tex = state.context.getCurrentTexture();
          const view = state.useSrgbView
            ? tex.createView({ format: state.targetFormat })
            : tex.createView();

          state.renderer.render(
            state.device,
            view,
            cameraRef.current,
            canvas.width,
            canvas.height,
            animTimeRef.current,
            shadertoyCamRef.current ? 1.0 : 0.0,
            sceneRef.current,
            selectedIdx,
            {
              lightingMode: lightingModeRef.current,
              intervalN: intervalNRef.current,
              pendingBakePasses: passesToBake,
              roomScale: roomScaleRef.current,
              showRoom: showRoomRef.current,
              quality: qualityRef.current,
              walls: wallsRef.current,
              giMethod: giMethodRef.current,
              debugCascadeBounds: showCascadeBoundsRef.current,
              debugProbeGrid: showProbeGridRef.current,
              debugProbeMode: debugProbeModeRef.current,
              debugProbeScale: debugProbeScaleRef.current,
              debugProbeHideInvalid: debugProbeHideInvalidRef.current,
              radianceVolume: radVolumeRef.current,
              taaEnabled: taaEnabledRef.current,
              softShadows: softShadowsRef.current,
              volumetric: volumetricRef.current,
              ssaoEnabled: ssaoEnabledRef.current,
              ssaoIntensity: ssaoIntensityRef.current,
              rasterOnly: rasterOnlyRef.current,
              ibl: iblRef.current,
              shadowResolution: shadowResRef.current,
              studioMask: studioMaskRef.current,
            },
          );
        }

        // Update 2D reticle & positional light gizmo projections in Move mode
        if (cursorModeRef.current === 'move') {
          const S = Math.max(0.25, roomScaleRef.current);
          const camState = getEffectiveCameraBasis(
            cameraRef.current,
            shadertoyCamRef.current,
            animTimeRef.current,
            S,
          );
          if (selectedMeshIdRef.current) {
            const sel = meshesRef.current.find((m) => m.id === selectedMeshIdRef.current);
            if (sel && sel.visible) {
              setReticlePos(
                projectWorldToScreen(
                  sel.pos,
                  camState,
                  canvas.clientWidth,
                  canvas.clientHeight,
                ),
              );
            } else {
              setReticlePos(null);
            }
          } else {
            setReticlePos(null);
          }

          const positionalLights = lightsRef.current.filter((lt) => lt.type !== 'directional');
          if (positionalLights.length > 0) {
            const projectedLights: ProjectedLightGizmo[] = [];
            for (const lt of positionalLights) {
              const p2 = projectWorldToScreen(
                lt.pos,
                camState,
                canvas.clientWidth,
                canvas.clientHeight,
              );
              if (!p2) continue;
              let tip: { x: number; y: number } | null = null;
              if (lt.type !== 'point') {
                const dir = lightDirection(lt.yaw, lt.pitch);
                const tipWorld: Vec3 = [
                  lt.pos[0] + dir[0] * (0.12 * S),
                  lt.pos[1] + dir[1] * (0.12 * S),
                  lt.pos[2] + dir[2] * (0.12 * S),
                ];
                tip = projectWorldToScreen(
                  tipWorld,
                  camState,
                  canvas.clientWidth,
                  canvas.clientHeight,
                );
              }
              projectedLights.push({
                id: lt.id,
                name: lt.name,
                type: lt.type,
                color: lt.color,
                enabled: lt.enabled,
                selected: lt.id === selectedLightIdRef.current,
                pos: p2,
                tip,
              });
            }
            setLightGizmos(projectedLights);
          } else {
            setLightGizmos((prev) => (prev.length === 0 ? prev : []));
          }
        } else {
          setReticlePos(null);
          setLightGizmos((prev) => (prev.length === 0 ? prev : []));
        }

        if (cursorModeRef.current === 'drawWall') {
          const S = Math.max(0.25, roomScaleRef.current);
          const camState = getEffectiveCameraBasis(
            cameraRef.current,
            shadertoyCamRef.current,
            animTimeRef.current,
            S,
          );
          const a = wallChainStartRef.current;
          const b = wallPreviewPtRef.current;
          const floorY = showRoomRef.current ? wallsRef.current.yMin * S : 0;
          const H = showRoomRef.current
            ? Math.max(0.08 * S, (wallsRef.current.yMax - wallsRef.current.yMin) * S)
            : wallHeightRef.current * S;
          if (b) {
            const p1b = projectWorldToScreen([b[0], floorY, b[1]], camState, canvas.clientWidth, canvas.clientHeight);
            const p1t = projectWorldToScreen([b[0], floorY + H, b[1]], camState, canvas.clientWidth, canvas.clientHeight);
            const p0b = a ? projectWorldToScreen([a[0], floorY, a[1]], camState, canvas.clientWidth, canvas.clientHeight) : null;
            const p0t = a ? projectWorldToScreen([a[0], floorY + H, a[1]], camState, canvas.clientWidth, canvas.clientHeight) : null;
            const segLen = a ? Math.hypot(b[0] - a[0], b[1] - a[1]) : 0;
            setWallGhostOverlay({
              p0b,
              p0t,
              p1b,
              p1t,
              snapped: wallPreviewSnapEndRef.current,
              length: segLen,
            });
          } else {
            setWallGhostOverlay(null);
          }
        } else {
          setWallGhostOverlay((prev) => (prev === null ? prev : null));
        }

        hudAccum += elapsed;
        hudFrames += 1;
        if (hudAccum >= 0.25) {
          const avg = hudAccum / hudFrames;
          const fps = avg > 0 ? 1 / avg : 0;
          setHudText(`${Math.round(fps)} FPS  ${(avg * 1000).toFixed(1)} MS`);
          setTimeDisplay(animTimeRef.current);
          setCamPlanPose({
            x: cameraRef.current.pos[0],
            z: cameraRef.current.pos[2],
            yaw: cameraRef.current.yaw,
          });
          if (
            lightingModeRef.current === 'baked' &&
            Math.abs(animTimeRef.current - prevTimeForBake) > 0.05 &&
            !pausedRef.current
          ) {
            prevTimeForBake = animTimeRef.current;
            setBakeStale(true);
          }
          hudAccum = 0;
          hudFrames = 0;
        }

        rafId = requestAnimationFrame(frame);
      };

      rafId = requestAnimationFrame(frame);

      return () => {
        resizeObserver.disconnect();
      };
    };

    let cleanupObserver: (() => void) | undefined;
    init()
      .then((fn) => {
        cleanupObserver = fn;
      })
      .catch((err) => {
        console.error(err);
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
        }
      });

    return () => {
      cancelled = true;
      if (rafId) cancelAnimationFrame(rafId);
      cleanupObserver?.();
      if (gpuRef.current) {
        gpuRef.current.renderer.destroy();
        gpuRef.current.device.destroy();
        gpuRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const isFormInput = (target: EventTarget | null): boolean => {
      if (!(target instanceof HTMLElement)) return false;
      const tag = target.tagName;
      return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (isFormInput(e.target)) return;

      if (
        e.code === 'Tab' ||
        e.code === 'Space' ||
        e.code === 'ArrowLeft' ||
        e.code === 'ArrowRight'
      ) {
        e.preventDefault();
      }

      if (!e.repeat) {
        switch (e.code) {
          case 'KeyP':
            togglePause();
            break;
          case 'Tab':
            toggleCameraMode();
            break;
          case 'KeyR':
            resetCamera();
            break;
          case 'KeyH':
            setShowControls((v) => !v);
            break;
          case 'KeyM':
            toggleCursorMode();
            break;
          case 'KeyB':
            if (lightingModeRef.current !== 'baked') {
              changeLightingMode('baked');
            } else {
              triggerBake();
            }
            break;
          case 'KeyG':
            toggleCascadeBounds();
            break;
          case 'KeyV':
            toggleProbeGrid();
            break;
          case 'Escape':
            if (cursorModeRef.current === 'drawWall') {
              if (wallChainStartRef.current) {
                wallChainOriginRef.current = null;
                wallChainStartRef.current = null;
                setWallChainStart(null);
              } else {
                toggleCursorMode('look');
              }
            }
            break;
          case 'Digit1':
            selectScene(0);
            break;
          case 'Digit2':
            selectScene(1);
            break;
          case 'Digit3':
            selectScene(2);
            break;
          case 'Digit4':
            selectScene(3);
            break;
          case 'Digit5':
            selectScene(4);
            break;
        }
      }
      keysRef.current.add(e.code);
    };

    const onKeyUp = (e: KeyboardEvent) => {
      keysRef.current.delete(e.code);
    };

    const onBlur = () => {
      keysRef.current.clear();
      dragStateRef.current.type = 'none';
    };

    const onPointerLockChange = () => {
      const locked = document.pointerLockElement === canvasRef.current;
      pointerLockedRef.current = locked;
      setPointerLocked(locked);
    };

    const onMouseMove = (e: MouseEvent) => {
      const canvas = canvasRef.current;
      if (!canvas) return;

      if (pointerLockedRef.current) {
        cameraRef.current.rotate(e.movementX, e.movementY);
        return;
      }

      const drag = dragStateRef.current;
      if (drag.type === 'camera') {
        cameraRef.current.rotate(e.movementX, e.movementY);
        return;
      }

      if (drag.type === 'mesh' || drag.type === 'light' || drag.type === 'wall') {
        const S = Math.max(0.25, roomScaleRef.current);
        const camState = getEffectiveCameraBasis(
          cameraRef.current,
          shadertoyCamRef.current,
          animTimeRef.current,
          S,
        );
        const ray = screenPixelToRay(e.clientX, e.clientY, canvas, camState);
        const denom = dot3(ray.dir, drag.planeNormal);
        if (Math.abs(denom) > 1e-4) {
          const diff: Vec3 = [
            drag.planeOrigin[0] - ray.origin[0],
            drag.planeOrigin[1] - ray.origin[1],
            drag.planeOrigin[2] - ray.origin[2],
          ];
          const t = dot3(diff, drag.planeNormal) / denom;
          if (t > 0.01 && t < 200 * S) {
            const hitPt: Vec3 = [
              ray.origin[0] + ray.dir[0] * t,
              ray.origin[1] + ray.dir[1] * t,
              ray.origin[2] + ray.dir[2] * t,
            ];

            if (drag.type === 'wall') {
              const deltaWorld = hitPt[drag.wallAxis] - drag.startPos[drag.wallAxis];
              updateWall(drag.targetId as RoomWallId, drag.startWallVal + deltaWorld / S);
              return;
            }

            let nx = hitPt[0] + drag.offset[0];
            let ny = hitPt[1] + drag.offset[1];
            let nz = hitPt[2] + drag.offset[2];

            const axis = dragAxisRef.current;
            if (axis === 'x') {
              ny = drag.startPos[1];
              nz = drag.startPos[2];
            } else if (axis === 'y') {
              nx = drag.startPos[0];
              nz = drag.startPos[2];
            } else if (axis === 'z') {
              nx = drag.startPos[0];
              ny = drag.startPos[1];
            }

            const clampedPos = clampScenePos([nx, ny, nz]);
            if (drag.type === 'mesh') {
              const mesh = meshesRef.current.find((m) => m.id === drag.targetId);
              const affectsRad = mesh ? !mesh.excludeFromRadiance : true;
              updateMesh(drag.targetId, { pos: clampedPos }, affectsRad);
            } else {
              updateLight(drag.targetId, { pos: clampedPos }, true);
            }
          }
        }
        return;
      }

      // Wall-draw ground-plane snapping preview
      if (cursorModeRef.current === 'drawWall' && e.target === canvas) {
        const S = Math.max(0.25, roomScaleRef.current);
        const camState = getEffectiveCameraBasis(
          cameraRef.current,
          shadertoyCamRef.current,
          animTimeRef.current,
          S,
        );
        const ray = screenPixelToRay(e.clientX, e.clientY, canvas, camState);
        if (Math.abs(ray.dir[1]) > 1e-4) {
          const floorY = showRoomRef.current ? wallsRef.current.yMin * S : 0;
          const t = (floorY - ray.origin[1]) / ray.dir[1];
          if (t > 0.02 && t < 150 * S) {
            const rawX = ray.origin[0] + ray.dir[0] * t;
            const rawZ = ray.origin[2] + ray.dir[2] * t;
            const extras: [number, number][] = [];
            if (wallChainOriginRef.current) extras.push(wallChainOriginRef.current);
            if (wallChainStartRef.current) extras.push(wallChainStartRef.current);
            const snapped = snapFloorPoint(
              [rawX, rawZ],
              meshesRef.current,
              extras,
              wallSnapRef.current * S,
              0.14 * S,
            );
            wallPreviewPtRef.current = snapped.point;
            wallPreviewSnapEndRef.current = snapped.snappedEndpoint;
            setWallPreviewPt(snapped.point);
          } else {
            wallPreviewPtRef.current = null;
            setWallPreviewPt(null);
          }
        }
        setHoveringMesh(false);
        return;
      }

      // Hover detection in Move mode
      if (cursorModeRef.current === 'move' && e.target === canvas) {
        const camState = getEffectiveCameraBasis(
          cameraRef.current,
          shadertoyCamRef.current,
          animTimeRef.current,
          roomScaleRef.current,
        );
        const ray = screenPixelToRay(e.clientX, e.clientY, canvas, camState);
        const pick = raycastMeshes(meshesRef.current, ray.origin, ray.dir);
        const pickWall = showRoomRef.current
          ? raycastRoomWalls(
              wallsRef.current,
              roomScaleRef.current,
              ray.origin,
              ray.dir,
              studioMaskRef.current,
            )
          : null;
        setHoveringMesh(pick !== null || pickWall !== null);
      } else {
        setHoveringMesh(false);
      }
    };

    const onMouseUp = () => {
      dragStateRef.current.type = 'none';
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    document.addEventListener('pointerlockchange', onPointerLockChange);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      document.removeEventListener('pointerlockchange', onPointerLockChange);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('mouseup', onMouseUp);
    };
  }, [
    changeLightingMode,
    clampScenePos,
    resetCamera,
    selectScene,
    toggleCameraMode,
    toggleCascadeBounds,
    toggleCursorMode,
    togglePause,
    triggerBake,
    updateLight,
    updateMesh,
    updateWall,
  ]);

  const startLightDrag = (light: SceneLight) => {
    if (light.type === 'directional') return;
    const camState = getEffectiveCameraBasis(
      cameraRef.current,
      shadertoyCamRef.current,
      animTimeRef.current,
      roomScaleRef.current,
    );
    selectedLightIdRef.current = light.id;
    activeTargetKindRef.current = 'light';
    setSelectedLightId(light.id);

    let planeNormal = camState.forward;
    const axis = dragAxisRef.current;
    if (axis === 'y') {
      planeNormal = normalize3([camState.forward[0], 0, camState.forward[2]]);
    } else if (axis === 'x' || axis === 'z') {
      planeNormal = Math.abs(camState.forward[1]) > 0.35 ? [0, 1, 0] : camState.forward;
    }

    dragStateRef.current = {
      type: 'light',
      targetId: light.id,
      planeOrigin: [...light.pos],
      planeNormal,
      offset: [0, 0, 0],
      startPos: [...light.pos],
      wallAxis: 0,
      startWallVal: 0,
    };
  };

  const handleCanvasMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    if (cursorModeRef.current === 'drawWall') {
      if (e.button === 2) {
        if (wallChainStartRef.current) {
          wallChainOriginRef.current = null;
          wallChainStartRef.current = null;
          setWallChainStart(null);
        } else {
          dragStateRef.current.type = 'camera';
        }
        return;
      }
      if (e.button === 0) {
        const S = Math.max(0.25, roomScaleRef.current);
        const camState = getEffectiveCameraBasis(
          cameraRef.current,
          shadertoyCamRef.current,
          animTimeRef.current,
          S,
        );
        const ray = screenPixelToRay(e.clientX, e.clientY, canvas, camState);
        if (Math.abs(ray.dir[1]) > 1e-4) {
          const inStudio = showRoomRef.current;
          const floorY = inStudio ? wallsRef.current.yMin * S : 0;
          const t = (floorY - ray.origin[1]) / ray.dir[1];
          if (t > 0.02 && t < 150 * S) {
            const rawX = ray.origin[0] + ray.dir[0] * t;
            const rawZ = ray.origin[2] + ray.dir[2] * t;
            const extras: [number, number][] = [];
            if (wallChainOriginRef.current) extras.push(wallChainOriginRef.current);
            if (wallChainStartRef.current) extras.push(wallChainStartRef.current);
            const snapped = snapFloorPoint(
              [rawX, rawZ],
              meshesRef.current,
              extras,
              wallSnapRef.current * S,
              0.14 * S,
            );
            const pt = snapped.point;
            const start = wallChainStartRef.current;
            if (!start) {
              wallChainOriginRef.current = pt;
              wallChainStartRef.current = pt;
              setWallChainStart(pt);
            } else {
              const segLen = Math.hypot(pt[0] - start[0], pt[1] - start[1]);
              if (segLen < 0.04 * S) {
                wallChainOriginRef.current = null;
                wallChainStartRef.current = null;
                setWallChainStart(null);
              } else {
                const drawH = inStudio
                  ? Math.max(0.08 * S, (wallsRef.current.yMax - wallsRef.current.yMin) * S)
                  : wallHeightRef.current * S;
                const newParts = buildWallSegmentMeshes(
                  start,
                  pt,
                  {
                    floorY,
                    height: drawH,
                    thickness: wallThickRef.current * S,
                    color: wallColorRef.current,
                    roughness: inStudio ? 0.9 : 0.78,
                    opening: wallOpeningRef.current,
                    miterExtend: true,
                  },
                  `house-draw-${Date.now()}`,
                  `Wall ${meshesRef.current.filter((m) => m.kind === 'wall').length + 1}`,
                );
                if (newParts.length > 0) {
                  const next = [...meshesRef.current, ...newParts];
                  selectedMeshIdRef.current = newParts[0].id;
                  setSelectedMeshId(newParts[0].id);
                  commitMeshes(next, true);
                }
                const orig = wallChainOriginRef.current;
                const closedLoop =
                  orig !== null && Math.hypot(pt[0] - orig[0], pt[1] - orig[1]) < 0.04 * S;
                if (closedLoop) {
                  wallChainOriginRef.current = null;
                  wallChainStartRef.current = null;
                  setWallChainStart(null);
                } else {
                  wallChainStartRef.current = pt;
                  setWallChainStart(pt);
                }
              }
            }
          }
        }
      }
      return;
    }

    if (cursorModeRef.current === 'look' && e.button === 0) {
      dragStateRef.current.type = 'camera';
      if (document.pointerLockElement !== canvas) {
        try {
          const res = canvas.requestPointerLock() as unknown as Promise<void> | undefined;
          if (res && typeof res.catch === 'function') {
            res.catch(() => {});
          }
        } catch {
          // Fallback camera drag remains active.
        }
      }
      return;
    }

    if (cursorModeRef.current === 'move') {
      if (e.button === 2) {
        dragStateRef.current.type = 'camera';
        return;
      }
      if (e.button === 0) {
        const S = Math.max(0.25, roomScaleRef.current);
        const camState = getEffectiveCameraBasis(
          cameraRef.current,
          shadertoyCamRef.current,
          animTimeRef.current,
          S,
        );
        const ray = screenPixelToRay(e.clientX, e.clientY, canvas, camState);
        const pick = raycastMeshes(meshesRef.current, ray.origin, ray.dir);
        const pickWall = showRoomRef.current
          ? raycastRoomWalls(wallsRef.current, S, ray.origin, ray.dir, studioMaskRef.current)
          : null;

        if (pick && (!pickWall || pick.t <= pickWall.t)) {
          const mesh = meshesRef.current[pick.meshIndex];
          selectedMeshIdRef.current = mesh.id;
          activeTargetKindRef.current = 'mesh';
          setSelectedMeshId(mesh.id);

          let planeNormal = camState.forward;
          const axis = dragAxisRef.current;
          if (axis === 'y') {
            planeNormal = normalize3([camState.forward[0], 0, camState.forward[2]]);
          } else if (axis === 'x' || axis === 'z') {
            planeNormal = Math.abs(camState.forward[1]) > 0.35 ? [0, 1, 0] : camState.forward;
          }

          dragStateRef.current = {
            type: 'mesh',
            targetId: mesh.id,
            planeOrigin: pick.hitPos,
            planeNormal,
            offset: [
              mesh.pos[0] - pick.hitPos[0],
              mesh.pos[1] - pick.hitPos[1],
              mesh.pos[2] - pick.hitPos[2],
            ],
            startPos: [...mesh.pos],
            wallAxis: 0,
            startWallVal: 0,
          };
        } else if (pickWall) {
          const wallId = pickWall.wallId;
          selectedWallIdRef.current = wallId;
          activeTargetKindRef.current = 'wall';
          setSelectedWallId(wallId);

          const wallAxis: 0 | 1 | 2 =
            wallId === 'xMin' || wallId === 'xMax'
              ? 0
              : wallId === 'yMin' || wallId === 'yMax'
                ? 1
                : 2;

          let planeNormal: Vec3;
          if (wallAxis === 0) {
            const len = Math.hypot(camState.forward[1], camState.forward[2]);
            planeNormal =
              len > 0.1
                ? [0, camState.forward[1] / len, camState.forward[2] / len]
                : [0, 0, 1];
          } else if (wallAxis === 1) {
            const len = Math.hypot(camState.forward[0], camState.forward[2]);
            planeNormal =
              len > 0.1
                ? [camState.forward[0] / len, 0, camState.forward[2] / len]
                : [0, 0, 1];
          } else {
            const len = Math.hypot(camState.forward[0], camState.forward[1]);
            planeNormal =
              len > 0.1
                ? [camState.forward[0] / len, camState.forward[1] / len, 0]
                : [1, 0, 0];
          }

          dragStateRef.current = {
            type: 'wall',
            targetId: wallId,
            planeOrigin: pickWall.hitPos,
            planeNormal,
            offset: [0, 0, 0],
            startPos: [...pickWall.hitPos],
            wallAxis,
            startWallVal: wallsRef.current[wallId],
          };
        } else {
          dragStateRef.current.type = 'camera';
        }
      }
    }
  };

  const handleCanvasWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (cursorModeRef.current !== 'move') return;
    const S = Math.max(0.25, roomScaleRef.current);
    const camState = getEffectiveCameraBasis(
      cameraRef.current,
      shadertoyCamRef.current,
      animTimeRef.current,
      S,
    );
    const step = -Math.sign(e.deltaY) * 0.025 * S;

    if (activeTargetKindRef.current === 'wall' && selectedWallIdRef.current) {
      const wid = selectedWallIdRef.current;
      updateWall(wid, wallsRef.current[wid] - Math.sign(e.deltaY) * 0.02);
      return;
    }

    if (activeTargetKindRef.current === 'light' && selectedLightIdRef.current) {
      const light = lightsRef.current.find((l) => l.id === selectedLightIdRef.current);
      if (!light || light.type === 'directional') return;
      const nextPos = clampScenePos([
        light.pos[0] + camState.forward[0] * step,
        light.pos[1] + camState.forward[1] * step,
        light.pos[2] + camState.forward[2] * step,
      ]);
      if (dragStateRef.current.type === 'light' && dragStateRef.current.targetId === light.id) {
        dragStateRef.current.planeOrigin = [
          dragStateRef.current.planeOrigin[0] + camState.forward[0] * step,
          dragStateRef.current.planeOrigin[1] + camState.forward[1] * step,
          dragStateRef.current.planeOrigin[2] + camState.forward[2] * step,
        ];
      }
      updateLight(light.id, { pos: nextPos }, true);
      return;
    }

    if (!selectedMeshIdRef.current) return;
    const mesh = meshesRef.current.find((m) => m.id === selectedMeshIdRef.current);
    if (!mesh) return;

    const nextPos = clampScenePos([
      mesh.pos[0] + camState.forward[0] * step,
      mesh.pos[1] + camState.forward[1] * step,
      mesh.pos[2] + camState.forward[2] * step,
    ]);

    if (dragStateRef.current.type === 'mesh' && dragStateRef.current.targetId === mesh.id) {
      dragStateRef.current.planeOrigin = [
        dragStateRef.current.planeOrigin[0] + camState.forward[0] * step,
        dragStateRef.current.planeOrigin[1] + camState.forward[1] * step,
        dragStateRef.current.planeOrigin[2] + camState.forward[2] * step,
      ];
    }
    updateMesh(mesh.id, { pos: nextPos }, !mesh.excludeFromRadiance);
  };

  const selectedMesh = meshes.find((m) => m.id === selectedMeshId) ?? null;
  const selectedLight = lights.find((l) => l.id === selectedLightId) ?? null;
  const activeScene = SCENES[scene];

  return (
    <div
      className="relative w-screen h-screen bg-black overflow-hidden select-none"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingFile(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingFile(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingFile(false);
        if (e.dataTransfer.files.length > 0) {
          void handleMeshFiles(e.dataTransfer.files);
        }
      }}
    >
      <canvas
        ref={canvasRef}
        onMouseDown={handleCanvasMouseDown}
        onWheel={handleCanvasWheel}
        onContextMenu={(e) => e.preventDefault()}
        className={`block w-full h-full ${
          cursorMode === 'look'
            ? 'cursor-crosshair'
            : hoveringMesh
              ? 'cursor-grab active:cursor-grabbing'
              : 'cursor-default'
        }`}
      />

      <input
        ref={fileInputRef}
        type="file"
        accept=".obj,.glb,.gltf"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            void handleMeshFiles(e.target.files);
            e.target.value = '';
          }
        }}
      />
      <input
        ref={iblInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            void handleIblImageFile(f);
            e.target.value = '';
          }
        }}
      />
      <input
        ref={goboInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          const lightId = goboTargetLightIdRef.current;
          if (f && lightId) {
            void handleGoboImageFile(f, lightId);
            e.target.value = '';
          }
        }}
      />

      {/* 2D Projected Selection Reticle when moving meshes */}
      {showControls && cursorMode === 'move' && selectedMesh && reticlePos && (
        <div
          className="pointer-events-none fixed -translate-x-1/2 -translate-y-1/2"
          style={{ left: reticlePos.x, top: reticlePos.y }}
        >
          <div className="w-6 h-6 border border-amber-400/90 flex items-center justify-center">
            <div className="w-1.5 h-1.5 bg-amber-400" />
          </div>
          <div className="mt-1 px-1.5 py-0.5 bg-black/75 border border-amber-400/50 text-[10px] text-amber-300 whitespace-nowrap text-center">
            {selectedMesh.name}
          </div>
        </div>
      )}

      {/* 3D Ghost Wall Preview when drawing walls in viewport */}
      {showControls && cursorMode === 'drawWall' && wallGhostOverlay && (
        <div className="pointer-events-none fixed inset-0 z-10 overflow-hidden">
          <svg className="w-full h-full">
            {wallGhostOverlay.p0b && wallGhostOverlay.p1b && wallGhostOverlay.p1t && wallGhostOverlay.p0t && (
              <polygon
                points={`${wallGhostOverlay.p0b.x},${wallGhostOverlay.p0b.y} ${wallGhostOverlay.p1b.x},${wallGhostOverlay.p1b.y} ${wallGhostOverlay.p1t.x},${wallGhostOverlay.p1t.y} ${wallGhostOverlay.p0t.x},${wallGhostOverlay.p0t.y}`}
                fill="rgba(251, 191, 36, 0.20)"
                stroke="#fbbf24"
                strokeWidth={2}
                strokeDasharray="6 4"
              />
            )}
            {wallGhostOverlay.p1b && (
              <circle
                cx={wallGhostOverlay.p1b.x}
                cy={wallGhostOverlay.p1b.y}
                r={wallGhostOverlay.snapped ? 7 : 4}
                fill={wallGhostOverlay.snapped ? '#34d399' : '#fbbf24'}
                stroke="#000"
                strokeWidth={1.5}
              />
            )}
          </svg>
          {wallGhostOverlay.p1b && (
            <div
              className="fixed -translate-x-1/2 translate-y-3 px-1.5 py-0.5 bg-black/80 border border-amber-400/50 text-[10px] text-amber-200 whitespace-nowrap tabular-nums"
              style={{ left: wallGhostOverlay.p1b.x, top: wallGhostOverlay.p1b.y }}
            >
              {wallChainStart
                ? `${wallGhostOverlay.length.toFixed(2)}m · Click End / Right-Click Done`
                : wallGhostOverlay.snapped
                  ? 'Snap Corner · Click Wall Start'
                  : 'Click Ground to Start Wall'}
            </div>
          )}
        </div>
      )}

      {/* Interactive 3D Light Gizmo Handles (Spot & Point) in Move mode */}
      {showControls && cursorMode === 'move' && lightGizmos.length > 0 && (
        <div className="pointer-events-none fixed inset-0 z-10 overflow-hidden">
          <svg className="w-full h-full">
            {lightGizmos.map((g) =>
              g.tip ? (
                <line
                  key={`ray-${g.id}`}
                  x1={g.pos.x}
                  y1={g.pos.y}
                  x2={g.tip.x}
                  y2={g.tip.y}
                  stroke={g.selected ? '#fbbf24' : g.color}
                  strokeWidth={g.selected ? 2 : 1.5}
                  strokeDasharray="4 3"
                  opacity={g.enabled ? 0.9 : 0.35}
                />
              ) : null,
            )}
          </svg>
          {lightGizmos.map((g) => {
            const lightObj = lights.find((l) => l.id === g.id);
            return (
              <div
                key={`gizmo-${g.id}`}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  if (e.button === 0 && lightObj) {
                    startLightDrag(lightObj);
                  }
                }}
                className="pointer-events-auto fixed -translate-x-1/2 -translate-y-1/2 cursor-grab active:cursor-grabbing flex flex-col items-center"
                style={{ left: g.pos.x, top: g.pos.y }}
              >
                <div
                  className={`w-6 h-6 border flex items-center justify-center bg-black/80 ${
                    g.selected ? 'border-amber-400 ring-1 ring-amber-400/60' : 'border-white/50'
                  } ${g.enabled ? 'opacity-100' : 'opacity-45'}`}
                >
                  {g.type === 'point' ? (
                    <Lightbulb className="w-3.5 h-3.5" style={{ color: g.color }} />
                  ) : g.type === 'rect' ? (
                    <Square className="w-3.5 h-3.5" style={{ color: g.color }} />
                  ) : g.type === 'torus' ? (
                    <Circle className="w-3.5 h-3.5" style={{ color: g.color }} />
                  ) : g.type === 'tube' ? (
                    <Minus className="w-3.5 h-3.5" style={{ color: g.color }} />
                  ) : (
                    <Crosshair className="w-3.5 h-3.5" style={{ color: g.color }} />
                  )}
                </div>
                <div
                  className={`mt-0.5 px-1 py-0.2 text-[9px] whitespace-nowrap border ${
                    g.selected
                      ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                      : 'bg-black/75 text-white/80 border-white/25'
                  }`}
                >
                  {g.name}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Dropzone overlay */}
      {isDraggingFile && (
        <div className="pointer-events-none fixed inset-0 bg-black/70 border-2 border-dashed border-amber-400 flex items-center justify-center z-40">
          <div className="bg-zinc-950 border border-amber-400/60 px-6 py-4 text-sm text-amber-200">
            Drop .OBJ, .GLB, or .GLTF mesh file to add to scene
          </div>
        </div>
      )}

      {/* Top-left FPS / frame-time HUD */}
      <div className="pointer-events-none fixed top-2.5 left-2.5 flex flex-col gap-1.5 z-10">
        <div className="flex items-center gap-2">
          <div className="bg-black/60 px-2.5 py-1.5 text-sm font-semibold tracking-wide text-white leading-none">
            {hudText}
          </div>
          <div className="bg-black/60 px-2 py-1.5 text-xs text-white/80 leading-none">
            {QUALITY_CONFIGS[quality].label.toUpperCase()} ·{' '}
            {lightingMode === 'live'
              ? 'GI: LIVE'
              : lightingMode === 'interval'
                ? `GI: EVERY ${intervalN}F`
                : bakeStale
                  ? 'GI: BAKED (STALE)'
                  : 'GI: BAKED'}
            {rasterOnly ? ' · RASTER ONLY' : ''}
            {giMethod === 'cascades3d' ? ' · 3D CASCADES' : ''}
          </div>
        </div>
        {showControls && (
          <div className="bg-black/60 px-2.5 py-1 text-xs text-white/85 max-w-md">
            {!showRoom
              ? `Open World · ${activeHouseName ?? 'Custom House & Exterior'} — Arbitrary Shape 24×12×24 Probe GI`
              : `Scene ${activeScene.id + 1}: ${activeScene.name} — ${activeScene.description}`}
          </div>
        )}
      </div>

      {/* Top-right compact mode switches */}
      <div className="fixed top-2.5 right-2.5 flex items-center gap-1.5 z-20">
        {pointerLocked && (
          <div className="pointer-events-none bg-black/65 px-2.5 py-1 text-xs text-amber-300 border border-amber-400/30">
            Mouse Locked (Esc)
          </div>
        )}
        <button
          type="button"
          onClick={() => toggleCursorMode('look')}
          className={`flex items-center gap-1.5 px-2.5 py-1 text-xs cursor-pointer border ${
            cursorMode === 'look'
              ? 'bg-white text-black border-white font-semibold'
              : 'bg-black/60 text-white/85 border-white/20 hover:border-white/50'
          }`}
        >
          <MousePointer className="w-3.5 h-3.5" />
          Fly Look
        </button>
        <button
          type="button"
          onClick={() => toggleCursorMode('move')}
          className={`flex items-center gap-1.5 px-2.5 py-1 text-xs cursor-pointer border ${
            cursorMode === 'move'
              ? 'bg-amber-400 text-black border-amber-400 font-semibold'
              : 'bg-black/60 text-white/85 border-white/20 hover:border-white/50'
          }`}
        >
          <Move className="w-3.5 h-3.5" />
          Move (M)
        </button>
        <button
          type="button"
          onClick={() => toggleCursorMode(cursorMode === 'drawWall' ? 'look' : 'drawWall')}
          className={`flex items-center gap-1.5 px-2.5 py-1 text-xs cursor-pointer border ${
            cursorMode === 'drawWall'
              ? 'bg-emerald-400 text-black border-emerald-400 font-semibold'
              : 'bg-black/60 text-white/85 border-white/20 hover:border-white/50'
          }`}
        >
          <PenTool className="w-3.5 h-3.5" />
          Draw Wall
        </button>
        <button
          type="button"
          onClick={() => setShowInspector((v) => !v)}
          className="bg-black/60 hover:bg-black/85 border border-white/20 px-2.5 py-1 text-xs text-white/90 cursor-pointer"
        >
          {showInspector ? 'Hide Panel' : 'Scene & Meshes'}
        </button>
        <button
          type="button"
          onClick={() => setShowControls((v) => !v)}
          className="bg-black/60 hover:bg-black/85 border border-white/20 px-2.5 py-1 text-xs text-white/90 cursor-pointer"
        >
          {showControls ? 'Hide HUD (H)' : 'Show HUD (H)'}
        </button>
      </div>

      {/* Right Scene & Mesh Inspector Drawer */}
      {showControls && showInspector && !errorMsg && (
        <aside className="fixed top-12 right-2.5 bottom-16 w-80 bg-black/75 backdrop-blur-sm border border-white/15 flex flex-col overflow-hidden z-20 text-xs">
          <div className="p-3 border-b border-white/10 flex items-center justify-between">
            <span className="font-semibold tracking-wider text-white/90 uppercase flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-amber-400" />
              Scene & Lighting
            </span>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1.5 bg-amber-400 hover:bg-amber-300 text-black font-semibold px-2.5 py-1 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Mesh
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-3 flex flex-col gap-3">
            {uploadStatus && (
              <div className="bg-white/5 border border-white/15 px-2 py-1.5 text-[11px] text-amber-200 flex items-center justify-between gap-2">
                <span className="truncate">{uploadStatus}</span>
                <button
                  type="button"
                  onClick={() => setUploadStatus(null)}
                  className="text-white/50 hover:text-white cursor-pointer"
                >
                  ×
                </button>
              </div>
            )}

            {/* Lighting Update Scheduler & Quality */}
            <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span>Quality & Radiance GI</span>
                {lightingMode === 'baked' && bakeStale && (
                  <span className="text-amber-300 font-semibold">Stale</span>
                )}
              </div>

              <div className="grid grid-cols-4 gap-1">
                {(['low', 'medium', 'high', 'ultra'] as QualityPreset[]).map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => changeQuality(q)}
                    className={`py-1 text-[11px] border cursor-pointer ${
                      quality === q
                        ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                        : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                    }`}
                  >
                    {QUALITY_CONFIGS[q].label}
                  </button>
                ))}
              </div>

              <div className="text-[10px] text-white/50 leading-tight">
                {quality === 'low'
                  ? 'Max FPS: 65% res · 2-frame GI stride · 24 probe rays · no AO'
                  : quality === 'medium'
                    ? 'Balanced: crisp res · 48 probe rays · 2 AO rays'
                    : quality === 'high'
                      ? 'High fidelity: 96 probe rays · 4 AO rays · full shadow GI'
                      : 'Ultra: 1.15× res · 144 probe rays · 6 AO rays'}
              </div>

              <div className="pt-0.5 flex flex-col gap-1">
                <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-white/60">
                  <span>GI Method</span>
                  <span className="text-[10px] text-cyan-300 font-semibold">
                    {giMethod === 'cascades3d' ? '3D Cascades' : 'Surface + DDGI'}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(
                    [
                      { id: 'default', label: 'Surface + DDGI' },
                      { id: 'cascades3d', label: '3D Cascades' },
                    ] as const
                  ).map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => changeGiMethod(m.id)}
                      className={`py-1 text-[11px] border cursor-pointer ${
                        giMethod === m.id
                          ? 'bg-cyan-400 text-black border-cyan-400 font-semibold'
                          : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <div className="text-[10px] text-white/50 leading-tight">
                  {giMethod === 'cascades3d'
                    ? '4-level 3D Radiance Cascades (24×12×24×16 → 3×2×3×1024)'
                    : '2D Surface Cascades + Wall Atlas + 3D SH DDGI Probe Grid'}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-1 pt-0.5">
                {(['live', 'interval', 'baked'] as LightingMode[]).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => changeLightingMode(mode)}
                    className={`py-1 text-[11px] border cursor-pointer ${
                      lightingMode === mode
                        ? 'bg-white text-black border-white font-semibold'
                        : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                    }`}
                  >
                    {mode === 'live' ? 'Live' : mode === 'interval' ? 'Every N' : 'Baked'}
                  </button>
                ))}
              </div>

              {lightingMode === 'interval' && (
                <div className="flex flex-col gap-1 pt-1">
                  <div className="flex justify-between text-[11px] text-white/75">
                    <span>Update every</span>
                    <span className="tabular-nums font-semibold text-white">
                      {intervalN} {intervalN === 1 ? 'frame' : 'frames'}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={30}
                    step={1}
                    value={intervalN}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      intervalNRef.current = val;
                      setIntervalN(val);
                    }}
                    className="w-full accent-amber-400 cursor-pointer"
                  />
                </div>
              )}

              {lightingMode === 'baked' && (
                <div className="flex flex-col gap-2 pt-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] text-white/75">Bounce passes</span>
                    <div className="flex gap-1">
                      {[1, 8, 12, 24].map((p) => (
                        <button
                          key={p}
                          type="button"
                          onClick={() => {
                            bakePassesRef.current = p;
                            setBakePasses(p);
                          }}
                          className={`px-1.5 py-0.5 text-[11px] border cursor-pointer ${
                            bakePasses === p
                              ? 'bg-white text-black border-white font-semibold'
                              : 'bg-black/40 text-white/75 border-white/15'
                          }`}
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => triggerBake()}
                    className={`w-full py-1.5 flex items-center justify-center gap-1.5 font-semibold border cursor-pointer ${
                      bakeStale
                        ? 'bg-amber-400 text-black border-amber-400 hover:bg-amber-300'
                        : 'bg-white/10 text-white border-white/25 hover:bg-white/20'
                    }`}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    {bakeStale ? 'Update Baked Lighting (B)' : 'Re-Bake Lighting (B)'}
                  </button>
                </div>
              )}

              <div className="grid grid-cols-2 gap-1 pt-0.5">
                <button
                  type="button"
                  onClick={() => {
                    const next = !taaEnabledRef.current;
                    taaEnabledRef.current = next;
                    setTaaEnabled(next);
                  }}
                  title="Temporal accumulation & subpixel anti-aliasing"
                  className={`py-1 px-2 text-[11px] border flex items-center justify-between cursor-pointer ${
                    taaEnabled
                      ? 'bg-emerald-400/20 border-emerald-400 text-emerald-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                  }`}
                >
                  <span>Temporal AA</span>
                  <span className="text-[10px]">{taaEnabled ? 'ON' : 'OFF'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const next = !softShadowsRef.current;
                    softShadowsRef.current = next;
                    setSoftShadows(next);
                  }}
                  title="Spatiotemporal 1-ray soft penumbra shadows"
                  className={`py-1 px-2 text-[11px] border flex items-center justify-between cursor-pointer ${
                    softShadows
                      ? 'bg-emerald-400/20 border-emerald-400 text-emerald-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                  }`}
                >
                  <span>Soft Shadows</span>
                  <span className="text-[10px]">{softShadows ? 'ON' : 'OFF'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const next = !ssaoEnabledRef.current;
                    ssaoEnabledRef.current = next;
                    setSsaoEnabled(next);
                  }}
                  title="Screen-space ambient occlusion pass over the primary G-Buffer for corner & crevice contact shadows"
                  className={`col-span-2 py-1 px-2 text-[11px] border flex items-center justify-between cursor-pointer ${
                    ssaoEnabled
                      ? 'bg-emerald-400/20 border-emerald-400 text-emerald-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                  }`}
                >
                  <span>Screen-Space AO (SSAO)</span>
                  <span className="text-[10px]">{ssaoEnabled ? 'ON' : 'OFF'}</span>
                </button>
                {ssaoEnabled && (
                  <div className="col-span-2 flex flex-col gap-0.5 pt-1 px-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>SSAO Intensity</span>
                      <span className="tabular-nums font-semibold text-emerald-200">
                        {ssaoIntensity.toFixed(2)}×
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={2.0}
                      step={0.05}
                      value={ssaoIntensity}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        ssaoIntensityRef.current = val;
                        setSsaoIntensity(val);
                      }}
                      className="w-full accent-emerald-400 cursor-pointer"
                    />
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => {
                    const next = !rasterOnlyRef.current;
                    rasterOnlyRef.current = next;
                    setRasterOnly(next);
                  }}
                  title="Rasterize all scene geometry into the G-buffer without per-pixel camera raytracing or reflections, while keeping Radiance Cascades GI active"
                  className={`col-span-2 py-1 px-2 text-[11px] border flex items-center justify-between cursor-pointer ${
                    rasterOnly
                      ? 'bg-amber-400/20 border-amber-400 text-amber-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                  }`}
                >
                  <span>Rasterizer Only (Keep GI)</span>
                  <span className="text-[10px]">{rasterOnly ? 'ON' : 'OFF'}</span>
                </button>
              </div>

              <div className="pt-1 border-t border-white/10 flex flex-col gap-1">
                <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-white/60">
                  <span>Shadow Map Res</span>
                  <span className="tabular-nums text-white/85 font-semibold">
                    {shadowResolution}×{shadowResolution}
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1">
                  {[256, 512, 1024, 2048].map((res) => (
                    <button
                      key={res}
                      type="button"
                      onClick={() => changeShadowResolution(res)}
                      className={`py-1 text-[10px] tabular-nums border cursor-pointer ${
                        shadowResolution === res
                          ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                          : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                      }`}
                    >
                      {res}
                    </button>
                  ))}
                </div>
              </div>

              <div className="pt-1.5 border-t border-white/10 flex flex-col gap-1.5">
                <button
                  type="button"
                  onClick={toggleCascadeBounds}
                  className={`w-full py-1.5 px-2 flex items-center justify-between text-[11px] border cursor-pointer ${
                    showCascadeBounds
                      ? 'bg-cyan-400/20 border-cyan-400 text-cyan-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/80 hover:border-white/40'
                  }`}
                >
                  <span className="flex items-center gap-1.5">
                    <Box className="w-3.5 h-3.5" />
                    Debug Cascade Bounds (G)
                  </span>
                  <span className="text-[10px] uppercase tracking-wider">
                    {showCascadeBounds ? 'ON' : 'OFF'}
                  </span>
                </button>

                {showCascadeBounds && (
                  <div className="bg-black/45 border border-white/10 px-2 py-1.5 text-[10px] flex flex-col gap-1 text-white/75">
                    <div className="flex items-center gap-1.5">
                      <span className="inline-block w-2 h-2 bg-cyan-400 shrink-0" />
                      <span>Radiance Volume (24×12×24 SH GI box)</span>
                    </div>
                    {showRoom && (
                      <div className="flex items-center gap-1.5">
                        <span className="inline-block w-2 h-2 bg-amber-400 shrink-0" />
                        <span>Room Enclosure (surface atlas walls)</span>
                      </div>
                    )}
                  </div>
                )}

                <button
                  type="button"
                  onClick={toggleProbeGrid}
                  className={`w-full py-1.5 px-2 flex items-center justify-between text-[11px] border cursor-pointer ${
                    showProbeGrid
                      ? 'bg-emerald-400/20 border-emerald-400 text-emerald-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/80 hover:border-white/40'
                  }`}
                >
                  <span className="flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5" />
                    Debug DDGI Probe Grid (V)
                  </span>
                  <span className="text-[10px] uppercase tracking-wider">
                    {showProbeGrid ? 'ON' : 'OFF'}
                  </span>
                </button>

                {showProbeGrid && (
                  <div className="bg-black/45 border border-white/10 px-2 py-1.5 text-[10px] flex flex-col gap-1.5 text-white/80">
                    <div className="grid grid-cols-3 gap-1">
                      {(
                        [
                          { id: 'sh', label: 'SH GI' },
                          { id: 'validity', label: 'Validity' },
                          { id: 'distance', label: 'Distance' },
                        ] as const
                      ).map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => changeDebugProbeMode(m.id)}
                          className={`py-1 text-[10px] border cursor-pointer ${
                            debugProbeMode === m.id
                              ? 'bg-emerald-400 text-black border-emerald-400 font-semibold'
                              : 'bg-black/40 text-white/75 border-white/15 hover:border-white/40'
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>

                    <div className="flex items-center gap-2">
                      <span className="w-12 text-white/60">Size</span>
                      <input
                        type="range"
                        min={0.25}
                        max={2.0}
                        step="any"
                        value={debugProbeScale}
                        onChange={(e) => changeDebugProbeScale(Number(e.target.value))}
                        className="flex-1 accent-emerald-400 cursor-pointer"
                      />
                      <span className="w-8 text-right tabular-nums text-white/75">
                        {debugProbeScale.toFixed(2)}×
                      </span>
                    </div>

                    <label className="flex items-center gap-2 cursor-pointer text-white/75">
                      <input
                        type="checkbox"
                        checked={debugProbeHideInvalid}
                        onChange={toggleDebugProbeHideInvalid}
                        className="accent-emerald-400 cursor-pointer"
                      />
                      <span>Hide invalid / embedded probes</span>
                    </label>

                    <div className="flex flex-col gap-0.5 text-[9.5px] text-white/65 border-t border-white/10 pt-1">
                      {debugProbeMode === 'sh' && (
                        <>
                          <span>Spheres show directional L1 SH irradiance</span>
                          <span className="text-pink-300">Magenta rim = invalidated probe (inside geo)</span>
                        </>
                      )}
                      {debugProbeMode === 'validity' && (
                        <div className="flex items-center gap-2">
                          <span className="text-emerald-300">● Valid</span>
                          <span className="text-rose-400">● Invalid</span>
                          <span className="text-amber-300">● Uninit</span>
                        </div>
                      )}
                      {debugProbeMode === 'distance' && (
                        <span>Chebyshev mean distance: Blue (near) → Cyan → Lime → Orange (far)</span>
                      )}
                    </div>
                  </div>
                )}

                <div className="bg-black/35 border border-white/10 p-2 flex flex-col gap-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold">
                      Radiance Volume
                    </span>
                    <div className="flex gap-1">
                      <button
                        type="button"
                        onClick={fitRadVolumeToRoom}
                        title="Fit radiance volume inside the room walls"
                        className="px-1.5 py-0.5 text-[10px] border border-white/15 hover:border-white/40 text-white/80 cursor-pointer"
                      >
                        Fit Room
                      </button>
                      <button
                        type="button"
                        onClick={() => expandRadVolumeAroundRoom(2.5)}
                        title="Expand radiance volume around exterior walls"
                        className="px-1.5 py-0.5 text-[10px] border border-cyan-400/40 bg-cyan-400/15 hover:bg-cyan-400/25 text-cyan-200 cursor-pointer"
                      >
                        2.5× Out
                      </button>
                    </div>
                  </div>

                  {(() => {
                    const S = Math.max(0.25, roomScale);
                    const minO = -3.0 * S;
                    const maxO = 4.0 * S;
                    const maxSize = 8.0 * S;
                    const axes = ['X', 'Y', 'Z'] as const;
                    const sizeLabels = ['W', 'H', 'D'] as const;
                    return (
                      <div className="flex flex-col gap-1">
                        <div className="text-[9px] uppercase tracking-wider text-white/50">
                          Origin (Center)
                        </div>
                        {axes.map((ax, idx) => (
                          <div key={`rv-o-${ax}`} className="flex items-center gap-2">
                            <span className="w-4 text-[10px] text-white/65">{ax}</span>
                            <input
                              type="range"
                              min={minO}
                              max={maxO}
                              step="any"
                              value={radVolume.origin[idx]}
                              onChange={(e) =>
                                updateRadVolumeOrigin(idx as 0 | 1 | 2, Number(e.target.value))
                              }
                              className="flex-1 accent-cyan-400 cursor-pointer"
                            />
                            <span className="w-10 text-right tabular-nums text-[10px] text-white/75">
                              {radVolume.origin[idx].toFixed(2)}
                            </span>
                          </div>
                        ))}

                        <div className="text-[9px] uppercase tracking-wider text-white/50 pt-0.5">
                          Size (Extents)
                        </div>
                        {sizeLabels.map((lbl, idx) => (
                          <div key={`rv-s-${lbl}`} className="flex items-center gap-2">
                            <span className="w-4 text-[10px] text-white/65">{lbl}</span>
                            <input
                              type="range"
                              min={0.15 * S}
                              max={maxSize}
                              step="any"
                              value={radVolume.size[idx]}
                              onChange={(e) =>
                                updateRadVolumeSize(idx as 0 | 1 | 2, Number(e.target.value))
                              }
                              className="flex-1 accent-cyan-400 cursor-pointer"
                            />
                            <span className="w-10 text-right tabular-nums text-[10px] text-white/75">
                              {radVolume.size[idx].toFixed(2)}
                            </span>
                          </div>
                        ))}
                      </div>
                    );
                  })()}
                </div>
              </div>
            </section>

            {/* Image-Based Lighting (IBL) */}
            <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span className="flex items-center gap-1.5">
                  <Sun className="w-3.5 h-3.5 text-sky-400" />
                  Image-Based Lighting (IBL)
                </span>
                <button
                  type="button"
                  onClick={() => updateIbl({ enabled: !ibl.enabled })}
                  className={`px-2 py-0.5 text-[10px] border cursor-pointer ${
                    ibl.enabled
                      ? 'bg-sky-400/20 border-sky-400 text-sky-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/60 hover:border-white/40'
                  }`}
                >
                  {ibl.enabled ? 'ON' : 'OFF'}
                </button>
              </div>

              {ibl.enabled && (
                <div className="flex flex-col gap-1.5">
                  <div className="grid grid-cols-2 gap-1">
                    <button
                      type="button"
                      onClick={() => updateIbl({ preset: 'procedural', texId: -1 })}
                      className={`py-1 px-1.5 text-[10px] border cursor-pointer truncate ${
                        ibl.preset === 'procedural'
                          ? 'bg-sky-400 text-black border-sky-400 font-semibold'
                          : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                      }`}
                    >
                      Procedural Sky
                    </button>
                    {IBL_TEXTURE_PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() =>
                          updateIbl({ preset: p.id as IblPreset, texId: p.layer })
                        }
                        className={`py-1 px-1.5 text-[10px] border cursor-pointer truncate ${
                          ibl.preset === p.id && ibl.texId === p.layer
                            ? 'bg-sky-400 text-black border-sky-400 font-semibold'
                            : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                        }`}
                      >
                        {p.label}
                      </button>
                    ))}
                    {customIblTexId !== null && (
                      <button
                        type="button"
                        onClick={() => updateIbl({ preset: 'custom', texId: customIblTexId })}
                        className={`py-1 px-1.5 text-[10px] border cursor-pointer truncate ${
                          ibl.preset === 'custom' && ibl.texId === customIblTexId
                            ? 'bg-sky-400 text-black border-sky-400 font-semibold'
                            : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                        }`}
                        title={customIblName}
                      >
                        {customIblName || 'Custom HDRI'}
                      </button>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => iblInputRef.current?.click()}
                    className="w-full py-1 px-2 text-[10px] border border-sky-400/35 bg-sky-400/10 hover:bg-sky-400/20 text-sky-200 flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <Upload className="w-3 h-3" />
                    Upload Panorama Image
                  </button>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Intensity</span>
                      <span className="tabular-nums">{ibl.intensity.toFixed(2)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={3.0}
                      step={0.05}
                      value={ibl.intensity}
                      onChange={(e) => updateIbl({ intensity: Number(e.target.value) })}
                      className="w-full accent-sky-400 cursor-pointer"
                    />
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Rotation</span>
                      <span className="tabular-nums">{Math.round(ibl.rotationDeg)}°</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={360}
                      step={1}
                      value={ibl.rotationDeg}
                      onChange={(e) => updateIbl({ rotationDeg: Number(e.target.value) })}
                      className="w-full accent-white cursor-pointer"
                    />
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Diffuse Ambient</span>
                      <span className="tabular-nums">{ibl.diffuseWeight.toFixed(2)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={1.5}
                      step={0.05}
                      value={ibl.diffuseWeight}
                      onChange={(e) => updateIbl({ diffuseWeight: Number(e.target.value) })}
                      className="w-full accent-sky-400 cursor-pointer"
                    />
                  </div>

                  <button
                    type="button"
                    onClick={() => updateIbl({ showBackground: !ibl.showBackground })}
                    className={`w-full py-1 px-2 text-[11px] border flex items-center justify-between cursor-pointer ${
                      ibl.showBackground
                        ? 'bg-sky-400/15 border-sky-400/60 text-sky-200 font-medium'
                        : 'bg-black/40 border-white/15 text-white/70 hover:border-white/40'
                    }`}
                  >
                    <span className="flex items-center gap-1.5">
                      {ibl.showBackground ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                      Show Environment Skybox
                    </span>
                    <span className="text-[10px]">{ibl.showBackground ? 'ON' : 'OFF'}</span>
                  </button>
                </div>
              )}
            </section>

            {/* Volumetric Lighting */}
            <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span className="flex items-center gap-1.5">
                  <Wind className="w-3.5 h-3.5 text-amber-400" />
                  Volumetric Fog
                </span>
                <button
                  type="button"
                  onClick={() => updateVolumetric({ enabled: !volumetric.enabled })}
                  className={`px-2 py-0.5 text-[10px] border cursor-pointer ${
                    volumetric.enabled
                      ? 'bg-amber-400/20 border-amber-400 text-amber-200 font-semibold'
                      : 'bg-black/40 border-white/15 text-white/60 hover:border-white/40'
                  }`}
                >
                  {volumetric.enabled ? 'ON' : 'OFF'}
                </button>
              </div>

              {volumetric.enabled && (
                <div className="flex flex-col gap-1.5">
                  <div className="grid grid-cols-2 gap-1">
                    <button
                      type="button"
                      onClick={() =>
                        updateVolumetric({
                          density: 0.9,
                          anisotropy: 0.68,
                          intensity: 1.8,
                          maxDistance: 6.0,
                        })
                      }
                      className="py-1 text-[10px] border border-amber-400/35 bg-amber-400/10 hover:bg-amber-400/20 text-amber-200 cursor-pointer"
                    >
                      Moody Rays
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        updateVolumetric({
                          density: 0.25,
                          anisotropy: 0.55,
                          intensity: 1.0,
                          maxDistance: 8.0,
                        })
                      }
                      className="py-1 text-[10px] border border-white/15 bg-black/40 hover:border-white/40 text-white/80 cursor-pointer"
                    >
                      Subtle Haze
                    </button>
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Density</span>
                      <span className="tabular-nums">{volumetric.density.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.0}
                      max={3.0}
                      step={0.02}
                      value={volumetric.density}
                      onChange={(e) => updateVolumetric({ density: Number(e.target.value) })}
                      className="w-full accent-amber-400 cursor-pointer"
                    />
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Forward Scatter (g)</span>
                      <span className="tabular-nums">{volumetric.anisotropy.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={-0.3}
                      max={0.9}
                      step={0.02}
                      value={volumetric.anisotropy}
                      onChange={(e) => updateVolumetric({ anisotropy: Number(e.target.value) })}
                      className="w-full accent-white cursor-pointer"
                    />
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Beam Intensity</span>
                      <span className="tabular-nums">{volumetric.intensity.toFixed(2)}×</span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={4.0}
                      step={0.05}
                      value={volumetric.intensity}
                      onChange={(e) => updateVolumetric({ intensity: Number(e.target.value) })}
                      className="w-full accent-amber-400 cursor-pointer"
                    />
                  </div>

                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Max Range</span>
                      <span className="tabular-nums">{volumetric.maxDistance.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={1.0}
                      max={20.0}
                      step={0.25}
                      value={volumetric.maxDistance}
                      onChange={(e) => updateVolumetric({ maxDistance: Number(e.target.value) })}
                      className="w-full accent-white cursor-pointer"
                    />
                  </div>
                </div>
              )}
            </section>

            {/* Bigger Scene & Environment */}
            <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span className="flex items-center gap-1.5">
                  <Maximize2 className="w-3 h-3 text-amber-400" />
                  Scene Scale & World
                </span>
                <span className="tabular-nums text-white font-semibold">
                  {roomScale.toFixed(1)}×
                </span>
              </div>

              <div className="grid grid-cols-4 gap-1">
                {[1, 2, 4, 8].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => changeRoomScale(s)}
                    className={`py-1 text-[11px] border cursor-pointer ${
                      Math.abs(roomScale - s) < 0.05
                        ? 'bg-white text-black border-white font-semibold'
                        : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                    }`}
                  >
                    {s}×
                  </button>
                ))}
              </div>

              <input
                type="range"
                min={0.5}
                max={10}
                step={0.25}
                value={roomScale}
                onChange={(e) => changeRoomScale(Number(e.target.value))}
                className="w-full accent-amber-400 cursor-pointer"
              />

              <div className="flex items-center justify-between gap-2 pt-0.5">
                <span className="text-[11px] text-white/75">Room Enclosure</span>
                <button
                  type="button"
                  onClick={() => toggleShowRoom()}
                  className={`px-2 py-0.5 text-[11px] border cursor-pointer ${
                    showRoom
                      ? 'bg-white/15 border-white/40 text-white font-medium'
                      : 'bg-amber-400/20 border-amber-400 text-amber-200 font-semibold'
                  }`}
                >
                  {showRoom ? 'Room Walls' : 'Open World'}
                </button>
              </div>

              <div className="flex flex-col gap-1">
                <div className="flex justify-between text-[11px] text-white/75">
                  <span>Camera Fly Speed</span>
                  <span className="tabular-nums text-white">{flySpeed.toFixed(1)}×</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={5}
                  step={0.1}
                  value={flySpeed}
                  onChange={(e) => {
                    const val = Number(e.target.value);
                    flySpeedRef.current = val;
                    setFlySpeed(val);
                  }}
                  className="w-full accent-white cursor-pointer"
                />
              </div>

              {showRoom && (
                <div className="flex flex-col gap-1.5 pt-2 border-t border-white/10">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] uppercase tracking-wider text-white/70">
                      Studio Customization
                    </span>
                    <button
                      type="button"
                      onClick={resetWalls}
                      title="Restore all studio walls and positions"
                      className="flex items-center gap-1 px-1.5 py-0.5 text-[10px] border border-white/15 hover:border-white/40 text-white/75 cursor-pointer"
                    >
                      <RotateCcw className="w-2.5 h-2.5" />
                      Reset
                    </button>
                  </div>

                  <div className="grid grid-cols-3 gap-1">
                    <button
                      type="button"
                      onClick={addStandaloneWall}
                      className="py-1 px-1 text-[10px] bg-white/10 hover:bg-amber-400 hover:text-black text-white border border-white/20 flex items-center justify-center gap-1 cursor-pointer font-medium"
                    >
                      <Plus className="w-3 h-3" />
                      Wall
                    </button>
                    <button
                      type="button"
                      onClick={() => toggleCursorMode(cursorMode === 'drawWall' ? 'look' : 'drawWall')}
                      className={`py-1 px-1 text-[10px] border flex items-center justify-center gap-1 cursor-pointer font-medium ${
                        cursorMode === 'drawWall'
                          ? 'bg-emerald-400 text-black border-emerald-400'
                          : 'bg-black/40 text-emerald-300 border-emerald-400/40 hover:border-emerald-300'
                      }`}
                    >
                      <PenTool className="w-3 h-3" />
                      {cursorMode === 'drawWall' ? 'Drawing' : 'Draw'}
                    </button>
                    <button
                      type="button"
                      onClick={convertAllStudioSurfaces}
                      title="Convert all remaining studio surfaces into editable, rotatable, carvable walls"
                      className="py-1 px-1 text-[10px] bg-black/40 hover:border-amber-400 text-amber-200 border border-amber-400/35 cursor-pointer"
                    >
                      Convert All
                    </button>
                  </div>

                  {(
                    [
                      { id: 'xMin', label: 'Left X-', bit: 2, min: -0.8, max: walls.xMax - 0.15 },
                      { id: 'xMax', label: 'Right X+', bit: 3, min: walls.xMin + 0.15, max: 2.0 },
                      { id: 'zMin', label: 'Back Z-', bit: 4, min: -0.8, max: walls.zMax - 0.16 },
                      { id: 'zMax', label: 'Front Z+', bit: 5, min: walls.zMin + 0.16, max: 2.0 },
                      { id: 'interiorZ', label: 'Arch Z', bit: 6, min: walls.zMin + 0.08, max: walls.zMax - 0.08 },
                      { id: 'yMin', label: 'Floor Y-', bit: 0, min: -0.5, max: walls.yMax - 0.12 },
                      { id: 'yMax', label: 'Ceil Y+', bit: 1, min: walls.yMin + 0.12, max: 1.5 },
                    ] as { id: RoomWallId; label: string; bit: number; min: number; max: number }[]
                  ).map((wItem) => {
                    const isHidden = (studioMask & (1 << wItem.bit)) !== 0;
                    const isActive = selectedWallId === wItem.id && cursorMode === 'move';
                    return (
                      <div
                        key={wItem.id}
                        className={`flex items-center gap-1 px-1 py-0.5 ${
                          isActive ? 'bg-amber-400/15 border border-amber-400/40' : ''
                        }`}
                      >
                        <button
                          type="button"
                          title={isHidden ? `Restore ${wItem.label}` : `Hide / Remove ${wItem.label}`}
                          onClick={() => updateStudioMask(studioMask ^ (1 << wItem.bit))}
                          className={`p-0.5 border cursor-pointer shrink-0 ${
                            isHidden
                              ? 'border-white/15 text-white/30 bg-black/30'
                              : 'border-emerald-400/40 text-emerald-300 bg-emerald-400/10'
                          }`}
                        >
                          {isHidden ? <EyeOff className="w-3 h-3" /> : <Eye className="w-3 h-3" />}
                        </button>
                        <span
                          className={`w-12 text-[10px] shrink-0 truncate ${
                            isHidden ? 'text-white/35 line-through' : 'text-white/75'
                          }`}
                        >
                          {wItem.label}
                        </span>
                        <input
                          type="range"
                          min={wItem.min}
                          max={wItem.max}
                          step="any"
                          disabled={isHidden}
                          value={walls[wItem.id]}
                          onChange={(e) => {
                            selectedWallIdRef.current = wItem.id;
                            activeTargetKindRef.current = 'wall';
                            setSelectedWallId(wItem.id);
                            updateWall(wItem.id, Number(e.target.value));
                          }}
                          className="flex-1 accent-amber-400 cursor-pointer disabled:opacity-30"
                        />
                        <button
                          type="button"
                          disabled={isHidden}
                          title={`Convert ${wItem.label} into an editable wall mesh to rotate or carve doors/windows`}
                          onClick={() => convertStudioSurface(wItem.id, true)}
                          className="px-1.5 py-0.5 text-[9px] border border-white/20 hover:border-amber-400 text-white/80 hover:text-amber-200 cursor-pointer disabled:opacity-25 shrink-0"
                        >
                          Edit
                        </button>
                      </div>
                    );
                  })}
                  <span className="text-[10px] text-white/45 leading-tight">
                    Toggle eye to remove any studio wall, click Edit to rotate or carve doors/windows, or Draw walls directly inside the room.
                  </span>
                </div>
              )}
            </section>

            {/* Open-World House Builder (Sims-style arbitrary walls & non-box GI) */}
            <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span className="flex items-center gap-1.5">
                  <Home className="w-3.5 h-3.5 text-emerald-400" />
                  House Builder (Open World)
                </span>
                <button
                  type="button"
                  onClick={clearHouseParts}
                  className="px-1.5 py-0.5 text-[10px] border border-white/15 hover:border-red-400/60 text-white/70 hover:text-red-300 cursor-pointer"
                >
                  Clear
                </button>
              </div>

              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: 'pentagon', label: '5-Wall House' },
                    { id: 'lshape', label: 'L-Shape' },
                    { id: 'courtyard', label: 'U-Villa' },
                  ] as { id: HousePresetId; label: string }[]
                ).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => applyHousePreset(p.id)}
                    className="py-1 px-1 text-[10px] bg-white/10 hover:bg-emerald-400 hover:text-black text-white border border-white/20 cursor-pointer font-medium whitespace-nowrap truncate"
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-1">
                <button
                  type="button"
                  onClick={() => toggleCursorMode(cursorMode === 'drawWall' ? 'look' : 'drawWall')}
                  className={`flex-1 flex items-center justify-center gap-1 py-1 text-[11px] border cursor-pointer font-semibold ${
                    cursorMode === 'drawWall'
                      ? 'bg-emerald-400 text-black border-emerald-400'
                      : 'bg-black/40 text-emerald-300 border-emerald-400/40 hover:border-emerald-300'
                  }`}
                >
                  <PenTool className="w-3 h-3" />
                  {cursorMode === 'drawWall' ? 'Drawing Walls (Esc)' : 'Draw Wall Chain'}
                </button>
                <button
                  type="button"
                  onClick={fitRadVolumeToHouse}
                  title="Fit 3D Radiance Probe Volume tightly around the custom house"
                  className="px-2 py-1 text-[10px] bg-black/40 text-cyan-300 border border-cyan-400/40 hover:border-cyan-300 cursor-pointer whitespace-nowrap"
                >
                  Fit GI
                </button>
              </div>

              <div className="grid grid-cols-3 gap-1">
                {(['solid', 'door', 'window'] as WallOpeningType[]).map((op) => (
                  <button
                    key={op}
                    type="button"
                    onClick={() => {
                      wallOpeningRef.current = op;
                      setWallOpening(op);
                    }}
                    className={`py-0.5 text-[10px] uppercase border cursor-pointer ${
                      wallOpening === op
                        ? 'bg-emerald-400/20 text-emerald-200 border-emerald-400 font-semibold'
                        : 'bg-black/40 text-white/70 border-white/15 hover:border-white/40'
                    }`}
                  >
                    {op}
                  </button>
                ))}
              </div>

              <div className="flex flex-col gap-1 text-[10px] text-white/70">
                <div className="flex items-center gap-2">
                  <span className="w-12 shrink-0">Height</span>
                  <input
                    type="range"
                    min={0.35}
                    max={2.0}
                    step={0.02}
                    value={wallHeight}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      wallHeightRef.current = v;
                      setWallHeight(v);
                    }}
                    className="flex-1 accent-emerald-400 cursor-pointer"
                  />
                  <span className="w-10 text-right tabular-nums text-white/80">
                    {(wallHeight * roomScale).toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="w-12 shrink-0">Thick</span>
                  <input
                    type="range"
                    min={0.03}
                    max={0.25}
                    step={0.005}
                    value={wallThick}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      wallThickRef.current = v;
                      setWallThick(v);
                    }}
                    className="flex-1 accent-emerald-400 cursor-pointer"
                  />
                  <span className="w-10 text-right tabular-nums text-white/80">
                    {(wallThick * roomScale).toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5">
                    <span>Snap</span>
                    {[0, 0.1, 0.25].map((sg) => (
                      <button
                        key={sg}
                        type="button"
                        onClick={() => {
                          wallSnapRef.current = sg;
                          setWallSnap(sg);
                        }}
                        className={`px-1.5 py-0.5 text-[9px] border cursor-pointer ${
                          Math.abs(wallSnap - sg) < 1e-4
                            ? 'bg-emerald-400/25 border-emerald-400 text-emerald-200'
                            : 'bg-black/40 border-white/15 text-white/65'
                        }`}
                      >
                        {sg === 0 ? 'Free' : `${sg}`}
                      </button>
                    ))}
                  </div>
                  <label className="flex items-center gap-1 cursor-pointer">
                    <span>Color</span>
                    <input
                      type="color"
                      value={wallColor}
                      onChange={(e) => {
                        wallColorRef.current = e.target.value;
                        setWallColor(e.target.value);
                      }}
                      className="w-5 h-4 bg-transparent border border-white/25 cursor-pointer"
                    />
                  </label>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-1">
                <button
                  type="button"
                  onClick={addHouseGroundYard}
                  className="py-1 text-[10px] bg-black/40 text-white/80 border border-white/15 hover:border-white/40 cursor-pointer"
                >
                  + Ground Yard
                </button>
                <button
                  type="button"
                  onClick={addRoofOverHouse}
                  className="py-1 text-[10px] bg-black/40 text-white/80 border border-white/15 hover:border-white/40 cursor-pointer"
                >
                  + Roof Slab
                </button>
              </div>

              {/* 2D Top-Down Mini Floorplan Preview */}
              {(() => {
                const fps = extractWallFootprints(meshes);
                const S = Math.max(0.25, roomScale);
                let minX = -1.6 * S, maxX = 1.6 * S, minZ = -1.4 * S, maxZ = 1.4 * S;
                for (const fp of fps) {
                  minX = Math.min(minX, fp.p0[0], fp.p1[0]);
                  maxX = Math.max(maxX, fp.p0[0], fp.p1[0]);
                  minZ = Math.min(minZ, fp.p0[1], fp.p1[1]);
                  maxZ = Math.max(maxZ, fp.p0[1], fp.p1[1]);
                }
                const span = Math.max(2.0 * S, maxX - minX, maxZ - minZ) * 1.25;
                const cx = (minX + maxX) * 0.5;
                const cz = (minZ + maxZ) * 0.5;
                const mapX = (x: number) => 50 + ((x - cx) / span) * 86;
                const mapY = (z: number) => 50 + ((z - cz) / span) * 86;
                const camX = mapX(camPlanPose.x);
                const camY = mapY(camPlanPose.z);
                const lookDx = Math.sin(camPlanPose.yaw) * 8;
                const lookDz = Math.cos(camPlanPose.yaw) * 8;
                return (
                  <svg
                    viewBox="0 0 100 100"
                    className="w-full h-28 bg-zinc-950/90 border border-white/10"
                  >
                    <line x1={50} y1={4} x2={50} y2={96} stroke="rgba(255,255,255,0.06)" strokeWidth={0.5} />
                    <line x1={4} y1={50} x2={96} y2={50} stroke="rgba(255,255,255,0.06)" strokeWidth={0.5} />
                    {fps
                      .filter((f) => f.isSlab)
                      .map((f) => (
                        <line
                          key={`fp-s-${f.id}`}
                          x1={mapX(f.p0[0])}
                          y1={mapY(f.p0[1])}
                          x2={mapX(f.p1[0])}
                          y2={mapY(f.p1[1])}
                          stroke="rgba(255,255,255,0.10)"
                          strokeWidth={Math.max(1.5, (f.thickness / span) * 86)}
                        />
                      ))}
                    {fps
                      .filter((f) => !f.isSlab)
                      .map((f) => {
                        const x0 = mapX(f.p0[0]);
                        const y0 = mapY(f.p0[1]);
                        const x1 = mapX(f.p1[0]);
                        const y1 = mapY(f.p1[1]);
                        const lw = Math.max(1.4, (f.thickness / span) * 86);
                        const segLen = Math.hypot(f.p1[0] - f.p0[0], f.p1[1] - f.p0[1]);
                        const op = f.opening ?? 'solid';
                        const hasOp = op !== 'solid' && segLen >= f.thickness * 2.4;
                        let frac = 0;
                        if (hasOp) {
                          const hx = segLen * 0.5;
                          const hy = f.height * 0.5;
                          const hz = f.thickness * 0.5;
                          const rawHalfW =
                            op === 'door'
                              ? Math.min(hx * 0.54, Math.max(hx * 0.2, hy * 0.48))
                              : Math.min(hx * 0.56, Math.max(hx * 0.24, hy * 0.62));
                          const ox = Math.min(rawHalfW, hx - Math.max(0.02 * hy, hz * 0.55));
                          if (ox > 0.02 * hx) frac = ox / hx;
                        }
                        const t0 = 0.5 - frac * 0.5;
                        const t1 = 0.5 + frac * 0.5;
                        const ox0 = x0 + (x1 - x0) * t0;
                        const oy0 = y0 + (y1 - y0) * t0;
                        const ox1 = x0 + (x1 - x0) * t1;
                        const oy1 = y0 + (y1 - y0) * t1;
                        return (
                          <g key={`fp-w-${f.id}`}>
                            <line
                              x1={x0}
                              y1={y0}
                              x2={x1}
                              y2={y1}
                              stroke={f.id === selectedMeshId ? '#fbbf24' : f.color}
                              strokeWidth={lw}
                              strokeLinecap="round"
                            />
                            {frac > 0 && (
                              <>
                                <line
                                  x1={ox0}
                                  y1={oy0}
                                  x2={ox1}
                                  y2={oy1}
                                  stroke="#09090b"
                                  strokeWidth={lw + 0.8}
                                />
                                {op === 'window' && (
                                  <line
                                    x1={ox0}
                                    y1={oy0}
                                    x2={ox1}
                                    y2={oy1}
                                    stroke="#38bdf8"
                                    strokeWidth={Math.max(0.9, lw * 0.45)}
                                  />
                                )}
                              </>
                            )}
                          </g>
                        );
                      })}
                    {wallChainStart && wallPreviewPt && (
                      <line
                        x1={mapX(wallChainStart[0])}
                        y1={mapY(wallChainStart[1])}
                        x2={mapX(wallPreviewPt[0])}
                        y2={mapY(wallPreviewPt[1])}
                        stroke="#34d399"
                        strokeWidth={1.6}
                        strokeDasharray="2 1.5"
                      />
                    )}
                    <line
                      x1={camX}
                      y1={camY}
                      x2={camX + lookDx}
                      y2={camY + lookDz}
                      stroke="#38bdf8"
                      strokeWidth={1.2}
                    />
                    <circle cx={camX} cy={camY} r={2} fill="#38bdf8" />
                  </svg>
                );
              })()}
            </section>

            {/* Cursor Drag Axis */}
            {cursorMode === 'move' && (
              <section className="border border-white/10 bg-white/[0.03] p-2.5 flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                  <span>Cursor Drag Plane</span>
                  <span className="text-[10px] text-white/50">Wheel: Depth</span>
                </div>
                <div className="grid grid-cols-4 gap-1">
                  {(['view', 'x', 'y', 'z'] as DragAxis[]).map((ax) => (
                    <button
                      key={ax}
                      type="button"
                      onClick={() => {
                        dragAxisRef.current = ax;
                        setDragAxis(ax);
                      }}
                      className={`py-1 text-[11px] uppercase border cursor-pointer ${
                        dragAxis === ax
                          ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                          : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                      }`}
                    >
                      {ax === 'view' ? 'View' : ax}
                    </button>
                  ))}
                </div>
              </section>
            )}

            {/* Lights Section (Spot, Point, Directional, Rect, Torus, Tube) */}
            <section className="flex flex-col gap-1.5 border-t border-white/10 pt-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span className="flex items-center gap-1.5">
                  <Sun className="w-3.5 h-3.5 text-amber-400" />
                  Lights ({lights.length})
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { type: 'spot', label: 'Spot' },
                    { type: 'point', label: 'Point' },
                    { type: 'directional', label: 'Dir' },
                    { type: 'rect', label: 'Rect' },
                    { type: 'torus', label: 'Torus' },
                    { type: 'tube', label: 'Tube' },
                  ] as { type: LightType; label: string }[]
                ).map((item) => (
                  <button
                    key={item.type}
                    type="button"
                    onClick={() => addLight(item.type)}
                    className="flex items-center justify-center gap-0.5 bg-white/10 hover:bg-amber-400 hover:text-black text-white border border-white/25 px-1.5 py-0.5 text-[10px] font-medium cursor-pointer"
                  >
                    <Plus className="w-2.5 h-2.5" />
                    {item.label}
                  </button>
                ))}
              </div>

              {lights.length > 0 && (
                <div className="flex flex-col gap-1 max-h-32 overflow-y-auto">
                  {lights.map((lt) => {
                    const selected = lt.id === selectedLightId;
                    const typeTag =
                      lt.type === 'spot'
                        ? 'SPOT'
                        : lt.type === 'point'
                          ? 'PT'
                          : lt.type === 'directional'
                            ? 'DIR'
                            : lt.type === 'rect'
                              ? 'RECT'
                              : lt.type === 'torus'
                                ? 'RING'
                                : 'TUBE';
                    const metric =
                      lt.type === 'spot'
                        ? `${Math.round(lt.outerAngleDeg)}° · ${lt.intensity.toFixed(1)}`
                        : lt.type === 'directional'
                          ? `${lt.intensity.toFixed(1)}`
                          : `R${lt.range.toFixed(1)} · ${lt.intensity.toFixed(1)}`;
                    return (
                      <div
                        key={lt.id}
                        onClick={() => {
                          selectedLightIdRef.current = lt.id;
                          activeTargetKindRef.current = 'light';
                          setSelectedLightId(lt.id);
                        }}
                        className={`px-2 py-1 border flex items-center justify-between gap-2 cursor-pointer ${
                          selected
                            ? 'bg-white/15 border-amber-400/80 text-white'
                            : 'bg-black/35 border-white/10 text-white/80 hover:border-white/30'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span
                            className="w-2.5 h-2.5 shrink-0 border border-white/30"
                            style={{ backgroundColor: lt.color, opacity: lt.enabled ? 1 : 0.3 }}
                          />
                          <span className="px-1 bg-white/10 text-[9px] text-white/75 border border-white/15 shrink-0">
                            {typeTag}
                          </span>
                          <span className="truncate font-medium">{lt.name}</span>
                          <span className="text-[10px] text-white/45 shrink-0 tabular-nums">
                            {metric}
                          </span>
                        </div>
                        <button
                          type="button"
                          title={lt.enabled ? 'Disable light' : 'Enable light'}
                          onClick={(e) => {
                            e.stopPropagation();
                            updateLight(lt.id, { enabled: !lt.enabled }, true);
                          }}
                          className={`p-0.5 border cursor-pointer ${
                            lt.enabled
                              ? 'border-amber-400/40 text-amber-300'
                              : 'border-white/15 text-white/35'
                          }`}
                        >
                          <Power className="w-3 h-3" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

              {selectedLight && (
                <div className="border border-white/15 bg-white/[0.04] p-2.5 flex flex-col gap-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-white truncate flex items-center gap-1.5">
                      {selectedLight.type === 'point' ? (
                        <Lightbulb className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : selectedLight.type === 'directional' ? (
                        <Sun className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : selectedLight.type === 'rect' ? (
                        <Square className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : selectedLight.type === 'torus' ? (
                        <Circle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : selectedLight.type === 'tube' ? (
                        <Minus className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      ) : (
                        <Crosshair className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                      )}
                      {selectedLight.name}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        title={selectedLight.enabled ? 'Turn off' : 'Turn on'}
                        onClick={() =>
                          updateLight(
                            selectedLight.id,
                            { enabled: !selectedLight.enabled },
                            true,
                          )
                        }
                        className={`p-1 border cursor-pointer ${
                          selectedLight.enabled
                            ? 'border-amber-400/50 text-amber-300'
                            : 'border-white/15 text-white/40'
                        }`}
                      >
                        <Power className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        title="Delete light"
                        onClick={() => deleteLight(selectedLight.id)}
                        className="p-1 border border-red-400/30 hover:border-red-400 text-red-300 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Quick Aim / Placement Actions */}
                  <div
                    className={`grid gap-1 ${
                      selectedLight.type === 'point' ? 'grid-cols-1' : 'grid-cols-2'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => aimLightFromCamera(selectedLight.id)}
                      className="py-1 px-1.5 border border-white/20 bg-black/40 hover:border-amber-400 text-white/85 flex items-center justify-center gap-1 text-[11px] cursor-pointer"
                    >
                      <Crosshair className="w-3 h-3 text-amber-400" />
                      {selectedLight.type === 'point'
                        ? 'Place at Camera'
                        : selectedLight.type === 'directional'
                          ? 'Dir from Cam'
                          : 'From Cam'}
                    </button>
                    {selectedLight.type !== 'point' && (
                      <button
                        type="button"
                        disabled={!selectedMesh}
                        onClick={() => aimLightAtSelectedMesh(selectedLight.id)}
                        className="py-1 px-1.5 border border-white/20 bg-black/40 hover:border-amber-400 text-white/85 disabled:opacity-40 flex items-center justify-center gap-1 text-[11px] cursor-pointer"
                      >
                        <Box className="w-3 h-3 text-amber-400" />
                        Aim at Mesh
                      </button>
                    )}
                  </div>

                  {/* Color */}
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-white/75">Color</span>
                    <label className="flex items-center gap-2 cursor-pointer">
                      <span className="text-[11px] text-white/60 uppercase">
                        {selectedLight.color}
                      </span>
                      <input
                        type="color"
                        value={selectedLight.color}
                        onChange={(e) =>
                          updateLight(selectedLight.id, { color: e.target.value }, true)
                        }
                        className="w-7 h-5 bg-transparent border border-white/25 cursor-pointer"
                      />
                    </label>
                  </div>

                  {/* Intensity */}
                  <div className="flex flex-col gap-0.5">
                    <div className="flex justify-between text-[11px] text-white/75">
                      <span>Intensity</span>
                      <span className="tabular-nums">{selectedLight.intensity.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.1}
                      max={
                        selectedLight.type === 'directional'
                          ? 15
                          : Math.max(20, 20 * roomScale)
                      }
                      step={0.1}
                      value={selectedLight.intensity}
                      onChange={(e) =>
                        updateLight(
                          selectedLight.id,
                          { intensity: Number(e.target.value) },
                          true,
                        )
                      }
                      className="w-full accent-amber-400 cursor-pointer"
                    />
                  </div>

                  {/* Cone Angles (Spot only) */}
                  {selectedLight.type === 'spot' && (
                    <div className="flex flex-col gap-1">
                      <div className="flex justify-between text-[11px] text-white/75">
                        <span>Inner / Outer Cone</span>
                        <span className="tabular-nums">
                          {Math.round(selectedLight.innerAngleDeg)}° /{' '}
                          {Math.round(selectedLight.outerAngleDeg)}°
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5">
                        <input
                          type="range"
                          min={1}
                          max={80}
                          step={1}
                          value={selectedLight.innerAngleDeg}
                          onChange={(e) => {
                            const inner = Number(e.target.value);
                            updateLight(
                              selectedLight.id,
                              {
                                innerAngleDeg: inner,
                                outerAngleDeg: Math.max(inner + 1, selectedLight.outerAngleDeg),
                              },
                              true,
                            );
                          }}
                          className="w-full accent-white cursor-pointer"
                        />
                        <input
                          type="range"
                          min={2}
                          max={89}
                          step={1}
                          value={selectedLight.outerAngleDeg}
                          onChange={(e) => {
                            const outer = Number(e.target.value);
                            updateLight(
                              selectedLight.id,
                              {
                                outerAngleDeg: outer,
                                innerAngleDeg: Math.min(selectedLight.innerAngleDeg, outer - 1),
                              },
                              true,
                            );
                          }}
                          className="w-full accent-white cursor-pointer"
                        />
                      </div>
                    </div>
                  )}

                  {(selectedLight.type === 'spot' || selectedLight.type === 'rect') && (
                    <div className="flex flex-col gap-1.5 pt-1 border-t border-white/10">
                      <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-white/65">
                        <span>
                          {selectedLight.type === 'rect'
                            ? 'Emissive Texture (Panel)'
                            : 'Projector Map (Gobo)'}
                        </span>
                        <span className="text-amber-300 truncate max-w-[120px]">
                          {(selectedLight.projectorTexId ?? -1) >= 1
                            ? selectedLight.projectorName ||
                              PROJECTOR_PRESETS.find((p) => p.layer === selectedLight.projectorTexId)?.label ||
                              `Layer #${selectedLight.projectorTexId}`
                            : 'None'}
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-1">
                        <button
                          type="button"
                          onClick={() =>
                            updateLight(
                              selectedLight.id,
                              { projectorTexId: -1, projectorName: undefined },
                              true,
                            )
                          }
                          className={`py-1 px-1.5 text-[10px] border cursor-pointer ${
                            (selectedLight.projectorTexId ?? -1) < 1
                              ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                              : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                          }`}
                        >
                          {selectedLight.type === 'rect'
                            ? 'None (Plain Panel)'
                            : 'None (Plain Cone)'}
                        </button>
                        {PROJECTOR_PRESETS.map((p) => (
                          <button
                            key={p.id}
                            type="button"
                            onClick={() =>
                              updateLight(
                                selectedLight.id,
                                { projectorTexId: p.layer, projectorName: p.label },
                                true,
                              )
                            }
                            className={`py-1 px-1.5 text-[10px] border cursor-pointer truncate ${
                              selectedLight.projectorTexId === p.layer
                                ? 'bg-amber-400 text-black border-amber-400 font-semibold'
                                : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                            }`}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          goboTargetLightIdRef.current = selectedLight.id;
                          goboInputRef.current?.click();
                        }}
                        className="w-full py-1 px-2 text-[10px] border border-amber-400/35 bg-amber-400/10 hover:bg-amber-400/20 text-amber-200 flex items-center justify-center gap-1.5 cursor-pointer"
                      >
                        <Upload className="w-3 h-3" />
                        {selectedLight.type === 'rect'
                          ? 'Upload Texture Image'
                          : 'Upload Gobo Image'}
                      </button>
                    </div>
                  )}

                  {/* Range (All positional lights) */}
                  {selectedLight.type !== 'directional' && (
                    <div className="flex flex-col gap-0.5">
                      <div className="flex justify-between text-[11px] text-white/75">
                        <span>Range</span>
                        <span className="tabular-nums">{selectedLight.range.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min={0.3}
                        max={Math.max(6, 6 * roomScale)}
                        step={0.05}
                        value={selectedLight.range}
                        onChange={(e) =>
                          updateLight(selectedLight.id, { range: Number(e.target.value) }, true)
                        }
                        className="w-full accent-white cursor-pointer"
                      />
                    </div>
                  )}

                  {/* Shape & Fixture Geometry */}
                  {selectedLight.type === 'rect' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      <div className="flex items-center gap-2">
                        <span className="w-12 text-white/60">Width</span>
                        <input
                          type="range"
                          min={0.05 * roomScale}
                          max={1.5 * roomScale}
                          step="any"
                          value={selectedLight.width}
                          onChange={(e) =>
                            updateLight(selectedLight.id, { width: Number(e.target.value) }, true)
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.width.toFixed(2)}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="w-12 text-white/60">Height</span>
                        <input
                          type="range"
                          min={0.05 * roomScale}
                          max={1.5 * roomScale}
                          step="any"
                          value={selectedLight.height}
                          onChange={(e) =>
                            updateLight(selectedLight.id, { height: Number(e.target.value) }, true)
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.height.toFixed(2)}
                        </span>
                      </div>
                      <label className="flex items-center gap-2 pt-0.5 cursor-pointer text-[11px] text-white/85">
                        <input
                          type="checkbox"
                          checked={selectedLight.twoSided}
                          onChange={(e) =>
                            updateLight(selectedLight.id, { twoSided: e.target.checked }, true)
                          }
                          className="accent-amber-400 cursor-pointer"
                        />
                        <span>Two-Sided Emission</span>
                      </label>
                    </div>
                  )}

                  {selectedLight.type === 'torus' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      <div className="flex items-center gap-2">
                        <span className="w-16 text-white/60">Ring Radius</span>
                        <input
                          type="range"
                          min={0.04 * roomScale}
                          max={0.8 * roomScale}
                          step="any"
                          value={selectedLight.radius}
                          onChange={(e) =>
                            updateLight(selectedLight.id, { radius: Number(e.target.value) }, true)
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.radius.toFixed(2)}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="w-16 text-white/60">Tube Radius</span>
                        <input
                          type="range"
                          min={0.006 * roomScale}
                          max={0.12 * roomScale}
                          step="any"
                          value={selectedLight.tubeRadius}
                          onChange={(e) =>
                            updateLight(
                              selectedLight.id,
                              { tubeRadius: Number(e.target.value) },
                              true,
                            )
                          }
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.tubeRadius.toFixed(3)}
                        </span>
                      </div>
                    </div>
                  )}

                  {selectedLight.type === 'tube' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      <div className="flex items-center gap-2">
                        <span className="w-16 text-white/60">Length</span>
                        <input
                          type="range"
                          min={0.06 * roomScale}
                          max={1.5 * roomScale}
                          step="any"
                          value={selectedLight.width}
                          onChange={(e) =>
                            updateLight(selectedLight.id, { width: Number(e.target.value) }, true)
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.width.toFixed(2)}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="w-16 text-white/60">Tube Radius</span>
                        <input
                          type="range"
                          min={0.006 * roomScale}
                          max={0.12 * roomScale}
                          step="any"
                          value={selectedLight.tubeRadius}
                          onChange={(e) =>
                            updateLight(
                              selectedLight.id,
                              { tubeRadius: Number(e.target.value) },
                              true,
                            )
                          }
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.tubeRadius.toFixed(3)}
                        </span>
                      </div>
                    </div>
                  )}

                  {(selectedLight.type === 'point' || selectedLight.type === 'spot') &&
                    selectedLight.showFixture && (
                      <div className="flex items-center gap-2 pt-1 border-t border-white/10">
                        <span className="w-16 text-white/60">Orb Radius</span>
                        <input
                          type="range"
                          min={0.008 * roomScale}
                          max={0.15 * roomScale}
                          step="any"
                          value={selectedLight.tubeRadius}
                          onChange={(e) =>
                            updateLight(
                              selectedLight.id,
                              { tubeRadius: Number(e.target.value) },
                              true,
                            )
                          }
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedLight.tubeRadius.toFixed(3)}
                        </span>
                      </div>
                    )}

                  {/* Direction Yaw & Pitch (Spot & Directional) */}
                  {selectedLight.type !== 'point' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      <div className="flex items-center gap-2">
                        <span className="w-8 text-white/60">Yaw</span>
                        <input
                          type="range"
                          min={-Math.PI}
                          max={Math.PI}
                          step="any"
                          value={selectedLight.yaw}
                          onChange={(e) =>
                            updateLight(
                              selectedLight.id,
                              { yaw: Number(e.target.value) },
                              true,
                            )
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {Math.round((selectedLight.yaw * 180) / Math.PI)}°
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="w-8 text-white/60">Pitch</span>
                        <input
                          type="range"
                          min={-Math.PI / 2 + 0.01}
                          max={Math.PI / 2 - 0.01}
                          step="any"
                          value={selectedLight.pitch}
                          onChange={(e) =>
                            updateLight(
                              selectedLight.id,
                              { pitch: Number(e.target.value) },
                              true,
                            )
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {Math.round((selectedLight.pitch * 180) / Math.PI)}°
                        </span>
                      </div>
                    </div>
                  )}

                  {/* Position X, Y, Z (Spot & Point) */}
                  {selectedLight.type !== 'directional' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      {(['X', 'Y', 'Z'] as const).map((axisLabel, idx) => {
                        const S = Math.max(0.25, roomScale);
                        const wMin = idx === 0 ? walls.xMin : idx === 1 ? walls.yMin : walls.zMin;
                        const wMax = idx === 0 ? walls.xMax : idx === 1 ? walls.yMax : walls.zMax;
                        const rMin = radVolume.origin[idx] - radVolume.size[idx] * 0.5;
                        const rMax = radVolume.origin[idx] + radVolume.size[idx] * 0.5;
                        const min = Math.min((wMin - 2.0) * S, rMin - 0.5 * S, -3 * S);
                        const max = Math.max((wMax + 2.0) * S, rMax + 0.5 * S, 4 * S);
                        return (
                          <div key={axisLabel} className="flex items-center gap-2">
                            <span className="w-3 text-white/60">{axisLabel}</span>
                            <input
                              type="range"
                              min={min}
                              max={max}
                              step="any"
                              value={selectedLight.pos[idx]}
                              onChange={(e) => {
                                const nextPos: Vec3 = [...selectedLight.pos] as Vec3;
                                nextPos[idx] = Number(e.target.value);
                                updateLight(selectedLight.id, { pos: nextPos }, true);
                              }}
                              className="flex-1 accent-white cursor-pointer"
                            />
                            <span className="w-10 text-right tabular-nums text-white/75">
                              {selectedLight.pos[idx].toFixed(2)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {selectedLight.type !== 'directional' && (
                    <label className="flex items-center gap-2 pt-0.5 cursor-pointer text-[11px] text-white/85">
                      <input
                        type="checkbox"
                        checked={selectedLight.showFixture}
                        onChange={(e) =>
                          updateLight(selectedLight.id, { showFixture: e.target.checked }, false)
                        }
                        className="accent-amber-400 cursor-pointer"
                      />
                      <span>Show Light Fixture</span>
                    </label>
                  )}

                  <label className="flex items-start gap-2 pt-0.5 cursor-pointer text-[11px] text-white/85">
                    <input
                      type="checkbox"
                      checked={selectedLight.castShadows}
                      onChange={(e) =>
                        updateLight(
                          selectedLight.id,
                          { castShadows: e.target.checked },
                          true,
                        )
                      }
                      className="mt-0.5 accent-amber-400 cursor-pointer"
                    />
                    <div className="flex flex-col">
                      <span>Cast Shadows</span>
                      {selectedLight.type === 'directional' && showRoom && selectedLight.castShadows && (
                        <span className="text-[10px] text-white/45 leading-tight">
                          Room walls block outer rays unless entering openings
                        </span>
                      )}
                    </div>
                  </label>
                </div>
              )}
            </section>

            {/* Scene Meshes List */}
            <section className="flex flex-col gap-1.5 border-t border-white/10 pt-2">
              <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/70">
                <span>Meshes ({meshes.length})</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={addSkinnedRig}
                    title="Add animated procedural skinned rig"
                    className="flex items-center gap-0.5 bg-white/10 hover:bg-amber-400 hover:text-black text-white border border-white/25 px-1.5 py-0.5 text-[10px] font-medium cursor-pointer"
                  >
                    <Plus className="w-2.5 h-2.5" />
                    Skinned
                  </button>
                  <button
                    type="button"
                    onClick={addStandaloneWall}
                    className="flex items-center gap-0.5 bg-white/10 hover:bg-amber-400 hover:text-black text-white border border-white/25 px-1.5 py-0.5 text-[10px] font-medium cursor-pointer"
                  >
                    <Plus className="w-2.5 h-2.5" />
                    Wall
                  </button>
                </div>
              </div>

              <div className="flex flex-col gap-1 max-h-40 overflow-y-auto">
                {meshes.map((m) => {
                  const selected = m.id === selectedMeshId;
                  return (
                    <div
                      key={m.id}
                      onClick={() => {
                        selectedMeshIdRef.current = m.id;
                        activeTargetKindRef.current = 'mesh';
                        setSelectedMeshId(m.id);
                      }}
                      className={`px-2 py-1.5 border flex items-center justify-between gap-2 cursor-pointer ${
                        selected
                          ? 'bg-white/15 border-amber-400/80 text-white'
                          : 'bg-black/35 border-white/10 text-white/80 hover:border-white/30'
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <span
                          className="w-2.5 h-2.5 shrink-0 border border-white/30"
                          style={{ backgroundColor: m.color }}
                        />
                        <span className="truncate font-medium">{m.name}</span>
                        {hasTriangleBvh(m) && (
                          <span className="text-[10px] text-white/45 shrink-0">
                            {m.triangleCount}t
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        {m.bvhData?.skinnedSource && (
                          <span className="px-1 py-0.2 bg-emerald-400/20 text-emerald-300 text-[9px] border border-emerald-400/40">
                            SKIN
                          </span>
                        )}
                        {!m.bvhData?.skinnedSource && m.kind === 'gltf' && (
                          <span className="px-1 py-0.2 bg-violet-400/20 text-violet-300 text-[9px] border border-violet-400/40">
                            GLTF
                          </span>
                        )}
                        {m.emissive && (
                          <span className="px-1 py-0.2 bg-amber-400/20 text-amber-300 text-[9px] border border-amber-400/40">
                            EMIT
                          </span>
                        )}
                        {m.mirror && !m.emissive && (
                          <span className="px-1 py-0.2 bg-sky-400/20 text-sky-300 text-[9px] border border-sky-400/40">
                            MIR
                          </span>
                        )}
                        {!m.emissive && !m.mirror && m.metallic >= 0.5 && (
                          <span className="px-1 py-0.2 bg-zinc-400/20 text-zinc-200 text-[9px] border border-zinc-400/40">
                            MTL
                          </span>
                        )}
                        {m.excludeFromRadiance && (
                          <span className="px-1 py-0.2 bg-zinc-700/60 text-zinc-300 text-[9px] border border-white/20">
                            EXCL
                          </span>
                        )}
                        {!m.visible && <EyeOff className="w-3 h-3 text-white/40" />}
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>

            {/* Selected Mesh Inspector */}
            {selectedMesh && (
              <section className="border border-white/15 bg-white/[0.04] p-2.5 flex flex-col gap-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-white truncate flex items-center gap-1.5">
                    {selectedMesh.bvhData?.skinnedSource ? (
                      <User className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    ) : (
                      <Box className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                    )}
                    {selectedMesh.name}
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      title={selectedMesh.visible ? 'Hide mesh' : 'Show mesh'}
                      onClick={() =>
                        updateMesh(
                          selectedMesh.id,
                          { visible: !selectedMesh.visible },
                          !selectedMesh.excludeFromRadiance,
                        )
                      }
                      className="p-1 border border-white/15 hover:border-white/40 text-white/80 cursor-pointer"
                    >
                      {selectedMesh.visible ? (
                        <Eye className="w-3.5 h-3.5" />
                      ) : (
                        <EyeOff className="w-3.5 h-3.5 text-white/40" />
                      )}
                    </button>
                    {selectedMesh.kind !== 'sphere' && selectedMesh.kind !== 'box' ? (
                      <button
                        type="button"
                        title="Delete mesh"
                        onClick={() => deleteMesh(selectedMesh.id)}
                        className="p-1 border border-red-400/30 hover:border-red-400 text-red-300 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    ) : (
                      <button
                        type="button"
                        title="Reset to default"
                        onClick={() => resetBuiltinMesh(selectedMesh.id)}
                        className="p-1 border border-white/15 hover:border-white/40 text-white/80 cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {/* Color Picker */}
                <div className="flex items-center justify-between gap-2">
                  <span className="text-white/75">Base Color</span>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <span className="text-[11px] text-white/60 uppercase">
                      {selectedMesh.color}
                    </span>
                    <input
                      type="color"
                      value={selectedMesh.color}
                      onChange={(e) =>
                        updateMesh(
                          selectedMesh.id,
                          { color: e.target.value },
                          !selectedMesh.excludeFromRadiance,
                        )
                      }
                      className="w-7 h-5 bg-transparent border border-white/25 cursor-pointer"
                    />
                  </label>
                </div>

                {/* PBR Material Presets & Surface Controls */}
                <div className="flex flex-col gap-1.5 pt-1 border-t border-white/10">
                  <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-white/65">
                    <span>PBR Surface</span>
                    {(selectedMesh.albedoTexId >= 0 ||
                      selectedMesh.mrTexId >= 0 ||
                      selectedMesh.normalTexId >= 0 ||
                      selectedMesh.emissiveTexId >= 0) && (
                      <span className="text-emerald-300">
                        {[
                          selectedMesh.albedoTexId >= 0 ? 'Alb' : '',
                          selectedMesh.mrTexId >= 0 ? 'M/R' : '',
                          selectedMesh.normalTexId >= 0 ? 'Nrm' : '',
                          selectedMesh.emissiveTexId >= 0 ? 'Emi' : '',
                        ]
                          .filter(Boolean)
                          .join('·')}
                      </span>
                    )}
                  </div>

                  <div className="grid grid-cols-4 gap-1">
                    {(
                      [
                        {
                          label: 'Diffuse',
                          active: !selectedMesh.emissive && !selectedMesh.mirror && selectedMesh.metallic < 0.2 && selectedMesh.roughness >= 0.6,
                          patch: { emissive: false, mirror: false, metallic: 0.0, roughness: 0.85, clearcoat: 0.0 },
                        },
                        {
                          label: 'Plastic',
                          active: !selectedMesh.emissive && !selectedMesh.mirror && selectedMesh.metallic < 0.2 && selectedMesh.roughness < 0.6,
                          patch: { emissive: false, mirror: false, metallic: 0.0, roughness: 0.25, clearcoat: 0.3 },
                        },
                        {
                          label: 'Metal',
                          active: !selectedMesh.emissive && !selectedMesh.mirror && selectedMesh.metallic >= 0.5,
                          patch: { emissive: false, mirror: false, metallic: 0.95, roughness: 0.22, clearcoat: 0.0 },
                        },
                        {
                          label: 'Mirror',
                          active: !selectedMesh.emissive && selectedMesh.mirror,
                          patch: { emissive: false, mirror: true, metallic: 1.0, roughness: 0.04, clearcoat: 0.0 },
                        },
                      ] as const
                    ).map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          updateMesh(
                            selectedMesh.id,
                            { ...preset.patch },
                            !selectedMesh.excludeFromRadiance,
                          )
                        }
                        className={`py-1 text-[10px] border cursor-pointer ${
                          preset.active
                            ? 'bg-white text-black border-white font-semibold'
                            : 'bg-black/40 text-white/80 border-white/15 hover:border-white/40'
                        }`}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        updateMesh(
                          selectedMesh.id,
                          {
                            emissive: !selectedMesh.emissive,
                            mirror: !selectedMesh.emissive ? false : selectedMesh.mirror,
                          },
                          !selectedMesh.excludeFromRadiance,
                        )
                      }
                      className={`py-1 px-2 border flex items-center justify-center gap-1.5 cursor-pointer ${
                        selectedMesh.emissive
                          ? 'bg-amber-400/25 border-amber-400 text-amber-200 font-semibold'
                          : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                      }`}
                    >
                      <Flame className="w-3.5 h-3.5" />
                      Emissive
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        updateMesh(
                          selectedMesh.id,
                          {
                            mirror: !selectedMesh.mirror,
                            emissive: !selectedMesh.mirror ? false : selectedMesh.emissive,
                            metallic: !selectedMesh.mirror ? 1.0 : selectedMesh.metallic,
                            roughness: !selectedMesh.mirror ? 0.04 : selectedMesh.roughness,
                          },
                          !selectedMesh.excludeFromRadiance,
                        )
                      }
                      className={`py-1 px-2 border flex items-center justify-center gap-1.5 cursor-pointer ${
                        selectedMesh.mirror && !selectedMesh.emissive
                          ? 'bg-sky-400/25 border-sky-400 text-sky-200 font-semibold'
                          : 'bg-black/40 border-white/15 text-white/75 hover:border-white/40'
                      }`}
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      Mirror
                    </button>
                  </div>

                  {!selectedMesh.emissive && (
                    <div className="flex flex-col gap-1 pt-0.5">
                      <div className="flex items-center gap-2">
                        <span className="w-16 text-[10px] text-white/65">Metallic</span>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.01}
                          value={selectedMesh.metallic}
                          onChange={(e) =>
                            updateMesh(
                              selectedMesh.id,
                              { metallic: Number(e.target.value), mirror: false },
                              !selectedMesh.excludeFromRadiance,
                            )
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                          {selectedMesh.metallic.toFixed(2)}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="w-16 text-[10px] text-white/65">Roughness</span>
                        <input
                          type="range"
                          min={0.04}
                          max={1}
                          step={0.01}
                          value={selectedMesh.roughness}
                          onChange={(e) =>
                            updateMesh(
                              selectedMesh.id,
                              { roughness: Number(e.target.value), mirror: false },
                              !selectedMesh.excludeFromRadiance,
                            )
                          }
                          className="flex-1 accent-amber-400 cursor-pointer"
                        />
                        <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                          {selectedMesh.roughness.toFixed(2)}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="w-16 text-[10px] text-white/65">Clearcoat</span>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.01}
                          value={selectedMesh.clearcoat}
                          onChange={(e) =>
                            updateMesh(
                              selectedMesh.id,
                              { clearcoat: Number(e.target.value) },
                              !selectedMesh.excludeFromRadiance,
                            )
                          }
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                          {selectedMesh.clearcoat.toFixed(2)}
                        </span>
                      </div>
                    </div>
                  )}

                  {selectedMesh.emissive && (
                    <div className="flex flex-col gap-1">
                      <div className="flex justify-between text-[11px] text-white/75">
                        <span>Emissive Power</span>
                        <span className="tabular-nums">
                          {selectedMesh.emissiveIntensity.toFixed(1)}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={15}
                        step={0.25}
                        value={selectedMesh.emissiveIntensity}
                        onChange={(e) =>
                          updateMesh(
                            selectedMesh.id,
                            { emissiveIntensity: Number(e.target.value) },
                            !selectedMesh.excludeFromRadiance,
                          )
                        }
                        className="w-full accent-amber-400 cursor-pointer"
                      />
                    </div>
                  )}
                </div>

                {/* Skeletal Skinning & Animation Inspector */}
                {selectedMesh.bvhData?.skinnedSource && (
                  <div className="flex flex-col gap-1.5 pt-1.5 border-t border-white/10">
                    <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-emerald-300">
                      <span>Skinned Skeleton</span>
                      <span className="text-white/60">
                        {selectedMesh.bvhData.skinnedSource.jointNodeIndices.length} joints ·{' '}
                        {selectedMesh.bvhData.skinnedSource.vertexCount}v
                      </span>
                    </div>

                    <label className="flex items-start gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(selectedMesh.capsuleShadows)}
                        onChange={(e) =>
                          updateMesh(
                            selectedMesh.id,
                            { capsuleShadows: e.target.checked },
                            !selectedMesh.excludeFromRadiance,
                          )
                        }
                        className="mt-0.5 accent-emerald-400 cursor-pointer"
                      />
                      <div className="flex flex-col">
                        <span className="text-white/90 font-medium">Capsule Shadows</span>
                        <span className="text-[10px] text-white/50 leading-tight">
                          Soft bone-capsule direct shadows &amp; grounding occlusion (
                          {selectedMesh.bvhData.skinnedSource.capsules?.length ?? 0} capsules)
                        </span>
                      </div>
                    </label>

                    {selectedMesh.capsuleShadows && (
                      <div className="flex items-center gap-2">
                        <span className="w-14 text-[10px] text-white/65">Softness</span>
                        <input
                          type="range"
                          min={0.25}
                          max={2.5}
                          step={0.05}
                          value={selectedMesh.capsuleShadowSoftness ?? 1.0}
                          onChange={(e) =>
                            updateMesh(
                              selectedMesh.id,
                              { capsuleShadowSoftness: Number(e.target.value) },
                              false,
                            )
                          }
                          className="flex-1 accent-emerald-400 cursor-pointer"
                        />
                        <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                          {(selectedMesh.capsuleShadowSoftness ?? 1.0).toFixed(2)}×
                        </span>
                      </div>
                    )}

                    {selectedMesh.bvhData.skinnedSource.animations.length > 0 && (
                      <>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() =>
                              updateMesh(
                                selectedMesh.id,
                                { animPlaying: !selectedMesh.animPlaying },
                                false,
                              )
                            }
                            className={`px-2 py-1 border flex items-center gap-1 cursor-pointer ${
                              selectedMesh.animPlaying
                                ? 'bg-emerald-400/20 border-emerald-400 text-emerald-200 font-semibold'
                                : 'bg-black/40 border-white/20 text-white/80'
                            }`}
                          >
                            {selectedMesh.animPlaying ? (
                              <Pause className="w-3 h-3" />
                            ) : (
                              <Play className="w-3 h-3" />
                            )}
                            {selectedMesh.animPlaying ? 'Playing' : 'Paused'}
                          </button>

                          <select
                            value={selectedMesh.animClipIndex ?? 0}
                            onChange={(e) => {
                              skinRefitDirtyIdsRef.current.add(selectedMesh.id);
                              updateMesh(
                                selectedMesh.id,
                                {
                                  animClipIndex: Number(e.target.value),
                                  animLocalTime: 0,
                                },
                                !selectedMesh.excludeFromRadiance,
                              );
                            }}
                            className="flex-1 bg-black/60 border border-white/20 text-white px-1.5 py-1 text-[11px] cursor-pointer"
                          >
                            {selectedMesh.bvhData.skinnedSource.animations.map((clip, ci) => (
                              <option key={`${clip.name}-${ci}`} value={ci}>
                                {clip.name}
                              </option>
                            ))}
                          </select>
                        </div>

                        <div className="flex items-center gap-2">
                          <span className="w-12 text-[10px] text-white/65">Speed</span>
                          <input
                            type="range"
                            min={0.1}
                            max={3.0}
                            step={0.1}
                            value={selectedMesh.animSpeed ?? 1.0}
                            onChange={(e) =>
                              updateMesh(
                                selectedMesh.id,
                                { animSpeed: Number(e.target.value) },
                                false,
                              )
                            }
                            className="flex-1 accent-emerald-400 cursor-pointer"
                          />
                          <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                            {(selectedMesh.animSpeed ?? 1.0).toFixed(1)}×
                          </span>
                        </div>

                        {(() => {
                          const clips = selectedMesh.bvhData.skinnedSource.animations;
                          const clip = clips[selectedMesh.animClipIndex ?? 0] ?? clips[0];
                          const dur = Math.max(0.01, clip.duration);
                          const curT = (((selectedMesh.animLocalTime ?? 0) % dur) + dur) % dur;
                          return (
                            <div className="flex items-center gap-2">
                              <span className="w-12 text-[10px] text-white/65">Pose</span>
                              <input
                                type="range"
                                min={0}
                                max={dur}
                                step="any"
                                value={curT}
                                onChange={(e) => {
                                  const nextT = Number(e.target.value);
                                  skinRefitDirtyIdsRef.current.add(selectedMesh.id);
                                  updateMesh(
                                    selectedMesh.id,
                                    { animLocalTime: nextT },
                                    !selectedMesh.excludeFromRadiance,
                                  );
                                }}
                                className="flex-1 accent-white cursor-pointer"
                              />
                              <span className="w-8 text-right tabular-nums text-[10px] text-white/75">
                                {curT.toFixed(2)}s
                              </span>
                            </div>
                          );
                        })()}
                      </>
                    )}
                  </div>
                )}

                {/* Exclude from Radiance Calculation */}
                <label className="flex items-start gap-2 pt-1 border-t border-white/10 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedMesh.excludeFromRadiance}
                    onChange={(e) =>
                      updateMesh(
                        selectedMesh.id,
                        { excludeFromRadiance: e.target.checked },
                        true,
                      )
                    }
                    className="mt-0.5 accent-amber-400 cursor-pointer"
                  />
                  <div className="flex flex-col">
                    <span className="text-white/90 font-medium">
                      Exclude from radiance calculation
                    </span>
                    <span className="text-[10px] text-white/50 leading-tight">
                      Uses room radiance lighting and casts direct shadows without contributing bounce radiance to cascades
                    </span>
                  </div>
                </label>

                {/* Position X, Y, Z & Size (scaled for bigger scenes) */}
                <div className="flex flex-col gap-1.5 pt-1 border-t border-white/10">
                  {(['X', 'Y', 'Z'] as const).map((axisLabel, idx) => {
                    const S = Math.max(0.25, roomScale);
                    const wMin = idx === 0 ? walls.xMin : idx === 1 ? walls.yMin : walls.zMin;
                    const wMax = idx === 0 ? walls.xMax : idx === 1 ? walls.yMax : walls.zMax;
                    const rMin = radVolume.origin[idx] - radVolume.size[idx] * 0.5;
                    const rMax = radVolume.origin[idx] + radVolume.size[idx] * 0.5;
                    const min = Math.min((wMin - 2.0) * S, rMin - 0.5 * S, -3 * S);
                    const max = Math.max((wMax + 2.0) * S, rMax + 0.5 * S, 4 * S);
                    return (
                      <div key={axisLabel} className="flex items-center gap-2">
                        <span className="w-3 text-white/60">{axisLabel}</span>
                        <input
                          type="range"
                          min={min}
                          max={max}
                          step="any"
                          value={selectedMesh.pos[idx]}
                          onChange={(e) => {
                            const nextPos: Vec3 = [...selectedMesh.pos] as Vec3;
                            nextPos[idx] = Number(e.target.value);
                            updateMesh(
                              selectedMesh.id,
                              { pos: nextPos },
                              !selectedMesh.excludeFromRadiance,
                            );
                          }}
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {selectedMesh.pos[idx].toFixed(2)}
                        </span>
                      </div>
                    );
                  })}

                  <div className="flex items-center gap-2">
                    <span className="w-8 text-white/60">Size</span>
                    <input
                      type="range"
                      min={0.03 * Math.max(0.5, roomScale * 0.5)}
                      max={Math.max(0.6, (showRoom ? 0.6 : 2.5) * roomScale)}
                      step="any"
                      value={selectedMesh.scale}
                      onChange={(e) =>
                        updateMesh(
                          selectedMesh.id,
                          { scale: Number(e.target.value) },
                          !selectedMesh.excludeFromRadiance,
                        )
                      }
                      className="flex-1 accent-white cursor-pointer"
                    />
                    <span className="w-10 text-right tabular-nums text-white/75">
                      {selectedMesh.scale.toFixed(2)}
                    </span>
                  </div>

                  {selectedMesh.kind === 'wall' && (
                    <div className="flex flex-col gap-1 pt-1 border-t border-white/10">
                      {(['Width', 'Height', 'Thick'] as const).map((dimLabel, dIdx) => {
                        const dims = selectedMesh.dims ?? [1.0, 0.75, 0.12];
                        const maxVal = dIdx === 2 ? 1.0 : 3.0;
                        return (
                          <div key={dimLabel} className="flex items-center gap-2">
                            <span className="w-9 text-[10px] text-white/60">{dimLabel}</span>
                            <input
                              type="range"
                              min={0.05}
                              max={maxVal}
                              step="any"
                              value={dims[dIdx]}
                              onChange={(e) => {
                                const nextDims: Vec3 = [...dims] as Vec3;
                                nextDims[dIdx] = Number(e.target.value);
                                updateMesh(
                                  selectedMesh.id,
                                  { dims: nextDims },
                                  !selectedMesh.excludeFromRadiance,
                                );
                              }}
                              className="flex-1 accent-amber-400 cursor-pointer"
                            />
                            <span className="w-10 text-right tabular-nums text-white/75">
                              {dims[dIdx].toFixed(2)}
                            </span>
                          </div>
                        );
                      })}
                      <div className="grid grid-cols-3 gap-1 pt-1">
                        {(
                          [
                            ['solid', 'Solid', 'bg-zinc-500/25 border-zinc-300/60 text-white'],
                            ['door', 'Doorway', 'bg-emerald-500/25 border-emerald-400 text-emerald-200'],
                            ['window', 'Window', 'bg-sky-500/25 border-sky-400 text-sky-200'],
                          ] as [WallOpeningType, string, string][]
                        ).map(([opVal, opLabel, activeCls]) => {
                          const isActive = (selectedMesh.opening ?? 'solid') === opVal;
                          return (
                            <button
                              key={opVal}
                              type="button"
                              onClick={() => carveSelectedWall(selectedMesh.id, opVal)}
                              className={`py-1 text-[10px] border cursor-pointer ${
                                isActive
                                  ? `${activeCls} font-semibold`
                                  : 'bg-black/40 hover:bg-white/10 border-white/15 text-white/70'
                              }`}
                            >
                              {opLabel}
                            </button>
                          );
                        })}
                      </div>
                      <button
                        type="button"
                        onClick={() => deleteMesh(selectedMesh.id)}
                        className="w-full py-1 text-[10px] bg-red-500/15 hover:bg-red-500/30 border border-red-400/40 text-red-200 flex items-center justify-center gap-1 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                        Remove Wall
                      </button>
                    </div>
                  )}

                  {selectedMesh.kind !== 'sphere' && (
                    <div className="flex flex-col gap-1">
                      <div className="flex items-center gap-2">
                        <span className="w-8 text-white/60">RotY</span>
                        <input
                          type="range"
                          min={-Math.PI}
                          max={Math.PI}
                          step="any"
                          value={
                            ((selectedMesh.rotY + Math.PI) % (2 * Math.PI) + 2 * Math.PI) %
                              (2 * Math.PI) -
                            Math.PI
                          }
                          onChange={(e) =>
                            updateMesh(
                              selectedMesh.id,
                              { rotY: Number(e.target.value) },
                              !selectedMesh.excludeFromRadiance,
                            )
                          }
                          className="flex-1 accent-white cursor-pointer"
                        />
                        <span className="w-10 text-right tabular-nums text-white/75">
                          {Math.round((selectedMesh.rotY * 180) / Math.PI)}°
                        </span>
                      </div>
                      {selectedMesh.kind === 'wall' && (
                        <div className="grid grid-cols-4 gap-1">
                          {([-90, -45, 45, 90] as const).map((deg) => (
                            <button
                              key={deg}
                              type="button"
                              onClick={() => {
                                const nextRot = selectedMesh.rotY + (deg * Math.PI) / 180;
                                updateMesh(
                                  selectedMesh.id,
                                  { rotY: nextRot },
                                  !selectedMesh.excludeFromRadiance,
                                );
                              }}
                              className="py-0.5 text-[10px] border border-white/15 bg-black/40 hover:border-amber-400 text-white/80 cursor-pointer"
                            >
                              {deg > 0 ? `+${deg}°` : `${deg}°`}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </section>
            )}
          </div>
        </aside>
      )}

      {/* Bottom control bar */}
      {showControls && !errorMsg && (
        <div className="fixed bottom-2.5 left-1/2 -translate-x-1/2 max-w-[96vw] bg-black/70 border border-white/15 px-3 py-1.5 flex flex-col gap-1.5 z-20">
          <div className="flex flex-wrap items-center justify-center gap-1.5">
            {SCENES.map((s) => {
              const active = s.id === scene;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => selectScene(s.id)}
                  className={`px-2 py-0.5 text-xs cursor-pointer border transition-colors ${
                    active
                      ? 'bg-white text-black border-white font-semibold'
                      : 'bg-black/40 text-white/85 border-white/20 hover:border-white/50'
                  }`}
                >
                  [{s.key}] {s.name}
                </button>
              );
            })}

            <span className="mx-0.5 text-white/25">|</span>

            <button
              type="button"
              onClick={togglePause}
              className="px-2 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50"
            >
              {paused ? 'Resume (P)' : 'Pause (P)'}
            </button>

            <button
              type="button"
              onClick={() => scrubTime(-0.5)}
              title="Scrub backward (Left Arrow)"
              className="px-1.5 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50"
            >
              ←
            </button>
            <span className="text-xs text-white/75 px-0.5 tabular-nums">
              t={timeDisplay.toFixed(1)}s
            </span>
            <button
              type="button"
              onClick={() => scrubTime(0.5)}
              title="Scrub forward (Right Arrow)"
              className="px-1.5 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50"
            >
              →
            </button>

            <button
              type="button"
              onClick={toggleCameraMode}
              className="px-2 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50"
            >
              Cam: {shadertoyCam ? 'Shadertoy Path' : 'Free-Fly'} (Tab)
            </button>

            <button
              type="button"
              onClick={resetCamera}
              className="px-2 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50"
            >
              Reset (R)
            </button>

            <button
              type="button"
              onClick={handleScreenshot}
              disabled={capturing}
              className="px-2 py-0.5 text-xs cursor-pointer bg-black/40 text-white/90 border border-white/20 hover:border-white/50 disabled:opacity-50"
            >
              {capturing ? 'Capturing...' : 'PNG'}
            </button>
          </div>

          <div className="text-[11px] text-white/55 text-center">
            {cursorMode === 'drawWall'
              ? 'Click Ground: Start/End Wall (Chain) · Right-Click/Esc: Finish Chain · WASD: Fly · M: Move Mode'
              : cursorMode === 'move'
                ? 'Drag Mesh/Wall/Light: Move · Scroll: Depth · Right-Drag: Look · WASD+Space/Shift: Fly · M: Fly Mode · B: Bake · G: Bounds · V: Probes · H: Hide HUD'
                : 'Click/Drag: Look · WASD+Space/Shift: Fly · M: Move Mode · 1–5: Scene · P: Pause · Tab: Camera · B: Bake · G: Bounds · V: Probes'}
          </div>
        </div>
      )}

      {/* WebGPU unsupported / initialization error screen */}
      {errorMsg && (
        <div className="fixed inset-0 flex items-center justify-center bg-black/90 p-6 z-50">
          <div className="max-w-lg border border-white/20 bg-zinc-950 p-6 text-sm leading-relaxed">
            <div className="text-base font-semibold text-white mb-2">
              WebGPU Initialization Error
            </div>
            <p className="text-white/80 mb-4">{errorMsg}</p>
            <p className="text-xs text-white/55">
              Providentia V5 Radiance Cascades executes multi-bounce compute-shader GI in WGSL
              directly on the GPU via WebGPU.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
