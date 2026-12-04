import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { MathSceneMode } from "./MathSpacePoster";

export interface SceneSelectionInfo {
  title: string;
  detail: string;
}

interface MathSpace3DProps {
  mode: MathSceneMode;
  playing: boolean;
  reducedMotion: boolean;
  visible: boolean;
  resetToken: number;
  normalSign: 1 | -1;
  onToggleNormalSign: () => void;
  onSelectInfo: (info: SceneSelectionInfo | null) => void;
}

const UP_VEC = new THREE.Vector3(0, 1, 0);

function CoordinateRig() {
  const axesGeo = useMemo(() => {
    const pts = new Float32Array([
      -2.4, 0, 0, 2.4, 0, 0,
      0, -1.7, 0, 0, 1.9, 0,
      0, 0, -2.4, 0, 0, 2.4,
    ]);
    const colors = new Float32Array([
      0.435, 0.702, 0.659, 0.435, 0.702, 0.659,
      0.851, 0.91, 0.78, 0.851, 0.91, 0.78,
      0.494, 0.608, 0.71, 0.494, 0.608, 0.71,
    ]);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pts, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geo;
  }, []);

  useEffect(() => {
    return () => {
      axesGeo.dispose();
    };
  }, [axesGeo]);

  return (
    <group>
      <gridHelper args={[5.2, 12, "#35383D", "#232528"]} position={[0, -1.35, 0]} />
      <lineSegments geometry={axesGeo}>
        <lineBasicMaterial vertexColors transparent opacity={0.5} />
      </lineSegments>
    </group>
  );
}

function SaddleSurface({
  playing,
  reducedMotion,
  onSelectInfo,
}: {
  playing: boolean;
  reducedMotion: boolean;
  onSelectInfo: (info: SceneSelectionInfo | null) => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const pulseRef = useRef<THREE.Mesh>(null);
  const invalidate = useThree((state) => state.invalidate);

  const { geometry, wireGeometry } = useMemo(() => {
    const segs = 38;
    const size = 3.2;
    const geo = new THREE.PlaneGeometry(size, size, segs, segs);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const cLow = new THREE.Color("#52748F");
    const cMid = new THREE.Color("#2D343B");
    const cHigh = new THREE.Color("#D9E8C7");
    const tmp = new THREE.Color();

    for (let i = 0; i < pos.count; i += 1) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const y = 0.34 * (x * x - z * z);
      pos.setY(i, y);
      const t = THREE.MathUtils.clamp((y + 0.95) / 1.9, 0, 1);
      if (t < 0.5) {
        tmp.lerpColors(cLow, cMid, t * 2);
      } else {
        tmp.lerpColors(cMid, cHigh, (t - 0.5) * 2);
      }
      colors[i * 3] = tmp.r;
      colors[i * 3 + 1] = tmp.g;
      colors[i * 3 + 2] = tmp.b;
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    const wire = new THREE.WireframeGeometry(geo);
    return { geometry: geo, wireGeometry: wire };
  }, []);

  useEffect(() => {
    invalidate();
    return () => {
      geometry.dispose();
      wireGeometry.dispose();
    };
  }, [geometry, wireGeometry, invalidate]);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.1);
    if (groupRef.current && playing && !reducedMotion) {
      groupRef.current.rotation.y += dt * 0.24;
    }
    if (pulseRef.current) {
      const targetScale =
        playing && !reducedMotion
          ? 1 + Math.sin(state.clock.elapsedTime * 2.4) * 0.12
          : 1;
      const next = THREE.MathUtils.damp(pulseRef.current.scale.x, targetScale, 8, dt);
      pulseRef.current.scale.setScalar(next);
    }
  });

  return (
    <group ref={groupRef}>
      <mesh geometry={geometry}>
        <meshStandardMaterial
          vertexColors
          roughness={0.32}
          metalness={0.18}
          side={THREE.DoubleSide}
        />
      </mesh>
      <lineSegments geometry={wireGeometry}>
        <lineBasicMaterial color="#D9E8C7" transparent opacity={0.14} />
      </lineSegments>
      <mesh
        ref={pulseRef}
        position={[0, 0.03, 0]}
        onClick={(event) => {
          event.stopPropagation();
          onSelectInfo({
            title: "Punto de silla (0, 0, 0)",
            detail: "z = x² − y² · ∇f = (0, 0) · det(H) = −4 < 0",
          });
        }}
        onPointerOver={() => {
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          document.body.style.cursor = "auto";
        }}
      >
        <sphereGeometry args={[0.12, 20, 20]} />
        <meshStandardMaterial
          color="#D9E8C7"
          emissive="#D9E8C7"
          emissiveIntensity={0.38}
          roughness={0.26}
        />
      </mesh>
    </group>
  );
}

function FrenetHelix({
  playing,
  reducedMotion,
  onSelectInfo,
}: {
  playing: boolean;
  reducedMotion: boolean;
  onSelectInfo: (info: SceneSelectionInfo | null) => void;
}) {
  const triadGroupRef = useRef<THREE.Group>(null);
  const tArrowRef = useRef<THREE.Group>(null);
  const nArrowRef = useRef<THREE.Group>(null);
  const bArrowRef = useRef<THREE.Group>(null);
  const oscPlaneRef = useRef<THREE.Mesh>(null);
  const paramRef = useRef(0.9);
  const invalidate = useThree((state) => state.invalidate);

  const scratch = useMemo(
    () => ({
      pos: new THREE.Vector3(),
      T: new THREE.Vector3(),
      N: new THREE.Vector3(),
      B: new THREE.Vector3(),
      qT: new THREE.Quaternion(),
      qN: new THREE.Quaternion(),
      qB: new THREE.Quaternion(),
      basisMat: new THREE.Matrix4(),
      qPlane: new THREE.Quaternion(),
    }),
    []
  );

  const tubeGeometry = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    const steps = 160;
    const tMin = -Math.PI * 1.4;
    const tMax = Math.PI * 1.4;
    for (let i = 0; i <= steps; i += 1) {
      const t = tMin + ((tMax - tMin) * i) / steps;
      pts.push(new THREE.Vector3(1.25 * Math.cos(t), 0.34 * t, 1.25 * Math.sin(t)));
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    return new THREE.TubeGeometry(curve, 160, 0.045, 12, false);
  }, []);

  useEffect(() => {
    invalidate();
    return () => {
      tubeGeometry.dispose();
    };
  }, [tubeGeometry, invalidate]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.1);
    if (playing && !reducedMotion) {
      paramRef.current += dt * 0.72;
      if (paramRef.current > Math.PI * 1.35) {
        paramRef.current = -Math.PI * 1.35;
      }
    }
    const t = paramRef.current;
    const R = 1.25;
    const c = 0.34;
    const speed = Math.hypot(R, c);

    scratch.pos.set(R * Math.cos(t), c * t, R * Math.sin(t));
    scratch.T.set(-R * Math.sin(t), c, R * Math.cos(t)).divideScalar(speed);
    scratch.N.set(-Math.cos(t), 0, -Math.sin(t)).normalize();
    scratch.B.crossVectors(scratch.T, scratch.N).normalize();

    if (triadGroupRef.current) {
      triadGroupRef.current.position.copy(scratch.pos);
    }
    if (tArrowRef.current) {
      scratch.qT.setFromUnitVectors(UP_VEC, scratch.T);
      tArrowRef.current.quaternion.copy(scratch.qT);
    }
    if (nArrowRef.current) {
      scratch.qN.setFromUnitVectors(UP_VEC, scratch.N);
      nArrowRef.current.quaternion.copy(scratch.qN);
    }
    if (bArrowRef.current) {
      scratch.qB.setFromUnitVectors(UP_VEC, scratch.B);
      bArrowRef.current.quaternion.copy(scratch.qB);
    }
    if (oscPlaneRef.current) {
      scratch.basisMat.makeBasis(scratch.T, scratch.N, scratch.B);
      scratch.qPlane.setFromRotationMatrix(scratch.basisMat);
      oscPlaneRef.current.quaternion.copy(scratch.qPlane);
    }
  });

  return (
    <group>
      <mesh geometry={tubeGeometry}>
        <meshStandardMaterial
          color="#7E9BB5"
          emissive="#476178"
          emissiveIntensity={0.16}
          roughness={0.34}
          metalness={0.22}
        />
      </mesh>
      <group ref={triadGroupRef}>
        <mesh
          onClick={(event) => {
            event.stopPropagation();
            onSelectInfo({
              title: "Triedro de Frenet-Serret {T, N, B}",
              detail: "Hélice circular · Base ortonormal móvil + plano osculador (T, N)",
            });
          }}
          onPointerOver={() => {
            document.body.style.cursor = "pointer";
          }}
          onPointerOut={() => {
            document.body.style.cursor = "auto";
          }}
        >
          <sphereGeometry args={[0.095, 18, 18]} />
          <meshStandardMaterial color="#F3F2EE" emissive="#D9E8C7" emissiveIntensity={0.25} />
        </mesh>
        {/* Vector Tangente T (salvia #D9E8C7) */}
        <group ref={tArrowRef}>
          <mesh position={[0, 0.42, 0]}>
            <cylinderGeometry args={[0.024, 0.024, 0.84, 10]} />
            <meshStandardMaterial color="#D9E8C7" emissive="#D9E8C7" emissiveIntensity={0.22} />
          </mesh>
          <mesh position={[0, 0.9, 0]}>
            <coneGeometry args={[0.068, 0.18, 12]} />
            <meshStandardMaterial color="#D9E8C7" emissive="#D9E8C7" emissiveIntensity={0.22} />
          </mesh>
        </group>
        {/* Vector Normal N (turquesa apagado #6FB3A8) */}
        <group ref={nArrowRef}>
          <mesh position={[0, 0.36, 0]}>
            <cylinderGeometry args={[0.022, 0.022, 0.72, 10]} />
            <meshStandardMaterial color="#6FB3A8" emissive="#6FB3A8" emissiveIntensity={0.22} />
          </mesh>
          <mesh position={[0, 0.78, 0]}>
            <coneGeometry args={[0.064, 0.16, 12]} />
            <meshStandardMaterial color="#6FB3A8" emissive="#6FB3A8" emissiveIntensity={0.22} />
          </mesh>
        </group>
        {/* Vector Binormal B (azul grisáceo #7E9BB5) */}
        <group ref={bArrowRef}>
          <mesh position={[0, 0.34, 0]}>
            <cylinderGeometry args={[0.021, 0.021, 0.68, 10]} />
            <meshStandardMaterial color="#7E9BB5" emissive="#7E9BB5" emissiveIntensity={0.22} />
          </mesh>
          <mesh position={[0, 0.74, 0]}>
            <coneGeometry args={[0.06, 0.16, 12]} />
            <meshStandardMaterial color="#7E9BB5" emissive="#7E9BB5" emissiveIntensity={0.22} />
          </mesh>
        </group>
        {/* Plano osculador */}
        <mesh ref={oscPlaneRef}>
          <planeGeometry args={[1.15, 1.15]} />
          <meshStandardMaterial
            color="#D9E8C7"
            transparent
            opacity={0.14}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      </group>
    </group>
  );
}

function VectorField3D({
  playing,
  reducedMotion,
  onSelectInfo,
}: {
  playing: boolean;
  reducedMotion: boolean;
  onSelectInfo: (info: SceneSelectionInfo | null) => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const conesRef = useRef<THREE.InstancedMesh>(null);
  const shaftsRef = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((state) => state.invalidate);

  const points = useMemo(() => {
    const out: Array<{ pos: THREE.Vector3; dir: THREE.Vector3; color: THREE.Color }> = [];
    const coords = [-1.35, -0.45, 0.45, 1.35];
    const ys = [-0.9, 0, 0.9];
    const cMin = new THREE.Color("#6FB3A8");
    const cMax = new THREE.Color("#D9E8C7");
    for (const x of coords) {
      for (const y of ys) {
        for (const z of coords) {
          const vx = -z;
          const vy = 0.35 * y;
          const vz = x;
          const mag = Math.hypot(vx, vy, vz);
          if (mag < 0.05) continue;
          const dir = new THREE.Vector3(vx / mag, vy / mag, vz / mag);
          const color = new THREE.Color().lerpColors(
            cMin,
            cMax,
            THREE.MathUtils.clamp((mag - 0.5) / 1.6, 0, 1)
          );
          out.push({ pos: new THREE.Vector3(x, y, z), dir, color });
        }
      }
    }
    return out;
  }, []);

  useEffect(() => {
    const dummy = new THREE.Object3D();
    const quat = new THREE.Quaternion();
    const offset = new THREE.Vector3();
    points.forEach((pt, idx) => {
      quat.setFromUnitVectors(UP_VEC, pt.dir);
      dummy.position.copy(pt.pos);
      dummy.quaternion.copy(quat);
      dummy.scale.setScalar(1);
      dummy.updateMatrix();
      shaftsRef.current?.setMatrixAt(idx, dummy.matrix);
      shaftsRef.current?.setColorAt(idx, pt.color);

      offset.copy(pt.dir).multiplyScalar(0.2);
      dummy.position.copy(pt.pos).add(offset);
      dummy.updateMatrix();
      conesRef.current?.setMatrixAt(idx, dummy.matrix);
      conesRef.current?.setColorAt(idx, pt.color);
    });
    if (shaftsRef.current) {
      shaftsRef.current.instanceMatrix.needsUpdate = true;
      if (shaftsRef.current.instanceColor) {
        shaftsRef.current.instanceColor.needsUpdate = true;
      }
    }
    if (conesRef.current) {
      conesRef.current.instanceMatrix.needsUpdate = true;
      if (conesRef.current.instanceColor) {
        conesRef.current.instanceColor.needsUpdate = true;
      }
    }
    invalidate();
  }, [points, invalidate]);

  useFrame((_, delta) => {
    if (groupRef.current && playing && !reducedMotion) {
      groupRef.current.rotation.y += Math.min(delta, 0.1) * 0.28;
    }
  });

  return (
    <group
      ref={groupRef}
      onClick={(event) => {
        event.stopPropagation();
        onSelectInfo({
          title: "Campo F = (−y, x, 0.35z)",
          detail: "rot F = (0, 0, 2) ≠ 0 (vórtice) · div F = 0.35",
        });
      }}
      onPointerOver={() => {
        document.body.style.cursor = "pointer";
      }}
      onPointerOut={() => {
        document.body.style.cursor = "auto";
      }}
    >
      <instancedMesh ref={shaftsRef} args={[undefined, undefined, points.length]}>
        <cylinderGeometry args={[0.018, 0.018, 0.32, 8]} />
        <meshStandardMaterial roughness={0.35} metalness={0.25} />
      </instancedMesh>
      <instancedMesh ref={conesRef} args={[undefined, undefined, points.length]}>
        <coneGeometry args={[0.052, 0.14, 10]} />
        <meshStandardMaterial roughness={0.3} metalness={0.3} />
      </instancedMesh>
    </group>
  );
}

function OrientedTorusSurface({
  playing,
  reducedMotion,
  normalSign,
  onToggleNormalSign,
  onSelectInfo,
}: {
  playing: boolean;
  reducedMotion: boolean;
  normalSign: 1 | -1;
  onToggleNormalSign: () => void;
  onSelectInfo: (info: SceneSelectionInfo | null) => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const normalsRef = useRef<THREE.InstancedMesh>(null);
  const currentSignRef = useRef<number>(normalSign);
  const invalidate = useThree((state) => state.invalidate);

  const samples = useMemo(() => {
    const out: Array<{ pos: THREE.Vector3; normal: THREE.Vector3 }> = [];
    const R = 1.2;
    const r = 0.45;
    for (let i = 0; i < 12; i += 1) {
      const u = (i / 12) * Math.PI * 2;
      for (let j = 0; j < 6; j += 1) {
        const v = (j / 6) * Math.PI * 2;
        const cosU = Math.cos(u);
        const sinU = Math.sin(u);
        const cosV = Math.cos(v);
        const sinV = Math.sin(v);
        const x = (R + r * cosV) * cosU;
        const y = r * sinV;
        const z = (R + r * cosV) * sinU;
        const nx = cosV * cosU;
        const ny = sinV;
        const nz = cosV * sinU;
        out.push({
          pos: new THREE.Vector3(x, y, z),
          normal: new THREE.Vector3(nx, ny, nz).normalize(),
        });
      }
    }
    return out;
  }, []);

  const scratch = useMemo(
    () => ({
      dummy: new THREE.Object3D(),
      dir: new THREE.Vector3(),
      quat: new THREE.Quaternion(),
      offset: new THREE.Vector3(),
    }),
    []
  );

  useEffect(() => {
    invalidate();
  }, [normalSign, invalidate]);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.1);
    if (groupRef.current && playing && !reducedMotion) {
      groupRef.current.rotation.y += dt * 0.22;
      groupRef.current.rotation.x = 0.35;
    }
    const nextSign = THREE.MathUtils.damp(currentSignRef.current, normalSign, 10, dt);
    const moving = Math.abs(nextSign - normalSign) > 0.002;
    currentSignRef.current = moving ? nextSign : normalSign;

    if (normalsRef.current) {
      const len = Math.max(0.08, Math.abs(currentSignRef.current));
      const sign = currentSignRef.current >= 0 ? 1 : -1;
      for (let i = 0; i < samples.length; i += 1) {
        const s = samples[i];
        scratch.dir.copy(s.normal).multiplyScalar(sign);
        scratch.quat.setFromUnitVectors(UP_VEC, scratch.dir);
        scratch.offset.copy(scratch.dir).multiplyScalar(0.16 * len);
        scratch.dummy.position.copy(s.pos).add(scratch.offset);
        scratch.dummy.quaternion.copy(scratch.quat);
        scratch.dummy.scale.set(1, len, 1);
        scratch.dummy.updateMatrix();
        normalsRef.current.setMatrixAt(i, scratch.dummy.matrix);
      }
      normalsRef.current.instanceMatrix.needsUpdate = true;
    }
    if (moving) {
      invalidate();
    }
  });

  return (
    <group ref={groupRef} rotation={[0.35, 0, 0]}>
      <mesh
        onClick={(event) => {
          event.stopPropagation();
          onToggleNormalSign();
          onSelectInfo({
            title: normalSign === 1 ? "Orientación invertida (−n̂)" : "Orientación exterior (+n̂)",
            detail: "Invertir el vector normal cambia el signo del flujo ∬ F · dS.",
          });
        }}
        onPointerOver={() => {
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          document.body.style.cursor = "auto";
        }}
      >
        <torusGeometry args={[1.2, 0.45, 24, 56]} />
        <meshStandardMaterial
          color="#3A4754"
          roughness={0.38}
          metalness={0.22}
          transparent
          opacity={0.9}
        />
      </mesh>
      <instancedMesh ref={normalsRef} args={[undefined, undefined, samples.length]}>
        <coneGeometry args={[0.045, 0.24, 8]} />
        <meshStandardMaterial
          color={normalSign === 1 ? "#D9E8C7" : "#6FB3A8"}
          emissive={normalSign === 1 ? "#9EB38A" : "#4E8980"}
          emissiveIntensity={0.22}
          roughness={0.32}
        />
      </instancedMesh>
    </group>
  );
}

function CameraController({ resetToken }: { resetToken: number }) {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera, invalidate } = useThree();

  useEffect(() => {
    if (resetToken === 0) return;
    camera.position.set(3.6, 2.5, 4.1);
    camera.lookAt(0, 0, 0);
    controlsRef.current?.target.set(0, 0, 0);
    controlsRef.current?.update();
    invalidate();
  }, [resetToken, camera, invalidate]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      enablePan={false}
      minDistance={2.8}
      maxDistance={8.5}
    />
  );
}

export default function MathSpace3D({
  mode,
  playing,
  reducedMotion,
  visible,
  resetToken,
  normalSign,
  onToggleNormalSign,
  onSelectInfo,
}: MathSpace3DProps) {
  const frameloop = visible && playing && !reducedMotion ? "always" : "demand";

  return (
    <Canvas
      camera={{ position: [3.6, 2.5, 4.1], fov: 42 }}
      dpr={[1, 1.5]}
      frameloop={frameloop}
      gl={{ antialias: true, powerPreference: "high-performance", alpha: true }}
      onPointerMissed={() => onSelectInfo(null)}
    >
      <ambientLight intensity={0.72} color="#F3F2EE" />
      <directionalLight position={[5, 7, 5]} intensity={1.25} color="#F3F2EE" />
      <pointLight position={[-4, -3, -4]} intensity={0.48} color="#7E9BB5" />
      <pointLight position={[3, 2, -3]} intensity={0.4} color="#D9E8C7" />

      <CoordinateRig />

      {mode === "saddle" && (
        <SaddleSurface
          playing={playing}
          reducedMotion={reducedMotion}
          onSelectInfo={onSelectInfo}
        />
      )}
      {mode === "frenet" && (
        <FrenetHelix
          playing={playing}
          reducedMotion={reducedMotion}
          onSelectInfo={onSelectInfo}
        />
      )}
      {mode === "field" && (
        <VectorField3D
          playing={playing}
          reducedMotion={reducedMotion}
          onSelectInfo={onSelectInfo}
        />
      )}
      {mode === "surface" && (
        <OrientedTorusSurface
          playing={playing}
          reducedMotion={reducedMotion}
          normalSign={normalSign}
          onToggleNormalSign={onToggleNormalSign}
          onSelectInfo={onSelectInfo}
        />
      )}

      <CameraController resetToken={resetToken} />
    </Canvas>
  );
}
