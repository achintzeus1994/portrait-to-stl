import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { ReliefModel } from "./mesh";

interface ReliefPreviewProps {
  model: ReliefModel | null;
  externalMeshUrl?: string | null;
  externalFallbackMeshUrl?: string | null;
  externalStlBase64?: string | null;
  emptyLabel?: string;
  isGenerating: boolean;
}

export function ReliefPreview({
  model,
  externalMeshUrl = null,
  externalFallbackMeshUrl = null,
  externalStlBase64 = null,
  emptyLabel = "Upload portrait",
  isGenerating,
}: ReliefPreviewProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshRef = useRef<THREE.Mesh | null>(null);
  const materialRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const [previewState, setPreviewState] = useState<
    "idle" | "loading" | "ready" | "failed"
  >("idle");

  useEffect(() => {
    const host = hostRef.current;
    if (!host) {
      return;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf5f7f8);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 2000);
    camera.position.set(0, -110, 120);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 20;
    controls.maxDistance = 650;
    controls.target.set(0, 0, 3);
    controlsRef.current = controls;

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
    keyLight.position.set(-80, -100, 140);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xfff3df, 0.9);
    fillLight.position.set(90, 40, 90);
    scene.add(fillLight);

    const ambient = new THREE.AmbientLight(0xffffff, 1.2);
    scene.add(ambient);

    const resize = () => {
      const width = host.clientWidth;
      const height = host.clientHeight;

      if (width === 0 || height === 0) {
        return;
      }

      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    };

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);
    resize();

    let animationFrame = 0;
    const animate = () => {
      controls.update();
      renderer.render(scene, camera);
      animationFrame = window.requestAnimationFrame(animate);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(animationFrame);
      resizeObserver.disconnect();
      controls.dispose();
      materialRef.current?.dispose();
      meshRef.current?.geometry.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      scene.clear();
    };
  }, []);

  useEffect(() => {
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    const controls = controlsRef.current;

    if (!scene || !camera || !controls) {
      return;
    }

    if (meshRef.current) {
      scene.remove(meshRef.current);
      meshRef.current.geometry.dispose();
      meshRef.current = null;
    }

    materialRef.current?.dispose();
    materialRef.current = null;

    if (!model && !externalMeshUrl && !externalStlBase64) {
      setPreviewState("idle");
      return;
    }

    let cancelled = false;
    const material = new THREE.MeshStandardMaterial({
      color: 0xd9e5dd,
      roughness: 0.72,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });
    materialRef.current = material;
    setPreviewState(externalMeshUrl || externalStlBase64 ? "loading" : "ready");

    const installGeometry = (geometry: THREE.BufferGeometry, isBodyLike: boolean) => {
      if (cancelled) {
        geometry.dispose();
        return;
      }

      geometry.computeVertexNormals();
      geometry.computeBoundingBox();
      geometry.computeBoundingSphere();

      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      scene.add(mesh);
      meshRef.current = mesh;

      const box = new THREE.Box3().setFromObject(mesh);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDimension = Math.max(size.x, size.y, size.z, 10);
      const fov = THREE.MathUtils.degToRad(camera.fov);
      const aspect = Math.max(camera.aspect, 0.1);
      const fitHeightDistance = maxDimension / (2 * Math.tan(fov / 2));
      const fitWidthDistance = fitHeightDistance / aspect;
      const distance = Math.max(fitHeightDistance, fitWidthDistance) * 1.35;

      camera.near = 0.1;
      camera.far = Math.max(800, maxDimension * 8);
      if (isBodyLike) {
        camera.position.set(center.x, center.y + size.y * 0.04, center.z + distance);
      } else {
        camera.position.set(center.x, center.y - distance * 0.66, center.z + distance * 0.5);
      }
      camera.updateProjectionMatrix();

      controls.target.set(center.x, center.y, center.z);
      controls.update();
      setPreviewState("ready");
    };

    if (externalStlBase64 || externalMeshUrl) {
      loadPreviewGeometry(externalMeshUrl, externalFallbackMeshUrl, externalStlBase64)
        .then((geometry) => installGeometry(geometry, true))
        .catch((error) => {
          if (!cancelled) {
            console.warn("Could not load preview mesh.", error);
            material.dispose();
            setPreviewState("failed");
          }
        });
    } else if (model) {
      installGeometry(model.geometry.clone(), model.kind === "body360");
    }

    return () => {
      cancelled = true;
    };
  }, [externalFallbackMeshUrl, externalMeshUrl, externalStlBase64, model]);

  const previewLabel =
    previewState === "loading"
      ? "Loading mesh"
      : previewState === "failed"
        ? "Preview failed"
        : isGenerating
          ? "Building mesh"
          : "";

  return (
    <div className="previewHost" ref={hostRef}>
      {!model && !externalMeshUrl && !externalStlBase64 && (
        <div className="emptyPreview" aria-live="polite">
          <div className="emptyCube" />
          <span>{emptyLabel}</span>
        </div>
      )}
      {previewLabel && (
        <div className="previewStatus" aria-live="polite">
          {previewLabel}
        </div>
      )}
    </div>
  );
}

const loadPreviewGeometry = async (
  primaryUrl: string | null,
  fallbackUrl: string | null,
  stlBase64: string | null,
) => {
  if (stlBase64) {
    return parseBinaryStlGeometry(base64ToArrayBuffer(stlBase64));
  }

  const urls = [primaryUrl, fallbackUrl].filter(
    (url): url is string => Boolean(url),
  );
  let lastError: unknown = null;

  for (const url of urls) {
    try {
      return await loadExternalGeometry(url);
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError ?? new Error("Could not load preview mesh.");
};

const loadExternalGeometry = async (url: string) => {
  if (url.toLowerCase().endsWith(".obj")) {
    return loadObjGeometry(url);
  }

  return loadStlGeometry(url);
};

const base64ToArrayBuffer = (value: string) => {
  const binary = window.atob(value);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes.buffer;
};

const loadStlGeometry = async (url: string) => {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Could not load preview STL: ${response.status}`);
  }

  return parseBinaryStlGeometry(await response.arrayBuffer());
};

const loadObjGeometry = async (url: string) => {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error("Could not load preview mesh.");
  }

  return parseObjGeometry(await response.text());
};

const parseObjGeometry = (source: string) => {
  const vertices: number[] = [];
  const indices: number[] = [];

  for (const line of source.split(/\r?\n/)) {
    if (line.startsWith("v ")) {
      const [, x, y, z] = line.trim().split(/\s+/);
      vertices.push(Number(x), Number(y), Number(z));
    } else if (line.startsWith("f ")) {
      const face = line
        .trim()
        .split(/\s+/)
        .slice(1)
        .map((token) => {
          const rawIndex = Number(token.split("/")[0]);
          return rawIndex > 0 ? rawIndex - 1 : vertices.length / 3 + rawIndex;
        });

      for (let index = 1; index < face.length - 1; index += 1) {
        indices.push(face[0], face[index], face[index + 1]);
      }
    }
  }

  if (vertices.length === 0 || indices.length === 0) {
    throw new Error("Preview mesh had no vertices.");
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  return geometry;
};

const parseBinaryStlGeometry = (buffer: ArrayBuffer) => {
  if (buffer.byteLength < 84) {
    throw new Error("Preview STL was too small.");
  }

  const view = new DataView(buffer);
  const triangleCount = view.getUint32(80, true);
  const expectedLength = 84 + triangleCount * 50;

  if (expectedLength > buffer.byteLength) {
    throw new Error("Preview STL was incomplete.");
  }

  const positions = new Float32Array(triangleCount * 9);
  let sourceOffset = 84;
  let positionOffset = 0;

  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    sourceOffset += 12;

    for (let vertex = 0; vertex < 3; vertex += 1) {
      positions[positionOffset] = view.getFloat32(sourceOffset, true);
      positions[positionOffset + 1] = view.getFloat32(sourceOffset + 4, true);
      positions[positionOffset + 2] = view.getFloat32(sourceOffset + 8, true);
      sourceOffset += 12;
      positionOffset += 3;
    }

    sourceOffset += 2;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  return geometry;
};
