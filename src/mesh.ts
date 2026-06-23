import * as THREE from "three";

export type ReliefMode =
  | "aiFace"
  | "aiBody"
  | "relief"
  | "lithophane"
  | "body360";
export type ModelKind = "panel" | "body360";
export type SubjectPreviewMode = "cutout" | "removed";
export type AiFaceBodyStyle =
  | "bust"
  | "athleticHero"
  | "spiderHero"
  | "darkHero"
  | "romanBust";

export interface ReliefSettings {
  mode: ReliefMode;
  widthMm: number;
  bodyHeightMm: number;
  baseThicknessMm: number;
  reliefDepthMm: number;
  bodyDepthScale: number;
  bodySegments: number;
  resolution: number;
  smoothing: number;
  contrast: number;
  detailBoost: number;
  edgeFade: number;
  hairVolumeMm: number;
  eyeDetailMm: number;
  bodyStyle: AiFaceBodyStyle;
  invert: boolean;
  removeBackground: boolean;
  backgroundTolerance: number;
  backgroundCleanup: number;
}

export interface ReliefModel {
  kind: ModelKind;
  geometry: THREE.BufferGeometry;
  triangles: Triangle[];
  dimensions: {
    widthMm: number;
    heightMm: number;
    thicknessMm: number;
  };
  stats: {
    rows: number;
    columns: number;
    triangles: number;
  };
}

export type Vec3 = [number, number, number];
export type Triangle = [Vec3, Vec3, Vec3];

interface SampledSubject {
  columns: number;
  rows: number;
  luminance: Float32Array;
  mask: Float32Array;
}

interface BackgroundColor {
  red: number;
  green: number;
  blue: number;
  count: number;
  sideMask: number;
  cornerCount: number;
}

const clamp = (value: number, min = 0, max = 1) =>
  Math.min(max, Math.max(min, value));

const smoothstep = (edge0: number, edge1: number, value: number) => {
  if (edge0 === edge1) {
    return value < edge0 ? 0 : 1;
  }

  const t = clamp((value - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
};

const subtract = (a: Vec3, b: Vec3): Vec3 => [
  a[0] - b[0],
  a[1] - b[1],
  a[2] - b[2],
];

const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const normalize = (value: Vec3): Vec3 => {
  const length = Math.hypot(value[0], value[1], value[2]);
  if (length === 0) {
    return [0, 0, 0];
  }

  return [value[0] / length, value[1] / length, value[2] / length];
};

const triangleNormal = (a: Vec3, b: Vec3, c: Vec3): Vec3 =>
  normalize(cross(subtract(b, a), subtract(c, a)));

const copyField = (values: Float32Array) => new Float32Array(values);

const blurField = (
  values: Float32Array,
  columns: number,
  rows: number,
  iterations: number,
) => {
  let current = copyField(values);

  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const next = new Float32Array(current.length);

    for (let y = 0; y < rows; y += 1) {
      for (let x = 0; x < columns; x += 1) {
        let sum = 0;
        let weight = 0;

        for (let yy = -1; yy <= 1; yy += 1) {
          for (let xx = -1; xx <= 1; xx += 1) {
            const sx = clamp(x + xx, 0, columns - 1);
            const sy = clamp(y + yy, 0, rows - 1);
            const sampleWeight =
              xx === 0 && yy === 0 ? 4 : xx === 0 || yy === 0 ? 2 : 1;

            sum += current[sy * columns + sx] * sampleWeight;
            weight += sampleWeight;
          }
        }

        next[y * columns + x] = sum / weight;
      }
    }

    current = next;
  }

  return current;
};

const smoothProfile = (values: Float32Array, iterations: number) => {
  let current = copyField(values);

  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const next = new Float32Array(current.length);

    for (let index = 0; index < current.length; index += 1) {
      const before = current[Math.max(0, index - 1)];
      const after = current[Math.min(current.length - 1, index + 1)];
      next[index] = before * 0.22 + current[index] * 0.56 + after * 0.22;
    }

    current = next;
  }

  return current;
};

const sobelAt = (
  values: Float32Array,
  columns: number,
  rows: number,
  x: number,
  y: number,
) => {
  const sample = (sx: number, sy: number) =>
    values[
      clamp(sy, 0, rows - 1) * columns + clamp(sx, 0, columns - 1)
    ];

  const gx =
    -sample(x - 1, y - 1) -
    2 * sample(x - 1, y) -
    sample(x - 1, y + 1) +
    sample(x + 1, y - 1) +
    2 * sample(x + 1, y) +
    sample(x + 1, y + 1);

  const gy =
    -sample(x - 1, y - 1) -
    2 * sample(x, y - 1) -
    sample(x + 1, y - 1) +
    sample(x - 1, y + 1) +
    2 * sample(x, y + 1) +
    sample(x + 1, y + 1);

  return clamp(Math.hypot(gx, gy) * 0.5);
};

const readImageData = (
  image: CanvasImageSource,
  columns: number,
  rows: number,
) => {
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;

  const context = canvas.getContext("2d", {
    alpha: true,
    willReadFrequently: true,
  });

  if (!context) {
    throw new Error("Could not prepare image canvas.");
  }

  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.fillStyle = "#fff";
  context.fillRect(0, 0, columns, rows);
  context.drawImage(image, 0, 0, columns, rows);

  return context.getImageData(0, 0, columns, rows);
};

const colorDistance = (
  pixels: Uint8ClampedArray,
  firstIndex: number,
  secondIndex: number,
) => {
  const red = pixels[firstIndex] - pixels[secondIndex];
  const green = pixels[firstIndex + 1] - pixels[secondIndex + 1];
  const blue = pixels[firstIndex + 2] - pixels[secondIndex + 2];
  const luminance = red * 0.2126 + green * 0.7152 + blue * 0.0722;

  return Math.hypot(red, green, blue, luminance * 0.65) / 505;
};

const colorDistanceToBackground = (
  pixels: Uint8ClampedArray,
  pixelIndex: number,
  background: Pick<BackgroundColor, "red" | "green" | "blue">,
) => {
  const red = pixels[pixelIndex] - background.red;
  const green = pixels[pixelIndex + 1] - background.green;
  const blue = pixels[pixelIndex + 2] - background.blue;
  const luminance = red * 0.2126 + green * 0.7152 + blue * 0.0722;

  return Math.hypot(red, green, blue, luminance * 0.65) / 505;
};

const sideCount = (sideMask: number) => {
  let count = 0;
  let value = sideMask;

  while (value > 0) {
    count += value & 1;
    value >>= 1;
  }

  return count;
};

const edgeSideMask = (
  x: number,
  y: number,
  columns: number,
  rows: number,
  edgeBand: number,
) => {
  let sideMask = 0;

  if (y < edgeBand) {
    sideMask |= 1;
  }
  if (x >= columns - edgeBand) {
    sideMask |= 2;
  }
  if (y >= rows - edgeBand) {
    sideMask |= 4;
  }
  if (x < edgeBand) {
    sideMask |= 8;
  }

  return sideMask;
};

const collectBackgroundColors = (
  pixels: Uint8ClampedArray,
  columns: number,
  rows: number,
) => {
  const candidates: BackgroundColor[] = [];
  const step = Math.max(1, Math.floor(Math.min(columns, rows) / 26));
  const rings = Math.min(4, Math.floor(Math.min(columns, rows) / 18));
  const edgeBand = rings + 1;

  const add = (x: number, y: number) => {
    const clampedX = Math.round(clamp(x, 0, columns - 1));
    const clampedY = Math.round(clamp(y, 0, rows - 1));
    const index = (clampedY * columns + clampedX) * 4;
    const sideMask = edgeSideMask(clampedX, clampedY, columns, rows, edgeBand);
    const cornerCount = (sideMask & 1) && (sideMask & (2 | 8)) ? 1 : 0;
    const red = pixels[index];
    const green = pixels[index + 1];
    const blue = pixels[index + 2];
    let bestCluster: BackgroundColor | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;

    for (const cluster of candidates) {
      const distance = colorDistanceToBackground(pixels, index, cluster);

      if (distance < bestDistance) {
        bestCluster = cluster;
        bestDistance = distance;
      }
    }

    if (bestCluster && bestDistance <= 0.105) {
      const nextCount = bestCluster.count + 1;
      bestCluster.red = (bestCluster.red * bestCluster.count + red) / nextCount;
      bestCluster.green =
        (bestCluster.green * bestCluster.count + green) / nextCount;
      bestCluster.blue = (bestCluster.blue * bestCluster.count + blue) / nextCount;
      bestCluster.count = nextCount;
      bestCluster.sideMask |= sideMask;
      bestCluster.cornerCount += cornerCount;
      return;
    }

    candidates.push({
      red,
      green,
      blue,
      count: 1,
      sideMask,
      cornerCount,
    });
  };

  for (let ring = 0; ring <= rings; ring += 1) {
    for (let x = ring; x < columns - ring; x += step) {
      add(x, ring);
      add(x, rows - 1 - ring);
    }

    for (let y = ring; y < rows - ring; y += step) {
      add(ring, y);
      add(columns - 1 - ring, y);
    }
  }

  if (candidates.length === 0) {
    return [{ red: 255, green: 255, blue: 255, count: 1, sideMask: 15, cornerCount: 1 }];
  }

  const topCount = Math.max(...candidates.map((candidate) => candidate.count));
  const ranked = candidates
    .map((candidate) => ({
      ...candidate,
      score:
        candidate.count +
        sideCount(candidate.sideMask & ~4) * 10 +
        candidate.cornerCount * 18,
    }))
    .sort((a, b) => b.score - a.score);
  const selected = ranked.filter((candidate, index) => {
    const nonBottomSides = sideCount(candidate.sideMask & ~4);
    const isBottomOnly = (candidate.sideMask & ~4) === 0;
    const brightness = (candidate.red + candidate.green + candidate.blue) / 3;
    const redDominant =
      candidate.red > candidate.green * 1.18 &&
      candidate.red > candidate.blue * 1.12 &&
      candidate.red - candidate.green > 38;
    const hairDark = brightness < 86 && candidate.cornerCount === 0;

    if (isBottomOnly) {
      return false;
    }

    if (redDominant || hairDark) {
      return false;
    }

    if (candidate.cornerCount > 0 && candidate.count >= 2) {
      return true;
    }

    if (nonBottomSides >= 2 && candidate.count >= Math.max(3, topCount * 0.1)) {
      return true;
    }

    if (
      candidate.sideMask & 1 &&
      brightness > 132 &&
      candidate.count >= Math.max(5, topCount * 0.22)
    ) {
      return true;
    }

    return index === 0 && nonBottomSides >= 1;
  });

  return (selected.length > 0 ? selected : ranked.slice(0, 1)).slice(0, 7);
};

const minSampleDistance = (
  pixels: Uint8ClampedArray,
  pixelIndex: number,
  backgroundColors: BackgroundColor[],
) => {
  let minDistance = Number.POSITIVE_INFINITY;

  for (const background of backgroundColors) {
    minDistance = Math.min(
      minDistance,
      colorDistanceToBackground(pixels, pixelIndex, background),
    );
  }

  return minDistance;
};

const cleanupBinaryMask = (
  mask: Uint8Array,
  columns: number,
  rows: number,
  iterations: number,
) => {
  let current = new Uint8Array(mask);

  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const next = new Uint8Array(current.length);

    for (let y = 0; y < rows; y += 1) {
      for (let x = 0; x < columns; x += 1) {
        let count = 0;

        for (let yy = -1; yy <= 1; yy += 1) {
          for (let xx = -1; xx <= 1; xx += 1) {
            const sx = clamp(x + xx, 0, columns - 1);
            const sy = clamp(y + yy, 0, rows - 1);
            count += current[sy * columns + sx];
          }
        }

        const index = y * columns + x;
        next[index] = current[index] ? (count >= 4 ? 1 : 0) : count >= 6 ? 1 : 0;
      }
    }

    current = next;
  }

  return current;
};

const keepMainForegroundComponents = (
  mask: Uint8Array,
  columns: number,
  rows: number,
) => {
  const labels = new Int32Array(mask.length);
  const queue = new Int32Array(mask.length);
  const areas: number[] = [0];
  let label = 0;

  for (let start = 0; start < mask.length; start += 1) {
    if (!mask[start] || labels[start]) {
      continue;
    }

    label += 1;
    let head = 0;
    let tail = 0;
    labels[start] = label;
    queue[tail] = start;
    tail += 1;

    while (head < tail) {
      const index = queue[head];
      head += 1;

      const x = index % columns;
      const y = Math.floor(index / columns);
      const neighbors = [
        x > 0 ? index - 1 : -1,
        x < columns - 1 ? index + 1 : -1,
        y > 0 ? index - columns : -1,
        y < rows - 1 ? index + columns : -1,
      ];

      for (const neighbor of neighbors) {
        if (neighbor < 0 || !mask[neighbor] || labels[neighbor]) {
          continue;
        }

        labels[neighbor] = label;
        queue[tail] = neighbor;
        tail += 1;
      }
    }

    areas[label] = tail;
  }

  if (label <= 1) {
    return mask;
  }

  const largestArea = Math.max(...areas);
  const keepThreshold = Math.max(largestArea * 0.16, mask.length * 0.006);
  const keep = new Uint8Array(label + 1);

  for (let index = 1; index < areas.length; index += 1) {
    if (areas[index] >= keepThreshold) {
      keep[index] = 1;
    }
  }

  const filtered = new Uint8Array(mask.length);

  for (let index = 0; index < mask.length; index += 1) {
    filtered[index] = keep[labels[index]];
  }

  return filtered;
};

const shouldProtectPortraitPixel = (
  pixels: Uint8ClampedArray,
  pixelIndex: number,
  x: number,
  y: number,
  columns: number,
  rows: number,
  backgroundDistance: number,
  threshold: number,
) => {
  if (backgroundDistance < threshold * 0.62) {
    return false;
  }

  const nx = x / Math.max(1, columns - 1);
  const ny = y / Math.max(1, rows - 1);
  const centeredX = Math.abs(nx - 0.5);
  const red = pixels[pixelIndex] / 255;
  const green = pixels[pixelIndex + 1] / 255;
  const blue = pixels[pixelIndex + 2] / 255;
  const maxChannel = Math.max(red, green, blue);
  const minChannel = Math.min(red, green, blue);
  const saturation = maxChannel - minChannel;
  const luminance = red * 0.2126 + green * 0.7152 + blue * 0.0722;
  const skinLike =
    red > 0.34 &&
    green > 0.23 &&
    blue > 0.16 &&
    red >= green * 0.92 &&
    green >= blue * 0.72 &&
    red - blue > 0.055 &&
    centeredX < 0.43 &&
    ny > 0.14 &&
    ny < 0.9;
  const hairLike =
    luminance < 0.28 &&
    centeredX < 0.47 &&
    ny > 0.06 &&
    ny < 0.55;
  const browOrEyeLike =
    luminance < 0.34 &&
    saturation < 0.28 &&
    centeredX < 0.36 &&
    ny > 0.27 &&
    ny < 0.56;
  const shirtLike =
    red > green * 1.18 &&
    red > blue * 1.18 &&
    saturation > 0.16 &&
    centeredX < 0.55 &&
    ny > 0.72;

  return skinLike || hairLike || browOrEyeLike || shirtLike;
};

const buildForegroundMask = (
  pixels: Uint8ClampedArray,
  columns: number,
  rows: number,
  tolerance: number,
  cleanup: number,
) => {
  const threshold = clamp(tolerance, 0.04, 0.55);
  const localThreshold = 0.045 + threshold * 0.24;
  const sampleThreshold = threshold * 1.75;
  const backgroundColors = collectBackgroundColors(pixels, columns, rows);
  const edgeDistance = new Float32Array(columns * rows);

  for (let index = 0; index < edgeDistance.length; index += 1) {
    const pixelIndex = index * 4;
    edgeDistance[index] = minSampleDistance(
      pixels,
      pixelIndex,
      backgroundColors,
    );
  }

  const backgroundMask = new Uint8Array(columns * rows);
  const queue = new Int32Array(columns * rows);
  let head = 0;
  let tail = 0;

  const enqueue = (x: number, y: number) => {
    const index = y * columns + x;
    if (backgroundMask[index] || edgeDistance[index] > threshold * 1.15) {
      return;
    }

    backgroundMask[index] = 1;
    queue[tail] = index;
    tail += 1;
  };

  for (let x = 0; x < columns; x += 1) {
    enqueue(x, 0);
    enqueue(x, rows - 1);
  }

  for (let y = 1; y < rows - 1; y += 1) {
    enqueue(0, y);
    enqueue(columns - 1, y);
  }

  while (head < tail) {
    const index = queue[head];
    head += 1;

    const x = index % columns;
    const y = Math.floor(index / columns);

    const tryNeighbor = (nextIndex: number) => {
      if (backgroundMask[nextIndex]) {
        return;
      }

      const distanceToKnownBackground = colorDistance(
        pixels,
        index * 4,
        nextIndex * 4,
      );
      const distanceToEdgeSamples = edgeDistance[nextIndex];
      const isBackground =
        distanceToEdgeSamples <= threshold ||
        (distanceToEdgeSamples <= sampleThreshold &&
          distanceToKnownBackground <= localThreshold);

      if (!isBackground) {
        return;
      }

      backgroundMask[nextIndex] = 1;
      queue[tail] = nextIndex;
      tail += 1;
    };

    if (x > 0) {
      tryNeighbor(index - 1);
    }
    if (x < columns - 1) {
      tryNeighbor(index + 1);
    }
    if (y > 0) {
      tryNeighbor(index - columns);
    }
    if (y < rows - 1) {
      tryNeighbor(index + columns);
    }
  }

  let binaryMask: Uint8Array<ArrayBufferLike> = new Uint8Array(columns * rows);
  const protectedMask = new Uint8Array(columns * rows);

  for (let index = 0; index < binaryMask.length; index += 1) {
    const x = index % columns;
    const y = Math.floor(index / columns);
    const protectPortraitPixel = shouldProtectPortraitPixel(
      pixels,
      index * 4,
      x,
      y,
      columns,
      rows,
      edgeDistance[index],
      threshold,
    );

    protectedMask[index] = protectPortraitPixel ? 1 : 0;
    binaryMask[index] = backgroundMask[index] && !protectPortraitPixel ? 0 : 1;
  }

  const cleanupIterations = Math.round(clamp(cleanup, 0, 5));
  if (cleanupIterations > 0) {
    binaryMask = cleanupBinaryMask(
      binaryMask,
      columns,
      rows,
      cleanupIterations,
    );
  }

  binaryMask = keepMainForegroundComponents(binaryMask, columns, rows);

  for (let index = 0; index < binaryMask.length; index += 1) {
    if (protectedMask[index]) {
      binaryMask[index] = 1;
    }
  }

  const mask = new Float32Array(binaryMask.length);
  for (let index = 0; index < mask.length; index += 1) {
    mask[index] = binaryMask[index];
  }

  const softened = blurField(mask, columns, rows, cleanupIterations > 2 ? 2 : 1);

  for (let index = 0; index < softened.length; index += 1) {
    softened[index] = smoothstep(0.2, 0.7, softened[index]);
  }

  return softened;
};

const sampleSubject = (
  image: CanvasImageSource,
  columns: number,
  rows: number,
  removeBackground: boolean,
  backgroundTolerance: number,
  backgroundCleanup: number,
): SampledSubject => {
  const imageData = readImageData(image, columns, rows);
  const pixels = imageData.data;
  const luminance = new Float32Array(columns * rows);

  for (let index = 0; index < luminance.length; index += 1) {
    const pixelIndex = index * 4;
    const red = pixels[pixelIndex] / 255;
    const green = pixels[pixelIndex + 1] / 255;
    const blue = pixels[pixelIndex + 2] / 255;

    luminance[index] = red * 0.2126 + green * 0.7152 + blue * 0.0722;
  }

  return {
    columns,
    rows,
    luminance,
    mask: removeBackground
      ? buildForegroundMask(
          pixels,
          columns,
          rows,
          backgroundTolerance,
          backgroundCleanup,
        )
      : new Float32Array(columns * rows).fill(1),
  };
};

const addTriangle = (
  triangles: Triangle[],
  a: Vec3,
  b: Vec3,
  c: Vec3,
  outward: Vec3,
) => {
  const normal = triangleNormal(a, b, c);

  if (dot(normal, outward) >= 0) {
    triangles.push([a, b, c]);
    return;
  }

  triangles.push([a, c, b]);
};

const addQuad = (
  triangles: Triangle[],
  a: Vec3,
  b: Vec3,
  c: Vec3,
  d: Vec3,
  outward: Vec3,
) => {
  addTriangle(triangles, a, b, c, outward);
  addTriangle(triangles, a, c, d, outward);
};

const geometryFromTriangles = (triangles: Triangle[]) => {
  const positions = new Float32Array(triangles.length * 9);
  let offset = 0;

  for (const triangle of triangles) {
    for (const vertex of triangle) {
      positions[offset] = vertex[0];
      positions[offset + 1] = vertex[1];
      positions[offset + 2] = vertex[2];
      offset += 3;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return geometry;
};

export const buildReliefModel = (
  image: ImageBitmap,
  settings: ReliefSettings,
): ReliefModel => {
  const aspect = Math.max(0.15, image.width / image.height);
  const targetResolution = Math.round(clamp(settings.resolution, 48, 260));
  const columns =
    aspect >= 1
      ? targetResolution
      : Math.max(24, Math.round(targetResolution * aspect));
  const rows =
    aspect >= 1
      ? Math.max(24, Math.round(targetResolution / aspect))
      : targetResolution;

  const subject = sampleSubject(
    image,
    columns,
    rows,
    settings.removeBackground,
    settings.backgroundTolerance,
    settings.backgroundCleanup,
  );
  const source = new Float32Array(subject.luminance.length);

  for (let index = 0; index < source.length; index += 1) {
    source[index] =
      subject.luminance[index] * subject.mask[index] + (1 - subject.mask[index]);
  }

  const smoothed = blurField(
    source,
    columns,
    rows,
    Math.round(clamp(settings.smoothing, 0, 5)),
  );

  const widthMm = clamp(settings.widthMm, 35, 220);
  const heightMm = widthMm / aspect;
  const baseThicknessMm = clamp(settings.baseThicknessMm, 0.8, 8);
  const reliefDepthMm = clamp(settings.reliefDepthMm, 0.4, 14);
  const contrast = clamp(settings.contrast, 0.25, 3);
  const detailBoost = clamp(settings.detailBoost, 0, 1);
  const edgeFade = clamp(settings.edgeFade, 0, 0.35);

  const heightField = new Float32Array(columns * rows);

  for (let y = 0; y < rows; y += 1) {
    for (let x = 0; x < columns; x += 1) {
      const index = y * columns + x;
      const contrastValue = clamp((smoothed[index] - 0.5) * contrast + 0.5);
      const detail = sobelAt(source, columns, rows, x, y) * detailBoost * 0.28;
      let heightValue =
        settings.mode === "lithophane"
          ? 1 - contrastValue + detail
          : Math.pow(contrastValue, 0.82) + detail;

      if (settings.invert) {
        heightValue = 1 - heightValue;
      }

      const distanceToEdge = Math.min(
        x / Math.max(1, columns - 1),
        1 - x / Math.max(1, columns - 1),
        y / Math.max(1, rows - 1),
        1 - y / Math.max(1, rows - 1),
      );

      const edgeMultiplier =
        edgeFade === 0 ? 1 : smoothstep(0, edgeFade, distanceToEdge);

      heightField[index] =
        baseThicknessMm + clamp(heightValue) * reliefDepthMm * edgeMultiplier;
    }
  }

  const front: Vec3[][] = [];
  const back: Vec3[][] = [];

  for (let y = 0; y < rows; y += 1) {
    front[y] = [];
    back[y] = [];

    for (let x = 0; x < columns; x += 1) {
      const px = (x / Math.max(1, columns - 1) - 0.5) * widthMm;
      const py = (0.5 - y / Math.max(1, rows - 1)) * heightMm;
      const z = heightField[y * columns + x];

      front[y][x] = [px, py, z];
      back[y][x] = [px, py, 0];
    }
  }

  const triangles: Triangle[] = [];

  for (let y = 0; y < rows - 1; y += 1) {
    for (let x = 0; x < columns - 1; x += 1) {
      addQuad(
        triangles,
        front[y][x],
        front[y + 1][x],
        front[y + 1][x + 1],
        front[y][x + 1],
        [0, 0, 1],
      );

      addQuad(
        triangles,
        back[y][x],
        back[y][x + 1],
        back[y + 1][x + 1],
        back[y + 1][x],
        [0, 0, -1],
      );
    }
  }

  for (let y = 0; y < rows - 1; y += 1) {
    addQuad(
      triangles,
      front[y][0],
      front[y + 1][0],
      back[y + 1][0],
      back[y][0],
      [-1, 0, 0],
    );

    addQuad(
      triangles,
      front[y][columns - 1],
      back[y][columns - 1],
      back[y + 1][columns - 1],
      front[y + 1][columns - 1],
      [1, 0, 0],
    );
  }

  for (let x = 0; x < columns - 1; x += 1) {
    addQuad(
      triangles,
      front[0][x],
      front[0][x + 1],
      back[0][x + 1],
      back[0][x],
      [0, 1, 0],
    );

    addQuad(
      triangles,
      front[rows - 1][x],
      back[rows - 1][x],
      back[rows - 1][x + 1],
      front[rows - 1][x + 1],
      [0, -1, 0],
    );
  }

  return {
    kind: "panel",
    geometry: geometryFromTriangles(triangles),
    triangles,
    dimensions: {
      widthMm,
      heightMm,
      thicknessMm: baseThicknessMm + reliefDepthMm,
    },
    stats: {
      rows,
      columns,
      triangles: triangles.length,
    },
  };
};

const findSubjectBounds = (subject: SampledSubject) => {
  let minX = subject.columns;
  let maxX = -1;
  let minY = subject.rows;
  let maxY = -1;
  let count = 0;

  for (let y = 0; y < subject.rows; y += 1) {
    for (let x = 0; x < subject.columns; x += 1) {
      if (subject.mask[y * subject.columns + x] <= 0.42) {
        continue;
      }

      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
      count += 1;
    }
  }

  if (count < subject.columns * subject.rows * 0.015) {
    throw new Error("Could not find enough foreground for a 360 body mesh.");
  }

  return { minX, maxX, minY, maxY, count };
};

const addOvalBase = (
  triangles: Triangle[],
  radiusX: number,
  radiusZ: number,
  yBottom: number,
  yTop: number,
  segments: number,
) => {
  const topCenter: Vec3 = [0, yTop, 0];
  const bottomCenter: Vec3 = [0, yBottom, 0];

  for (let segment = 0; segment < segments; segment += 1) {
    const next = (segment + 1) % segments;
    const angle = (segment / segments) * Math.PI * 2;
    const nextAngle = (next / segments) * Math.PI * 2;
    const topA: Vec3 = [Math.cos(angle) * radiusX, yTop, Math.sin(angle) * radiusZ];
    const topB: Vec3 = [
      Math.cos(nextAngle) * radiusX,
      yTop,
      Math.sin(nextAngle) * radiusZ,
    ];
    const bottomA: Vec3 = [
      Math.cos(angle) * radiusX,
      yBottom,
      Math.sin(angle) * radiusZ,
    ];
    const bottomB: Vec3 = [
      Math.cos(nextAngle) * radiusX,
      yBottom,
      Math.sin(nextAngle) * radiusZ,
    ];
    const outward: Vec3 = [
      Math.cos(angle + Math.PI / segments),
      0,
      Math.sin(angle + Math.PI / segments),
    ];

    addQuad(triangles, topA, bottomA, bottomB, topB, outward);
    addTriangle(triangles, topCenter, topB, topA, [0, 1, 0]);
    addTriangle(triangles, bottomCenter, bottomA, bottomB, [0, -1, 0]);
  }
};

export const buildBody360Model = (
  image: ImageBitmap,
  settings: ReliefSettings,
): ReliefModel => {
  const aspect = Math.max(0.15, image.width / image.height);
  const rows = Math.round(clamp(settings.resolution, 72, 230));
  const columns = Math.max(42, Math.round(rows * aspect));
  const subject = sampleSubject(
    image,
    columns,
    rows,
    settings.removeBackground,
    settings.backgroundTolerance,
    settings.backgroundCleanup,
  );
  const bounds = findSubjectBounds(subject);
  const profileRows = Math.max(8, bounds.maxY - bounds.minY + 1);
  const lefts = new Float32Array(profileRows);
  const rights = new Float32Array(profileRows);
  const centers = new Float32Array(profileRows);
  const maxSubjectWidthPx = Math.max(1, bounds.maxX - bounds.minX + 1);
  const fallbackCenter = (bounds.minX + bounds.maxX) / 2;

  for (let row = 0; row < profileRows; row += 1) {
    const y = bounds.minY + row;
    let left = subject.columns;
    let right = -1;
    let weightedSum = 0;
    let weight = 0;

    for (let x = 0; x < subject.columns; x += 1) {
      const mask = subject.mask[y * subject.columns + x];

      if (mask <= 0.35) {
        continue;
      }

      left = Math.min(left, x);
      right = Math.max(right, x);
      weightedSum += x * mask;
      weight += mask;
    }

    if (right < left) {
      left = bounds.minX;
      right = bounds.maxX;
      centers[row] = fallbackCenter;
    } else {
      centers[row] = weightedSum / Math.max(0.001, weight);
    }

    lefts[row] = left;
    rights[row] = right;
  }

  const smoothIterations = Math.round(clamp(settings.smoothing + 1, 1, 6));
  const smoothLefts = smoothProfile(lefts, smoothIterations);
  const smoothRights = smoothProfile(rights, smoothIterations);
  const smoothCenters = smoothProfile(centers, smoothIterations);
  const bodyHeightMm = clamp(settings.bodyHeightMm, 60, 240);
  const baseThicknessMm = clamp(settings.baseThicknessMm, 0.8, 8);
  const figureHeightMm = Math.max(40, bodyHeightMm - baseThicknessMm);
  const pixelToMm = figureHeightMm / Math.max(1, bounds.maxY - bounds.minY + 1);
  const bodyDepthScale = clamp(settings.bodyDepthScale, 0.18, 1.2);
  const segments = Math.round(clamp(settings.bodySegments, 18, 96));
  const detailMm = clamp(settings.detailBoost, 0, 1) * 1.8;
  const rings: Vec3[][] = [];
  let maxHalfX = 0;
  let maxHalfZ = 0;

  for (let row = 0; row < profileRows; row += 1) {
    const t = row / Math.max(1, profileRows - 1);
    const sourceY = bounds.minY + row;
    const widthPx = Math.max(2, smoothRights[row] - smoothLefts[row] + 1);
    const widthRatio = clamp(widthPx / maxSubjectWidthPx, 0.08, 1);
    const centerX = (smoothCenters[row] - fallbackCenter) * pixelToMm;
    const halfX = Math.max(0.8, (widthPx * pixelToMm) / 2);
    const profileDepth = 0.58 + Math.sqrt(widthRatio) * 0.42;
    const halfZ = Math.max(0.8, halfX * bodyDepthScale * profileDepth);
    const y = bodyHeightMm / 2 - t * figureHeightMm;

    maxHalfX = Math.max(maxHalfX, Math.abs(centerX) + halfX);
    maxHalfZ = Math.max(maxHalfZ, halfZ);
    rings[row] = [];

    for (let segment = 0; segment < segments; segment += 1) {
      const angle = (segment / segments) * Math.PI * 2;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const sourceX = Math.round(clamp(smoothCenters[row] + cos * (widthPx / 2), 0, columns - 1));
      const imageIndex = sourceY * columns + sourceX;
      const frontWeight = smoothstep(0, 0.95, sin);
      const maskWeight = subject.mask[imageIndex];
      const frontDetail =
        (0.5 - subject.luminance[imageIndex]) * detailMm * frontWeight * maskWeight;
      const x = centerX + cos * halfX;
      const z = sin * halfZ + frontDetail;

      rings[row][segment] = [x, y, z];
      maxHalfZ = Math.max(maxHalfZ, Math.abs(z));
    }
  }

  const triangles: Triangle[] = [];

  for (let row = 0; row < rings.length - 1; row += 1) {
    for (let segment = 0; segment < segments; segment += 1) {
      const next = (segment + 1) % segments;
      const angle = ((segment + 0.5) / segments) * Math.PI * 2;

      addQuad(
        triangles,
        rings[row][segment],
        rings[row + 1][segment],
        rings[row + 1][next],
        rings[row][next],
        [Math.cos(angle), 0, Math.sin(angle)],
      );
    }
  }

  const topCenter = rings[0].reduce<Vec3>(
    (sum, vertex) => [sum[0] + vertex[0], sum[1] + vertex[1], sum[2] + vertex[2]],
    [0, 0, 0],
  ).map((value) => value / segments) as Vec3;
  const bottomCenter = rings[rings.length - 1].reduce<Vec3>(
    (sum, vertex) => [sum[0] + vertex[0], sum[1] + vertex[1], sum[2] + vertex[2]],
    [0, 0, 0],
  ).map((value) => value / segments) as Vec3;

  for (let segment = 0; segment < segments; segment += 1) {
    const next = (segment + 1) % segments;

    addTriangle(triangles, topCenter, rings[0][segment], rings[0][next], [0, 1, 0]);
    addTriangle(
      triangles,
      bottomCenter,
      rings[rings.length - 1][next],
      rings[rings.length - 1][segment],
      [0, -1, 0],
    );
  }

  const baseRadiusX = Math.max(14, maxHalfX * 1.12);
  const baseRadiusZ = Math.max(10, maxHalfZ * 1.08);
  const yBottom = -bodyHeightMm / 2;
  const yTop = yBottom + baseThicknessMm;

  addOvalBase(triangles, baseRadiusX, baseRadiusZ, yBottom, yTop, segments);

  return {
    kind: "body360",
    geometry: geometryFromTriangles(triangles),
    triangles,
    dimensions: {
      widthMm: baseRadiusX * 2,
      heightMm: bodyHeightMm,
      thicknessMm: baseRadiusZ * 2,
    },
    stats: {
      rows: rings.length,
      columns: segments,
      triangles: triangles.length,
    },
  };
};

export const createSubjectPreviewUrl = (
  image: ImageBitmap,
  settings: ReliefSettings,
  previewMode: SubjectPreviewMode = "cutout",
  maxSide = 720,
) => {
  const scale = Math.min(1, maxSide / Math.max(image.width, image.height));
  const columns = Math.max(1, Math.round(image.width * scale));
  const rows = Math.max(1, Math.round(image.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;

  const context = canvas.getContext("2d", {
    alpha: true,
    willReadFrequently: true,
  });

  if (!context) {
    throw new Error("Could not prepare image preview.");
  }

  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, columns, rows);

  if (settings.removeBackground) {
    const imageData = context.getImageData(0, 0, columns, rows);
    const mask = buildForegroundMask(
      imageData.data,
      columns,
      rows,
      settings.backgroundTolerance,
      settings.backgroundCleanup,
    );

    for (let index = 0; index < mask.length; index += 1) {
      const pixelIndex = index * 4;
      const alpha = mask[index];

      if (previewMode === "removed") {
        if (alpha < 0.5) {
          imageData.data[pixelIndex] = Math.round(
            imageData.data[pixelIndex] * 0.35 + 230 * 0.65,
          );
          imageData.data[pixelIndex + 1] = Math.round(
            imageData.data[pixelIndex + 1] * 0.28 + 62 * 0.72,
          );
          imageData.data[pixelIndex + 2] = Math.round(
            imageData.data[pixelIndex + 2] * 0.28 + 52 * 0.72,
          );
          imageData.data[pixelIndex + 3] = 255;
        } else {
          imageData.data[pixelIndex] = Math.round(
            imageData.data[pixelIndex] * 0.96,
          );
          imageData.data[pixelIndex + 1] = Math.round(
            imageData.data[pixelIndex + 1] * 1.03,
          );
          imageData.data[pixelIndex + 2] = Math.round(
            imageData.data[pixelIndex + 2] * 0.96,
          );
          imageData.data[pixelIndex + 3] = 255;
        }
      } else {
        imageData.data[pixelIndex + 3] = Math.round(alpha * 255);
      }
    }

    context.putImageData(imageData, 0, 0);
  }

  return canvas.toDataURL("image/png");
};

export const writeBinaryStl = (triangles: Triangle[], name: string) => {
  const buffer = new ArrayBuffer(84 + triangles.length * 50);
  const view = new DataView(buffer);
  const encoder = new TextEncoder();
  const headerText = `Generated by Photo to STL: ${name}`.slice(0, 80);
  const header = encoder.encode(headerText);

  new Uint8Array(buffer, 0, header.length).set(header);
  view.setUint32(80, triangles.length, true);

  let offset = 84;

  for (const triangle of triangles) {
    const normal = triangleNormal(triangle[0], triangle[1], triangle[2]);
    const values = [
      normal[0],
      normal[1],
      normal[2],
      triangle[0][0],
      triangle[0][1],
      triangle[0][2],
      triangle[1][0],
      triangle[1][1],
      triangle[1][2],
      triangle[2][0],
      triangle[2][1],
      triangle[2][2],
    ];

    for (const value of values) {
      view.setFloat32(offset, value, true);
      offset += 4;
    }

    view.setUint16(offset, 0, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "model/stl" });
};

export const stlFileName = (sourceName: string, kind: ModelKind) => {
  const stem = sourceName
    .replace(/\.[^.]+$/, "")
    .replace(/[^a-z0-9]+/gi, "-")
    .replace(/^-|-$/g, "")
    .toLowerCase();
  const suffix = kind === "body360" ? "360-body" : "relief";

  return `${stem || "portrait"}-${suffix}.stl`;
};
