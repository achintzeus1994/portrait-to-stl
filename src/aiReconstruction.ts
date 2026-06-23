import { createSubjectPreviewUrl, type ReliefMode, type ReliefSettings } from "./mesh";

export type AiReconstructionMode = Extract<ReliefMode, "aiFace" | "aiBody">;

export interface AiBackendStatus {
  deca: {
    available: boolean;
    root: string;
    python?: string;
    missing?: string[];
  };
  econ: {
    available: boolean;
    root: string;
    python?: string;
    missing?: string[];
  };
  python: string;
}

export interface AiReconstructionResult {
  ok: boolean;
  status: "ready" | "setup_required" | "failed";
  backend: "deca" | "econ" | "none";
  message: string;
  detail?: string;
  meshUrl?: string;
  stlUrl?: string;
  previewStlBase64?: string;
  fileName?: string;
  dimensions?: {
    widthMm: number;
    heightMm: number;
    thicknessMm: number;
  };
  stats?: {
    vertices: number;
    faces: number;
    triangles: number;
  };
  setup?: string[];
}

export const isAiMode = (mode: ReliefMode): mode is AiReconstructionMode =>
  mode === "aiFace" || mode === "aiBody";

export const imageBitmapToDataUrl = (
  image: ImageBitmap,
  maxSide = 1600,
  mimeType = "image/jpeg",
  quality = 0.94,
) => {
  const scale = Math.min(1, maxSide / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));

  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Could not prepare AI input image.");
  }

  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  return canvas.toDataURL(mimeType, quality);
};

export const buildAiInputDataUrl = (
  image: ImageBitmap,
  settings: ReliefSettings,
) => {
  if (!settings.removeBackground) {
    return imageBitmapToDataUrl(image);
  }

  return createSubjectPreviewUrl(image, settings, "cutout", 1600);
};

export const getAiBackendStatus = async () => {
  const response = await fetch("/api/reconstruct/status");

  if (!response.ok) {
    throw new Error("Could not read AI backend status.");
  }

  return (await response.json()) as AiBackendStatus;
};

export const requestAiReconstruction = async ({
  image,
  fileName,
  settings,
}: {
  image: ImageBitmap;
  fileName: string;
  settings: ReliefSettings;
}) => {
  if (!isAiMode(settings.mode)) {
    throw new Error("AI reconstruction requires AI Face or AI Body mode.");
  }

  const response = await fetch("/api/reconstruct", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      mode: settings.mode,
      fileName,
      imageDataUrl: buildAiInputDataUrl(image, settings),
      targetHeightMm: settings.bodyHeightMm,
      baseThicknessMm: settings.baseThicknessMm,
      hairVolumeMm: settings.hairVolumeMm,
      eyeDetailMm: settings.eyeDetailMm,
      bodyStyle: settings.bodyStyle,
      removeBackground: settings.removeBackground,
    }),
  });

  const result = (await response.json()) as AiReconstructionResult;

  if (!response.ok && result.status !== "setup_required") {
    return {
      ...result,
      ok: false,
      status: "failed" as const,
    };
  }

  return result;
};
