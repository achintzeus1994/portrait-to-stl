import react from "@vitejs/plugin-react";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import fs from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

const projectRoot = fileURLToPath(new URL(".", import.meta.url));
const publicGeneratedRoot = path.join(projectRoot, "public", "generated", "jobs");
const pythonRunner = path.join(projectRoot, "server", "reconstruct.py");

const sendJson = (
  response: ServerResponse,
  statusCode: number,
  payload: unknown,
) => {
  response.statusCode = statusCode;
  response.setHeader("Content-Type", "application/json");
  response.end(JSON.stringify(payload));
};

const readJsonBody = async (request: IncomingMessage) =>
  new Promise<Record<string, unknown>>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;

    request.on("data", (chunk: Buffer) => {
      size += chunk.byteLength;

      if (size > 34 * 1024 * 1024) {
        reject(new Error("Upload is too large for local reconstruction."));
        request.destroy();
        return;
      }

      chunks.push(chunk);
    });

    request.on("end", () => {
      try {
        const text = Buffer.concat(chunks).toString("utf8");
        resolve(text ? JSON.parse(text) : {});
      } catch {
        reject(new Error("Request body was not valid JSON."));
      }
    });

    request.on("error", reject);
  });

const imageExtensionForMime = (mimeType: string) => {
  if (mimeType === "image/jpeg" || mimeType === "image/jpg") {
    return "jpg";
  }

  if (mimeType === "image/webp") {
    return "webp";
  }

  return "png";
};

const saveImageDataUrl = async (
  imageDataUrl: unknown,
  outputDirectory: string,
) => {
  if (typeof imageDataUrl !== "string") {
    throw new Error("No input image was sent.");
  }

  const match = imageDataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);
  if (!match) {
    throw new Error("Input image was not a data URL.");
  }

  const [, mimeType, encodedImage] = match;
  const extension = imageExtensionForMime(mimeType);
  const inputPath = path.join(outputDirectory, `input.${extension}`);
  await writeFile(inputPath, Buffer.from(encodedImage, "base64"));

  return inputPath;
};

const backendStatus = () => {
  const decaRoot =
    process.env.DECA_ROOT ?? path.join(projectRoot, "ml_backends", "DECA");
  const econRoot =
    process.env.ECON_ROOT ?? path.join(projectRoot, "ml_backends", "ECON");
  const decaRequiredFiles = [
    path.join(decaRoot, "demos", "demo_reconstruct.py"),
    path.join(decaRoot, "data", "deca_model.tar"),
    path.join(decaRoot, "data", "generic_model.pkl"),
  ];
  const econRequiredFiles = [
    path.join(econRoot, "apps", "infer.py"),
    path.join(econRoot, "data", "smpl_related", "models", "smpl", "SMPL_NEUTRAL.pkl"),
    path.join(econRoot, "data", "HPS"),
  ];
  const decaMissing = decaRequiredFiles.filter((filePath) => !fs.existsSync(filePath));
  const econMissing = econRequiredFiles.filter((filePath) => !fs.existsSync(filePath));
  const econHardwareMissing =
    process.platform === "darwin" ? ["NVIDIA CUDA GPU for local ECON"] : [];

  return {
    deca: {
      available: decaMissing.length === 0,
      root: decaRoot,
      python: process.env.DECA_PYTHON ?? process.env.AI_RECON_PYTHON ?? "python3",
      missing: decaMissing.map((filePath) => path.relative(decaRoot, filePath)),
    },
    econ: {
      available: econMissing.length === 0 && econHardwareMissing.length === 0,
      root: econRoot,
      python: process.env.ECON_PYTHON ?? process.env.AI_RECON_PYTHON ?? "python3",
      missing: [
        ...econMissing.map((filePath) => path.relative(econRoot, filePath)),
        ...econHardwareMissing,
      ],
    },
    python: process.env.AI_RECON_PYTHON ?? "python3",
  };
};

const runReconstruction = async (
  payload: Record<string, unknown>,
  jobId: string,
  jobDirectory: string,
  inputPath: string,
) =>
  new Promise<Record<string, unknown>>((resolve) => {
    const python = process.env.AI_RECON_PYTHON ?? "python3";
    const args = [
      pythonRunner,
      "--input",
      inputPath,
      "--out-dir",
      jobDirectory,
      "--job-id",
      jobId,
      "--mode",
      String(payload.mode ?? "aiFace"),
      "--height-mm",
      String(payload.targetHeightMm ?? 160),
      "--base-mm",
      String(payload.baseThicknessMm ?? 3),
      "--hair-mm",
      String(payload.hairVolumeMm ?? 4),
      "--eye-detail-mm",
      String(payload.eyeDetailMm ?? 0.45),
      "--body-style",
      String(payload.bodyStyle ?? "bust"),
    ];
    const child = spawn(python, args, {
      cwd: projectRoot,
      env: process.env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    const timeout = setTimeout(() => {
      child.kill("SIGTERM");
    }, 1000 * 60 * 18);

    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString("utf8");
    });
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf8");
    });

    child.on("close", (code) => {
      clearTimeout(timeout);
      try {
        const result = JSON.parse(stdout.trim() || "{}") as Record<string, unknown>;
        const stlFile = typeof result.stlFile === "string" ? result.stlFile : null;
        const meshFile =
          typeof result.meshFile === "string" ? result.meshFile : stlFile;

        const stlPath = stlFile
          ? path.join(jobDirectory, path.basename(stlFile))
          : null;
        const previewStlBase64 =
          stlPath && fs.existsSync(stlPath) && fs.statSync(stlPath).size <= 8 * 1024 * 1024
            ? fs.readFileSync(stlPath).toString("base64")
            : undefined;

        resolve({
          ...result,
          stlUrl: stlFile
            ? `/generated/jobs/${jobId}/${path.basename(stlFile)}`
            : undefined,
          meshUrl: meshFile
            ? `/generated/jobs/${jobId}/${path.basename(meshFile)}`
            : undefined,
          previewStlBase64,
          detail: typeof result.detail === "string" ? result.detail : stderr.trim(),
        });
      } catch {
        resolve({
          ok: false,
          status: "failed",
          backend: "none",
          message:
            code === 0
              ? "The reconstruction worker did not return a result."
              : "The reconstruction worker failed.",
          detail: stderr.trim() || stdout.trim(),
        });
      }
    });

    child.on("error", (error) => {
      clearTimeout(timeout);
      resolve({
        ok: false,
        status: "failed",
        backend: "none",
        message: error.message,
      });
    });
  });

const aiReconstructionPlugin = (): Plugin => ({
  name: "ai-reconstruction-api",
  configureServer(server) {
    server.middlewares.use(async (request, response, next) => {
      const url = new URL(request.url ?? "/", "http://127.0.0.1");

      if (url.pathname === "/api/reconstruct/status") {
        sendJson(response, 200, backendStatus());
        return;
      }

      if (url.pathname !== "/api/reconstruct") {
        next();
        return;
      }

      if (request.method !== "POST") {
        sendJson(response, 405, {
          ok: false,
          status: "failed",
          backend: "none",
          message: "Use POST for reconstruction.",
        });
        return;
      }

      try {
        const payload = await readJsonBody(request);
        const jobId = `${Date.now()}-${randomUUID().slice(0, 8)}`;
        const jobDirectory = path.join(publicGeneratedRoot, jobId);
        await mkdir(jobDirectory, { recursive: true });
        const inputPath = await saveImageDataUrl(payload.imageDataUrl, jobDirectory);
        const result = await runReconstruction(
          payload,
          jobId,
          jobDirectory,
          inputPath,
        );

        sendJson(response, 200, result);
      } catch (error) {
        sendJson(response, 400, {
          ok: false,
          status: "failed",
          backend: "none",
          message:
            error instanceof Error
              ? error.message
              : "Could not prepare reconstruction.",
        });
      }
    });
  },
});

export default defineConfig({
  plugins: [react(), aiReconstructionPlugin()],
});
