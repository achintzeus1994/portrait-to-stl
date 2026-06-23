import { ChangeEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  Cuboid,
  Download,
  ImageUp,
  RefreshCcw,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { ReliefPreview } from "./ReliefPreview";
import {
  getAiBackendStatus,
  isAiMode,
  requestAiReconstruction,
  type AiBackendStatus,
  type AiReconstructionResult,
} from "./aiReconstruction";
import {
  buildBody360Model,
  buildReliefModel,
  createSubjectPreviewUrl,
  stlFileName,
  writeBinaryStl,
  type ReliefMode,
  type ReliefModel,
  type ReliefSettings,
  type AiFaceBodyStyle,
  type SubjectPreviewMode,
} from "./mesh";
import "./styles.css";

interface UploadedImage {
  bitmap: ImageBitmap;
  url: string;
  name: string;
}

const DEFAULT_SETTINGS: ReliefSettings = {
  mode: "aiFace",
  widthMm: 90,
  bodyHeightMm: 160,
  baseThicknessMm: 3,
  reliefDepthMm: 5,
  bodyDepthScale: 0.56,
  bodySegments: 48,
  resolution: 150,
  smoothing: 2,
  contrast: 1.25,
  detailBoost: 0.35,
  edgeFade: 0.08,
  hairVolumeMm: 0,
  eyeDetailMm: 0.45,
  bodyStyle: "bust",
  invert: false,
  removeBackground: true,
  backgroundTolerance: 0.06,
  backgroundCleanup: 1,
};

const MODE_OPTIONS: Array<{ label: string; mode: ReliefMode }> = [
  { label: "AI Face (DECA)", mode: "aiFace" },
  { label: "AI Body (ECON)", mode: "aiBody" },
  { label: "Quick 360", mode: "body360" },
  { label: "Relief", mode: "relief" },
  { label: "Litho", mode: "lithophane" },
];

const AI_MODE_NOTES: Record<Extract<ReliefMode, "aiFace" | "aiBody">, string> = {
  aiFace: "DECA makes a printable head/face mesh from a face photo.",
  aiBody: "ECON makes a clothed full-body mesh from a standing full-body photo and needs NVIDIA CUDA.",
};

type ImagePreviewMode = "original" | SubjectPreviewMode;

const IMAGE_PREVIEW_OPTIONS: Array<{ label: string; mode: ImagePreviewMode }> = [
  { label: "Original", mode: "original" },
  { label: "Cutout", mode: "cutout" },
  { label: "Removed", mode: "removed" },
];

const AI_FACE_BODY_OPTIONS: Array<{ label: string; value: AiFaceBodyStyle }> = [
  { label: "Bust", value: "bust" },
  { label: "Athletic Hero", value: "athleticHero" },
  { label: "Spider Hero", value: "spiderHero" },
  { label: "Dark Hero", value: "darkHero" },
  { label: "Roman Bust", value: "romanBust" },
];

const formatNumber = (value: number, digits = 0) => value.toFixed(digits);

function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadedImage, setUploadedImage] = useState<UploadedImage | null>(null);
  const [processedPreviewUrl, setProcessedPreviewUrl] = useState<string | null>(
    null,
  );
  const [imagePreviewMode, setImagePreviewMode] =
    useState<ImagePreviewMode>("removed");
  const [settings, setSettings] = useState<ReliefSettings>(DEFAULT_SETTINGS);
  const [model, setModel] = useState<ReliefModel | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [aiResult, setAiResult] = useState<AiReconstructionResult | null>(null);
  const [aiBackendStatus, setAiBackendStatus] =
    useState<AiBackendStatus | null>(null);
  const [isAiGenerating, setIsAiGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isAiReconstructionMode = isAiMode(settings.mode);
  const isQuickBodyMode = settings.mode === "body360";
  const isBodyLikeMode = isQuickBodyMode || settings.mode === "aiBody";
  const isBusy = isGenerating || isAiGenerating;
  const canDownloadStl =
    (isAiReconstructionMode && Boolean(aiResult?.stlUrl)) ||
    (!isAiReconstructionMode && Boolean(model));

  useEffect(() => {
    return () => {
      if (uploadedImage?.url) {
        URL.revokeObjectURL(uploadedImage.url);
      }
    };
  }, [uploadedImage?.url]);

  useEffect(() => {
    let cancelled = false;

    getAiBackendStatus()
      .then((status) => {
        if (!cancelled) {
          setAiBackendStatus(status);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAiBackendStatus(null);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!uploadedImage) {
      setProcessedPreviewUrl(null);
      return;
    }

    if (!settings.removeBackground || imagePreviewMode === "original") {
      setProcessedPreviewUrl(uploadedImage.url);
      return;
    }

    try {
      setProcessedPreviewUrl(
        createSubjectPreviewUrl(uploadedImage.bitmap, settings, imagePreviewMode),
      );
    } catch {
      setProcessedPreviewUrl(uploadedImage.url);
    }
  }, [
    settings.backgroundTolerance,
    settings.backgroundCleanup,
    settings.removeBackground,
    imagePreviewMode,
    uploadedImage,
  ]);

  useEffect(() => {
    setAiResult(null);
  }, [
    settings.backgroundCleanup,
    settings.backgroundTolerance,
    settings.baseThicknessMm,
    settings.bodyStyle,
    settings.bodyHeightMm,
    settings.eyeDetailMm,
    settings.hairVolumeMm,
    settings.mode,
    settings.removeBackground,
    uploadedImage,
  ]);

  useEffect(() => {
    if (!uploadedImage || isAiReconstructionMode) {
      setModel((previousModel) => {
        previousModel?.geometry.dispose();
        return null;
      });
      setIsGenerating(false);
      return;
    }

    let cancelled = false;
    setIsGenerating(true);
    setError(null);

    const handle = window.setTimeout(() => {
      try {
        const nextModel =
          settings.mode === "body360"
            ? buildBody360Model(uploadedImage.bitmap, settings)
            : buildReliefModel(uploadedImage.bitmap, settings);

        if (!cancelled) {
          setModel((previousModel) => {
            previousModel?.geometry.dispose();
            return nextModel;
          });
        }
      } catch (buildError) {
        if (!cancelled) {
          setError(
            buildError instanceof Error
              ? buildError.message
              : "Could not generate the model.",
          );
          setModel((previousModel) => {
            previousModel?.geometry.dispose();
            return null;
          });
        }
      } finally {
        if (!cancelled) {
          setIsGenerating(false);
        }
      }
    }, 120);

    return () => {
      cancelled = true;
      window.clearTimeout(handle);
    };
  }, [isAiReconstructionMode, settings, uploadedImage]);

  const modelSummary = useMemo(() => {
    if (isAiReconstructionMode && aiResult?.dimensions && aiResult.stats) {
      const { widthMm, heightMm, thicknessMm } = aiResult.dimensions;

      return {
        size: `${formatNumber(widthMm)} x ${formatNumber(heightMm)} x ${formatNumber(
          thicknessMm,
          1,
        )} mm`,
        detail: aiResult.backend === "deca" ? "DECA head mesh" : "ECON body mesh",
        triangles: aiResult.stats.triangles.toLocaleString(),
        largeForPlate: Math.max(widthMm, heightMm, thicknessMm) > 250,
      };
    }

    if (!model) {
      return null;
    }

    const { widthMm, heightMm, thicknessMm } = model.dimensions;
    const detail =
      model.kind === "body360"
        ? `${model.stats.rows} slices x ${model.stats.columns} sides`
        : `${model.stats.columns} x ${model.stats.rows}`;

    return {
      size: `${formatNumber(widthMm)} x ${formatNumber(heightMm)} x ${formatNumber(
        thicknessMm,
        1,
      )} mm`,
      detail,
      triangles: model.stats.triangles.toLocaleString(),
      largeForPlate: Math.max(widthMm, heightMm, thicknessMm) > 250,
    };
  }, [aiResult, isAiReconstructionMode, model]);

  const updateNumberSetting = (
    key: keyof Pick<
      ReliefSettings,
      | "widthMm"
      | "bodyHeightMm"
      | "baseThicknessMm"
      | "reliefDepthMm"
      | "bodyDepthScale"
      | "bodySegments"
      | "resolution"
      | "smoothing"
      | "contrast"
      | "detailBoost"
      | "edgeFade"
      | "hairVolumeMm"
      | "eyeDetailMm"
      | "backgroundTolerance"
      | "backgroundCleanup"
    >,
    value: number,
  ) => {
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const updateBodyStyle = (bodyStyle: AiFaceBodyStyle) => {
    setSettings((current) => ({ ...current, bodyStyle }));
  };

  const setMode = (mode: ReliefMode) => {
    setSettings((current) => ({
      ...current,
      mode,
      removeBackground:
        mode === "body360" || isAiMode(mode) ? true : current.removeBackground,
    }));
  };

  const loadImageFile = async (file: File) => {
    try {
      const bitmap = await createImageBitmap(file, {
        imageOrientation: "from-image",
      });
      const url = URL.createObjectURL(file);

      setError(null);
      setUploadedImage((current) => {
        if (current?.url) {
          URL.revokeObjectURL(current.url);
        }

        current?.bitmap.close();
        return { bitmap, url, name: file.name };
      });
    } catch {
      setError("That image could not be opened.");
    }
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";

    if (!file) {
      return;
    }

    await loadImageFile(file);
  };

  const loadDemoPortrait = async () => {
    const file = await createDemoBodyFile();
    await loadImageFile(file);
  };

  const generateAiModel = async () => {
    if (!uploadedImage || !isAiReconstructionMode) {
      return;
    }

    setIsAiGenerating(true);
    setError(null);
    setAiResult(null);

    try {
      const result = await requestAiReconstruction({
        image: uploadedImage.bitmap,
        fileName: uploadedImage.name,
        settings,
      });

      setAiResult(result);
      if (!result.ok) {
        setError(result.message);
      }
    } catch (buildError) {
      setError(
        buildError instanceof Error
          ? buildError.message
          : "Could not start AI reconstruction.",
      );
    } finally {
      setIsAiGenerating(false);
    }
  };

  const downloadStl = () => {
    if (!uploadedImage) {
      return;
    }

    if (isAiReconstructionMode && aiResult?.stlUrl) {
      const anchor = document.createElement("a");
      anchor.href = aiResult.stlUrl;
      anchor.download =
        aiResult.fileName ?? stlFileName(uploadedImage.name, "body360");
      anchor.click();
      return;
    }

    if (!model) {
      return;
    }

    const filename = stlFileName(uploadedImage.name, model.kind);
    const blob = writeBinaryStl(model.triangles, filename);
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const resetSettings = () => {
    setSettings(DEFAULT_SETTINGS);
  };

  const aiBackendLabel = settings.mode === "aiFace" ? "DECA" : "ECON";
  const activeAiBackend =
    settings.mode === "aiFace" ? aiBackendStatus?.deca : aiBackendStatus?.econ;
  const aiBackendReady = Boolean(activeAiBackend?.available);
  const aiModeNote = isAiMode(settings.mode)
    ? AI_MODE_NOTES[settings.mode]
    : "";
  const aiSetupHints =
    aiResult?.setup ??
    activeAiBackend?.missing?.map((item) => `Missing: ${item}`) ??
    [];

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brandIcon" aria-hidden="true">
            <Cuboid size={22} />
          </span>
          <div>
            <h1>Photo to STL</h1>
            <p>{uploadedImage?.name ?? "No image selected"}</p>
          </div>
        </div>

        <div className="topbarActions">
          <input
            ref={fileInputRef}
            className="fileInput"
            type="file"
            accept="image/png,image/jpeg,image/webp,image/heic,image/heif,image/*"
            onChange={handleFileChange}
          />
          <button
            className="button secondary"
            type="button"
            title="Load demo"
            onClick={loadDemoPortrait}
          >
            <Sparkles size={18} />
            <span>Demo</span>
          </button>
          <button
            className="button secondary"
            type="button"
            title="Upload image"
            onClick={() => fileInputRef.current?.click()}
          >
            <ImageUp size={18} />
            <span>Upload</span>
          </button>
          <button
            className="button primary"
            type="button"
            title="Download STL"
            disabled={!canDownloadStl || isBusy}
            onClick={downloadStl}
          >
            <Download size={18} />
            <span>STL</span>
          </button>
        </div>
      </header>

      <main className="workspace">
        <aside className="controlsPanel">
          <section className="sourcePanel" aria-label="Source image">
            <div className="thumbnailFrame">
              {uploadedImage ? (
                <img src={processedPreviewUrl ?? uploadedImage.url} alt="" />
              ) : (
                <div className="thumbnailEmpty">Body Photo</div>
              )}
            </div>
            <div className="previewSwitch" aria-label="Image preview">
              {IMAGE_PREVIEW_OPTIONS.map(({ label, mode }) => (
                <button
                  key={mode}
                  className={imagePreviewMode === mode ? "active" : ""}
                  type="button"
                  disabled={!settings.removeBackground && mode !== "original"}
                  onClick={() => setImagePreviewMode(mode)}
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="modeSwitch" aria-label="Mode">
              {MODE_OPTIONS.map(({ label, mode }) => (
                <button
                  key={mode}
                  className={settings.mode === mode ? "active" : ""}
                  type="button"
                  onClick={() => setMode(mode)}
                >
                  {label}
                </button>
              ))}
            </div>
          </section>

          <section className="controlSection" aria-label="Model controls">
            <div className="sectionHeader">
              <SlidersHorizontal size={17} />
              <h2>Model</h2>
              <button
                className="iconButton"
                type="button"
                title="Reset controls"
                onClick={resetSettings}
              >
                <RefreshCcw size={16} />
              </button>
            </div>

            {isAiReconstructionMode ? (
              <>
                <RangeControl
                  label="Print height"
                  value={settings.bodyHeightMm}
                  min={60}
                  max={220}
                  step={1}
                  suffix="mm"
                  onChange={(value) =>
                    updateNumberSetting("bodyHeightMm", value)
                  }
                />
                <RangeControl
                  label="Base"
                  value={settings.baseThicknessMm}
                  min={1}
                  max={8}
                  step={0.1}
                  suffix="mm"
                  digits={1}
                  onChange={(value) =>
                    updateNumberSetting("baseThicknessMm", value)
                  }
                />
                <button
                  className="button aiAction"
                  type="button"
                  disabled={!uploadedImage || isAiGenerating}
                  onClick={generateAiModel}
                >
                  <Sparkles size={18} />
                  <span>{isAiGenerating ? "Generating" : "AI Mesh"}</span>
                </button>
                {settings.mode === "aiFace" && (
                  <>
                    <SelectControl
                      label="Body"
                      value={settings.bodyStyle}
                      options={AI_FACE_BODY_OPTIONS}
                      onChange={updateBodyStyle}
                    />
                    <RangeControl
                      label="Hair"
                      value={settings.hairVolumeMm}
                      min={0}
                      max={10}
                      step={0.5}
                      suffix="mm"
                      digits={1}
                      onChange={(value) =>
                        updateNumberSetting("hairVolumeMm", value)
                      }
                    />
                    <RangeControl
                      label="Eyes"
                      value={settings.eyeDetailMm}
                      min={0}
                      max={2.5}
                      step={0.1}
                      suffix="mm"
                      digits={1}
                      onChange={(value) =>
                        updateNumberSetting("eyeDetailMm", value)
                      }
                    />
                  </>
                )}
                <div className="backendStatus">
                  <span>{aiBackendLabel}</span>
                  <strong className={aiBackendReady ? "ready" : "missing"}>
                    {aiBackendReady ? "ready" : "setup needed"}
                  </strong>
                </div>
                <p className="backendNote">
                  {aiModeNote}
                </p>
                {aiSetupHints.length > 0 && (
                  <div className="setupList">
                    {aiSetupHints.slice(0, 3).map((item) => (
                      <span key={item}>{item}</span>
                    ))}
                  </div>
                )}
              </>
            ) : isQuickBodyMode ? (
              <>
                <RangeControl
                  label="Height"
                  value={settings.bodyHeightMm}
                  min={80}
                  max={220}
                  step={1}
                  suffix="mm"
                  onChange={(value) =>
                    updateNumberSetting("bodyHeightMm", value)
                  }
                />
                <RangeControl
                  label="Base"
                  value={settings.baseThicknessMm}
                  min={1}
                  max={7}
                  step={0.1}
                  suffix="mm"
                  digits={1}
                  onChange={(value) =>
                    updateNumberSetting("baseThicknessMm", value)
                  }
                />
                <RangeControl
                  label="Depth"
                  value={settings.bodyDepthScale}
                  min={0.25}
                  max={0.95}
                  step={0.01}
                  digits={2}
                  onChange={(value) =>
                    updateNumberSetting("bodyDepthScale", value)
                  }
                />
                <RangeControl
                  label="Slices"
                  value={settings.resolution}
                  min={90}
                  max={220}
                  step={1}
                  onChange={(value) => updateNumberSetting("resolution", value)}
                />
                <RangeControl
                  label="Sides"
                  value={settings.bodySegments}
                  min={24}
                  max={72}
                  step={2}
                  onChange={(value) =>
                    updateNumberSetting("bodySegments", value)
                  }
                />
              </>
            ) : (
              <>
                <RangeControl
                  label="Width"
                  value={settings.widthMm}
                  min={45}
                  max={180}
                  step={1}
                  suffix="mm"
                  onChange={(value) => updateNumberSetting("widthMm", value)}
                />
                <RangeControl
                  label="Base"
                  value={settings.baseThicknessMm}
                  min={1}
                  max={5}
                  step={0.1}
                  suffix="mm"
                  digits={1}
                  onChange={(value) =>
                    updateNumberSetting("baseThicknessMm", value)
                  }
                />
                <RangeControl
                  label="Depth"
                  value={settings.reliefDepthMm}
                  min={1}
                  max={9}
                  step={0.1}
                  suffix="mm"
                  digits={1}
                  onChange={(value) =>
                    updateNumberSetting("reliefDepthMm", value)
                  }
                />
                <RangeControl
                  label="Detail"
                  value={settings.resolution}
                  min={80}
                  max={220}
                  step={1}
                  onChange={(value) => updateNumberSetting("resolution", value)}
                />
              </>
            )}
          </section>

          <section className="controlSection" aria-label="Image controls">
            <div className="sectionHeader compact">
              <h2>Surface</h2>
            </div>

            <div className="toggleRow">
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={settings.removeBackground}
                  onChange={(event) => {
                    const enabled = event.target.checked;
                    setImagePreviewMode(enabled ? "removed" : "original");
                    setSettings((current) => ({
                      ...current,
                      removeBackground: enabled,
                    }));
                  }}
                />
                <span>Remove BG</span>
              </label>
              {!isBodyLikeMode && !isAiReconstructionMode && (
                <label className="toggle">
                  <input
                    type="checkbox"
                    checked={settings.invert}
                    onChange={(event) =>
                      setSettings((current) => ({
                        ...current,
                        invert: event.target.checked,
                      }))
                    }
                  />
                  <span>Invert</span>
                </label>
              )}
            </div>

            <RangeControl
              label="BG tolerance"
              value={settings.backgroundTolerance}
              min={0.02}
              max={0.32}
              step={0.01}
              digits={2}
              onChange={(value) =>
                updateNumberSetting("backgroundTolerance", value)
              }
            />
            <RangeControl
              label="BG cleanup"
              value={settings.backgroundCleanup}
              min={0}
              max={5}
              step={1}
              onChange={(value) =>
                updateNumberSetting("backgroundCleanup", value)
              }
            />
            {!isBodyLikeMode && !isAiReconstructionMode && (
              <RangeControl
                label="Contrast"
                value={settings.contrast}
                min={0.5}
                max={2.4}
                step={0.05}
                digits={2}
                onChange={(value) => updateNumberSetting("contrast", value)}
              />
            )}
            {!isAiReconstructionMode && (
              <>
                <RangeControl
                  label="Texture"
                  value={settings.detailBoost}
                  min={0}
                  max={1}
                  step={0.01}
                  digits={2}
                  onChange={(value) => updateNumberSetting("detailBoost", value)}
                />
                <RangeControl
                  label="Smooth"
                  value={settings.smoothing}
                  min={0}
                  max={5}
                  step={1}
                  onChange={(value) => updateNumberSetting("smoothing", value)}
                />
              </>
            )}
            {!isBodyLikeMode && !isAiReconstructionMode && (
              <RangeControl
                label="Edge fade"
                value={settings.edgeFade}
                min={0}
                max={0.25}
                step={0.01}
                digits={2}
                onChange={(value) => updateNumberSetting("edgeFade", value)}
              />
            )}
          </section>
        </aside>

        <section className="viewerPanel" aria-label="3D preview">
          <ReliefPreview
            model={isAiReconstructionMode ? null : model}
            externalMeshUrl={
              isAiReconstructionMode
                ? aiResult?.stlUrl ?? aiResult?.meshUrl ?? null
                : null
            }
            externalFallbackMeshUrl={
              isAiReconstructionMode && aiResult?.meshUrl !== aiResult?.stlUrl
                ? aiResult?.meshUrl ?? null
                : null
            }
            externalStlBase64={
              isAiReconstructionMode ? aiResult?.previewStlBase64 ?? null : null
            }
            emptyLabel={
              uploadedImage && isAiReconstructionMode
                ? "Generate AI mesh"
                : "Upload portrait"
            }
            isGenerating={isBusy}
          />

          <div className="statusStrip">
            {error ? (
              <span className="errorText">{error}</span>
            ) : modelSummary ? (
              <>
                <span>{modelSummary.size}</span>
                <span>{modelSummary.detail}</span>
                <span>{modelSummary.triangles} triangles</span>
                {modelSummary.largeForPlate && (
                  <span className="warningText">Scale before printing</span>
                )}
              </>
            ) : aiResult?.message ? (
              <span>{aiResult.message}</span>
            ) : (
              <span>Ready</span>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

interface RangeControlProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  suffix?: string;
  digits?: number;
  onChange: (value: number) => void;
}

function RangeControl({
  label,
  value,
  min,
  max,
  step,
  suffix = "",
  digits = 0,
  onChange,
}: RangeControlProps) {
  return (
    <label className="rangeControl">
      <span className="rangeHeader">
        <span>{label}</span>
        <output>
          {formatNumber(value, digits)}
          {suffix}
        </output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

interface SelectControlProps<T extends string> {
  label: string;
  value: T;
  options: Array<{ label: string; value: T }>;
  onChange: (value: T) => void;
}

function SelectControl<T extends string>({
  label,
  value,
  options,
  onChange,
}: SelectControlProps<T>) {
  return (
    <label className="selectControl">
      <span>{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value as T)}
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export default App;

async function createDemoBodyFile() {
  const canvas = document.createElement("canvas");
  canvas.width = 900;
  canvas.height = 1300;

  const context = canvas.getContext("2d");
  if (!context) {
    throw new Error("Could not prepare demo image.");
  }

  const sky = context.createLinearGradient(0, 0, 0, canvas.height);
  sky.addColorStop(0, "#bfd9e6");
  sky.addColorStop(0.52, "#e8ded2");
  sky.addColorStop(1, "#cfd9c4");
  context.fillStyle = sky;
  context.fillRect(0, 0, canvas.width, canvas.height);

  context.fillStyle = "#9ebaa1";
  context.fillRect(0, 1110, canvas.width, 190);

  context.fillStyle = "#2a211e";
  context.beginPath();
  context.ellipse(450, 190, 84, 96, 0, 0, Math.PI * 2);
  context.fill();

  const faceGradient = context.createRadialGradient(450, 220, 30, 450, 230, 86);
  faceGradient.addColorStop(0, "#f1c6a6");
  faceGradient.addColorStop(1, "#9c684c");
  context.fillStyle = faceGradient;
  context.beginPath();
  context.ellipse(450, 245, 76, 96, 0, 0, Math.PI * 2);
  context.fill();

  context.fillStyle = "#2d3940";
  context.beginPath();
  context.moveTo(350, 360);
  context.quadraticCurveTo(450, 310, 550, 360);
  context.lineTo(590, 720);
  context.quadraticCurveTo(450, 770, 310, 720);
  context.closePath();
  context.fill();

  context.strokeStyle = "#9c684c";
  context.lineWidth = 58;
  context.lineCap = "round";
  context.beginPath();
  context.moveTo(338, 400);
  context.quadraticCurveTo(270, 550, 315, 755);
  context.stroke();
  context.beginPath();
  context.moveTo(562, 400);
  context.quadraticCurveTo(630, 550, 585, 755);
  context.stroke();

  context.fillStyle = "#26333d";
  context.beginPath();
  context.moveTo(365, 720);
  context.lineTo(445, 720);
  context.lineTo(430, 1118);
  context.lineTo(342, 1118);
  context.closePath();
  context.fill();
  context.beginPath();
  context.moveTo(455, 720);
  context.lineTo(535, 720);
  context.lineTo(558, 1118);
  context.lineTo(470, 1118);
  context.closePath();
  context.fill();

  context.fillStyle = "#1e2427";
  context.fillRect(326, 1096, 128, 42);
  context.fillRect(456, 1096, 132, 42);

  context.fillStyle = "#3b2b26";
  context.beginPath();
  context.ellipse(422, 244, 12, 8, 0, 0, Math.PI * 2);
  context.ellipse(478, 244, 12, 8, 0, 0, Math.PI * 2);
  context.fill();

  context.strokeStyle = "#723d37";
  context.lineWidth = 7;
  context.beginPath();
  context.moveTo(420, 292);
  context.quadraticCurveTo(450, 315, 482, 292);
  context.stroke();

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, "image/png"),
  );

  if (!blob) {
    throw new Error("Could not create demo image.");
  }

  return new File([blob], "demo-body.png", { type: "image/png" });
}
