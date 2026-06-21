import { useEffect, useMemo, useRef, useState } from "react";
import DropZone from "./DropZone";
import BeforeAfterSlider from "./BeforeAfterSlider";
import { GradeResponse, downloadClassicalLut, gradeClassical } from "../lib/api";
import { LutRenderer, createLutRenderer, loadImage } from "../lib/webglLut";

export default function Workbench() {
  const [sourceFile, setSourceFile] = useState<File | null>(null);
  const [referenceFile, setReferenceFile] = useState<File | null>(null);
  const [title, setTitle] = useState("my_grade");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [grade, setGrade] = useState<GradeResponse | null>(null);
  const [webglFailed, setWebglFailed] = useState(false);

  const rendererRef = useRef<LutRenderer | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Lazily create the offscreen canvas the BeforeAfterSlider will mount.
  // We reuse it across renders so the WebGL context survives state updates.
  if (!canvasRef.current) {
    canvasRef.current = document.createElement("canvas");
  }

  const sourceUrl = useMemo(
    () => (sourceFile ? URL.createObjectURL(sourceFile) : null),
    [sourceFile],
  );
  const referenceUrl = useMemo(
    () => (referenceFile ? URL.createObjectURL(referenceFile) : null),
    [referenceFile],
  );

  // Revoke object URLs on unmount / replacement to avoid leaks.
  useEffect(() => {
    return () => {
      if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    };
  }, [sourceUrl]);
  useEffect(() => {
    return () => {
      if (referenceUrl) URL.revokeObjectURL(referenceUrl);
    };
  }, [referenceUrl]);

  async function runGrade() {
    if (!sourceFile || !referenceFile) return;
    setBusy(true);
    setError(null);
    try {
      const resp = await gradeClassical(sourceFile, referenceFile, title);
      setGrade(resp);
      await renderWebGL(resp, sourceFile);
    } catch (e) {
      console.error(e);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function renderWebGL(resp: GradeResponse, source: File) {
    if (!canvasRef.current) return;
    try {
      if (!rendererRef.current) {
        rendererRef.current = createLutRenderer(canvasRef.current);
      }
      const sourceImg = await loadImage(URL.createObjectURL(source));
      const atlasImg = await loadImage(`data:image/png;base64,${resp.lut_atlas_png_b64}`);

      rendererRef.current.resize(sourceImg.naturalWidth, sourceImg.naturalHeight);
      rendererRef.current.setSource(sourceImg);
      rendererRef.current.setLut(atlasImg, resp.lut_size);
      rendererRef.current.setMix(1.0);
      rendererRef.current.render();
      setWebglFailed(false);
    } catch (e) {
      console.warn("WebGL preview failed, falling back to backend PNG", e);
      setWebglFailed(true);
    }
  }

  async function handleDownload() {
    if (!sourceFile || !referenceFile) return;
    setBusy(true);
    try {
      await downloadClassicalLut(sourceFile, referenceFile, title);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  // Auto-grade when both files present.
  useEffect(() => {
    if (sourceFile && referenceFile && !busy) {
      runGrade();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sourceFile, referenceFile]);

  const aspectRatio = grade
    ? grade.source_size[0] / grade.source_size[1]
    : 16 / 9;

  return (
    <div className="max-w-6xl mx-auto space-y-8">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <DropZone
          label="Source"
          file={sourceFile}
          previewUrl={sourceUrl}
          onFile={setSourceFile}
        />
        <DropZone
          label="Reference"
          file={referenceFile}
          previewUrl={referenceUrl}
          onFile={setReferenceFile}
        />
      </div>

      {error && (
        <div className="rounded-md border border-red-700 bg-red-950 px-4 py-3 text-sm text-red-200">
          {error}
        </div>
      )}

      {grade && sourceUrl && (
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-4">
            <h2 className="text-lg font-medium">Result</h2>
            <div className="flex items-center gap-3">
              <label className="text-xs text-neutral-400">LUT title</label>
              <input
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                className="bg-neutral-900 border border-neutral-700 rounded px-2 py-1 text-sm font-mono w-48"
                placeholder="my_grade"
              />
              <button
                onClick={handleDownload}
                disabled={busy}
                className="rounded-md bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-neutral-950 font-medium px-4 py-2 text-sm"
              >
                Download .cube
              </button>
            </div>
          </div>

          {webglFailed ? (
            <div className="space-y-2">
              <div className="text-xs text-yellow-400">
                WebGL preview unavailable — showing backend-rendered PNG.
              </div>
              <img
                src={`data:image/png;base64,${grade.graded_png_b64}`}
                alt="graded"
                className="w-full rounded-lg"
              />
            </div>
          ) : (
            <BeforeAfterSlider
              beforeUrl={sourceUrl}
              afterCanvas={canvasRef.current}
              aspectRatio={aspectRatio}
            />
          )}

          <p className="text-xs text-neutral-500 leading-relaxed">
            The before/after split shows the live in-browser WebGL preview applied to the
            full-resolution source. The downloaded <code className="text-neutral-300">.cube</code>{" "}
            file is the same 33³ LUT, ready to drop into DaVinci Resolve, Premiere, Final Cut,
            Photoshop, OBS, or any tool that speaks Adobe Cube v1.0.
          </p>
        </div>
      )}

      {busy && (
        <div className="text-sm text-neutral-400">Working…</div>
      )}

      {!sourceFile || !referenceFile ? (
        <div className="text-sm text-neutral-500">
          Drop a <strong>source</strong> photo and a <strong>reference</strong> still (any
          movie frame or photo whose colour grade you like). The tool will derive a LUT that
          carries the reference's grade across to your source.
        </div>
      ) : null}
    </div>
  );
}
