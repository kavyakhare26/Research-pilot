import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { CheckCircle2, FileText, Loader2, RefreshCw, Sparkles, Trash2, UploadCloud } from "lucide-react";
import { papersApi } from "../api/client";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 4: Multi-PDF upload with live upload progress bar and per-paper extraction status.
 */
export default function UploadPage() {
  const { projectId } = useParams();

  const [papers, setPapers] = useState([]);
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [pipelineStage, setPipelineStage] = useState(""); // "" | "uploading" | "extracting"
  const [uploadProgress, setUploadProgress] = useState(0);
  const [extractingId, setExtractingId] = useState(null);
  const [extractingAll, setExtractingAll] = useState(false);
  const [reprocessingId, setReprocessingId] = useState(null);
  const [reprocessingAll, setReprocessingAll] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [statusMessage, setStatusMessage] = useState("");
  const [error, setError] = useState("");

  const loadPapers = async () => {
    setLoading(true);
    try {
      const data = await papersApi.list(projectId);
      setPapers(data);
      return data;
    } catch (err) {
      setError(err.message || "Failed to load papers");
      return null;
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setError("");
    loadPapers();
  }, [projectId]);

  const handleFileChange = (e) => {
    setSelectedFiles(Array.from(e.target.files || []));
    setError("");
    setStatusMessage("");
  };

  const getPaperExtractionState = (paper) => {
    if (extractingId === paper.id || paper.extraction_status === "processing") return "processing";
    if (paper.extraction_status === "done" || paper.has_extraction || paper.status === "extracted") return "done";
    if (paper.extraction_status === "failed" || paper.status === "failed") return "failed";
    return "uploaded";
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFiles.length) return;

    const filesToUpload = [...selectedFiles];
    const priorIds = new Set(papers.map((p) => p.id));
    setUploading(true);
    setPipelineStage("uploading");
    setUploadProgress(0);
    setError("");
    setStatusMessage("");

    let uploadedItems = [];
    try {
      uploadedItems = await papersApi.upload(projectId, filesToUpload, (pct) => setUploadProgress(pct));
    } catch (err) {
      // Check DB before showing a false upload error if the file actually finished saving before proxy/connection drop
      const refreshed = await loadPapers();
      const targetNames = new Set(filesToUpload.map((f) => f.name));
      const newlySaved = (refreshed || []).filter((p) => !priorIds.has(p.id) && targetNames.has(p.filename));
      if (newlySaved.length > 0 && (err?.kind === "network" || err?.kind === "server" || !err?.status)) {
        uploadedItems = newlySaved.map((p) => ({ paper: p }));
      } else {
        setError(err.message || "PDF upload failed");
        setUploading(false);
        setPipelineStage("");
        return;
      }
    }

    setSelectedFiles([]);
    await loadPapers();

    // Run decoupled structured extraction sequentially so uploads never time out and status updates per paper
    setPipelineStage("extracting");
    let doneCount = 0;
    let failedCount = 0;
    let lastErrorMsg = "";
    for (const item of uploadedItems) {
      const pId = item.paper?.id;
      if (!pId) continue;
      setExtractingId(pId);
      try {
        await papersApi.extract(projectId, pId, false);
        doneCount += 1;
      } catch (err) {
        failedCount += 1;
        lastErrorMsg = err.message || "Structured extraction failed";
      } finally {
        setExtractingId(null);
      }
    }

    await loadPapers();
    setUploading(false);
    setPipelineStage("");

    if (failedCount === 0) {
      setStatusMessage(
        `Uploaded and extracted ${doneCount} PDF(s) — Comparison Matrix, Claims, and Paper Graph updated.`
      );
    } else {
      setStatusMessage(
        doneCount > 0
          ? `Saved ${uploadedItems.length} PDF(s): ${doneCount} extracted, ${failedCount} failed (you can retry failed papers below).`
          : `Saved ${uploadedItems.length} PDF(s) cleanly. Structured extraction did not complete — use Retry extraction below.`
      );
      setError(lastErrorMsg);
    }
  };

  const handleExtractSingle = async (paperId, force = false) => {
    setExtractingId(paperId);
    setError("");
    setStatusMessage("");
    try {
      const res = await papersApi.extract(projectId, paperId, force);
      setStatusMessage(
        `Extracted "${res.paper_title}" (${res.extraction?.paper_type || "paper"}) — ${
          res.extraction?.claims?.length || 0
        } claims, ${res.extraction?.limitations?.length || 0} limitations${res.cached ? " (cached)" : ""}.`
      );
      await loadPapers();
    } catch (err) {
      await loadPapers();
      setError(err.message || "Structured extraction failed");
    } finally {
      setExtractingId(null);
    }
  };

  const handleExtractAll = async () => {
    setExtractingAll(true);
    setError("");
    setStatusMessage("");
    try {
      const allDone = papers.length > 0 && papers.every((p) => getPaperExtractionState(p) === "done");
      const results = await papersApi.extractAll(projectId, allDone);
      const okCount = results.filter((r) => r.extraction_status === "done").length;
      const failItems = results.filter((r) => r.extraction_status === "failed");
      if (failItems.length > 0) {
        setStatusMessage(`Extracted ${okCount}/${results.length} paper(s).`);
        setError(failItems[0].extraction_error || "Some papers failed extraction");
      } else {
        setStatusMessage(`Structured extraction completed for ${okCount} paper(s).`);
      }
      await loadPapers();
    } catch (err) {
      await loadPapers();
      setError(err.message || "Batch extraction failed");
    } finally {
      setExtractingAll(false);
    }
  };

  const handleReprocessPaper = async (paper) => {
    setReprocessingId(paper.id);
    setError("");
    setStatusMessage("");
    try {
      const res = await papersApi.reprocess(projectId, paper.id);
      if (res.extraction_status === "done") {
        setStatusMessage(
          `Re-processed "${res.paper_title}" (${res.chunks_created} chunks) and extracted metadata.`
        );
      } else {
        setStatusMessage(`Rebuilt ${res.chunks_created} chunks for "${res.paper_title}".`);
        if (res.extraction_error) setError(res.extraction_error);
      }
      await loadPapers();
    } catch (err) {
      await loadPapers();
      setError(err.message || "Re-process failed");
    } finally {
      setReprocessingId(null);
    }
  };

  const handleReprocessAll = async () => {
    setReprocessingAll(true);
    setError("");
    setStatusMessage("");
    try {
      const results = await papersApi.reprocessAll(projectId);
      const readyCount = results.filter((r) => r.ingestion_status === "ready").length;
      const failItem = results.find((r) => r.ingestion_error || r.extraction_error);
      setStatusMessage(`Re-processed ${readyCount}/${results.length} paper(s).`);
      if (failItem) {
        setError(failItem.ingestion_error || failItem.extraction_error);
      }
      await loadPapers();
    } catch (err) {
      await loadPapers();
      setError(err.message || "Batch re-process failed");
    } finally {
      setReprocessingAll(false);
    }
  };

  // Smart retry: retry only the stage that failed (ingestion -> vision -> extraction)
  const handleSmartRetry = async (paper) => {
    const ingFailed = paper.ingestion_status === "failed" || (paper.chunk_count || 0) === 0;
    const visFailed = paper.vision_status && paper.vision_status.startsWith("failed");
    const extState = getPaperExtractionState(paper);

    if (ingFailed) {
      await handleReprocessPaper(paper);
      return;
    }

    if (visFailed && extState !== "done") {
      setExtractingId(paper.id);
      setError("");
      setStatusMessage("");
      try {
        await papersApi.processVision(projectId, paper.id, true);
        await papersApi.extract(projectId, paper.id, true);
        setStatusMessage(`Retried Vision & Extraction for "${paper.title}".`);
      } catch (err) {
        setError(err.message || "Retry failed");
      } finally {
        setExtractingId(null);
        await loadPapers();
      }
      return;
    }

    if (visFailed) {
      setExtractingId(paper.id);
      setError("");
      setStatusMessage("");
      try {
        await papersApi.processVision(projectId, paper.id, true);
        setStatusMessage(`Retried Vision for "${paper.title}".`);
      } catch (err) {
        setError(err.message || "Vision retry failed");
      } finally {
        setExtractingId(null);
        await loadPapers();
      }
      return;
    }

    await handleExtractSingle(paper.id, extState === "done");
  };

  const handleDelete = async (paper) => {
    if (!window.confirm(`Delete "${paper.title}" and its chunks/vectors?`)) return;
    setDeletingId(paper.id);
    setError("");
    try {
      await papersApi.remove(projectId, paper.id);
      setPapers((prev) => prev.filter((p) => p.id !== paper.id));
    } catch (err) {
      setError(err.message || "Failed to delete paper");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Upload & Extract Papers</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Parse multi-PDF uploads with PyMuPDF, chunk (~500 tokens), embed into Chroma, and run Pydantic extraction.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={handleReprocessAll}
            disabled={reprocessingAll || extractingAll || papers.length === 0}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-50 text-slate-800 text-sm font-semibold transition"
          >
            {reprocessingAll ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
            <span>Re-process all papers</span>
          </button>
          <button
            onClick={handleExtractAll}
            disabled={extractingAll || reprocessingAll || papers.length === 0}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-sm font-semibold transition"
          >
            {extractingAll ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            <span>Extract All Papers</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {statusMessage && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>{statusMessage}</span>
        </div>
      )}

      {/* Multi-PDF Upload Box */}
      <form onSubmit={handleUpload} className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
        <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-xl p-8 cursor-pointer hover:border-brand-500 hover:bg-brand-50/30 transition">
          <UploadCloud className="w-8 h-8 text-brand-600 mb-2" />
          <span className="text-sm font-semibold text-slate-800">Select one or more PDF papers</span>
          <span className="text-xs text-slate-500 mt-1">
            {selectedFiles.length > 0
              ? `${selectedFiles.length} file(s) selected: ${selectedFiles.map((f) => f.name).join(", ")}`
              : "PDF files only • Parsed page-by-page for exact citations"}
          </span>
          <input type="file" accept=".pdf,application/pdf" multiple onChange={handleFileChange} className="hidden" />
        </label>

        {uploading && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs font-medium text-slate-600">
              <span>
                {pipelineStage === "extracting"
                  ? "Extracting structured metadata & rebuilding graph..."
                  : uploadProgress < 100
                  ? "Uploading PDFs..."
                  : "Saving file & parsing text chunks..."}
              </span>
              <span>{pipelineStage === "extracting" ? "Extracting" : `${uploadProgress}%`}</span>
            </div>
            <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-brand-600 transition-all duration-200"
                style={{ width: `${pipelineStage === "extracting" ? 100 : uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={uploading || selectedFiles.length === 0}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-sm font-semibold transition"
          >
            {uploading && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>
              {pipelineStage === "extracting" ? "Extracting..." : uploading ? "Uploading..." : "Upload & Extract"}
            </span>
          </button>
        </div>
      </form>

      {/* Papers List */}
      <section className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">Workspace Papers ({papers.length})</h2>
        </div>

        {loading ? (
          <LoadingState label="Loading workspace papers..." />
        ) : papers.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500">No PDFs uploaded yet.</div>
        ) : (
          <div className="divide-y divide-slate-100">
            {papers.map((paper) => {
              const extState = getPaperExtractionState(paper);
              const ingStatus = paper.ingestion_status || ((paper.chunk_count || 0) > 0 ? "ready" : "failed");
              const visFailed = Boolean(paper.vision_status && paper.vision_status.startsWith("failed"));
              const anyFailed = ingStatus === "failed" || extState === "failed" || visFailed;
              const badgeLabel =
                extState === "done"
                  ? "Done"
                  : extState === "processing"
                  ? "Extracting"
                  : extState === "failed"
                  ? "Failed"
                  : "Uploaded";
              return (
              <div key={paper.id} className="px-6 py-4 flex flex-wrap items-center justify-between gap-4">
                <div className="flex items-start gap-3 min-w-0 flex-1">
                  <div className="w-9 h-9 rounded-lg bg-slate-100 flex items-center justify-center text-slate-600 shrink-0 mt-0.5">
                    <FileText className="w-4 h-4" />
                  </div>
                  <div className="min-w-0">
                    <h3 className="text-sm font-semibold text-slate-900 truncate">{paper.title}</h3>
                    <div className="text-xs text-slate-500 mt-0.5">
                      {paper.filename} • {paper.page_count} pages • {paper.chunk_count} chunks
                      {paper.images_count > 0 ? ` • ${paper.images_count} images` : ""}
                      {paper.scanned_pages_count > 0 ? ` • ${paper.scanned_pages_count} scanned` : ""}
                    </div>
                    {paper.ingestion_error && (
                      <div className="text-xs text-red-600 font-medium mt-1">
                        Ingestion: {paper.ingestion_error}
                      </div>
                    )}
                    {extState === "failed" && paper.extraction_error && (
                      <div className="text-xs text-red-600 font-medium mt-1">
                        Extraction: {paper.extraction_error}
                      </div>
                    )}
                    {visFailed && (
                      <div className="text-xs text-amber-700 font-medium mt-1">
                        Vision: {paper.vision_status}
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                    {paper.paper_type}
                  </span>
                  <span
                    className={`px-2.5 py-1 rounded-full text-xs font-medium ${
                      ingStatus === "ready"
                        ? "bg-teal-50 text-teal-700"
                        : ingStatus === "failed"
                        ? "bg-red-50 text-red-700"
                        : "bg-blue-50 text-blue-700"
                    }`}
                    title={paper.ingestion_error || `Ingestion: ${ingStatus}`}
                  >
                    ingest: {ingStatus}
                  </span>
                  {paper.vision_status && paper.vision_status !== "deferred" && (
                    <span
                      className={`px-2.5 py-1 rounded-full text-xs font-medium ${
                        paper.vision_status.startsWith("completed")
                          ? "bg-indigo-50 text-indigo-700"
                          : visFailed
                          ? "bg-red-50 text-red-700"
                          : paper.vision_status.includes("no readable") || paper.vision_status.includes("disabled") || paper.vision_status === "pending"
                          ? "bg-amber-50 text-amber-700"
                          : "bg-slate-100 text-slate-600"
                      }`}
                      title="Gemini Vision processing status"
                    >
                      vision: {paper.vision_status}
                    </span>
                  )}
                  <span
                    className={`px-2.5 py-1 rounded-full text-xs font-medium ${
                      extState === "done"
                        ? "bg-emerald-50 text-emerald-700"
                        : extState === "failed"
                        ? "bg-red-50 text-red-700"
                        : "bg-blue-50 text-blue-700"
                    }`}
                    title={paper.extraction_error || undefined}
                  >
                    {badgeLabel}
                  </span>

                  <button
                    onClick={() => handleReprocessPaper(paper)}
                    disabled={reprocessingId === paper.id || reprocessingAll || uploading}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 hover:bg-slate-50 text-xs font-medium text-slate-700 disabled:opacity-50 transition"
                    title="Rebuild chunks from stored text and re-run extraction"
                  >
                    {reprocessingId === paper.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5" />
                    )}
                    <span>{reprocessingId === paper.id ? "Re-processing..." : "Re-process paper"}</span>
                  </button>

                  <button
                    onClick={() => handleSmartRetry(paper)}
                    disabled={extState === "processing" || reprocessingId === paper.id || uploading}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium disabled:opacity-50 transition ${
                      anyFailed
                        ? "border-red-300 text-red-700 hover:bg-red-50"
                        : "border-slate-300 text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {extState === "processing" ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : extState === "done" || anyFailed ? (
                      <RefreshCw className="w-3.5 h-3.5" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5 text-brand-600" />
                    )}
                    <span>
                      {extState === "processing"
                        ? "Extracting..."
                        : anyFailed
                        ? "Retry extraction"
                        : extState === "done"
                        ? "Re-run extraction"
                        : "Extract"}
                    </span>
                  </button>

                  <button
                    onClick={() => handleDelete(paper)}
                    disabled={deletingId === paper.id}
                    className="p-1.5 rounded-lg text-slate-400 hover:text-red-600 hover:bg-red-50 transition disabled:opacity-50"
                    title="Delete paper"
                  >
                    {deletingId === paper.id ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Trash2 className="w-4 h-4" />
                    )}
                  </button>
                </div>
              </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
