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
  const [uploadProgress, setUploadProgress] = useState(0);
  const [extractingId, setExtractingId] = useState(null);
  const [extractingAll, setExtractingAll] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [statusMessage, setStatusMessage] = useState("");
  const [error, setError] = useState("");

  const loadPapers = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await papersApi.list(projectId);
      setPapers(data);
    } catch (err) {
      setError(err.message || "Failed to load papers");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadPapers();
  }, [projectId]);

  const handleFileChange = (e) => {
    setSelectedFiles(Array.from(e.target.files || []));
    setError("");
    setStatusMessage("");
  };

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFiles.length) return;

    setUploading(true);
    setUploadProgress(0);
    setError("");
    setStatusMessage("");
    try {
      const uploaded = await papersApi.upload(projectId, selectedFiles, (pct) => setUploadProgress(pct));
      setStatusMessage(`Uploaded and ingested ${uploaded.length} PDF(s) into Chroma & PostgreSQL.`);
      setSelectedFiles([]);
      await loadPapers();
    } catch (err) {
      setError(err.message || "PDF upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleExtractSingle = async (paperId, force = false) => {
    setExtractingId(paperId);
    setError("");
    setStatusMessage("");
    try {
      const res = await papersApi.extract(projectId, paperId, force);
      setStatusMessage(
        `Extracted "${res.paper_title}" (${res.extraction.paper_type}) — ${res.extraction.claims.length} claims, ${res.extraction.limitations.length} limitations${
          res.cached ? " (cached)" : ""
        }.`
      );
      await loadPapers();
    } catch (err) {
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
      const results = await papersApi.extractAll(projectId, false);
      setStatusMessage(`Structured extraction completed for ${results.length} paper(s).`);
      await loadPapers();
    } catch (err) {
      setError(err.message || "Batch extraction failed");
    } finally {
      setExtractingAll(false);
    }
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
        <button
          onClick={handleExtractAll}
          disabled={extractingAll || papers.length === 0}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-sm font-semibold transition"
        >
          {extractingAll ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
          <span>Extract All Papers</span>
        </button>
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
              <span>{uploadProgress < 100 ? "Uploading PDFs..." : "Parsing, chunking & embedding in Chroma..."}</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-brand-600 transition-all duration-200"
                style={{ width: `${uploadProgress}%` }}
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
            <span>Upload & Ingest</span>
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
            {papers.map((paper) => (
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
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                    {paper.paper_type}
                  </span>
                  {paper.vision_status && (
                    <span
                      className={`px-2.5 py-1 rounded-full text-xs font-medium ${
                        paper.vision_status.startsWith("completed")
                          ? "bg-indigo-50 text-indigo-700"
                          : paper.vision_status.includes("no readable") || paper.vision_status.includes("disabled")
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
                      paper.status === "extracted"
                        ? "bg-emerald-50 text-emerald-700"
                        : paper.status === "failed"
                        ? "bg-red-50 text-red-700"
                        : "bg-blue-50 text-blue-700"
                    }`}
                  >
                    {paper.status}
                  </span>

                  <button
                    onClick={() => handleExtractSingle(paper.id, paper.has_extraction)}
                    disabled={extractingId === paper.id}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 hover:bg-slate-50 text-xs font-medium text-slate-700 disabled:opacity-50 transition"
                  >
                    {extractingId === paper.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : paper.has_extraction ? (
                      <RefreshCw className="w-3.5 h-3.5" />
                    ) : (
                      <Sparkles className="w-3.5 h-3.5 text-brand-600" />
                    )}
                    <span>{paper.has_extraction ? "Re-extract" : "Extract"}</span>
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
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
