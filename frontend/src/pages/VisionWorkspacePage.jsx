import React, { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  BarChart2,
  BookOpen,
  CheckCircle2,
  Eye,
  FileImage,
  Filter,
  ImagePlus,
  Loader2,
  MessageSquare,
  PlusCircle,
  RefreshCw,
  ScanLine,
  Search,
  Send,
  Sparkles,
  Table2,
  X,
} from "lucide-react";
import { buildApiImageUrl, visionApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/** Renders table_rows JSON (array of objects or array of arrays) as a clean HTML table. */
function ExtractedTableView({ rows }) {
  if (!Array.isArray(rows) || rows.length === 0) return null;

  const isObjRows = typeof rows[0] === "object" && !Array.isArray(rows[0]) && rows[0] !== null;
  const headers = isObjRows
    ? Array.from(new Set(rows.flatMap((r) => Object.keys(r || {}))))
    : rows[0].map((_, idx) => `Col ${idx + 1}`);

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-200">
      <table className="min-w-full divide-y divide-slate-200 text-xs">
        <thead className="bg-slate-50">
          <tr>
            {headers.map((h) => (
              <th key={h} className="px-3 py-2 text-left font-semibold text-slate-700 whitespace-nowrap">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100 bg-white">
          {rows.map((row, rIdx) => (
            <tr key={rIdx} className="hover:bg-slate-50/70">
              {isObjRows
                ? headers.map((h) => (
                    <td key={h} className="px-3 py-2 text-slate-700 whitespace-nowrap">
                      {row?.[h] !== undefined && row?.[h] !== null ? String(row[h]) : "—"}
                    </td>
                  ))
                : (Array.isArray(row) ? row : [row]).map((cell, cIdx) => (
                    <td key={cIdx} className="px-3 py-2 text-slate-700 whitespace-nowrap">
                      {cell !== undefined && cell !== null ? String(cell) : "—"}
                    </td>
                  ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TypeBadge({ type }) {
  const styles = {
    table: "bg-emerald-50 text-emerald-700 border-emerald-200",
    chart: "bg-indigo-50 text-indigo-700 border-indigo-200",
    figure: "bg-sky-50 text-sky-700 border-sky-200",
  };
  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border capitalize ${
        styles[type] || styles.figure
      }`}
    >
      {type === "table" ? <Table2 className="w-3 h-3" /> : type === "chart" ? <BarChart2 className="w-3 h-3" /> : <FileImage className="w-3 h-3" />}
      {type}
    </span>
  );
}

/**
 * Vision Workspace: gallery, filters, detail inspection, single-image re-run,
 * add-to-comparison, custom image upload + Q&A, and per-paper vision status.
 */
export default function VisionWorkspacePage() {
  const { projectId } = useParams();

  const [workspace, setWorkspace] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Filters
  const [paperFilter, setPaperFilter] = useState("all");
  const [typeFilter, setTypeFilter] = useState("all");
  const [pageFilter, setPageFilter] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  // Selected item detail drawer + item actions
  const [selectedItem, setSelectedItem] = useState(null);
  const [rerunningId, setRerunningId] = useState(null);
  const [addingId, setAddingId] = useState(null);
  const [activeCitation, setActiveCitation] = useState(null);

  // "Ask about this image" inside detail panel
  const [itemChatOpen, setItemChatOpen] = useState(false);
  const [itemQuestion, setItemQuestion] = useState("");
  const [itemAsking, setItemAsking] = useState(false);
  const [itemChatMessages, setItemChatMessages] = useState([]);

  // Custom image upload form
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadQuestion, setUploadQuestion] = useState("");
  const [uploading, setUploading] = useState(false);

  const loadVisionWorkspace = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await visionApi.list(projectId);
      setWorkspace(data);
      if (selectedItem) {
        const refreshed = (data.items || []).find((it) => it.item_id === selectedItem.item_id);
        if (refreshed) setSelectedItem(refreshed);
      }
    } catch (err) {
      setError(err.message || "Failed to load Vision Workspace");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadVisionWorkspace();
  }, [projectId]);

  const filteredItems = useMemo(() => {
    const items = workspace?.items || [];
    const q = searchQuery.trim().toLowerCase();
    const pg = pageFilter.trim() ? Number(pageFilter.trim()) : null;

    return items.filter((item) => {
      if (paperFilter !== "all") {
        if (paperFilter === "custom" && item.source_kind !== "custom_upload") return false;
        if (paperFilter !== "custom" && String(item.paper_id) !== paperFilter) return false;
      }
      if (typeFilter !== "all" && item.type !== typeFilter) return false;
      if (pg !== null && !Number.isNaN(pg) && item.page_number !== pg) return false;
      if (q) {
        const hay = [
          item.paper_title,
          item.description,
          JSON.stringify(item.visible_numbers || []),
          JSON.stringify(item.table_rows || []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [workspace, paperFilter, typeFilter, pageFilter, searchQuery]);

  const openDetail = (item) => {
    setSelectedItem(item);
    setItemChatOpen(false);
    setItemQuestion("");
    setItemChatMessages(
      item.question && item.answer
        ? [
            { role: "user", text: item.question },
            { role: "assistant", text: item.answer },
          ]
        : []
    );
  };

  const handleRerunVision = async (item) => {
    if (!item.chunk_id) return;
    setRerunningId(item.chunk_id);
    setError("");
    setNotice("");
    try {
      const updated = await visionApi.rerun(projectId, item.chunk_id);
      setNotice(`Re-ran Gemini Vision on "${item.paper_title}" (p. ${item.page_number}).`);
      setSelectedItem(updated);
      await loadVisionWorkspace();
    } catch (err) {
      setError(err.message || "Failed to re-run vision on image");
    } finally {
      setRerunningId(null);
    }
  };

  const handleAddToComparison = async (item) => {
    if (!item.chunk_id) return;
    setAddingId(item.chunk_id);
    setError("");
    setNotice("");
    try {
      const res = await visionApi.addToComparison(projectId, item.chunk_id);
      setNotice(res.message);
    } catch (err) {
      setError(err.message || "Failed to add vision numbers to Comparison Matrix");
    } finally {
      setAddingId(null);
    }
  };

  const handleAskItem = async (e) => {
    e.preventDefault();
    const q = itemQuestion.trim();
    if (!q || !selectedItem || itemAsking) return;

    setItemAsking(true);
    setError("");
    setItemQuestion("");
    setItemChatMessages((prev) => [...prev, { role: "user", text: q }]);

    try {
      const res = await visionApi.ask(projectId, {
        question: q,
        chunkId: selectedItem.chunk_id,
        uploadId: selectedItem.upload_id,
      });
      setItemChatMessages((prev) => [...prev, { role: "assistant", text: res.answer, cached: res.cached }]);
    } catch (err) {
      setError(err.message || "Failed to answer question about this image");
    } finally {
      setItemAsking(false);
    }
  };

  const handleUploadCustomImage = async (e) => {
    e.preventDefault();
    if (!uploadFile || uploading) return;

    setUploading(true);
    setError("");
    setNotice("");
    try {
      const created = await visionApi.uploadImage(projectId, {
        image: uploadFile,
        question: uploadQuestion,
        title: uploadTitle,
      });
      setUploadFile(null);
      setUploadTitle("");
      setUploadQuestion("");
      setNotice(`Saved "${created.paper_title}" to Vision Workspace gallery.`);
      await loadVisionWorkspace();
      openDetail(created);
    } catch (err) {
      setError(err.message || "Failed to upload and analyze image");
    } finally {
      setUploading(false);
    }
  };

  const summary = workspace?.summary;
  const papers = workspace?.papers || [];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2.5">
            <Eye className="w-6 h-6 text-brand-600" />
            <span>Vision Workspace</span>
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Inspect extracted figures, charts, tables, scanned pages, and upload screenshots for Gemini Vision Q&amp;A.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          {workspace && (
            <span
              className={`px-3 py-1 rounded-full text-xs font-semibold ${
                workspace.vision_enabled ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"
              }`}
            >
              {workspace.vision_enabled ? "Vision Enabled" : "Vision Disabled (VISION_ENABLED=false)"}
            </span>
          )}
          <button
            type="button"
            onClick={loadVisionWorkspace}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {notice && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>{notice}</span>
          </div>
          <Link to={`/projects/${projectId}/table`} className="text-xs font-semibold text-emerald-800 underline">
            View Comparison Table
          </Link>
        </div>
      )}

      {/* Summary Counts */}
      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
          {[
            { label: "Total Gallery Items", value: summary.total_images, icon: FileImage, tone: "text-brand-600" },
            { label: "Tables Found", value: summary.tables_found, icon: Table2, tone: "text-emerald-600" },
            { label: "Charts & Figures", value: summary.charts_found + summary.figures_found, icon: BarChart2, tone: "text-sky-600" },
            { label: "Scanned Pages", value: summary.scanned_pages, icon: ScanLine, tone: "text-purple-600" },
            { label: "Uploaded Images", value: summary.custom_uploads, icon: ImagePlus, tone: "text-amber-600" },
          ].map((tile) => {
            const Icon = tile.icon;
            return (
              <div key={tile.label} className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-500">{tile.label}</span>
                  <Icon className={`w-4 h-4 ${tile.tone}`} />
                </div>
                <div className="mt-2 text-2xl font-bold text-slate-900">{tile.value}</div>
              </div>
            );
          })}
        </div>
      )}

      {/* Upload Own Image + Paper Vision Status */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <form onSubmit={handleUploadCustomImage} className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-3.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <ImagePlus className="w-4 h-4 text-brand-600" />
            <span>Upload Your Own Image (Screenshot, Chart, or Table)</span>
          </div>

          <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-xl p-4 cursor-pointer hover:border-brand-500 hover:bg-brand-50/30 transition text-center">
            <span className="text-xs font-semibold text-slate-700">
              {uploadFile ? `Selected: ${uploadFile.name}` : "Click to choose PNG, JPG, or WEBP image"}
            </span>
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,image/gif"
              onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
              className="hidden"
            />
          </label>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <input
              type="text"
              value={uploadTitle}
              onChange={(e) => setUploadTitle(e.target.value)}
              placeholder="Optional title (e.g. Table 2 Screenshot)"
              className="px-3 py-2 text-xs border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
            <input
              type="text"
              value={uploadQuestion}
              onChange={(e) => setUploadQuestion(e.target.value)}
              placeholder="Optional question about this image..."
              className="px-3 py-2 text-xs border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
          </div>

          <div className="flex justify-end">
            <button
              type="submit"
              disabled={!uploadFile || uploading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-xs font-semibold transition"
            >
              {uploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
              <span>{uploading ? "Analyzing with Gemini Vision..." : "Upload & Analyze"}</span>
            </button>
          </div>
        </form>

        {/* Per-Paper Vision Processing Status */}
        <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">Per-Paper Vision Status &amp; Counts</h2>
          {papers.length === 0 ? (
            <div className="flex-1 flex items-center justify-center text-xs text-slate-500 py-6">
              No papers uploaded to this workspace yet.
            </div>
          ) : (
            <div className="overflow-y-auto max-h-52 divide-y divide-slate-100">
              {papers.map((p) => (
                <div key={p.paper_id} className="py-2.5 flex items-center justify-between gap-3 text-xs">
                  <div className="min-w-0">
                    <div className="font-semibold text-slate-800 truncate">{p.title}</div>
                    <div className="text-slate-500 mt-0.5">
                      {p.images_count} image(s) • {p.tables_count} table(s) • {p.scanned_pages_count} scanned page(s)
                    </div>
                  </div>
                  <span
                    className={`px-2.5 py-0.5 rounded-full font-medium shrink-0 ${
                      (p.vision_status || "").startsWith("completed")
                        ? "bg-emerald-50 text-emerald-700"
                        : (p.vision_status || "").includes("processing")
                        ? "bg-indigo-50 text-indigo-700"
                        : (p.vision_status || "").includes("no readable") || (p.vision_status || "").includes("disabled")
                        ? "bg-amber-50 text-amber-700"
                        : "bg-slate-100 text-slate-600"
                    }`}
                  >
                    {p.vision_status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Filters */}
      <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm flex flex-wrap items-center gap-3">
        <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600">
          <Filter className="w-3.5 h-3.5 text-brand-600" />
          <span>Filters:</span>
        </div>

        <select
          value={paperFilter}
          onChange={(e) => setPaperFilter(e.target.value)}
          className="px-3 py-1.5 text-xs border border-slate-300 rounded-xl bg-white focus:outline-none focus:ring-2 focus:ring-brand-500"
        >
          <option value="all">All Papers &amp; Uploads</option>
          {papers.map((p) => (
            <option key={p.paper_id} value={String(p.paper_id)}>
              {p.title}
            </option>
          ))}
          <option value="custom">Uploaded Screenshots</option>
        </select>

        <select
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          className="px-3 py-1.5 text-xs border border-slate-300 rounded-xl bg-white focus:outline-none focus:ring-2 focus:ring-brand-500"
        >
          <option value="all">All Types</option>
          <option value="figure">Figure</option>
          <option value="table">Table</option>
          <option value="chart">Chart</option>
        </select>

        <input
          type="number"
          min={1}
          value={pageFilter}
          onChange={(e) => setPageFilter(e.target.value)}
          placeholder="Page #"
          className="w-24 px-3 py-1.5 text-xs border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
        />

        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search descriptions, numbers, or table values..."
            className="w-full pl-8 pr-3 py-1.5 text-xs border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
          />
        </div>
      </div>

      {/* Gallery */}
      {loading ? (
        <LoadingState label="Loading extracted figures, charts, and tables..." />
      ) : filteredItems.length === 0 ? (
        <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-12 text-center space-y-2">
          <FileImage className="w-10 h-10 text-slate-300 mx-auto" />
          <div className="text-sm font-semibold text-slate-700">No vision items match your current filters</div>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            Upload PDFs with figures/tables or upload your own screenshot above to inspect them here.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-5">
          {filteredItems.map((item) => (
            <button
              key={item.item_id}
              type="button"
              onClick={() => openDetail(item)}
              className="text-left bg-white rounded-2xl border border-slate-200 hover:border-brand-400 hover:shadow-md transition overflow-hidden flex flex-col"
            >
              <div className="h-44 bg-slate-100 flex items-center justify-center overflow-hidden border-b border-slate-100">
                <img
                  src={buildApiImageUrl(item.image_url)}
                  alt={`${item.paper_title} p.${item.page_number}`}
                  className="w-full h-full object-contain bg-white"
                  loading="lazy"
                />
              </div>
              <div className="p-4 space-y-2 flex-1 flex flex-col justify-between">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <TypeBadge type={item.type} />
                    <span className="text-[11px] font-semibold text-slate-500">
                      {item.source_kind === "custom_upload" ? "Uploaded" : `p. ${item.page_number}`}
                    </span>
                  </div>
                  <h3 className="text-xs font-semibold text-slate-900 line-clamp-1">{item.paper_title}</h3>
                  <p className="text-xs text-slate-600 line-clamp-2">{item.description || "No description extracted."}</p>
                </div>
                <div className="pt-2 border-t border-slate-100 flex items-center justify-between text-[11px]">
                  <span className="px-2 py-0.5 rounded-md bg-amber-50 text-amber-800 font-medium">from figure/table</span>
                  <span className="text-brand-600 font-semibold">Inspect →</span>
                </div>
              </div>
            </button>
          ))}
        </div>
      )}

      {/* Detail Side Panel */}
      {selectedItem && (
        <div className="fixed inset-0 z-40 flex justify-end bg-slate-900/40 backdrop-blur-[1px]">
          <div className="w-full max-w-2xl bg-white h-full shadow-2xl border-l border-slate-200 flex flex-col">
            <div className="px-5 py-4 border-b border-slate-200 flex items-start justify-between gap-4 bg-slate-50">
              <div className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <TypeBadge type={selectedItem.type} />
                  <span className="px-2 py-0.5 rounded-md bg-amber-50 text-amber-800 border border-amber-200 text-[11px] font-semibold">
                    from figure/table (lower confidence)
                  </span>
                </div>
                <h3 className="text-base font-bold text-slate-900 truncate">{selectedItem.paper_title}</h3>
                <div className="flex items-center gap-3 text-xs text-slate-500">
                  <span>{selectedItem.source_kind === "custom_upload" ? "Custom workspace upload" : `Page ${selectedItem.page_number}`}</span>
                  {selectedItem.paper_id && (
                    <button
                      type="button"
                      onClick={() =>
                        setActiveCitation({
                          chunk_id: selectedItem.chunk_id,
                          paper_id: selectedItem.paper_id,
                          paper_title: selectedItem.paper_title,
                          page_number: selectedItem.page_number,
                          chunk_type: selectedItem.type,
                          image_path: selectedItem.image_url,
                        })
                      }
                      className="inline-flex items-center gap-1 text-brand-600 hover:underline font-semibold"
                    >
                      <BookOpen className="w-3.5 h-3.5" />
                      <span>Open Source Page (p. {selectedItem.page_number})</span>
                    </button>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedItem(null)}
                className="p-1.5 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-200/70 transition"
                aria-label="Close detail panel"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              {/* Full Image */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-2 flex justify-center">
                <img
                  src={buildApiImageUrl(selectedItem.image_url)}
                  alt={selectedItem.paper_title}
                  className="max-h-96 object-contain rounded-lg"
                />
              </div>

              {/* Action Buttons */}
              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  onClick={() => setItemChatOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 text-white text-xs font-semibold transition"
                >
                  <MessageSquare className="w-3.5 h-3.5" />
                  <span>Ask about this image</span>
                </button>

                {selectedItem.chunk_id && (
                  <>
                    <button
                      type="button"
                      onClick={() => handleAddToComparison(selectedItem)}
                      disabled={addingId === selectedItem.chunk_id}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-50 text-slate-700 text-xs font-semibold transition"
                    >
                      {addingId === selectedItem.chunk_id ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <PlusCircle className="w-3.5 h-3.5 text-emerald-600" />
                      )}
                      <span>Add to comparison</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => handleRerunVision(selectedItem)}
                      disabled={rerunningId === selectedItem.chunk_id}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-50 text-slate-700 text-xs font-semibold transition"
                    >
                      {rerunningId === selectedItem.chunk_id ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <RefreshCw className="w-3.5 h-3.5 text-brand-600" />
                      )}
                      <span>Re-run vision</span>
                    </button>
                  </>
                )}
              </div>

              {/* Inline Image Chat */}
              {itemChatOpen && (
                <div className="rounded-xl border border-brand-200 bg-brand-50/40 p-4 space-y-3">
                  <div className="text-xs font-semibold text-brand-800">Ask Gemini Vision about this image</div>
                  {itemChatMessages.length > 0 && (
                    <div className="space-y-2 max-h-48 overflow-y-auto">
                      {itemChatMessages.map((m, idx) => (
                        <div
                          key={idx}
                          className={`rounded-lg px-3 py-2 text-xs whitespace-pre-wrap ${
                            m.role === "user" ? "bg-slate-900 text-white ml-8" : "bg-white border border-slate-200 text-slate-800 mr-8"
                          }`}
                        >
                          {m.text}
                        </div>
                      ))}
                    </div>
                  )}
                  <form onSubmit={handleAskItem} className="flex gap-2">
                    <input
                      type="text"
                      value={itemQuestion}
                      onChange={(e) => setItemQuestion(e.target.value)}
                      placeholder="Ask about a bar value, axis, legend, or table row..."
                      className="flex-1 px-3 py-2 text-xs bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
                    />
                    <button
                      type="submit"
                      disabled={itemAsking || itemQuestion.trim().length < 2}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-xs font-semibold"
                    >
                      {itemAsking ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
                      <span>Ask</span>
                    </button>
                  </form>
                </div>
              )}

              {/* Gemini Description */}
              <div className="space-y-1.5">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Gemini Vision Description</h4>
                <p className="text-sm text-slate-800 bg-slate-50 rounded-xl border border-slate-200 p-3.5 leading-relaxed">
                  {selectedItem.description || "No description available."}
                </p>
              </div>

              {/* Visible Numbers */}
              {selectedItem.visible_numbers?.length > 0 && (
                <div className="space-y-1.5">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Extracted Numbers ({selectedItem.visible_numbers.length})
                  </h4>
                  <div className="flex flex-wrap gap-2">
                    {selectedItem.visible_numbers.map((num, idx) => (
                      <span
                        key={idx}
                        className="px-2.5 py-1 rounded-lg bg-slate-100 border border-slate-200 text-xs text-slate-800"
                      >
                        {typeof num === "object" && num !== null
                          ? `${num.label || num.name || "Value"}: ${num.value ?? JSON.stringify(num)}`
                          : String(num)}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Table Rows */}
              {selectedItem.table_rows?.length > 0 && (
                <div className="space-y-1.5">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Extracted Table ({selectedItem.table_rows.length} rows)
                  </h4>
                  <ExtractedTableView rows={selectedItem.table_rows} />
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      <CitationDrawer projectId={projectId} citation={activeCitation} onClose={() => setActiveCitation(null)} />
    </div>
  );
}
