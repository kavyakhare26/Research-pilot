import React, { useEffect, useState } from "react";
import { BookOpen, FileImage, FileText, Hash, Loader2, X } from "lucide-react";
import { buildApiImageUrl, citationsApi } from "../api/client";

/**
 * Slide-over side panel that fetches and displays the exact source chunk(s)
 * when a user clicks any [Paper, page] citation.
 */
export default function CitationDrawer({ projectId, citation, onClose }) {
  const [chunks, setChunks] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!citation || !projectId) {
      return;
    }

    let active = true;
    async function loadSource() {
      setLoading(true);
      setError("");
      setChunks([]);
      try {
        if (citation.chunk_id) {
          const single = await citationsApi.getChunk(projectId, citation.chunk_id);
          if (active) setChunks([single]);
        } else if (citation.paper_id && citation.page_number) {
          const list = await citationsApi.getPageChunks(projectId, citation.paper_id, citation.page_number);
          if (active) setChunks(list);
        } else {
          if (active) setError("Citation does not reference a chunk ID or paper page.");
        }
      } catch (err) {
        if (active) setError(err.message || "Failed to load source chunk");
      } finally {
        if (active) setLoading(false);
      }
    }

    loadSource();
    return () => {
      active = false;
    };
  }, [projectId, citation]);

  if (!citation) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/35 backdrop-blur-[1px]">
      <div className="w-full max-w-xl bg-white h-full shadow-2xl border-l border-slate-200 flex flex-col">
        <div className="px-5 py-4 border-b border-slate-200 flex items-start justify-between gap-4 bg-slate-50">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-brand-600">
              <BookOpen className="w-3.5 h-3.5" />
              <span>Source Verification</span>
            </div>
            <h3 className="mt-1 text-base font-semibold text-slate-900 truncate">
              {citation.paper_title || "Source Paper"}
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Page {citation.page_number || "?"}
              {citation.chunk_id ? ` • Chunk #${citation.chunk_id}` : ""}
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-200/70 transition"
            aria-label="Close citation panel"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {loading && (
            <div className="flex items-center gap-2.5 text-sm text-slate-600 py-8 justify-center">
              <Loader2 className="w-4 h-4 animate-spin text-brand-600" />
              <span>Loading exact source chunk...</span>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
              {error}
            </div>
          )}

          {!loading &&
            !error &&
            chunks.map((chunk) => (
              <div
                key={chunk.chunk_id}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 border-b border-slate-200 pb-2">
                  <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                    {chunk.image_path ? (
                      <FileImage className="w-3.5 h-3.5 text-brand-600" />
                    ) : (
                      <FileText className="w-3.5 h-3.5 text-brand-600" />
                    )}
                    <span>
                      Page {chunk.page_number} (Chunk {chunk.chunk_index})
                    </span>
                    {chunk.chunk_type && chunk.chunk_type !== "text" && (
                      <span className="px-2 py-0.5 rounded-md bg-amber-50 text-amber-800 border border-amber-200 text-[10px] font-semibold uppercase">
                        from {chunk.chunk_type}
                      </span>
                    )}
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Hash className="w-3 h-3" />
                    {chunk.token_count} tokens • {chunk.chroma_id}
                  </span>
                </div>

                {chunk.image_path && (
                  <div className="rounded-lg border border-slate-200 bg-white p-2 flex justify-center">
                    <img
                      src={buildApiImageUrl(`/api/projects/${projectId}/chunks/${chunk.chunk_id}/image`)}
                      alt={`${chunk.paper_title} page ${chunk.page_number}`}
                      className="max-h-96 object-contain rounded"
                    />
                  </div>
                )}

                <p className="text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
                  {chunk.content}
                </p>
              </div>
            ))}
        </div>
      </div>
    </div>
  );
}
