import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { BookOpen, Compass, Lightbulb, Loader2, Play } from "lucide-react";
import { gapsApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 10: Research Gaps — clustered limitations & review challenges with LLM gap + direction + citations.
 */
export default function GapsPage() {
  const { projectId } = useParams();

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  const loadGaps = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await gapsApi.list(projectId);
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load research gaps");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadGaps();
  }, [projectId]);

  const handleDetect = async () => {
    setDetecting(true);
    setError("");
    try {
      const res = await gapsApi.detect(projectId, 5);
      setData(res);
    } catch (err) {
      setError(err.message || "Gap detection failed");
    } finally {
      setDetecting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Research Gap Detection</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Embeds paper limitations & review challenges, clusters with scikit-learn, and synthesizes directions via Gemini.
          </p>
        </div>

        <button
          onClick={handleDetect}
          disabled={detecting}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-sm font-semibold transition"
        >
          {detecting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
          <span>Detect Research Gaps</span>
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {loading ? (
        <LoadingState label="Loading research gap clusters..." />
      ) : !data || data.gaps.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          No research gaps synthesized yet. Extract limitations from your papers and click{" "}
          <span className="font-semibold text-slate-700">Detect Research Gaps</span>.
        </div>
      ) : (
        <div className="space-y-5">
          {data.gaps.map((gap) => (
            <div key={gap.id} className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <div className="w-8 h-8 rounded-lg bg-purple-50 text-purple-600 flex items-center justify-center">
                    <Lightbulb className="w-4 h-4" />
                  </div>
                  <span className="text-xs font-semibold uppercase tracking-wider text-purple-700">
                    Cluster #{gap.cluster_id}
                  </span>
                </div>
                <span className="px-3 py-1 rounded-full bg-purple-50 text-purple-700 text-xs font-semibold">
                  Mentioned in {gap.paper_count} {gap.paper_count === 1 ? "paper" : "papers"}
                </span>
              </div>

              <div className="space-y-2">
                <h2 className="text-base font-bold text-slate-900">{gap.gap_statement}</h2>
                <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-4 flex items-start gap-2.5">
                  <Compass className="w-4 h-4 text-emerald-700 mt-0.5 shrink-0" />
                  <div className="text-sm text-emerald-900">
                    <span className="font-semibold">Suggested Research Direction: </span>
                    {gap.suggested_direction}
                  </div>
                </div>
              </div>

              {/* Linked Papers & Pages */}
              <div className="pt-2 border-t border-slate-100 space-y-2">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Linked Evidence ({gap.linked_sources.length} limitation excerpts)
                </div>
                <div className="space-y-2">
                  {gap.linked_sources.map((src) => (
                    <div
                      key={src.limitation_id}
                      className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 flex flex-wrap items-start justify-between gap-3"
                    >
                      <div className="space-y-1 flex-1 min-w-[240px]">
                        <div className="flex items-center gap-2 text-xs">
                          <span className="font-semibold text-slate-900">{src.paper_title}</span>
                          <span className="px-1.5 py-0.5 rounded bg-slate-200 text-slate-700 text-[10px] capitalize">
                            {src.paper_type}
                          </span>
                        </div>
                        <p className="text-xs text-slate-700">{src.limitation_text}</p>
                      </div>

                      {src.page_number && (
                        <button
                          type="button"
                          onClick={() =>
                            setActiveCitation({
                              chunk_id: src.chunk_id,
                              paper_id: src.paper_id,
                              paper_title: src.paper_title,
                              page_number: src.page_number,
                            })
                          }
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-brand-50 text-brand-700 hover:bg-brand-100 text-xs font-semibold shrink-0 transition"
                        >
                          <BookOpen className="w-3 h-3" />
                          p. {src.page_number}
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      <CitationDrawer
        projectId={projectId}
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
