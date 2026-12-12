import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { AlertTriangle, BookOpen, CheckCircle2, HelpCircle, Loader2, Play, SlidersHorizontal } from "lucide-react";
import { contradictionsApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 8: Contradiction Detection — side-by-side claims grouped by task+dataset with citations.
 */
export default function ContradictionsPage() {
  const { projectId } = useParams();

  const [data, setData] = useState(null);
  const [threshold, setThreshold] = useState(5.0);
  const [labelFilter, setLabelFilter] = useState("all");
  const [loading, setLoading] = useState(true);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  const loadContradictions = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await contradictionsApi.list(projectId, threshold);
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load contradictions");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadContradictions();
  }, [projectId]);

  const handleDetect = async () => {
    setDetecting(true);
    setError("");
    try {
      const res = await contradictionsApi.detect(projectId, threshold);
      setData(res);
    } catch (err) {
      setError(err.message || "Contradiction detection failed");
    } finally {
      setDetecting(false);
    }
  };

  const items = (data?.contradictions || []).filter((item) =>
    labelFilter === "all" ? true : item.label === labelFilter
  );

  const labelBadge = (label) => {
    if (label === "disagree") {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-red-50 text-red-700 border border-red-200">
          <AlertTriangle className="w-3.5 h-3.5" /> Disagree
        </span>
      );
    }
    if (label === "agree") {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
          <CheckCircle2 className="w-3.5 h-3.5" /> Agree
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-slate-100 text-slate-700 border border-slate-200">
        <HelpCircle className="w-3.5 h-3.5" /> Unrelated
      </span>
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Contradiction Detection</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Groups claims by task + dataset, flags metric differences above threshold, and verifies pairs via Gemini.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-2 bg-white border border-slate-300 rounded-xl px-3 py-2 text-xs font-medium text-slate-700">
            <SlidersHorizontal className="w-3.5 h-3.5 text-slate-400" />
            <span>Metric Diff Threshold:</span>
            <input
              type="number"
              min="0"
              step="0.5"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value) || 0)}
              className="w-16 font-semibold text-slate-900 border-b border-slate-300 focus:outline-none text-center"
            />
          </label>

          <button
            onClick={handleDetect}
            disabled={detecting}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-sm font-semibold transition"
          >
            {detecting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            <span>Run Detection</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 bg-white rounded-xl border border-slate-200 px-4 py-3">
        <div className="flex items-center gap-2">
          {["all", "disagree", "agree", "unrelated"].map((lbl) => (
            <button
              key={lbl}
              onClick={() => setLabelFilter(lbl)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold capitalize transition ${
                labelFilter === lbl
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
        {data && (
          <div className="text-xs text-slate-500">
            Evaluated <span className="font-semibold text-slate-800">{data.pairs_evaluated}</span> pair(s) •{" "}
            <span className="font-semibold text-red-600">{data.disagreements_count}</span> disagreement(s)
          </div>
        )}
      </div>

      {loading ? (
        <LoadingState label="Loading claim comparisons..." />
      ) : items.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          No contradiction pairs found for this filter. Make sure at least two papers share a task + dataset and click{" "}
          <span className="font-semibold text-slate-700">Run Detection</span>.
        </div>
      ) : (
        <div className="space-y-4">
          {items.map((item) => (
            <div key={item.id} className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  {labelBadge(item.label)}
                  <span className="px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 font-medium">
                    Task: {item.task || "N/A"}
                  </span>
                  <span className="px-2.5 py-1 rounded-lg bg-slate-100 text-slate-700 font-medium">
                    Dataset: {item.dataset || "N/A"}
                  </span>
                  {item.metric_diff !== null && (
                    <span
                      className={`px-2.5 py-1 rounded-lg font-semibold ${
                        item.numeric_conflict_flagged
                          ? "bg-red-100 text-red-800"
                          : "bg-slate-100 text-slate-700"
                      }`}
                    >
                      Δ {item.metric_name || "Metric"}: {item.metric_diff}
                    </span>
                  )}
                </div>
              </div>

              {/* Side-by-side Claims */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {[item.claim_a, item.claim_b].map((side, idx) => (
                  <div
                    key={`${item.id}-${side.claim_id}-${idx}`}
                    className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-2"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-900">{side.paper_title}</span>
                      {side.page_number && (
                        <button
                          type="button"
                          onClick={() =>
                            setActiveCitation({
                              chunk_id: side.chunk_id,
                              paper_id: side.paper_id,
                              paper_title: side.paper_title,
                              page_number: side.page_number,
                            })
                          }
                          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-brand-50 text-brand-700 hover:bg-brand-100 text-xs font-semibold shrink-0 transition"
                        >
                          <BookOpen className="w-3 h-3" />
                          p. {side.page_number}
                        </button>
                      )}
                    </div>
                    <p className="text-sm text-slate-800 leading-relaxed">{side.claim_text}</p>
                    <div className="text-xs text-slate-500 flex flex-wrap gap-3 pt-1">
                      {side.method && <span>Method: {side.method}</span>}
                      {side.metric_name && side.metric_value !== null && (
                        <span className="font-semibold text-brand-700">
                          {side.metric_name}: {side.metric_value}
                          {side.unit ? ` ${side.unit}` : ""}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>

              <div className="rounded-xl bg-slate-900 text-slate-100 px-4 py-2.5 text-xs leading-relaxed">
                <span className="font-semibold text-brand-400 mr-1.5">Verification Note:</span>
                {item.explanation}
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
