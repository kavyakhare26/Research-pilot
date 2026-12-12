import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { BookOpen, Calculator, Loader2, RefreshCw, ShieldCheck } from "lucide-react";
import { evidenceApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 9: Evidence Strength Score (0-100) per paper and claim with transparent reasons.
 */
export default function EvidencePage() {
  const { projectId } = useParams();

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [computing, setComputing] = useState(false);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  const loadEvidence = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await evidenceApi.get(projectId);
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load evidence scores");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadEvidence();
  }, [projectId]);

  const handleCompute = async () => {
    setComputing(true);
    setError("");
    try {
      const res = await evidenceApi.compute(projectId);
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to compute evidence scores");
    } finally {
      setComputing(false);
    }
  };

  const tierStyle = (tier) => {
    if (tier === "Strong") return "bg-emerald-50 text-emerald-700 border-emerald-200";
    if (tier === "Moderate") return "bg-amber-50 text-amber-700 border-amber-200";
    return "bg-red-50 text-red-700 border-red-200";
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Evidence Strength Scores</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Transparent 0–100 audit score based on dataset size, real-world testing, code availability, and multi-dataset evaluation.
          </p>
        </div>
        <button
          onClick={handleCompute}
          disabled={computing}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-sm font-semibold transition"
        >
          {computing ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
          <span>Recompute Scores</span>
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {data && (
        <div className="bg-slate-900 text-slate-100 rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <Calculator className="w-5 h-5 text-brand-400 mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-brand-400">Scoring Formula</div>
              <div className="text-sm text-slate-200 mt-0.5">{data.formula_description}</div>
            </div>
          </div>
          <div className="text-right">
            <div className="text-xs text-slate-400">Project Average</div>
            <div className="text-2xl font-bold text-white">{data.average_score} / 100</div>
          </div>
        </div>
      )}

      {loading ? (
        <LoadingState label="Calculating evidence strength scores..." />
      ) : !data || data.papers.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          No papers found in this workspace. Upload and extract papers first.
        </div>
      ) : (
        <div className="space-y-4">
          {data.papers.map((paper) => (
            <div key={paper.paper_id} className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="w-5 h-5 text-brand-600" />
                    <h2 className="text-base font-bold text-slate-900">{paper.paper_title}</h2>
                    <span className="px-2 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                      {paper.paper_type}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    Datasets: {paper.dataset_count} • Size: {paper.dataset_size || "unknown"}
                  </p>
                </div>

                <div className="flex items-center gap-3">
                  <span className={`px-3 py-1 rounded-full text-xs font-semibold border ${tierStyle(paper.tier)}`}>
                    {paper.tier}
                  </span>
                  <div className="text-2xl font-bold text-slate-900">
                    {paper.score}
                    <span className="text-sm font-normal text-slate-400">/100</span>
                  </div>
                </div>
              </div>

              {/* Reasons Breakdown */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {paper.reasons.map((r) => (
                  <div key={r.criterion} className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-1">
                    <div className="flex items-center justify-between text-xs font-semibold text-slate-800">
                      <span>{r.criterion}</span>
                      <span className="text-brand-700">
                        {r.points}/{r.max_points}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 leading-snug">{r.reason}</p>
                  </div>
                ))}
              </div>

              {/* Per-Claim Inherited Evidence Score */}
              {paper.claims.length > 0 && (
                <div className="pt-3 border-t border-slate-100">
                  <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                    Claims Grounded in This Evidence ({paper.claims.length})
                  </div>
                  <div className="space-y-1.5">
                    {paper.claims.map((c) => (
                      <div
                        key={c.claim_id}
                        className="flex items-center justify-between gap-3 text-xs bg-slate-50 rounded-lg px-3 py-2"
                      >
                        <span className="text-slate-700">{c.claim_text}</span>
                        <div className="flex items-center gap-2 shrink-0">
                          {c.page_number && (
                            <button
                              type="button"
                              onClick={() =>
                                setActiveCitation({
                                  paper_id: paper.paper_id,
                                  paper_title: paper.paper_title,
                                  page_number: c.page_number,
                                })
                              }
                              className="inline-flex items-center gap-1 text-brand-600 hover:underline font-medium"
                            >
                              <BookOpen className="w-3 h-3" /> p. {c.page_number}
                            </button>
                          )}
                          <span className="font-semibold text-slate-800">{c.score}/100</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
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
