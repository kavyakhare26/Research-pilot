import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { BookOpen, Filter } from "lucide-react";
import { claimsApi, papersApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 7: Claims table with paper, clickable page citation, dataset, method, metric, and value/unit.
 */
export default function ClaimsPage() {
  const { projectId } = useParams();

  const [claims, setClaims] = useState([]);
  const [papers, setPapers] = useState([]);
  const [selectedPaperId, setSelectedPaperId] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  useEffect(() => {
    let active = true;
    papersApi
      .list(projectId)
      .then((list) => {
        if (active) setPapers(list);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [projectId]);

  useEffect(() => {
    let active = true;
    async function loadClaims() {
      setLoading(true);
      setError("");
      try {
        const data = await claimsApi.list(projectId, selectedPaperId || null);
        if (active) setClaims(data);
      } catch (err) {
        if (active) setError(err.message || "Failed to load claims");
      } finally {
        if (active) setLoading(false);
      }
    }
    loadClaims();
    return () => {
      active = false;
    };
  }, [projectId, selectedPaperId]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Extracted Claims</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Every extracted claim includes its paper, method, dataset, metric value/unit, and clickable source page.
          </p>
        </div>

        <div className="flex items-center gap-2 bg-white border border-slate-300 rounded-xl px-3 py-2 text-sm">
          <Filter className="w-4 h-4 text-slate-400" />
          <select
            value={selectedPaperId}
            onChange={(e) => setSelectedPaperId(e.target.value)}
            className="bg-transparent text-slate-700 focus:outline-none max-w-[260px]"
          >
            <option value="">All Papers ({claims.length})</option>
            {papers.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {loading ? (
        <LoadingState label="Loading extracted claims..." />
      ) : claims.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          No extracted claims found. Upload PDFs and run structured extraction first.
        </div>
      ) : (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-sm">
            <thead className="bg-slate-50">
              <tr>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Paper</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Citation</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Claim</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Method</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Dataset</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Metric</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 align-top">
              {claims.map((c) => (
                <tr key={c.id} className="hover:bg-slate-50/70">
                  <td className="px-4 py-3 max-w-[200px]">
                    <div className="font-medium text-slate-900">{c.paper_title}</div>
                    <span className="text-[11px] text-slate-500 capitalize">{c.paper_type}</span>
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap">
                    {c.page_number ? (
                      <button
                        type="button"
                        onClick={() =>
                          setActiveCitation({
                            chunk_id: c.chunk_id,
                            paper_id: c.paper_id,
                            paper_title: c.paper_title,
                            page_number: c.page_number,
                          })
                        }
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-brand-50 text-brand-700 hover:bg-brand-100 text-xs font-semibold transition"
                      >
                        <BookOpen className="w-3 h-3" />
                        p. {c.page_number}
                      </button>
                    ) : (
                      <span className="text-slate-400">—</span>
                    )}
                  </td>
                  <td className="px-4 py-3 max-w-md text-slate-800">{c.claim_text}</td>
                  <td className="px-4 py-3 text-slate-700">{c.method || "—"}</td>
                  <td className="px-4 py-3 text-slate-700">{c.dataset || "—"}</td>
                  <td className="px-4 py-3 text-slate-700">{c.metric_name || "—"}</td>
                  <td className="px-4 py-3 whitespace-nowrap font-semibold text-brand-700">
                    <div>
                      {c.metric_value !== null && c.metric_value !== undefined
                        ? `${c.metric_value}${c.unit ? ` ${c.unit}` : ""}`
                        : "—"}
                    </div>
                    {c.source_type === "vision" && (
                      <span
                        className="mt-1 inline-flex items-center px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 text-[10px] font-semibold"
                        title="Extracted via Gemini Vision from a figure or table (lower confidence)"
                      >
                        from figure/table
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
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
