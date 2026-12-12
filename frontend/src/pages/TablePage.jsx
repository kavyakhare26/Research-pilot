import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { ArrowDown, ArrowUp, ArrowUpDown, BookOpen, Check, X } from "lucide-react";
import { matrixApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 6: Sortable Comparison Matrix across papers (paper, type, method, dataset, metrics, limitations).
 */
export default function TablePage() {
  const { projectId } = useParams();

  const [matrix, setMatrix] = useState(null);
  const [sortBy, setSortBy] = useState("title");
  const [order, setOrder] = useState("asc");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  useEffect(() => {
    let active = true;
    async function loadMatrix() {
      setLoading(true);
      setError("");
      try {
        const data = await matrixApi.get(projectId, { sort_by: sortBy, order });
        if (active) setMatrix(data);
      } catch (err) {
        if (active) setError(err.message || "Failed to load comparison matrix");
      } finally {
        if (active) setLoading(false);
      }
    }
    loadMatrix();
    return () => {
      active = false;
    };
  }, [projectId, sortBy, order]);

  const toggleSort = (col) => {
    if (sortBy === col) {
      setOrder((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(col);
      setOrder("asc");
    }
  };

  const SortIcon = ({ col }) => {
    if (sortBy !== col) return <ArrowUpDown className="w-3.5 h-3.5 text-slate-400" />;
    return order === "asc" ? (
      <ArrowUp className="w-3.5 h-3.5 text-brand-600" />
    ) : (
      <ArrowDown className="w-3.5 h-3.5 text-brand-600" />
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Comparison Matrix</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            {matrix
              ? `${matrix.extracted_papers} of ${matrix.total_papers} papers structured-extracted`
              : "Compare methods, datasets, metrics, and limitations side by side."}
          </p>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {loading ? (
        <LoadingState label="Loading comparison matrix..." />
      ) : !matrix || matrix.rows.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          No papers in this workspace yet. Upload and extract papers to populate the comparison table.
        </div>
      ) : (
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-sm">
            <thead className="bg-slate-50">
              <tr>
                {[
                  { key: "title", label: "Paper" },
                  { key: "paper_type", label: "Type" },
                  { key: "method", label: "Method" },
                  { key: "dataset", label: "Dataset" },
                  { key: "dataset_size_num", label: "Size" },
                ].map((col) => (
                  <th key={col.key} className="px-4 py-3 text-left font-semibold text-slate-700 whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => toggleSort(col.key)}
                      className="inline-flex items-center gap-1.5 hover:text-brand-600 transition"
                    >
                      <span>{col.label}</span>
                      <SortIcon col={col.key} />
                    </button>
                  </th>
                ))}
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Metrics</th>
                <th className="px-4 py-3 text-left font-semibold text-slate-700">Limitations</th>
                <th className="px-4 py-3 text-center font-semibold text-slate-700">
                  <button
                    type="button"
                    onClick={() => toggleSort("real_world_tested")}
                    className="inline-flex items-center gap-1 hover:text-brand-600"
                  >
                    <span>Real-World</span>
                    <SortIcon col="real_world_tested" />
                  </button>
                </th>
                <th className="px-4 py-3 text-center font-semibold text-slate-700">
                  <button
                    type="button"
                    onClick={() => toggleSort("code_available")}
                    className="inline-flex items-center gap-1 hover:text-brand-600"
                  >
                    <span>Code</span>
                    <SortIcon col="code_available" />
                  </button>
                </th>
                <th className="px-4 py-3 text-center font-semibold text-slate-700">
                  <button
                    type="button"
                    onClick={() => toggleSort("evidence_score")}
                    className="inline-flex items-center gap-1 hover:text-brand-600"
                  >
                    <span>Evidence</span>
                    <SortIcon col="evidence_score" />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 align-top">
              {matrix.rows.map((row) => (
                <tr key={row.paper_id} className="hover:bg-slate-50/70">
                  <td className="px-4 py-3.5 max-w-[220px]">
                    <div className="font-semibold text-slate-900 leading-snug">{row.title}</div>
                    <div className="text-xs text-slate-400 mt-0.5">
                      {row.page_count}p • {row.claims_count} claims
                    </div>
                  </td>
                  <td className="px-4 py-3.5 whitespace-nowrap">
                    <span className="px-2 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                      {row.paper_type}
                    </span>
                  </td>
                  <td className="px-4 py-3.5 max-w-[200px] text-slate-700">{row.method || "—"}</td>
                  <td className="px-4 py-3.5 max-w-[180px] text-slate-700">{row.dataset || "—"}</td>
                  <td className="px-4 py-3.5 whitespace-nowrap text-slate-700">{row.dataset_size || "—"}</td>
                  <td className="px-4 py-3.5 min-w-[200px]">
                    {row.metrics.length === 0 ? (
                      <span className="text-slate-400">—</span>
                    ) : (
                      <ul className="space-y-1">
                        {row.metrics.map((m, idx) => (
                          <li key={idx} className="text-xs">
                            <span className="font-medium text-slate-800">{m.name}:</span>{" "}
                            <span className="text-brand-700 font-semibold">{m.raw_value}</span>
                            {m.unit ? ` ${m.unit}` : ""}
                            {m.source_type === "vision" && (
                              <span
                                className="ml-1.5 inline-flex items-center px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 text-[10px] font-semibold"
                                title="Extracted via Gemini Vision from a figure or table (lower confidence)"
                              >
                                from figure/table
                              </span>
                            )}
                            {m.page_number && (
                              <button
                                type="button"
                                onClick={() =>
                                  setActiveCitation({
                                    paper_id: row.paper_id,
                                    paper_title: row.title,
                                    page_number: m.page_number,
                                  })
                                }
                                className="ml-1.5 text-[11px] text-brand-600 hover:underline"
                              >
                                [p. {m.page_number}]
                              </button>
                            )}
                          </li>
                        ))}
                      </ul>
                    )}
                  </td>
                  <td className="px-4 py-3.5 min-w-[240px]">
                    {row.limitations.length === 0 ? (
                      <span className="text-slate-400">—</span>
                    ) : (
                      <ul className="space-y-1.5">
                        {row.limitations.map((lim) => (
                          <li key={lim.id} className="text-xs text-slate-700 leading-snug">
                            • {lim.limitation_text}
                            {lim.page_number && (
                              <button
                                type="button"
                                onClick={() =>
                                  setActiveCitation({
                                    paper_id: row.paper_id,
                                    paper_title: row.title,
                                    page_number: lim.page_number,
                                  })
                                }
                                className="ml-1.5 inline-flex items-center gap-0.5 text-[11px] font-medium text-brand-600 hover:underline"
                              >
                                <BookOpen className="w-3 h-3" /> p. {lim.page_number}
                              </button>
                            )}
                          </li>
                        ))}
                      </ul>
                    )}
                  </td>
                  <td className="px-4 py-3.5 text-center">
                    {row.real_world_tested ? (
                      <Check className="w-4 h-4 text-emerald-600 mx-auto" />
                    ) : (
                      <X className="w-4 h-4 text-slate-300 mx-auto" />
                    )}
                  </td>
                  <td className="px-4 py-3.5 text-center">
                    {row.code_available ? (
                      <Check className="w-4 h-4 text-emerald-600 mx-auto" />
                    ) : (
                      <X className="w-4 h-4 text-slate-300 mx-auto" />
                    )}
                  </td>
                  <td className="px-4 py-3.5 text-center whitespace-nowrap font-semibold text-slate-800">
                    {row.evidence_score !== null && row.evidence_score !== undefined ? `${row.evidence_score}/100` : "—"}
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
