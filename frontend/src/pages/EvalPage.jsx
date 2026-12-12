import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BarChart3, CheckCircle2, FileSpreadsheet, Loader2, Play, RotateCcw, XCircle } from "lucide-react";
import { evalApi } from "../api/client";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

function BoolBadge({ ok }) {
  return ok ? (
    <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-700">
      <CheckCircle2 className="w-3.5 h-3.5" /> Pass
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 text-xs font-semibold text-red-600">
      <XCircle className="w-3.5 h-3.5" /> Miss
    </span>
  );
}

/**
 * Page 13: Evaluation Suite — Extraction Accuracy & Retrieval Hit Rate Benchmarks.
 */
export default function EvalPage() {
  const { projectId } = useParams();

  const [labelsCsv, setLabelsCsv] = useState("");
  const [questionsCsv, setQuestionsCsv] = useState("");
  const [visionLabelsCsv, setVisionLabelsCsv] = useState("");
  const [defaultTemplates, setDefaultTemplates] = useState({
    labels_csv: "",
    questions_csv: "",
    vision_labels_csv: "",
  });
  const [results, setResults] = useState(null);
  const [loadingTemplates, setLoadingTemplates] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [showCsvEditors, setShowCsvEditors] = useState(false);

  useEffect(() => {
    let active = true;
    setLoadingTemplates(true);
    evalApi
      .templates(projectId)
      .then((res) => {
        if (!active) return;
        setLabelsCsv(res.labels_csv || "");
        setQuestionsCsv(res.questions_csv || "");
        setVisionLabelsCsv(res.vision_labels_csv || "");
        setDefaultTemplates({
          labels_csv: res.labels_csv || "",
          questions_csv: res.questions_csv || "",
          vision_labels_csv: res.vision_labels_csv || "",
        });
      })
      .catch((err) => {
        if (active) setError(err.message || "Failed to load evaluation CSV templates");
      })
      .finally(() => {
        if (active) setLoadingTemplates(false);
      });
    return () => {
      active = false;
    };
  }, [projectId]);

  const handleRunEval = async () => {
    setRunning(true);
    setError("");
    try {
      const res = await evalApi.run(projectId, {
        labels_csv: labelsCsv,
        questions_csv: questionsCsv,
        vision_labels_csv: visionLabelsCsv,
      });
      setResults(res);
    } catch (err) {
      setError(err.message || "Evaluation run failed");
    } finally {
      setRunning(false);
    }
  };

  const handleResetTemplates = () => {
    setLabelsCsv(defaultTemplates.labels_csv);
    setQuestionsCsv(defaultTemplates.questions_csv);
    setVisionLabelsCsv(defaultTemplates.vision_labels_csv);
  };

  if (loadingTemplates) {
    return <LoadingState label="Loading evaluation benchmarks..." />;
  }

  const bestRetrieval = (results?.retrieval_comparisons || []).reduce(
    (best, item) => (!best || item.hit_at_1_pct > best.hit_at_1_pct ? item : best),
    null
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Evaluation &amp; Retrieval Benchmarks</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Measure structured extraction accuracy against labeled CSVs and compare 2 chunk sizes &times; 2 embedding models.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowCsvEditors((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            <span>{showCsvEditors ? "Hide CSV Inputs" : "Edit Labels / Questions CSV"}</span>
          </button>
          <button
            type="button"
            onClick={handleRunEval}
            disabled={running}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-60 text-white text-sm font-semibold transition"
          >
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            <span>{running ? "Evaluating..." : "Run Evaluation"}</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {showCsvEditors && (
        <div className="bg-white rounded-2xl border border-slate-200 p-5 space-y-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Evaluation Ground Truth CSVs</h2>
            <button
              type="button"
              onClick={handleResetTemplates}
              className="inline-flex items-center gap-1 text-xs font-semibold text-slate-600 hover:text-slate-900"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Reset to defaults
            </button>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                eval/labels.csv
              </label>
              <textarea
                rows={7}
                value={labelsCsv}
                onChange={(e) => setLabelsCsv(e.target.value)}
                className="w-full font-mono text-xs p-3 rounded-xl border border-slate-300 focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                eval/questions.csv
              </label>
              <textarea
                rows={7}
                value={questionsCsv}
                onChange={(e) => setQuestionsCsv(e.target.value)}
                className="w-full font-mono text-xs p-3 rounded-xl border border-slate-300 focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                eval/vision_labels.csv
              </label>
              <textarea
                rows={7}
                value={visionLabelsCsv}
                onChange={(e) => setVisionLabelsCsv(e.target.value)}
                className="w-full font-mono text-xs p-3 rounded-xl border border-slate-300 focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>
          </div>
        </div>
      )}

      {!results && !running && (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-3 shadow-sm">
          <BarChart3 className="w-10 h-10 text-brand-500 mx-auto" />
          <div className="text-base font-semibold text-slate-900">Run Project Benchmark</div>
          <p className="text-sm text-slate-500 max-w-lg mx-auto">
            Click <span className="font-semibold text-slate-700">Run Evaluation</span> to score extracted fields against{" "}
            <code>eval/labels.csv</code> and benchmark retrieval Hit@1, Hit@3, Hit@5, and PageHit@5 across 4 chunking and
            embedding configurations.
          </p>
        </div>
      )}

      {running && (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-2 shadow-sm">
          <Loader2 className="w-7 h-7 animate-spin text-brand-600 mx-auto" />
          <div className="text-sm font-medium text-slate-700">
            Computing extraction accuracy &amp; embedding retrieval benchmarks...
          </div>
        </div>
      )}

      {results && !running && (
        <div className="space-y-6">
          {/* KPI Summary */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Overall Extraction Accuracy
              </div>
              <div className="mt-2 text-3xl font-bold text-slate-900">
                {results.overall_extraction_accuracy_pct}%
              </div>
              <div className="mt-1 text-xs text-slate-500">{results.labels_evaluated} labeled papers</div>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Vision Extraction Accuracy
              </div>
              <div className="mt-2 text-3xl font-bold text-indigo-700">
                {results.vision_accuracy_pct ?? 0}%
              </div>
              <div className="mt-1 text-xs text-slate-500">{results.vision_labels_evaluated ?? 0} figure/table checks</div>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Best Retrieval Hit@1
              </div>
              <div className="mt-2 text-3xl font-bold text-emerald-700">
                {bestRetrieval ? `${bestRetrieval.hit_at_1_pct}%` : "—"}
              </div>
              <div className="mt-1 text-xs text-slate-500 truncate">
                {bestRetrieval ? bestRetrieval.config_label : "No retrieval data"}
              </div>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Best PageHit@5
              </div>
              <div className="mt-2 text-3xl font-bold text-brand-700">
                {bestRetrieval ? `${bestRetrieval.page_hit_at_5_pct}%` : "—"}
              </div>
              <div className="mt-1 text-xs text-slate-500">Exact page match in top 5</div>
            </div>
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Questions Benchmarked
              </div>
              <div className="mt-2 text-3xl font-bold text-slate-900">{results.questions_evaluated}</div>
              <div className="mt-1 text-xs text-slate-500">Across 4 retrieval configs</div>
            </div>
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900 mb-4">Per-Field Extraction Accuracy (%)</h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results.field_accuracies || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="field" tick={{ fontSize: 12 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                    <Tooltip formatter={(val) => `${val}%`} />
                    <Bar dataKey="accuracy_pct" name="Accuracy (%)" fill="#4f46e5" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h2 className="text-sm font-semibold text-slate-900 mb-4">
                Retrieval Hit Rate Comparison (Chunk Size &times; Embedding)
              </h2>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={results.retrieval_comparisons || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="config_label" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                    <Tooltip formatter={(val) => `${val}%`} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="hit_at_1_pct" name="Hit@1" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="hit_at_5_pct" name="Hit@5" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="page_hit_at_5_pct" name="PageHit@5" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Paper Extraction Match Table */}
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200">
              <h2 className="text-sm font-semibold text-slate-900">Per-Paper Extraction Verification</h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="px-4 py-3">Paper</th>
                    <th className="px-4 py-3">Method</th>
                    <th className="px-4 py-3">Dataset</th>
                    <th className="px-4 py-3">Metric</th>
                    <th className="px-4 py-3">Value</th>
                    <th className="px-4 py-3">Limitations</th>
                    <th className="px-4 py-3">Extracted Metrics</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {(results.paper_results || []).map((row) => (
                    <tr key={row.paper} className="hover:bg-slate-50/70">
                      <td className="px-4 py-3 font-medium text-slate-900">
                        <div>{row.paper}</div>
                        {row.matched_paper_title && (
                          <div className="text-xs text-slate-500 truncate max-w-[240px]">
                            {row.matched_paper_title}
                          </div>
                        )}
                      </td>
                      <td className="px-4 py-3"><BoolBadge ok={row.method_match} /></td>
                      <td className="px-4 py-3"><BoolBadge ok={row.dataset_match} /></td>
                      <td className="px-4 py-3"><BoolBadge ok={row.metric_match} /></td>
                      <td className="px-4 py-3"><BoolBadge ok={row.value_match} /></td>
                      <td className="px-4 py-3"><BoolBadge ok={row.limitations_match} /></td>
                      <td className="px-4 py-3 text-xs text-slate-600">{row.extracted_metrics || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Vision Figure & Table Accuracy Verification */}
          {(results.vision_results || []).length > 0 && (
            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
              <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Vision Figure &amp; Table Verification (eval/vision_labels.csv)
                </h2>
                <span className="text-xs font-semibold text-indigo-700">
                  {results.vision_accuracy_pct}% matched
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wider text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="px-4 py-3">Paper</th>
                      <th className="px-4 py-3">Page</th>
                      <th className="px-4 py-3">Item</th>
                      <th className="px-4 py-3">Expected</th>
                      <th className="px-4 py-3">Result</th>
                      <th className="px-4 py-3">Vision Chunk Preview</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {results.vision_results.map((vr, idx) => (
                      <tr key={`${vr.paper}-${vr.page}-${idx}`} className="hover:bg-slate-50/70">
                        <td className="px-4 py-3 font-medium text-slate-900">{vr.paper}</td>
                        <td className="px-4 py-3 text-slate-700">p. {vr.page}</td>
                        <td className="px-4 py-3 text-slate-700">{vr.item}</td>
                        <td className="px-4 py-3 font-mono text-xs text-brand-700 font-semibold">{vr.expected_value}</td>
                        <td className="px-4 py-3"><BoolBadge ok={vr.matched} /></td>
                        <td className="px-4 py-3 text-xs text-slate-500 max-w-xs truncate">
                          {vr.found_snippet || (vr.vision_chunks_on_page === 0 ? "No vision chunk on page" : "—")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

