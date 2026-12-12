import React, { useEffect, useState } from "react";
import { Link, useOutletContext, useParams } from "react-router-dom";
import {
  AlertTriangle,
  BarChart3,
  BookText,
  CheckCircle2,
  FileCheck2,
  FileText,
  Lightbulb,
  MessageSquareQuote,
  Mic,
  Network,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { claimsApi, contradictionsApi, gapsApi, matrixApi, papersApi } from "../api/client";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

const TYPE_COLORS = {
  empirical: "#4f46e5",
  benchmark: "#0ea5e9",
  review: "#8b5cf6",
  theory: "#10b981",
};

/**
 * Page 3: Workspace Dashboard showing live counts of papers, claims, contradictions, gaps, and paper-type chart.
 */
export default function DashboardPage() {
  const { projectId } = useParams();
  const { project } = useOutletContext() || {};

  const [stats, setStats] = useState({
    papers: 0,
    extractedPapers: 0,
    claims: 0,
    limitations: 0,
    contradictions: 0,
    contradictionPairs: 0,
    gaps: 0,
  });
  const [paperTypeData, setPaperTypeData] = useState([]);
  const [recentPapers, setRecentPapers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    async function loadDashboard() {
      setLoading(true);
      setError("");
      try {
        const [papersList, claimsList, matrixData, contradictionsData, gapsData] = await Promise.all([
          papersApi.list(projectId),
          claimsApi.list(projectId),
          matrixApi.get(projectId),
          contradictionsApi.list(projectId),
          gapsApi.list(projectId),
        ]);
        if (!active) return;

        const limitationsCount = (matrixData?.rows || []).reduce(
          (acc, row) => acc + (row.limitations?.length || 0),
          0
        );

        const typeCounts = { empirical: 0, benchmark: 0, review: 0, theory: 0 };
        for (const p of papersList) {
          const t = p.paper_type || "empirical";
          typeCounts[t] = (typeCounts[t] || 0) + 1;
        }
        setPaperTypeData(
          Object.entries(typeCounts).map(([type, count]) => ({
            type,
            count,
          }))
        );

        setStats({
          papers: papersList.length,
          extractedPapers: matrixData?.extracted_papers || 0,
          claims: claimsList.length,
          limitations: limitationsCount,
          contradictions: contradictionsData?.disagreements_count ?? 0,
          contradictionPairs: contradictionsData?.pairs_evaluated ?? 0,
          gaps: gapsData?.clusters_found ?? 0,
        });
        setRecentPapers(papersList.slice(0, 5));
      } catch (err) {
        if (active) setError(err.message || "Failed to load dashboard metrics");
      } finally {
        if (active) setLoading(false);
      }
    }

    loadDashboard();
    return () => {
      active = false;
    };
  }, [projectId]);

  if (loading) return <LoadingState label="Loading workspace overview..." />;

  const cards = [
    {
      label: "Uploaded Papers",
      value: stats.papers,
      sub: `${stats.extractedPapers} structured-extracted`,
      icon: FileText,
      color: "bg-blue-50 text-blue-600",
      to: `/projects/${projectId}/upload`,
    },
    {
      label: "Extracted Claims",
      value: stats.claims,
      sub: `${stats.limitations} limitations logged`,
      icon: FileCheck2,
      color: "bg-emerald-50 text-emerald-600",
      to: `/projects/${projectId}/claims`,
    },
    {
      label: "Contradictions",
      value: stats.contradictions,
      sub: `${stats.contradictionPairs} claim pairs evaluated`,
      icon: AlertTriangle,
      color: "bg-amber-50 text-amber-600",
      to: `/projects/${projectId}/contradictions`,
    },
    {
      label: "Research Gaps",
      value: stats.gaps,
      sub: "Clustered limitation themes",
      icon: Lightbulb,
      color: "bg-purple-50 text-purple-600",
      to: `/projects/${projectId}/gaps`,
    },
  ];

  const quickTools = [
    {
      title: "Voice & Citation Q&A",
      desc: "Speak or type your research problem with strict [Paper, p. X] citations.",
      icon: Mic,
      to: `/projects/${projectId}/ask`,
    },
    {
      title: "Evidence Scores",
      desc: "Inspect 0–100 dataset, code, and real-world validation scores.",
      icon: ShieldCheck,
      to: `/projects/${projectId}/evidence`,
    },
    {
      title: "Paper Relationship Graph",
      desc: "Explore shared methods, datasets, and synthesized research gaps.",
      icon: Network,
      to: `/projects/${projectId}/graph`,
    },
    {
      title: "Literature Review",
      desc: "Generate a structured, citation-linked Markdown review draft.",
      icon: BookText,
      to: `/projects/${projectId}/review`,
    },
    {
      title: "Evaluation Suite",
      desc: "Benchmark extraction accuracy and retrieval hit rates with Recharts.",
      icon: BarChart3,
      to: `/projects/${projectId}/eval`,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">{project?.name || `Workspace #${projectId}`}</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            {project?.description || "Audit papers, verify claims, and inspect citations."}
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <Link
            to={`/projects/${projectId}/upload`}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 text-white text-sm font-semibold transition"
          >
            <UploadCloud className="w-4 h-4" />
            Upload PDFs
          </Link>
          <Link
            to={`/projects/${projectId}/ask`}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-sm font-semibold transition"
          >
            <MessageSquareQuote className="w-4 h-4" />
            Ask Papers
          </Link>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {cards.map((card) => {
          const Icon = card.icon;
          return (
            <Link
              key={card.label}
              to={card.to}
              className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm hover:border-brand-300 transition block"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">{card.label}</span>
                <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${card.color}`}>
                  <Icon className="w-5 h-5" />
                </div>
              </div>
              <div className="mt-3 text-3xl font-bold text-slate-900">{card.value}</div>
              <div className="mt-1 text-xs text-slate-500">{card.sub}</div>
            </Link>
          );
        })}
      </div>

      {/* Distribution Chart + Audit Quick Links */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-2 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">Paper Type Distribution</h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={paperTypeData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="type" tick={{ fontSize: 12 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" name="Papers" radius={[6, 6, 0, 0]}>
                  {paperTypeData.map((entry) => (
                    <Cell key={entry.type} fill={TYPE_COLORS[entry.type] || "#4f46e5"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-3 bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
          <h2 className="text-sm font-semibold text-slate-900 mb-3">Research Audit Modules</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {quickTools.map((tool) => {
              const Icon = tool.icon;
              return (
                <Link
                  key={tool.to}
                  to={tool.to}
                  className="p-3.5 rounded-xl border border-slate-200 hover:border-brand-300 hover:bg-slate-50/70 transition flex items-start gap-3"
                >
                  <div className="w-8 h-8 rounded-lg bg-brand-50 text-brand-600 flex items-center justify-center shrink-0">
                    <Icon className="w-4 h-4" />
                  </div>
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-slate-900">{tool.title}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5 leading-snug">{tool.desc}</div>
                  </div>
                </Link>
              );
            })}
          </div>
        </div>
      </div>

      {/* Recent Papers */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-base font-semibold text-slate-900">Recent Papers in Workspace</h2>
          <Link to={`/projects/${projectId}/table`} className="text-xs font-semibold text-brand-600 hover:underline">
            View Comparison Table &rarr;
          </Link>
        </div>

        {recentPapers.length === 0 ? (
          <div className="text-center py-8 text-sm text-slate-500">
            No papers uploaded yet. Head to{" "}
            <Link to={`/projects/${projectId}/upload`} className="text-brand-600 font-medium hover:underline">
              Upload &amp; Extract
            </Link>{" "}
            to add PDFs.
          </div>
        ) : (
          <div className="divide-y divide-slate-100">
            {recentPapers.map((p) => (
              <div key={p.id} className="py-3 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900 truncate">{p.title}</div>
                  <div className="text-xs text-slate-500">
                    {p.filename} &bull; {p.page_count} pages &bull; {p.chunk_count} chunks
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700 capitalize">
                    {p.paper_type}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium ${
                      p.has_extraction
                        ? "bg-emerald-50 text-emerald-700"
                        : "bg-amber-50 text-amber-700"
                    }`}
                  >
                    {p.has_extraction ? <CheckCircle2 className="w-3 h-3" /> : <Sparkles className="w-3 h-3" />}
                    {p.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
