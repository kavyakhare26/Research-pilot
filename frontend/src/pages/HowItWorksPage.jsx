import React from "react";
import { Link, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BookText,
  Database,
  Eye,
  FileCheck2,
  HelpCircle,
  Lightbulb,
  MessageSquareQuote,
  Network,
  ShieldCheck,
  Table2,
  UploadCloud,
} from "lucide-react";

/**
 * How It Works page explaining the full ResearchPilot pipeline including the Gemini Vision layer.
 */
export default function HowItWorksPage() {
  const { projectId } = useParams();

  const stages = [
    {
      step: "1. Upload, Ingestion & Scanned OCR",
      title: "Upload & Extract",
      path: `/projects/${projectId}/upload`,
      icon: UploadCloud,
      summary:
        "PyMuPDF extracts page-by-page text (~500-token chunks with 80-token overlap) and saves non-tiny embedded images plus rendered figure/table pages under data/uploads/<paper_id>/images/. Low-text scanned pages are rendered to PNG and transcribed via Gemini Vision when VISION_ENABLED=true.",
      details: [
        "Re-ingesting a paper replaces prior chunks and Chroma vectors cleanly with zero duplicates.",
        "Tracks per-paper vision status (e.g. processing images 3/9, completed, no readable text).",
      ],
    },
    {
      step: "2. Multimodal Visual Understanding",
      title: "Vision Workspace",
      path: `/projects/${projectId}/vision`,
      icon: Eye,
      summary:
        "Browse every extracted figure, chart, and table across workspace papers. Each image is analyzed once with Gemini Vision (cached by SHA-256 image hash in PostgreSQL llm_cache, capped by MAX_IMAGES_PER_PAPER) and stored as an embedded chunk in Chroma and PostgreSQL.",
      details: [
        "Filter by paper, type (figure, table, chart), page number, or search extracted descriptions.",
        "Inspect structured table rows and visible numbers, re-run vision on one image, send numbers to Comparison Table, or upload your own screenshot with a question.",
      ],
    },
    {
      step: "3. Grounded Q&A & Image Chat",
      title: "Ask (Citations)",
      path: `/projects/${projectId}/ask`,
      icon: MessageSquareQuote,
      summary:
        "Embeds your question with all-MiniLM-L6-v2 and retrieves top-K matching text and figure/table chunks from Chroma. Answers strictly from retrieved evidence with clickable [Paper, p. X] and [Paper, p. X, Figure/Table] citations—or replies 'I don't know' when unsupported.",
      details: [
        "Figure and table citations show thumbnails that open the full rendered page image in a side panel.",
        "Includes 'Ask about an image' to upload any chart/table image directly alongside a question.",
      ],
    },
    {
      step: "4. Structured Extraction & Auditing",
      title: "Comparison Table & Claims",
      path: `/projects/${projectId}/table`,
      icon: Table2,
      summary:
        "Combines body text with [Page X - Figure/Table (Vision)] chunks to extract paper_type, method, dataset, metrics, claims, and limitations via Pydantic-validated Gemini JSON.",
      details: [
        "Metrics and claims extracted from images are marked source_type='vision' with a 'from figure/table' badge.",
        "Powers the sortable Comparison Table and filterable Claims explorer.",
      ],
    },
    {
      step: "5. Verification & Synthesis",
      title: "Contradictions, Evidence, Gaps, Graph & Review",
      path: `/projects/${projectId}/contradictions`,
      icon: ShieldCheck,
      summary:
        "Audits cross-paper consistency and synthesizes findings across the workspace.",
      details: [
        "Contradictions: pairs claims sharing task + dataset and classifies agree / disagree / unrelated.",
        "Evidence Scores: transparent 0–100 rubric (Dataset Size /35 + Real-World /25 + Code /20 + Multi-Dataset /20).",
        "Research Gaps & Paper Graph: clusters limitations with scikit-learn KMeans and visualizes relationships in React Flow.",
        "Literature Review: generates a citation-linked draft exportable as Markdown (.md).",
      ],
    },
    {
      step: "6. Quantitative Benchmarking",
      title: "Evaluation",
      path: `/projects/${projectId}/eval`,
      icon: BarChart3,
      summary:
        "Measures extraction accuracy (eval/labels.csv), retrieval Hit@1 / Hit@3 / Hit@5 / PageHit@5 across 2 chunk sizes × 2 embedding models (eval/questions.csv), and figure/table vision extraction accuracy (eval/vision_labels.csv).",
      details: [
        "All LLM calls are cached in PostgreSQL (llm_cache) and retried with exponential backoff on rate limits.",
      ],
    },
  ];

  const quickLinks = [
    { label: "Vision Workspace", to: `/projects/${projectId}/vision`, icon: Eye },
    { label: "Claims", to: `/projects/${projectId}/claims`, icon: FileCheck2 },
    { label: "Contradictions", to: `/projects/${projectId}/contradictions`, icon: AlertTriangle },
    { label: "Research Gaps", to: `/projects/${projectId}/gaps`, icon: Lightbulb },
    { label: "Paper Graph", to: `/projects/${projectId}/graph`, icon: Network },
    { label: "Literature Review", to: `/projects/${projectId}/review`, icon: BookText },
  ];

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2.5">
            <HelpCircle className="w-6 h-6 text-brand-600" />
            <span>How ResearchPilot Works</span>
          </h1>
          <p className="text-sm text-slate-500 mt-1 max-w-2xl">
            End-to-end architecture from PDF + Vision ingestion to grounded Q&amp;A, contradiction auditing, evidence
            scoring, and reproducible evaluation.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-xl px-3.5 py-2">
          <Database className="w-4 h-4 text-brand-600" />
          <span>PostgreSQL + ChromaDB + Gemini (Text &amp; Vision)</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {stages.map((st) => {
          const Icon = st.icon;
          return (
            <div key={st.step} className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col justify-between space-y-4">
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold uppercase tracking-wider text-brand-600">{st.step}</span>
                  <Icon className="w-4 h-4 text-slate-400" />
                </div>
                <h2 className="text-base font-bold text-slate-900">{st.title}</h2>
                <p className="text-sm text-slate-600 leading-relaxed">{st.summary}</p>
                <ul className="space-y-1.5 pt-1">
                  {st.details.map((d, idx) => (
                    <li key={idx} className="text-xs text-slate-600 flex gap-2">
                      <span className="text-brand-600 font-bold">•</span>
                      <span>{d}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div className="pt-3 border-t border-slate-100">
                <Link
                  to={st.path}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-brand-600 hover:underline"
                >
                  <span>Open {st.title}</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </Link>
              </div>
            </div>
          );
        })}
      </div>

      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">Quick Navigation</div>
        <div className="flex flex-wrap gap-2.5">
          {quickLinks.map((q) => {
            const Icon = q.icon;
            return (
              <Link
                key={q.to}
                to={q.to}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl border border-slate-200 hover:border-brand-400 hover:bg-brand-50 text-xs font-semibold text-slate-700 transition"
              >
                <Icon className="w-3.5 h-3.5 text-brand-600" />
                <span>{q.label}</span>
              </Link>
            );
          })}
        </div>
      </div>
    </div>
  );
}
