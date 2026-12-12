import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { BookText, Check, Copy, Download, Loader2, Sparkles } from "lucide-react";
import { papersApi, reviewApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner } from "../components/StatusBlocks";

/**
 * Renders inline [Paper Title, p. X] markers as clickable citation pills linked to CitationDrawer.
 */
function MarkdownLineWithCitations({ text, papers, onSelectCitation }) {
  const parts = text.split(/(\[[^\]]+,\s*p\.\s*\d+\])/gi);

  return (
    <>
      {parts.map((part, idx) => {
        const match = part.match(/^\[(.+?),\s*p\.\s*(\d+)\]$/i);
        if (!match) {
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        }
        const citedTitle = match[1].trim().toLowerCase();
        const citedPage = parseInt(match[2], 10);
        const matchedPaper = papers.find(
          (p) => p.title.toLowerCase().includes(citedTitle) || citedTitle.includes(p.title.toLowerCase())
        );

        return (
          <button
            key={idx}
            type="button"
            onClick={() =>
              onSelectCitation({
                paper_id: matchedPaper?.id,
                paper_title: matchedPaper?.title || match[1].trim(),
                page_number: citedPage,
              })
            }
            className="inline-flex items-center mx-0.5 px-1.5 py-0.5 rounded-md bg-brand-50 text-brand-700 hover:bg-brand-100 font-medium text-xs transition"
            title="Inspect cited paper page"
          >
            {part}
          </button>
        );
      })}
    </>
  );
}

/**
 * Lightweight structured Markdown renderer for the generated literature review.
 */
function ReviewMarkdown({ markdown, papers, onSelectCitation }) {
  const lines = (markdown || "").split(/\r?\n/);

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-slate-800">
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) {
          return <div key={idx} className="h-1" />;
        }
        if (line.startsWith("### ")) {
          return (
            <h3 key={idx} className="text-base font-bold text-slate-900 pt-2">
              {line.slice(4)}
            </h3>
          );
        }
        if (line.startsWith("## ")) {
          return (
            <h2 key={idx} className="text-lg font-bold text-slate-900 pt-3 border-t border-slate-100">
              {line.slice(3)}
            </h2>
          );
        }
        if (line.startsWith("# ")) {
          return (
            <h1 key={idx} className="text-xl font-extrabold text-slate-900 pb-1">
              {line.slice(2)}
            </h1>
          );
        }
        if (line.startsWith("- ") || line.startsWith("* ")) {
          return (
            <div key={idx} className="flex gap-2 pl-2">
              <span className="text-brand-600 font-bold">•</span>
              <div className="flex-1">
                <MarkdownLineWithCitations
                  text={line.slice(2)}
                  papers={papers}
                  onSelectCitation={onSelectCitation}
                />
              </div>
            </div>
          );
        }
        return (
          <p key={idx}>
            <MarkdownLineWithCitations
              text={line}
              papers={papers}
              onSelectCitation={onSelectCitation}
            />
          </p>
        );
      })}
    </div>
  );
}

/**
 * Page 12: Literature Review Draft Generator & Markdown Exporter.
 */
export default function ReviewPage() {
  const { projectId } = useParams();

  const [review, setReview] = useState(null);
  const [papers, setPapers] = useState([]);
  const [generating, setGenerating] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  useEffect(() => {
    let active = true;
    papersApi
      .list(projectId)
      .then((list) => {
        if (active) setPapers(list || []);
      })
      .catch(() => {
        if (active) setPapers([]);
      });
    return () => {
      active = false;
    };
  }, [projectId]);

  const handleGenerate = async () => {
    setGenerating(true);
    setError("");
    try {
      const res = await reviewApi.generate(projectId);
      setReview(res);
    } catch (err) {
      setError(err.message || "Failed to generate literature review");
    } finally {
      setGenerating(false);
    }
  };

  const handleCopy = async () => {
    if (!review?.markdown) return;
    await navigator.clipboard.writeText(review.markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    if (!review?.markdown) return;
    const blob = new Blob([review.markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = (review.project_name || `project-${projectId}`)
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    a.href = url;
    a.download = `${slug || "literature"}-review.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Literature Review Draft</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Synthesizes an exportable Markdown review from extracted claims, evidence scores, contradictions, and gaps.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {review?.markdown && (
            <>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? "Copied" : "Copy Markdown"}</span>
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export .md</span>
              </button>
            </>
          )}
          <button
            type="button"
            onClick={handleGenerate}
            disabled={generating}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-60 text-white text-sm font-semibold transition"
          >
            {generating ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            <span>{review ? "Regenerate Review" : "Generate Literature Review"}</span>
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {!review && !generating && (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-3 shadow-sm">
          <BookText className="w-10 h-10 text-brand-500 mx-auto" />
          <div className="text-base font-semibold text-slate-900">Ready to synthesize your review</div>
          <p className="text-sm text-slate-500 max-w-lg mx-auto">
            For best results, extract all uploaded papers and run Evidence Scores, Contradictions, and Research Gaps
            first. Every inline citation will open the source chunk drawer.
          </p>
        </div>
      )}

      {generating && (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center space-y-2 shadow-sm">
          <Loader2 className="w-7 h-7 animate-spin text-brand-600 mx-auto" />
          <div className="text-sm font-medium text-slate-700">Synthesizing structured literature review...</div>
        </div>
      )}

      {review && !generating && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="px-3 py-1 rounded-full bg-slate-100 text-slate-700 font-semibold">
              {review.paper_count} papers synthesized
            </span>
            <span className="px-3 py-1 rounded-full bg-amber-50 text-amber-700 font-semibold">
              {review.contradiction_count} contradictions referenced
            </span>
            <span className="px-3 py-1 rounded-full bg-purple-50 text-purple-700 font-semibold">
              {review.gap_count} research gaps included
            </span>
            {review.cached && (
              <span className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-brand-50 text-brand-700 font-semibold">
                <Sparkles className="w-3 h-3" /> Cached in llm_cache
              </span>
            )}
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 p-6 sm:p-8 shadow-sm">
            <ReviewMarkdown
              markdown={review.markdown}
              papers={papers}
              onSelectCitation={setActiveCitation}
            />
          </div>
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

