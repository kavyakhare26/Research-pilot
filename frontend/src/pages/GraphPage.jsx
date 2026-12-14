import React, { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { Background, Controls, Handle, MiniMap, Position, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { FileText, Lightbulb, RefreshCw } from "lucide-react";
import { graphApi } from "../api/client";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/** Custom React Flow node for a Research Paper. */
function PaperNode({ data }) {
  return (
    <div className="w-64 rounded-xl border border-slate-300 bg-white shadow-md p-3 text-left">
      <Handle type="target" position={Position.Left} className="!bg-brand-600" />
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-brand-700">
          <FileText className="w-3 h-3" /> {data.paper_type || "paper"}
        </span>
        {data.evidence_score !== null && data.evidence_score !== undefined && (
          <span className="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 text-[10px] font-bold">
            {data.evidence_score}/100
          </span>
        )}
      </div>
      <div className="text-xs font-bold text-slate-900 line-clamp-2">{data.title}</div>
      {data.method && <div className="mt-1 text-[11px] text-slate-600 truncate">Method: {data.method}</div>}
      {data.dataset && <div className="text-[11px] text-slate-500 truncate">Dataset: {data.dataset}</div>}
      <Handle type="source" position={Position.Right} className="!bg-brand-600" />
    </div>
  );
}

/** Custom React Flow node for a synthesized Research Gap. */
function GapNode({ data }) {
  return (
    <div className="w-72 rounded-xl border-2 border-purple-400 bg-purple-50 shadow-md p-3.5 text-left">
      <Handle type="target" position={Position.Left} className="!bg-purple-600" />
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="inline-flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider text-purple-800">
          <Lightbulb className="w-3.5 h-3.5" /> Research Gap #{data.cluster_id}
        </span>
        <span className="px-2 py-0.5 rounded-full bg-purple-200 text-purple-900 text-[10px] font-semibold">
          {data.paper_count} papers
        </span>
      </div>
      <div className="text-xs font-semibold text-purple-950 line-clamp-3">{data.gap_statement}</div>
    </div>
  );
}

const nodeTypes = {
  paperNode: PaperNode,
  gapNode: GapNode,
};

/**
 * Page 11: Interactive Paper Relationship Graph (React Flow) ending in Research Gap nodes.
 */
export default function GraphPage() {
  const { projectId } = useParams();

  const [nodes, setNodes] = useState([]);
  const [edges, setEdges] = useState([]);
  const [selectedNode, setSelectedNode] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const applyGraphResponse = (res) => {
    setNodes(res.nodes || []);
    setEdges(
      (res.edges || []).map((e) => ({
        ...e,
        style: e.animated ? { stroke: "#7c3aed", strokeWidth: 2 } : { stroke: "#6366f1", strokeWidth: 1.5 },
        labelStyle: { fontSize: 10, fill: "#334155", fontWeight: 600 },
        labelBgStyle: { fill: "#ffffff", fillOpacity: 0.9 },
      }))
    );
  };

  const loadGraph = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await graphApi.get(projectId);
      applyGraphResponse(res);
    } catch (err) {
      setError(err.message || "Failed to load paper relationship graph");
    } finally {
      setLoading(false);
    }
  };

  const handleRefreshGraph = async () => {
    setRefreshing(true);
    setError("");
    try {
      const res = await graphApi.refresh(projectId);
      applyGraphResponse(res);
    } catch (err) {
      setError(err.message || "Failed to refresh paper relationship graph");
    } finally {
      setRefreshing(false);
    }
  };

  useEffect(() => {
    loadGraph();
  }, [projectId]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Paper Relationship Graph</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Connects papers by shared method, dataset, or limitation cluster, terminating in detected research gaps.
          </p>
        </div>
        <button
          onClick={handleRefreshGraph}
          disabled={refreshing || loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 disabled:opacity-50 text-xs font-semibold text-slate-700 transition"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`} />
          {refreshing ? "Refreshing..." : "Refresh Graph"}
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {loading ? (
        <LoadingState label="Building paper relationship graph..." />
      ) : nodes.length === 0 ? (
        <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center text-sm text-slate-500">
          Upload and extract papers (and run Gap Detection) to visualize relationships.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
          <div className="lg:col-span-3 h-[620px] bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <ReactFlow
              nodes={nodes}
              edges={edges}
              nodeTypes={nodeTypes}
              onNodeClick={(_, node) => setSelectedNode(node)}
              fitView
            >
              <Background gap={18} color="#e2e8f0" />
              <Controls />
              <MiniMap />
            </ReactFlow>
          </div>

          {/* Inspector Sidebar */}
          <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm space-y-3 h-[620px] overflow-y-auto">
            <h2 className="text-sm font-bold text-slate-900 border-b border-slate-100 pb-2">Node Inspector</h2>
            {!selectedNode ? (
              <p className="text-xs text-slate-500">Click any paper or gap node in the graph to inspect details.</p>
            ) : selectedNode.data?.kind === "gap" ? (
              <div className="space-y-2.5 text-xs">
                <span className="inline-block px-2 py-0.5 rounded bg-purple-100 text-purple-800 font-semibold">
                  Gap Cluster #{selectedNode.data.cluster_id}
                </span>
                <p className="font-semibold text-slate-900 text-sm">{selectedNode.data.gap_statement}</p>
                <div className="p-2.5 rounded-lg bg-emerald-50 text-emerald-900">
                  <span className="font-semibold">Direction: </span>
                  {selectedNode.data.suggested_direction}
                </div>
                <p className="text-slate-500">Papers in cluster: {selectedNode.data.paper_count}</p>
              </div>
            ) : (
              <div className="space-y-2 text-xs">
                <span className="inline-block px-2 py-0.5 rounded bg-brand-50 text-brand-700 font-semibold capitalize">
                  {selectedNode.data?.paper_type}
                </span>
                <p className="font-semibold text-slate-900 text-sm">{selectedNode.data?.title}</p>
                <p className="text-slate-600">
                  <span className="font-semibold">Method:</span> {selectedNode.data?.method || "—"}
                </p>
                <p className="text-slate-600">
                  <span className="font-semibold">Dataset:</span> {selectedNode.data?.dataset || "—"}
                </p>
                <p className="text-slate-600">
                  <span className="font-semibold">Evidence Score:</span>{" "}
                  {selectedNode.data?.evidence_score !== null && selectedNode.data?.evidence_score !== undefined
                    ? `${selectedNode.data.evidence_score}/100`
                    : "Not computed"}
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
