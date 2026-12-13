import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, Compass, FileText, FolderPlus, Loader2, LogOut, Trash2 } from "lucide-react";
import { projectsApi } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { ErrorBanner, LoadingState } from "../components/StatusBlocks";

/**
 * Page 2: Project Workspaces management (create, list, open, delete).
 */
export default function ProjectsPage() {
  const { user, protectedMode, backendError, retryConnection, logout } = useAuth();
  const navigate = useNavigate();

  const [projects, setProjects] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [deletingId, setDeletingId] = useState(null);

  const loadProjects = async () => {
    setLoading(true);
    setError("");
    try {
      const data = await projectsApi.list();
      setProjects(data);
    } catch (err) {
      setError(err.message || "Failed to load projects");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (backendError) {
      setError(backendError);
      setLoading(false);
      return;
    }
    loadProjects();
  }, [backendError]);

  const handleCreate = async (e) => {
    e.preventDefault();
    if (!name.trim()) return;
    setCreating(true);
    setError("");
    try {
      const created = await projectsApi.create({
        name: name.trim(),
        description: description.trim() || null,
      });
      setProjects((prev) => [created, ...prev]);
      setName("");
      setDescription("");
    } catch (err) {
      setError(err.message || "Failed to create project");
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (project) => {
    if (!window.confirm(`Delete workspace "${project.name}" and all its papers and vectors?`)) {
      return;
    }
    setDeletingId(project.id);
    setError("");
    try {
      await projectsApi.remove(project.id);
      setProjects((prev) => prev.filter((p) => p.id !== project.id));
    } catch (err) {
      setError(err.message || "Failed to delete project");
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-brand-600 flex items-center justify-center text-white">
              <Compass className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900">ResearchPilot Workspaces</h1>
              <p className="text-xs text-slate-500">Isolated paper collections and vector indexes per project</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <span className="text-sm text-slate-600">{user?.full_name || "ResearchPilot Workspace"}</span>
            {protectedMode && (
              <button
                onClick={() => {
                  logout();
                  navigate("/login");
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-100 transition"
              >
                <LogOut className="w-3.5 h-3.5" />
                Lock
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-8 space-y-8">
        {error && (
          <div className="space-y-2">
            <ErrorBanner message={error} onDismiss={() => setError("")} />
            {backendError && (
              <button
                type="button"
                onClick={retryConnection}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-100 text-xs font-medium text-slate-700 transition"
              >
                Retry Backend Connection
              </button>
            )}
          </div>
        )}

        {/* Create Workspace Card */}
        <section className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <h2 className="text-base font-semibold text-slate-900 flex items-center gap-2 mb-4">
            <FolderPlus className="w-5 h-5 text-brand-600" />
            Create New Workspace
          </h2>
          <form onSubmit={handleCreate} className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Workspace name (e.g., AI Text Detection)"
              className="px-3.5 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
            <input
              type="text"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Optional description or research focus"
              className="px-3.5 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
            />
            <button
              type="submit"
              disabled={creating}
              className="px-4 py-2.5 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-60 text-white text-sm font-semibold flex items-center justify-center gap-2 transition"
            >
              {creating && <Loader2 className="w-4 h-4 animate-spin" />}
              <span>Create Workspace</span>
            </button>
          </form>
        </section>

        {/* Workspace List */}
        <section>
          <h2 className="text-base font-semibold text-slate-900 mb-4">Your Workspaces</h2>
          {loading ? (
            <LoadingState label="Loading project workspaces..." />
          ) : projects.length === 0 ? (
            <div className="bg-white rounded-2xl border border-dashed border-slate-300 p-12 text-center text-sm text-slate-500">
              No workspaces yet. Create one above to upload PDFs and start auditing papers.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
              {projects.map((project) => (
                <div
                  key={project.id}
                  className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm hover:shadow-md transition flex flex-col justify-between"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="font-semibold text-slate-900 text-base leading-snug">{project.name}</h3>
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-brand-50 text-brand-700 text-xs font-medium shrink-0">
                        <FileText className="w-3 h-3" />
                        {project.paper_count}
                      </span>
                    </div>
                    <p className="mt-2 text-sm text-slate-600 line-clamp-2">
                      {project.description || "No description provided."}
                    </p>
                    <p className="mt-3 text-[11px] font-mono text-slate-400 truncate">
                      Chroma: {project.chroma_collection}
                    </p>
                  </div>

                  <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between gap-2">
                    <button
                      onClick={() => navigate(`/projects/${project.id}/dashboard`)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-brand-600 hover:bg-brand-700 text-white text-xs font-semibold transition"
                    >
                      Open Workspace
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                    <button
                      onClick={() => handleDelete(project)}
                      disabled={deletingId === project.id}
                      className="p-2 rounded-xl text-slate-400 hover:text-red-600 hover:bg-red-50 transition disabled:opacity-50"
                      title="Delete workspace"
                    >
                      {deletingId === project.id ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                      ) : (
                        <Trash2 className="w-4 h-4" />
                      )}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
