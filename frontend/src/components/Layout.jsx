import React, { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  BarChart3,
  BookText,
  Compass,
  Eye,
  FileCheck2,
  FolderKanban,
  HelpCircle,
  LayoutDashboard,
  Lightbulb,
  LogOut,
  MessageSquareQuote,
  Network,
  ShieldCheck,
  Table2,
  UploadCloud,
} from "lucide-react";
import { projectsApi } from "../api/client";
import { useAuth } from "../context/AuthContext";

/**
 * Workspace shell with sidebar navigation for an active project.
 */
export default function WorkspaceLayout() {
  const { projectId } = useParams();
  const { user, protectedMode, logout } = useAuth();
  const navigate = useNavigate();
  const [project, setProject] = useState(null);

  useEffect(() => {
    let active = true;
    projectsApi
      .get(projectId)
      .then((res) => {
        if (active) setProject(res);
      })
      .catch(() => {
        if (active) setProject(null);
      });
    return () => {
      active = false;
    };
  }, [projectId]);

  const navItems = [
    { to: `/projects/${projectId}/dashboard`, label: "Dashboard", icon: LayoutDashboard },
    { to: `/projects/${projectId}/upload`, label: "Upload & Extract", icon: UploadCloud },
    { to: `/projects/${projectId}/ask`, label: "Ask (Citations)", icon: MessageSquareQuote },
    { to: `/projects/${projectId}/vision`, label: "Vision Workspace", icon: Eye },
    { to: `/projects/${projectId}/table`, label: "Comparison Table", icon: Table2 },
    { to: `/projects/${projectId}/claims`, label: "Claims", icon: FileCheck2 },
    { to: `/projects/${projectId}/contradictions`, label: "Contradictions", icon: AlertTriangle },
    { to: `/projects/${projectId}/evidence`, label: "Evidence Scores", icon: ShieldCheck },
    { to: `/projects/${projectId}/gaps`, label: "Research Gaps", icon: Lightbulb },
    { to: `/projects/${projectId}/graph`, label: "Paper Graph", icon: Network },
    { to: `/projects/${projectId}/review`, label: "Literature Review", icon: BookText },
    { to: `/projects/${projectId}/eval`, label: "Evaluation", icon: BarChart3 },
    { to: `/projects/${projectId}/how-it-works`, label: "How It Works", icon: HelpCircle },
  ];

  return (
    <div className="min-h-screen flex bg-slate-50">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-900 text-slate-200 flex flex-col shrink-0">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-brand-600 flex items-center justify-center text-white">
            <Compass className="w-5 h-5" />
          </div>
          <div>
            <div className="font-semibold text-white leading-tight">ResearchPilot</div>
            <div className="text-[11px] text-slate-400">Audit & Verification</div>
          </div>
        </div>

        <div className="px-4 py-3 border-b border-slate-800">
          <button
            onClick={() => navigate("/projects")}
            className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-white transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            All Workspaces
          </button>
          <div className="mt-2 flex items-center gap-2">
            <FolderKanban className="w-4 h-4 text-brand-500 shrink-0" />
            <span className="text-sm font-medium text-white truncate">
              {project ? project.name : `Project #${projectId}`}
            </span>
          </div>
          {project && (
            <div className="mt-1 text-[11px] text-slate-400">
              {project.paper_count} {project.paper_count === 1 ? "paper" : "papers"}
            </div>
          )}
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition ${
                    isActive
                      ? "bg-brand-600 text-white shadow-sm"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 space-y-2">
          <div className="text-xs text-slate-400 truncate">
            {user?.full_name || "ResearchPilot Workspace"}
          </div>
          {protectedMode && (
            <button
              onClick={() => {
                logout();
                navigate("/login");
              }}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition"
            >
              <LogOut className="w-3.5 h-3.5" />
              Lock Workspace
            </button>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 overflow-y-auto">
        <div className="max-w-7xl mx-auto px-6 py-6">
          <Outlet context={{ project }} />
        </div>
      </main>
    </div>
  );
}
