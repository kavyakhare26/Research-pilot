import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider } from "./context/AuthContext";
import ProtectedRoute from "./components/ProtectedRoute";
import WorkspaceLayout from "./components/Layout";
import LoginPage from "./pages/LoginPage";
import ProjectsPage from "./pages/ProjectsPage";
import DashboardPage from "./pages/DashboardPage";
import UploadPage from "./pages/UploadPage";
import AskPage from "./pages/AskPage";
import TablePage from "./pages/TablePage";
import ClaimsPage from "./pages/ClaimsPage";
import ContradictionsPage from "./pages/ContradictionsPage";
import EvidencePage from "./pages/EvidencePage";
import GapsPage from "./pages/GapsPage";
import GraphPage from "./pages/GraphPage";
import ReviewPage from "./pages/ReviewPage";
import EvalPage from "./pages/EvalPage";
import VisionWorkspacePage from "./pages/VisionWorkspacePage";
import HowItWorksPage from "./pages/HowItWorksPage";

/**
 * Top-level application routes for ResearchPilot.
 */
export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route
            path="/projects"
            element={
              <ProtectedRoute>
                <ProjectsPage />
              </ProtectedRoute>
            }
          />
          <Route
            path="/projects/:projectId"
            element={
              <ProtectedRoute>
                <WorkspaceLayout />
              </ProtectedRoute>
            }
          >
            <Route index element={<Navigate to="dashboard" replace />} />
            <Route path="dashboard" element={<DashboardPage />} />
            <Route path="upload" element={<UploadPage />} />
            <Route path="ask" element={<AskPage />} />
            <Route path="vision" element={<VisionWorkspacePage />} />
            <Route path="table" element={<TablePage />} />
            <Route path="claims" element={<ClaimsPage />} />
            <Route path="contradictions" element={<ContradictionsPage />} />
            <Route path="evidence" element={<EvidencePage />} />
            <Route path="gaps" element={<GapsPage />} />
            <Route path="graph" element={<GraphPage />} />
            <Route path="review" element={<ReviewPage />} />
            <Route path="eval" element={<EvalPage />} />
            <Route path="how-it-works" element={<HowItWorksPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/projects" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}
