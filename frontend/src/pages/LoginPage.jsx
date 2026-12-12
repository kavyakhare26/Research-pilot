import React, { useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Compass, KeyRound, Loader2 } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { ErrorBanner } from "../components/StatusBlocks";

/**
 * Shared access password/token prompt (shown only when APP_ACCESS_TOKEN is configured).
 */
export default function LoginPage() {
  const { user, verifyAccessToken } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const redirectTo = location.state?.from?.pathname || "/projects";

  const [accessToken, setAccessToken] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  if (user) {
    return <Navigate to={redirectTo} replace />;
  }

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      await verifyAccessToken(accessToken.trim());
      navigate(redirectTo, { replace: true });
    } catch (err) {
      setError(err.message || "Invalid access token");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-slate-900 via-slate-800 to-brand-900 px-4">
      <div className="w-full max-w-md bg-white rounded-2xl shadow-2xl border border-slate-200 p-8">
        <div className="flex items-center gap-3 mb-6">
          <div className="w-10 h-10 rounded-xl bg-brand-600 flex items-center justify-center text-white">
            <Compass className="w-6 h-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-900">ResearchPilot</h1>
            <p className="text-xs text-slate-500">AI Research &amp; Document Intelligence</p>
          </div>
        </div>

        <p className="text-sm text-slate-600 mb-5">
          This deployment is protected by a shared workspace access token. Enter the access password or token to continue.
        </p>

        {error && (
          <div className="mb-4">
            <ErrorBanner message={error} onDismiss={() => setError("")} />
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
              Access Password / Token
            </label>
            <div className="relative">
              <KeyRound className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
              <input
                type="password"
                required
                value={accessToken}
                onChange={(e) => setAccessToken(e.target.value)}
                placeholder="Enter APP_ACCESS_TOKEN"
                className="w-full pl-9 pr-3 py-2.5 text-sm border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting || !accessToken.trim()}
            className="w-full py-2.5 px-4 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-60 text-white text-sm font-semibold flex items-center justify-center gap-2 transition"
          >
            {submitting && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>Unlock Workspace</span>
          </button>
        </form>
      </div>
    </div>
  );
}
