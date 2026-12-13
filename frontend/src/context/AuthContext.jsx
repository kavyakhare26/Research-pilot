import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { accessApi, getStoredToken, healthApi, setStoredToken } from "../api/client";

const AuthContext = createContext(null);

/**
 * Manages optional deployment access password/token (no user accounts required)
 * and surfaces backend health/CORS/config errors clearly without spamming requests.
 */
export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(() => getStoredToken());
  const [protectedMode, setProtectedMode] = useState(false);
  const [backendError, setBackendError] = useState("");
  const [loading, setLoading] = useState(true);

  const checkAccess = useCallback(async () => {
    setLoading(true);
    setBackendError("");
    try {
      const res = await accessApi.status();
      setProtectedMode(Boolean(res.protected));
      if (!res.protected || res.authenticated) {
        setUser({ id: 1, full_name: "ResearchPilot Workspace", email: "default@researchpilot.local" });
      } else {
        setStoredToken(null);
        setToken(null);
        setUser(null);
      }
    } catch (err) {
      // Distinguish config/CORS/network/server errors; run one cached health check if needed
      let message = err?.message || "Unable to reach ResearchPilot backend.";
      if (!err?.kind || err.kind === "network") {
        const health = await healthApi.check();
        if (!health.ok && health.error && err?.kind !== "cors") {
          message = err?.message || health.error;
        }
      }
      setBackendError(message);
      setProtectedMode(false);
      setUser({ id: 1, full_name: "ResearchPilot Workspace", email: "default@researchpilot.local" });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    checkAccess();

    const handleUnauthorized = () => {
      setStoredToken(null);
      setToken(null);
      setUser(null);
      setProtectedMode(true);
    };
    window.addEventListener("rp:unauthorized", handleUnauthorized);
    return () => {
      window.removeEventListener("rp:unauthorized", handleUnauthorized);
    };
  }, [checkAccess]);

  const verifyAccessToken = async (accessToken) => {
    const res = await accessApi.verify(accessToken);
    if (res.access_token) {
      setStoredToken(res.access_token);
      setToken(res.access_token);
    }
    setProtectedMode(Boolean(res.protected));
    setBackendError("");
    const workspaceUser = { id: 1, full_name: "ResearchPilot Workspace", email: "default@researchpilot.local" };
    setUser(workspaceUser);
    return workspaceUser;
  };

  const logout = () => {
    setStoredToken(null);
    setToken(null);
    if (protectedMode) {
      setUser(null);
    }
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        loading,
        protectedMode,
        backendError,
        retryConnection: checkAccess,
        verifyAccessToken,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside an AuthProvider");
  }
  return ctx;
}
