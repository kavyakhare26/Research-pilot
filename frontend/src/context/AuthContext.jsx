import React, { createContext, useContext, useEffect, useState } from "react";
import { accessApi, getStoredToken, setStoredToken } from "../api/client";

const AuthContext = createContext(null);

/**
 * Manages optional deployment access password/token (no user accounts required).
 * When APP_ACCESS_TOKEN is unset on the backend, opens straight into the workspace.
 */
export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(() => getStoredToken());
  const [protectedMode, setProtectedMode] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;

    async function checkAccess() {
      try {
        const res = await accessApi.status();
        if (!active) return;

        setProtectedMode(Boolean(res.protected));
        if (!res.protected || res.authenticated) {
          setUser({ id: 1, full_name: "ResearchPilot Workspace", email: "default@researchpilot.local" });
        } else {
          setStoredToken(null);
          setToken(null);
          setUser(null);
        }
      } catch {
        // Fallback so offline/startup network errors surface inside Workspace pages instead of blocking routes
        if (active) {
          setProtectedMode(false);
          setUser({ id: 1, full_name: "ResearchPilot Workspace", email: "default@researchpilot.local" });
        }
      } finally {
        if (active) setLoading(false);
      }
    }

    checkAccess();

    const handleUnauthorized = () => {
      setStoredToken(null);
      setToken(null);
      setUser(null);
      setProtectedMode(true);
    };
    window.addEventListener("rp:unauthorized", handleUnauthorized);
    return () => {
      active = false;
      window.removeEventListener("rp:unauthorized", handleUnauthorized);
    };
  }, []);

  const verifyAccessToken = async (accessToken) => {
    const res = await accessApi.verify(accessToken);
    if (res.access_token) {
      setStoredToken(res.access_token);
      setToken(res.access_token);
    }
    setProtectedMode(Boolean(res.protected));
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
    <AuthContext.Provider value={{ user, token, loading, protectedMode, verifyAccessToken, logout }}>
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
