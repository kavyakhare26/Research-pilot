import React from "react";
import { AlertCircle, Loader2 } from "lucide-react";

/** Reusable inline error banner. */
export function ErrorBanner({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 flex items-start justify-between gap-3">
      <div className="flex items-start gap-2.5">
        <AlertCircle className="w-4 h-4 mt-0.5 text-red-600 shrink-0" />
        <span>{message}</span>
      </div>
      {onDismiss && (
        <button onClick={onDismiss} className="text-xs font-medium text-red-700 hover:underline">
          Dismiss
        </button>
      )}
    </div>
  );
}

/** Reusable centered loading state. */
export function LoadingState({ label = "Loading..." }) {
  return (
    <div className="flex items-center justify-center gap-2.5 py-12 text-sm text-slate-600">
      <Loader2 className="w-5 h-5 animate-spin text-brand-600" />
      <span>{label}</span>
    </div>
  );
}
