import React, { useEffect, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import {
  AudioLines,
  BookOpen,
  Bot,
  FileImage,
  ImagePlus,
  Loader2,
  Mic,
  MicOff,
  Send,
  Sparkles,
  Square,
  User,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { buildApiImageUrl, ragApi, visionApi } from "../api/client";
import CitationDrawer from "../components/CitationDrawer";
import { ErrorBanner } from "../components/StatusBlocks";

/**
 * Renders answer text while turning inline [Paper Title, p. X] or [Paper Title, p. X, Figure/Table] markers into clickable buttons.
 */
function CitedAnswerText({ text, citations, onSelectCitation }) {
  const parts = text.split(/(\[[^\]]+,\s*p\.\s*\d+(?:,\s*(?:Figure|Table))?\])/gi);

  return (
    <div className="text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
      {parts.map((part, idx) => {
        const match = part.match(/^\[(.+?),\s*p\.\s*(\d+)(?:,\s*(Figure|Table))?\]$/i);
        if (!match) {
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        }
        const citedTitle = match[1].trim().toLowerCase();
        const citedPage = parseInt(match[2], 10);
        const citedVisual = match[3] ? match[3].toLowerCase() : null;

        const matchedCitation =
          citations.find(
            (c) =>
              c.page_number === citedPage &&
              (!citedVisual || c.chunk_type === citedVisual) &&
              (c.paper_title.toLowerCase().includes(citedTitle) || citedTitle.includes(c.paper_title.toLowerCase()))
          ) ||
          citations.find(
            (c) =>
              c.page_number === citedPage &&
              (c.paper_title.toLowerCase().includes(citedTitle) || citedTitle.includes(c.paper_title.toLowerCase()))
          ) ||
          citations.find((c) => c.page_number === citedPage);

        return (
          <button
            key={idx}
            type="button"
            onClick={() =>
              onSelectCitation(
                matchedCitation || {
                  paper_title: match[1].trim(),
                  page_number: citedPage,
                }
              )
            }
            className="inline-flex items-center gap-1 mx-0.5 px-1.5 py-0.5 rounded-md bg-brand-50 text-brand-700 hover:bg-brand-100 font-medium text-xs transition"
            title="Click to inspect source chunk"
          >
            {part}
          </button>
        );
      })}
    </div>
  );
}

function pickAudioMimeType() {
  if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
    return "";
  }
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function formatDuration(seconds) {
  const mins = String(Math.floor(seconds / 60)).padStart(2, "0");
  const secs = String(seconds % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

/**
 * Page 5: Chat-style RAG Q&A with clickable paper + page citations and voice/audio mic input.
 */
export default function AskPage() {
  const { projectId } = useParams();

  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(6);
  const [messages, setMessages] = useState([]);
  const [asking, setAsking] = useState(false);
  const [processingAudio, setProcessingAudio] = useState(false);
  const [error, setError] = useState("");
  const [activeCitation, setActiveCitation] = useState(null);

  // Audio recording (MediaRecorder -> Gemini multimodal speech understanding)
  const [recording, setRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const recordingActionRef = useRef("ask"); // 'ask' | 'transcribe' | 'cancel'

  // Live browser dictation (Web Speech API)
  const SpeechRecognitionCtor =
    typeof window !== "undefined" ? window.SpeechRecognition || window.webkitSpeechRecognition : null;
  const [dictating, setDictating] = useState(false);
  const recognitionRef = useRef(null);

  // Optional Text-to-Speech playback for assistant answers
  const [speakingMessageId, setSpeakingMessageId] = useState(null);

  // "Ask about an image" box state
  const [askImageFile, setAskImageFile] = useState(null);
  const [askImagePreview, setAskImagePreview] = useState("");
  const [askImageQuestion, setAskImageQuestion] = useState("");
  const [askingImage, setAskingImage] = useState(false);

  useEffect(() => {
    if (!recording) {
      setRecordingSeconds(0);
      return;
    }
    const timer = setInterval(() => {
      setRecordingSeconds((s) => s + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [recording]);

  useEffect(() => {
    return () => {
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        recordingActionRef.current = "cancel";
        mediaRecorderRef.current.stop();
      }
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (recognitionRef.current) {
        try {
          recognitionRef.current.stop();
        } catch {
          // ignore
        }
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const handleAsk = async (e) => {
    e.preventDefault();
    const q = question.trim();
    if (!q || asking || processingAudio) return;

    setError("");
    setQuestion("");
    setMessages((prev) => [...prev, { id: Date.now(), role: "user", text: q }]);
    setAsking(true);

    try {
      const res = await ragApi.ask(projectId, { question: q, top_k: topK });
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          text: res.answer,
          found: res.found,
          cached: res.cached,
          citations: res.citations || [],
        },
      ]);
    } catch (err) {
      setError(err.message || "Failed to query papers");
    } finally {
      setAsking(false);
    }
  };

  const startVoiceRecording = async () => {
    if (recording || asking || processingAudio) return;
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("Audio recording is not supported in this browser. Try Chrome, Edge, or Firefox.");
      return;
    }

    setError("");
    if (dictating && recognitionRef.current) {
      recognitionRef.current.stop();
      setDictating(false);
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      audioChunksRef.current = [];
      recordingActionRef.current = "ask";

      const preferredMime = pickAudioMimeType();
      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream);

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = async () => {
        const action = recordingActionRef.current;
        const mimeType = recorder.mimeType || preferredMime || "audio/webm";
        const blob = new Blob(audioChunksRef.current, { type: mimeType });
        audioChunksRef.current = [];

        if (mediaStreamRef.current) {
          mediaStreamRef.current.getTracks().forEach((t) => t.stop());
          mediaStreamRef.current = null;
        }
        setRecording(false);

        if (action === "cancel" || blob.size === 0) {
          return;
        }

        const ext = mimeType.includes("ogg") ? "ogg" : mimeType.includes("mp4") ? "m4a" : "webm";
        const filename = `voice-query.${ext}`;
        setProcessingAudio(true);

        try {
          if (action === "transcribe") {
            const res = await ragApi.transcribeAudio(projectId, blob, filename);
            setQuestion(res.understood_problem || res.transcript || "");
          } else {
            const res = await ragApi.askAudio(projectId, blob, topK, filename);
            const askRes = res.ask_response;
            const now = Date.now();
            setMessages((prev) => [
              ...prev,
              {
                id: now,
                role: "user",
                text: res.understood_problem,
                transcript: res.transcript,
                detectedLanguage: res.detected_language,
                isVoice: true,
              },
              {
                id: now + 1,
                role: "assistant",
                text: askRes.answer,
                found: askRes.found,
                cached: askRes.cached,
                citations: askRes.citations || [],
              },
            ]);
          }
        } catch (err) {
          setError(err.message || "Failed to understand voice query");
        } finally {
          setProcessingAudio(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start(250);
      setRecording(true);
    } catch (err) {
      setError(
        err?.name === "NotAllowedError"
          ? "Microphone permission was denied. Allow mic access in your browser and try again."
          : err.message || "Unable to access microphone"
      );
    }
  };

  const stopVoiceRecording = (action = "ask") => {
    if (!mediaRecorderRef.current || mediaRecorderRef.current.state === "inactive") return;
    recordingActionRef.current = action;
    mediaRecorderRef.current.stop();
  };

  const toggleLiveDictation = () => {
    if (!SpeechRecognitionCtor) return;
    if (dictating && recognitionRef.current) {
      recognitionRef.current.stop();
      setDictating(false);
      return;
    }

    setError("");
    const recognition = new SpeechRecognitionCtor();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.continuous = true;

    const baseText = question.trim();
    recognition.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i += 1) {
        transcript += event.results[i][0].transcript;
      }
      const joined = [baseText, transcript.trim()].filter(Boolean).join(" ");
      setQuestion(joined);
    };

    recognition.onerror = (event) => {
      if (event.error !== "aborted") {
        setError(`Speech dictation error: ${event.error}`);
      }
      setDictating(false);
    };

    recognition.onend = () => {
      setDictating(false);
    };

    recognitionRef.current = recognition;
    recognition.start();
    setDictating(true);
  };

  const toggleSpeakAnswer = (msg) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setError("Text-to-speech is not supported in this browser.");
      return;
    }

    if (speakingMessageId === msg.id) {
      window.speechSynthesis.cancel();
      setSpeakingMessageId(null);
      return;
    }

    window.speechSynthesis.cancel();
    const cleanText = msg.text.replace(/\[([^\]]+),\s*p\.\s*\d+(?:,\s*(?:Figure|Table))?\]/gi, "");
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.onend = () => setSpeakingMessageId(null);
    utterance.onerror = () => setSpeakingMessageId(null);
    setSpeakingMessageId(msg.id);
    window.speechSynthesis.speak(utterance);
  };

  const handleImageSelect = (e) => {
    const file = e.target.files?.[0] || null;
    if (askImagePreview) {
      URL.revokeObjectURL(askImagePreview);
    }
    setAskImageFile(file);
    setAskImagePreview(file ? URL.createObjectURL(file) : "");
    setError("");
  };

  const handleAskImageSubmit = async (e) => {
    e.preventDefault();
    const q = askImageQuestion.trim();
    if (!askImageFile || q.length < 2 || askingImage) return;

    const previewUrl = askImagePreview;
    const fileToSend = askImageFile;
    setError("");
    setAskImageQuestion("");
    setAskingImage(true);
    setMessages((prev) => [
      ...prev,
      { id: Date.now(), role: "user", text: q, uploadedImageUrl: previewUrl, imageName: fileToSend.name },
    ]);

    try {
      const res = await visionApi.ask(projectId, { question: q, image: fileToSend });
      const ans = res.answer || "I don't know";
      const isNotFound = ans.trim().toLowerCase().startsWith("i don't know");
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: "assistant",
          text: ans,
          found: !isNotFound,
          cached: res.cached,
          citations: [],
        },
      ]);
      setAskImageFile(null);
      setAskImagePreview("");
    } catch (err) {
      setError(err.message || "Failed to analyze uploaded image");
    } finally {
      setAskingImage(false);
    }
  };

  return (
    <div className="flex flex-col h-[calc(100vh-4rem)] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Ask Workspace Papers</h1>
          <p className="text-sm text-slate-500">
            Type or speak your research problem. Answers are grounded strictly in retrieved chunks with [Paper, page]
            citations.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-600 bg-white border border-slate-200 rounded-xl px-3 py-1.5">
          <span>Top-K chunks:</span>
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="font-semibold text-slate-900 bg-transparent focus:outline-none"
          >
            {[3, 6, 10, 15].map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError("")} />}

      {/* Ask about an image box */}
      <form
        onSubmit={handleAskImageSubmit}
        className="bg-white rounded-2xl border border-slate-200 px-4 py-3 shadow-sm flex flex-wrap items-center gap-3"
      >
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-800 shrink-0">
          <ImagePlus className="w-4 h-4 text-brand-600" />
          <span>Ask about an image:</span>
        </div>

        <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border border-dashed border-slate-300 hover:border-brand-500 bg-slate-50 hover:bg-brand-50/40 text-xs text-slate-700 cursor-pointer transition">
          {askImagePreview ? (
            <img src={askImagePreview} alt="Preview" className="w-6 h-6 rounded object-cover border border-slate-200" />
          ) : (
            <FileImage className="w-3.5 h-3.5 text-slate-500" />
          )}
          <span className="max-w-[160px] truncate">{askImageFile ? askImageFile.name : "Upload PNG / JPG"}</span>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            onChange={handleImageSelect}
            className="hidden"
          />
        </label>

        <input
          type="text"
          value={askImageQuestion}
          onChange={(e) => setAskImageQuestion(e.target.value)}
          placeholder="Ask a question about this chart, table, or screenshot..."
          className="flex-1 min-w-[200px] px-3 py-1.5 text-xs bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500"
        />

        <button
          type="submit"
          disabled={!askImageFile || askImageQuestion.trim().length < 2 || askingImage}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 text-white text-xs font-semibold transition"
        >
          {askingImage ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
          <span>Ask Image</span>
        </button>
      </form>

      {/* Chat Transcript */}
      <div className="flex-1 overflow-y-auto bg-white rounded-2xl border border-slate-200 p-5 space-y-5 shadow-sm">
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center text-slate-500 max-w-md mx-auto">
            <BookOpen className="w-10 h-10 text-brand-500 mb-3" />
            <p className="text-sm font-medium text-slate-700">Ask by text or explain your problem with the mic</p>
            <p className="text-xs mt-1">
              Click the <span className="font-semibold text-slate-700">Mic</span> button to record your spoken research
              problem. Gemini will transcribe and clarify it, then answer strictly from uploaded papers with{" "}
              <span className="font-semibold">[Paper, p. X]</span> citations.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div key={msg.id} className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
            {msg.role === "assistant" && (
              <div className="w-8 h-8 rounded-lg bg-brand-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                <Bot className="w-4 h-4" />
              </div>
            )}

            <div
              className={`max-w-3xl rounded-2xl px-4 py-3 ${
                msg.role === "user"
                  ? "bg-slate-900 text-white text-sm space-y-1.5"
                  : "bg-slate-50 border border-slate-200 space-y-3"
              }`}
            >
              {msg.role === "user" ? (
                <>
                  {msg.isVoice && (
                    <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-brand-300">
                      <AudioLines className="w-3.5 h-3.5" />
                      <span>Voice Problem Understanding</span>
                      {msg.detectedLanguage && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-normal normal-case">
                          {msg.detectedLanguage}
                        </span>
                      )}
                    </div>
                  )}
                  {msg.uploadedImageUrl && (
                    <div className="mb-1.5">
                      <img
                        src={msg.uploadedImageUrl}
                        alt={msg.imageName || "Uploaded image"}
                        className="max-h-40 rounded-lg border border-slate-700 object-contain"
                      />
                    </div>
                  )}
                  <div>{msg.text}</div>
                  {msg.transcript && msg.transcript.trim().toLowerCase() !== msg.text.trim().toLowerCase() && (
                    <div className="text-xs text-slate-300 border-t border-slate-700 pt-1.5">
                      <span className="font-semibold text-slate-400">Spoken transcript:</span> &ldquo;{msg.transcript}&rdquo;
                    </div>
                  )}
                </>
              ) : (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`text-[11px] font-semibold uppercase tracking-wider ${
                        msg.found ? "text-emerald-700" : "text-amber-700"
                      }`}
                    >
                      {msg.found ? "Grounded Answer" : "Not Found in Retrieved Context"}
                    </span>
                    <div className="flex items-center gap-2">
                      {msg.cached && (
                        <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                          <Sparkles className="w-3 h-3" /> cached
                        </span>
                      )}
                      <button
                        type="button"
                        onClick={() => toggleSpeakAnswer(msg)}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border border-slate-200 bg-white hover:bg-slate-100 text-[11px] text-slate-600 transition"
                        title={speakingMessageId === msg.id ? "Stop reading" : "Read answer aloud"}
                      >
                        {speakingMessageId === msg.id ? (
                          <>
                            <VolumeX className="w-3 h-3 text-red-600" />
                            <span>Stop</span>
                          </>
                        ) : (
                          <>
                            <Volume2 className="w-3 h-3 text-brand-600" />
                            <span>Listen</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                  <CitedAnswerText
                    text={msg.text}
                    citations={msg.citations}
                    onSelectCitation={setActiveCitation}
                  />

                  {msg.citations?.length > 0 && (
                    <div className="pt-2 border-t border-slate-200">
                      <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                        Retrieved Sources ({msg.citations.length})
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {msg.citations.map((c) => {
                          const isVisual = (c.chunk_type === "figure" || c.chunk_type === "table") && c.chunk_id;
                          return (
                            <button
                              key={c.chroma_id}
                              type="button"
                              onClick={() => setActiveCitation(c)}
                              className="inline-flex items-center gap-2 px-2.5 py-1.5 rounded-xl bg-white border border-slate-200 hover:border-brand-400 hover:bg-brand-50 text-xs text-slate-700 transition"
                              title={isVisual ? "Click to open full page image in side panel" : "Click to inspect source chunk"}
                            >
                              {isVisual && c.image_path ? (
                                <img
                                  src={buildApiImageUrl(`/api/projects/${projectId}/chunks/${c.chunk_id}/image`)}
                                  alt={`${c.paper_title} p.${c.page_number}`}
                                  className="w-9 h-9 rounded object-cover border border-slate-200 shrink-0 bg-slate-100"
                                />
                              ) : (
                                <BookOpen className="w-3.5 h-3.5 text-brand-600 shrink-0" />
                              )}
                              <div className="text-left">
                                <div className="max-w-[200px] truncate font-medium">{c.paper_title}</div>
                                <div className="flex items-center gap-1.5 text-[11px]">
                                  <span className="text-brand-700 font-semibold">p. {c.page_number}</span>
                                  {isVisual && (
                                    <span className="px-1.5 py-0.2 rounded bg-amber-50 text-amber-800 border border-amber-200 capitalize font-semibold">
                                      {c.chunk_type}
                                    </span>
                                  )}
                                </div>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>

            {msg.role === "user" && (
              <div className="w-8 h-8 rounded-lg bg-slate-200 text-slate-700 flex items-center justify-center shrink-0 mt-0.5">
                <User className="w-4 h-4" />
              </div>
            )}
          </div>
        ))}

        {(asking || processingAudio) && (
          <div className="flex items-center gap-2.5 text-sm text-slate-600">
            <Loader2 className="w-4 h-4 animate-spin text-brand-600" />
            <span>
              {processingAudio
                ? "Listening to audio, understanding your problem, and verifying citations..."
                : "Retrieving chunks and verifying citations..."}
            </span>
          </div>
        )}
      </div>

      {/* Active Recording Bar */}
      {recording && (
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 rounded-xl bg-red-50 border border-red-200 text-sm">
          <div className="flex items-center gap-2.5 text-red-700 font-medium">
            <span className="w-2.5 h-2.5 rounded-full bg-red-600 animate-pulse" />
            <span>Recording spoken problem...</span>
            <span className="font-mono text-xs bg-white px-2 py-0.5 rounded border border-red-200">
              {formatDuration(recordingSeconds)}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => stopVoiceRecording("transcribe")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-white border border-slate-300 hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
            >
              <Square className="w-3 h-3 text-slate-600" />
              <span>Transcribe to Box</span>
            </button>
            <button
              type="button"
              onClick={() => stopVoiceRecording("ask")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-600 hover:bg-red-700 text-xs font-semibold text-white transition"
            >
              <Send className="w-3 h-3" />
              <span>Stop &amp; Ask Papers</span>
            </button>
            <button
              type="button"
              onClick={() => stopVoiceRecording("cancel")}
              className="p-1.5 rounded-lg text-slate-500 hover:text-slate-700 hover:bg-red-100 transition"
              title="Cancel recording"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* Input Bar */}
      <form onSubmit={handleAsk} className="flex flex-wrap sm:flex-nowrap gap-2.5">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question or click the mic to explain your research problem by voice..."
          className="flex-1 min-w-[220px] px-4 py-3 text-sm bg-white border border-slate-300 rounded-xl focus:outline-none focus:ring-2 focus:ring-brand-500 shadow-sm"
        />

        <button
          type="button"
          onClick={recording ? () => stopVoiceRecording("ask") : startVoiceRecording}
          disabled={asking || processingAudio}
          title={recording ? "Stop recording and ask" : "Record audio to understand your research problem"}
          className={`px-3.5 py-3 rounded-xl border text-sm font-semibold inline-flex items-center gap-2 transition shadow-sm ${
            recording
              ? "bg-red-600 border-red-600 text-white hover:bg-red-700"
              : "bg-white border-slate-300 text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          }`}
        >
          {recording ? <Square className="w-4 h-4" /> : <Mic className="w-4 h-4 text-brand-600" />}
          <span className="hidden md:inline">{recording ? "Stop & Ask" : "Voice Mic"}</span>
        </button>

        {SpeechRecognitionCtor && (
          <button
            type="button"
            onClick={toggleLiveDictation}
            disabled={recording || asking || processingAudio}
            title={dictating ? "Stop live dictation" : "Live speech-to-text dictation"}
            className={`px-3.5 py-3 rounded-xl border text-sm font-semibold inline-flex items-center gap-1.5 transition shadow-sm ${
              dictating
                ? "bg-amber-50 border-amber-300 text-amber-800"
                : "bg-white border-slate-300 text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            }`}
          >
            {dictating ? <MicOff className="w-4 h-4 text-amber-600" /> : <AudioLines className="w-4 h-4 text-slate-600" />}
            <span className="hidden lg:inline">{dictating ? "Listening..." : "Dictate"}</span>
          </button>
        )}

        <button
          type="submit"
          disabled={asking || processingAudio || recording || question.trim().length < 2}
          className="px-5 py-3 rounded-xl bg-brand-600 hover:bg-brand-700 disabled:opacity-50 text-white text-sm font-semibold inline-flex items-center gap-2 transition shadow-sm"
        >
          {asking ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          <span>Ask</span>
        </button>
      </form>

      <CitationDrawer
        projectId={projectId}
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
