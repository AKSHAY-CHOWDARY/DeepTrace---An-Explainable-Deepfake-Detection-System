"use client";

import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertTriangle, BrainCircuit, CheckCircle2, Loader2, Play, UploadCloud } from "lucide-react";
import ReactMarkdown from "react-markdown";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";

type ApiResponse = {
  prediction: "REAL" | "FAKE";
  confidence: number;
  frames: string[];
  explanation: string;
};

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";
const loadingSteps = ["Analyzing frames...", "Detecting inconsistencies...", "Generating explanation..."];

export default function HomePage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [loadingStep, setLoadingStep] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ApiResponse | null>(null);
  const [activeFrame, setActiveFrame] = useState(0);
  const [isPlayingFrames, setIsPlayingFrames] = useState(false);
  const [typedExplanation, setTypedExplanation] = useState("");

  useEffect(() => {
    if (!isLoading) return;
    const interval = window.setInterval(() => {
      setLoadingStep((current) => (current + 1) % loadingSteps.length);
    }, 1800);
    return () => window.clearInterval(interval);
  }, [isLoading]);

  useEffect(() => {
    if (!result?.explanation) {
      setTypedExplanation("");
      return;
    }

    setTypedExplanation("");
    let index = 0;
    const text = result.explanation;
    const interval = window.setInterval(() => {
      index += 1;
      setTypedExplanation(text.slice(0, index));
      if (index >= text.length) {
        window.clearInterval(interval);
      }
    }, 12);

    return () => window.clearInterval(interval);
  }, [result?.explanation]);

  useEffect(() => {
    if (!isPlayingFrames || !result?.frames.length) return;
    const interval = window.setInterval(() => {
      setActiveFrame((current) => (current + 1) % result.frames.length);
    }, 500);
    return () => window.clearInterval(interval);
  }, [isPlayingFrames, result?.frames.length]);

  const confidencePct = useMemo(() => Math.round((result?.confidence || 0) * 100), [result?.confidence]);

  async function onFileChosen(file: File) {
    setError(null);
    setResult(null);
    setIsPlayingFrames(false);
    setUploadProgress(0);
    setLoadingStep(0);
    setIsLoading(true);

    try {
      const response = await uploadVideo(file, (value) => setUploadProgress(value));
      setResult(response);
      setActiveFrame(0);
    } catch (uploadError) {
      const message = uploadError instanceof Error ? uploadError.message : "Upload failed.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) onFileChosen(file);
  }

  return (
    <main className="hero-grid noise relative min-h-screen overflow-hidden px-4 py-8 sm:px-8 lg:px-14">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-8">
        <motion.section
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7 }}
          className="rounded-3xl border border-white/10 bg-gradient-to-br from-slate-900/80 via-slate-950/85 to-slate-900/75 p-8 shadow-[0_25px_80px_rgba(0,0,0,0.45)]"
        >
          <div className="inline-flex items-center rounded-full border border-blue-300/20 bg-blue-400/10 px-3 py-1 text-xs uppercase tracking-[0.18em] text-blue-200">
            Explainable AI Security
          </div>
          <h1 className="mt-4 text-4xl font-bold leading-tight tracking-tight sm:text-5xl" style={{ fontFamily: "var(--font-space-grotesk)" }}>
            Deepfake Detection with Explainable AI
          </h1>
          <p className="mt-4 max-w-2xl text-base text-slate-300 sm:text-lg">
            Upload a video and see what the AI sees. Inspect confidence, frame-by-frame Grad-CAM focus regions, and a technical explanation generated from the model output.
          </p>
        </motion.section>

        <motion.section
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1, duration: 0.7 }}
        >
          <Card className="border-blue-400/20 bg-slate-950/80">
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-2xl">
                <UploadCloud className="h-6 w-6 text-blue-300" /> Upload Video
              </CardTitle>
              <CardDescription>Drag and drop your file or click to browse.</CardDescription>
            </CardHeader>
            <CardContent>
              <div
                onDragOver={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={onDrop}
                onClick={() => inputRef.current?.click()}
                className={cn(
                  "group relative cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-all duration-300",
                  isDragging
                    ? "border-blue-300 bg-blue-400/10 shadow-[0_0_30px_rgba(59,130,246,0.25)]"
                    : "border-slate-600/80 bg-slate-900/55 hover:border-blue-400/70 hover:bg-slate-900"
                )}
              >
                <div className="pointer-events-none absolute -inset-px rounded-2xl bg-gradient-to-r from-blue-500/0 via-blue-400/25 to-sky-400/0 opacity-0 blur transition duration-300 group-hover:opacity-100" />
                <p className="relative text-lg font-medium">Drop your video here</p>
                <p className="relative mt-2 text-sm text-slate-400">MP4 / MOV / AVI</p>
              </div>

              <input
                ref={inputRef}
                type="file"
                accept="video/*"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) onFileChosen(file);
                }}
              />

              <AnimatePresence>
                {isLoading && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    className="mt-6 space-y-3"
                  >
                    <div className="flex items-center gap-2 text-sm text-blue-200">
                      <Loader2 className="h-4 w-4 animate-spin" />
                      <span>{loadingSteps[loadingStep]}</span>
                    </div>
                    <Progress value={uploadProgress} />
                    <p className="text-xs text-slate-400">Upload {uploadProgress}%</p>
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      {Array.from({ length: 4 }).map((_, index) => (
                        <Skeleton key={index} className="h-20 w-full rounded-xl" />
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>

              {error && (
                <div className="mt-6 flex items-start gap-2 rounded-xl border border-red-500/45 bg-red-500/12 p-4 text-sm text-red-100">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <p>{error}</p>
                </div>
              )}
            </CardContent>
          </Card>
        </motion.section>

        <AnimatePresence>
          {result && (
            <motion.section
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 30 }}
              transition={{ duration: 0.6 }}
              className="grid grid-cols-1 gap-6 xl:grid-cols-3"
            >
              <Card className="xl:col-span-1">
                <CardHeader>
                  <CardTitle className="text-xl">Prediction</CardTitle>
                  <CardDescription>Model verdict with confidence score.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-5">
                  <Badge variant={result.prediction === "FAKE" ? "fake" : "real"} className="text-base tracking-wide">
                    {result.prediction}
                  </Badge>
                  <div
                    className={cn(
                      "rounded-xl p-4",
                      result.prediction === "FAKE"
                        ? "bg-danger/10 shadow-[0_0_30px_rgba(239,68,68,0.22)]"
                        : "bg-success/10 shadow-[0_0_30px_rgba(34,197,94,0.22)]"
                    )}
                  >
                    <p className="text-sm text-slate-300">Confidence</p>
                    <p className="text-3xl font-bold">{confidencePct}%</p>
                    <Progress className="mt-4" value={confidencePct} />
                  </div>
                </CardContent>
              </Card>

              <Card className="xl:col-span-2">
                <CardHeader className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <CardTitle className="text-xl">Grad-CAM Visualization</CardTitle>
                    <CardDescription>Inspect highlighted regions the model relied on.</CardDescription>
                  </div>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={result.frames.length === 0}
                    onClick={() => setIsPlayingFrames((current) => !current)}
                  >
                    <Play className="mr-1 h-4 w-4" />
                    {isPlayingFrames ? "Pause" : "Play Frames"}
                  </Button>
                </CardHeader>
                <CardContent className="space-y-4">
                  {result.frames.length > 0 ? (
                    <>
                      <div className="overflow-hidden rounded-xl border border-white/10 bg-black/30">
                        <img
                          src={result.frames[activeFrame]}
                          alt={`Grad-CAM frame ${activeFrame + 1}`}
                          className="h-[300px] w-full object-contain sm:h-[420px]"
                        />
                      </div>
                      <div className="scrollbar-soft grid max-h-[220px] grid-cols-2 gap-3 overflow-auto sm:grid-cols-4">
                        {result.frames.map((frameUrl, index) => (
                          <button
                            key={frameUrl}
                            onClick={() => setActiveFrame(index)}
                            className={cn(
                              "overflow-hidden rounded-lg border transition-all",
                              activeFrame === index
                            ? "border-blue-300 shadow-[0_0_20px_rgba(59,130,246,0.35)]"
                            : "border-white/10 hover:border-white/30"
                            )}
                          >
                            <img
                              src={frameUrl}
                              alt={`Frame ${index + 1}`}
                              className="h-24 w-full object-cover transition-transform duration-300 hover:scale-105"
                            />
                          </button>
                        ))}
                      </div>
                    </>
                  ) : (
                    <div className="rounded-xl border border-white/10 bg-white/5 p-4 text-sm text-slate-300">
                      No Grad-CAM frames were returned for this upload.
                    </div>
                  )}
                </CardContent>
              </Card>

              <Card className="xl:col-span-3">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-xl">
                    <BrainCircuit className="h-5 w-5 text-blue-300" /> AI Explanation
                  </CardTitle>
                  <CardDescription>Generated from prediction confidence and visual evidence context.</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="rounded-xl border border-white/10 bg-slate-900/70 p-5">
                    <div className="min-h-24 leading-relaxed text-slate-100">
                      <ReactMarkdown
                        components={{
                          p: ({ children }) => <p className="mb-3 text-slate-100 last:mb-0">{children}</p>,
                          strong: ({ children }) => <strong className="font-semibold text-white">{children}</strong>,
                          ul: ({ children }) => <ul className="mb-3 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>,
                          ol: ({ children }) => <ol className="mb-3 list-decimal space-y-1 pl-5 last:mb-0">{children}</ol>,
                          li: ({ children }) => <li className="text-slate-200">{children}</li>,
                          code: ({ children }) => (
                            <code className="rounded bg-white/10 px-1.5 py-0.5 text-blue-200">{children}</code>
                          )
                        }}
                      >
                        {typedExplanation}
                      </ReactMarkdown>
                      <span className="ml-1 inline-block h-5 w-[2px] animate-pulse bg-blue-200 align-middle" />
                    </div>
                  </div>
                  <div className="mt-4 flex items-center gap-2 text-xs text-slate-400">
                    <CheckCircle2 className="h-4 w-4 text-blue-300" />
                    Qwen-VL explanation synced with model verdict and Grad-CAM frames.
                  </div>
                </CardContent>
              </Card>
            </motion.section>
          )}
        </AnimatePresence>
      </div>
    </main>
  );
}

function uploadVideo(file: File, onProgress: (value: number) => void): Promise<ApiResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/upload`);

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      const progress = Math.round((event.loaded / event.total) * 100);
      onProgress(progress);
    };

    xhr.onerror = () => reject(new Error("Network error while uploading."));

    xhr.onload = () => {
      try {
        const parsed = JSON.parse(xhr.responseText || "{}");
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as ApiResponse);
          return;
        }

        reject(new Error(parsed.error || parsed.detail || "Failed to process video."));
      } catch {
        reject(new Error("Invalid server response."));
      }
    };

    xhr.send(formData);
  });
}
