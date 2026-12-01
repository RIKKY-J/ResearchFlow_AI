import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Header } from "@/components/Header";
import { TopicForm } from "@/components/TopicForm";
import { PipelineProgress } from "@/components/PipelineProgress";
import { ReportView } from "@/components/ReportView";
import { HistoryPanel } from "@/components/HistoryPanel";
import {
  api,
  buildMockRun,
  isMockMode,
  subscribeMockMode,
  type FullResearchResponse,
  type HistorySession,
  type PipelineStatus,
} from "@/services/api";

type View = "idle" | "running" | "report";

export default function App() {
  const [view, setView] = useState<View>("idle");
  const [topic, setTopic] = useState("");
  const [status, setStatus] = useState<PipelineStatus | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [report, setReport] = useState<FullResearchResponse | null>(null);
  const [history, setHistory] = useState<HistorySession[]>([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [mockMode, setMockMode] = useState<boolean>(() => isMockMode());
  const [coldStartNotice, setColdStartNotice] = useState<string | null>(null);
  const pollIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);

  const stopPolling = useCallback(() => {
    if (pollIntervalRef.current) {
      clearInterval(pollIntervalRef.current);
      pollIntervalRef.current = null;
    }
    timers.current.forEach(clearTimeout);
    timers.current = [];
    setColdStartNotice(null);
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeMockMode(setMockMode);
    void api.getHistory().then(setHistory);
    return () => {
      unsubscribe();
      stopPolling();
    };
  }, [stopPolling]);

  const run = useCallback(
    async (nextTopic: string, budget: number) => {
      stopPolling();
      setTopic(nextTopic);
      setReport(null);
      setLogs([]);
      setColdStartNotice(null);
      setStatus({
        task_id: "pending",
        current_node: "planner",
        call_count: 0,
        max_call_budget: budget,
        token_count: 0,
      });
      setView("running");

      const coldStartTimer = setTimeout(() => {
        const msg = "Waking up backend server (may take ~30s on cold start)...";
        setColdStartNotice(msg);
        setLogs((l) => [...l, `[System] ${msg}`]);
      }, 4000);
      timers.current.push(coldStartTimer);

      const { task_id } = await api.startResearch(nextTopic, budget);
      clearTimeout(coldStartTimer);
      setColdStartNotice(null);

      const initialStatus: PipelineStatus = {
        task_id,
        current_node: "planner",
        call_count: 0,
        max_call_budget: budget,
        token_count: 0,
      };
      setStatus(initialStatus);

      if (isMockMode()) {
        // Fallback simulation mode if backend API is not running locally
        const steps = buildMockRun(task_id, budget);
        steps.forEach((step, i) => {
          const t = setTimeout(
            () => {
              void (async () => {
                const live = await api.getStatus(task_id);
                setStatus(live ?? step.status);
                if (step.routerLog) setLogs((l) => [...l, step.routerLog!]);
                if (i === steps.length - 1) {
                  const result = await api.getResult(task_id, nextTopic);
                  setReport(result);
                  setView("report");
                  void api.getHistory().then(setHistory);
                }
              })();
            },
            900 + i * 1400,
          );
          timers.current.push(t);
        });
      } else {
        // Real-time live polling against FastAPI backend
        let lastNode = "";
        let lastRouterReasoning = "";
        pollIntervalRef.current = setInterval(async () => {
          const live = await api.getStatus(task_id);
          if (live) {
            setStatus(live);
            const reasoning = live.routing_decision?.reasoning ?? "";
            if (
              live.current_node !== lastNode ||
              (reasoning && reasoning !== lastRouterReasoning)
            ) {
              lastNode = live.current_node;
              if (reasoning && reasoning !== lastRouterReasoning) {
                lastRouterReasoning = reasoning;
                setLogs((l) => [
                  ...l,
                  `[Router] route=${live.routing_decision?.route ?? "unknown"} — ${reasoning}`,
                ]);
              } else {
                const label =
                  live.current_node.charAt(0).toUpperCase() + live.current_node.slice(1);
                setLogs((l) => [...l, `[${label}] Active step processing...`]);
              }
            }

            if (live.current_node === "completed" || live.status === "completed") {
              stopPolling();
              const result = await api.getResult(task_id, nextTopic);
              setReport(result);
              setView("report");
              void api.getHistory().then(setHistory);
            } else if (live.current_node === "failed" || live.status === "failed") {
              stopPolling();
              setLogs((l) => [
                ...l,
                `[ERROR] Pipeline execution failed: ${live.errors?.join(", ") || "Unknown error"}`,
              ]);
            }
          }
        }, 2500);
      }
    },
    [stopPolling],
  );

  const loadSession = useCallback(
    async (s: HistorySession) => {
      stopPolling();
      setHistoryOpen(false);
      setTopic(s.topic);
      const result = await api.getResult(s.task_id, s.topic);
      setReport(result);
      setStatus({
        task_id: s.task_id,
        current_node: "completed",
        call_count: result.call_count,
        max_call_budget: 12,
        token_count: result.token_count,
      });
      setView("report");
    },
    [stopPolling],
  );

  return (
    <div className="ambient-glow min-h-screen bg-background text-foreground">
      <Header
        tokenCount={status?.token_count ?? 0}
        callCount={status?.call_count ?? 0}
        maxCallBudget={status?.max_call_budget ?? 12}
        historyCount={history.length}
        isMockMode={mockMode}
        onOpenHistory={() => setHistoryOpen(true)}
      />

      <main>
        <AnimatePresence mode="wait">
          {view === "idle" && (
            <motion.div key="idle" exit={{ opacity: 0, y: -12 }}>
              <TopicForm onSubmit={(t, b) => void run(t, b)} />
            </motion.div>
          )}

          {view === "running" && status && (
            <motion.div key="run" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
              <PipelineProgress
                status={status}
                logs={logs}
                topic={topic}
                coldStartNotice={coldStartNotice}
              />
            </motion.div>
          )}

          {view === "report" && report && (
            <motion.div key="report" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}>
              <div className="mx-auto max-w-5xl px-4 pt-6 sm:px-6">
                <button
                  onClick={() => setView("idle")}
                  className="rounded-lg border border-border bg-elevated/60 px-3 py-2 text-xs transition-colors hover:bg-accent"
                >
                  ← New research run
                </button>
              </div>
              <ReportView data={report} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      <HistoryPanel
        open={historyOpen}
        sessions={history}
        onClose={() => setHistoryOpen(false)}
        onSelect={(s) => void loadSession(s)}
      />
    </div>
  );
}
