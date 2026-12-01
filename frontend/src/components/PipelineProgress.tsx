import { motion, AnimatePresence } from "framer-motion";
import { Check, Loader2, GitBranch, Terminal, RefreshCw, Gauge, Cpu } from "lucide-react";
import { NODE_CHAIN, type PipelineStatus } from "@/services/api";

const LABELS: Record<string, string> = {
  planner: "Planner",
  research: "Research",
  router: "Router",
  analysis: "Analysis",
  merge: "Merge",
  report: "Report",
  critic: "Critic",
};

interface Props {
  status: PipelineStatus;
  logs: string[];
  topic: string;
  coldStartNotice?: string | null;
}

export function PipelineProgress({ status, logs, topic, coldStartNotice }: Props) {
  const activeIndex =
    status.current_node === "completed"
      ? NODE_CHAIN.length
      : NODE_CHAIN.indexOf(status.current_node);
  const retryEntries = Object.entries(status.subq_retry_counts ?? {});
  const callPct = Math.min(100, (status.call_count / Math.max(1, status.max_call_budget)) * 100);

  return (
    <section className="mx-auto w-full max-w-6xl px-4 py-10 sm:px-6">
      <div className="mb-6 text-center">
        <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-active">
          Pipeline executing
        </p>
        <h2 className="mt-2 text-balance text-xl font-semibold sm:text-2xl">{topic}</h2>
      </div>

      <AnimatePresence>
        {coldStartNotice && (
          <motion.div
            initial={{ opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            className="mb-4 flex items-center justify-center gap-2 rounded-xl border border-warning/40 bg-warning/10 px-4 py-3 text-xs text-warning"
          >
            <Loader2 className="size-4 animate-spin shrink-0" />
            <span className="font-medium">{coldStartNotice}</span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Graph */}
      <div className="glass rounded-2xl p-5 sm:p-7">
        <div className="flex flex-wrap items-stretch justify-center gap-2 sm:gap-3">
          {NODE_CHAIN.map((node, i) => {
            const done = i < activeIndex;
            const active = i === activeIndex;
            const retrying =
              active && node === "research" && retryEntries.length > 0 && status.call_count > 3;
            return (
              <div key={node} className="flex items-center gap-2 sm:gap-3">
                <motion.div
                  layout
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: active ? 1.04 : 1 }}
                  transition={{ type: "spring", stiffness: 220, damping: 20 }}
                  className={[
                    "relative flex min-w-[104px] flex-col items-center gap-1.5 rounded-xl border px-3 py-3",
                    done
                      ? "border-success/40 bg-success/10"
                      : retrying
                        ? "border-warning/60 bg-warning/10"
                        : active
                          ? "node-active border-active/60 bg-active/10"
                          : "border-border bg-background/50",
                  ].join(" ")}
                >
                  <span
                    className={[
                      "grid size-7 place-items-center rounded-lg",
                      done
                        ? "bg-success/20 text-success"
                        : active
                          ? "bg-active/20 text-active"
                          : "bg-elevated text-muted-foreground",
                    ].join(" ")}
                  >
                    {done ? (
                      <Check className="size-4" />
                    ) : active ? (
                      <Loader2 className="size-4 animate-spin" />
                    ) : (
                      <span className="font-mono text-[10px]">{i + 1}</span>
                    )}
                  </span>
                  <span
                    className={[
                      "text-[11px] font-medium",
                      done ? "text-success" : active ? "text-active" : "text-muted-foreground",
                    ].join(" ")}
                  >
                    {LABELS[node]}
                  </span>
                  {node === "analysis" && (
                    <span className="font-mono text-[9px] text-muted-foreground">parallel ×5</span>
                  )}
                  {retrying && (
                    <span className="absolute -top-2 rounded-full bg-warning px-1.5 font-mono text-[9px] font-semibold text-background">
                      retry
                    </span>
                  )}
                </motion.div>
                {i < NODE_CHAIN.length - 1 && (
                  <div className="hidden h-px w-4 bg-border sm:block lg:w-6">
                    <motion.div
                      className="h-px bg-success"
                      animate={{ width: done ? "100%" : "0%" }}
                      transition={{ duration: 0.4 }}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Router banner */}
      <AnimatePresence mode="popLayout">
        {status.routing_decision && (
          <motion.div
            key={status.routing_decision.reasoning}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="mt-4 rounded-xl border border-violet/40 bg-violet/10 p-4"
          >
            <div className="flex items-center gap-2 text-violet">
              <GitBranch className="size-3.5" />
              <span className="font-mono text-[10px] uppercase tracking-[0.18em]">
                Router strategic decision
              </span>
            </div>
            <p className="mt-2 font-mono text-xs leading-relaxed">
              route=<span className="text-violet">{status.routing_decision.route}</span>
              {status.routing_decision.subq_id && (
                <>
                  {" "}
                  · subq=<span className="text-active">{status.routing_decision.subq_id}</span>
                </>
              )}
              {status.routing_decision.failing_subqs &&
                status.routing_decision.failing_subqs.length > 0 && (
                  <>
                    {" "}
                    · failing=
                    <span className="text-active">
                      {status.routing_decision.failing_subqs.join(", ")}
                    </span>
                  </>
                )}
            </p>
            <p className="mt-1 text-xs text-muted-foreground">
              {status.routing_decision.reasoning}
            </p>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Metrics */}
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <div className="glass rounded-xl p-4">
          <div className="flex items-center gap-2 text-muted-foreground">
            <Gauge className="size-3.5 text-primary" />
            <span className="font-mono text-[10px] uppercase tracking-[0.18em]">
              API call gauge
            </span>
          </div>
          <div className="mt-3 flex items-end gap-1">
            <span className="font-mono text-2xl font-semibold tabular-nums">
              {status.call_count}
            </span>
            <span className="mb-1 font-mono text-xs text-muted-foreground">
              / {status.max_call_budget}
            </span>
          </div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-background/80">
            <motion.div
              className="h-full rounded-full"
              style={{ background: "var(--gradient-brand)" }}
              animate={{ width: `${callPct}%` }}
              transition={{ type: "spring", stiffness: 110, damping: 20 }}
            />
          </div>
        </div>

        <div className="glass rounded-xl p-4">
          <div className="flex items-center gap-2 text-muted-foreground">
            <Cpu className="size-3.5 text-violet" />
            <span className="font-mono text-[10px] uppercase tracking-[0.18em]">
              Tokens consumed
            </span>
          </div>
          <div className="mt-3 font-mono text-2xl font-semibold tabular-nums">
            {status.token_count.toLocaleString()}
          </div>
          <p className="mt-2 text-[11px] text-muted-foreground">Accumulating across all agents</p>
        </div>

        <div className="glass rounded-xl p-4">
          <div className="flex items-center gap-2 text-muted-foreground">
            <RefreshCw className="size-3.5 text-warning" />
            <span className="font-mono text-[10px] uppercase tracking-[0.18em]">
              Retries & revisions
            </span>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {retryEntries.length === 0 && (
              <span className="text-[11px] text-muted-foreground">No retries yet</span>
            )}
            {retryEntries.map(([k, v]) => (
              <span
                key={k}
                className="rounded-md border border-warning/40 bg-warning/10 px-2 py-0.5 font-mono text-[10px] text-warning"
              >
                {k}: {v} retry
              </span>
            ))}
            {status.critic_retry_count != null && (
              <span className="rounded-md border border-violet/40 bg-violet/10 px-2 py-0.5 font-mono text-[10px] text-violet">
                critic attempt {status.critic_retry_count}/1
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Terminal log */}
      <div className="mt-4 overflow-hidden rounded-xl border border-border bg-[#05070C]">
        <div className="flex items-center gap-2 border-b border-border px-4 py-2">
          <Terminal className="size-3.5 text-active" />
          <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
            Orchestration log
          </span>
        </div>
        <div className="max-h-56 space-y-1 overflow-y-auto p-4 font-mono text-[11px] leading-relaxed">
          {logs.map((l, i) => (
            <motion.div
              key={`${i}-${l}`}
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              className={
                l.includes("[Router")
                  ? "text-violet"
                  : l.includes("[Critic")
                    ? "text-warning"
                    : "text-muted-foreground"
              }
            >
              <span className="text-active/70">›</span> {l}
            </motion.div>
          ))}
          <div className="text-active">
            <span className="animate-pulse">▍</span>
          </div>
        </div>
      </div>
    </section>
  );
}
