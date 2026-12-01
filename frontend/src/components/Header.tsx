import { motion } from "framer-motion";
import { Sparkles, History, Activity, Cpu } from "lucide-react";
import { API_BASE_URL } from "@/services/api";

interface HeaderProps {
  tokenCount: number;
  callCount: number;
  maxCallBudget: number;
  historyCount: number;
  isMockMode: boolean;
  onOpenHistory: () => void;
}

export function Header({
  tokenCount,
  callCount,
  maxCallBudget,
  historyCount,
  isMockMode,
  onOpenHistory,
}: HeaderProps) {
  const pct = Math.min(100, (callCount / Math.max(1, maxCallBudget)) * 100);

  return (
    <header className="sticky top-0 z-40 glass border-b border-border">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-2.5">
          <motion.span
            animate={{ rotate: [0, 12, -8, 0], scale: [1, 1.15, 1] }}
            transition={{ duration: 3.5, repeat: Infinity, ease: "easeInOut" }}
            className="grid size-9 place-items-center rounded-xl"
            style={{ background: "var(--gradient-brand)", boxShadow: "var(--shadow-glow)" }}
          >
            <Sparkles className="size-5 text-primary-foreground" />
          </motion.span>
          <div className="leading-tight">
            <div className="text-[15px] font-semibold tracking-tight">
              Research<span className="gradient-text">Flow</span>-AI
            </div>
            <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              Multi-Agent Engine
            </div>
          </div>
        </div>

        <div className="ml-auto flex flex-wrap items-center gap-3">
          <div className="hidden items-center gap-2 rounded-lg border border-border bg-elevated/60 px-3 py-1.5 sm:flex">
            <Cpu className="size-3.5 text-violet" />
            <span className="font-mono text-xs tabular-nums">{tokenCount.toLocaleString()}</span>
            <span className="text-[10px] uppercase tracking-wider text-muted-foreground">
              tokens
            </span>
          </div>

          <div className="hidden min-w-[168px] rounded-lg border border-border bg-elevated/60 px-3 py-1.5 md:block">
            <div className="flex items-center justify-between text-[10px] uppercase tracking-wider text-muted-foreground">
              <span>Call budget</span>
              <span className="font-mono tabular-nums text-foreground">
                {callCount}/{maxCallBudget}
              </span>
            </div>
            <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-background/80">
              <motion.div
                className="h-full rounded-full"
                style={{ background: "var(--gradient-brand)" }}
                animate={{ width: `${pct}%` }}
                transition={{ type: "spring", stiffness: 120, damping: 20 }}
              />
            </div>
          </div>

          <div
            className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 ${
              isMockMode ? "border-warning/40 bg-warning/10" : "border-success/30 bg-success/10"
            }`}
            title={
              isMockMode
                ? `Backend unreachable at ${API_BASE_URL} — showing simulated mock data`
                : `Connected to live backend at ${API_BASE_URL}`
            }
          >
            <span className="relative flex size-1.5">
              {!isMockMode && (
                <span className="absolute inline-flex size-full animate-ping rounded-full bg-success opacity-70" />
              )}
              <span
                className={`relative inline-flex size-1.5 rounded-full ${
                  isMockMode ? "bg-warning" : "bg-success"
                }`}
              />
            </span>
            <span
              className={`text-[11px] font-medium ${isMockMode ? "text-warning" : "text-success"}`}
            >
              {isMockMode ? "Mock Mode" : "Live API"}
            </span>
          </div>

          <button
            onClick={onOpenHistory}
            className="relative grid size-9 place-items-center rounded-lg border border-border bg-elevated/60 transition-colors hover:bg-accent"
            aria-label="Open research history"
          >
            <History className="size-4" />
            {historyCount > 0 && (
              <span
                className="absolute -right-1.5 -top-1.5 grid min-w-4 place-items-center rounded-full px-1 font-mono text-[9px] font-semibold text-primary-foreground"
                style={{ background: "var(--gradient-brand)" }}
              >
                {historyCount}
              </span>
            )}
          </button>
        </div>
      </div>

      <div className="flex items-center justify-center gap-1.5 border-t border-border/60 py-1 sm:hidden">
        <Activity className="size-3 text-active" />
        <span className="font-mono text-[10px] text-muted-foreground">
          {tokenCount.toLocaleString()} tokens · {callCount}/{maxCallBudget} calls
        </span>
      </div>
    </header>
  );
}
