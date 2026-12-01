import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, Search, Clock, FileText, AlertTriangle } from "lucide-react";
import type { HistorySession } from "@/services/api";

const STATUS_CLS: Record<HistorySession["status"], string> = {
  Grounded: "border-success/40 bg-success/10 text-success",
  Flagged: "border-warning/40 bg-warning/10 text-warning",
  Incomplete: "border-danger/40 bg-danger/10 text-danger",
};

interface Props {
  open: boolean;
  sessions: HistorySession[];
  onClose: () => void;
  onSelect: (session: HistorySession) => void;
}

export function HistoryPanel({ open, sessions, onClose, onSelect }: Props) {
  const [q, setQ] = useState("");
  const filtered = sessions.filter((s) => s.topic.toLowerCase().includes(q.toLowerCase().trim()));

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-50 bg-background/70 backdrop-blur-sm"
          />
          <motion.aside
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 260, damping: 30 }}
            className="glass fixed right-0 top-0 z-50 flex h-full w-full max-w-md flex-col border-l border-border"
          >
            <div className="flex items-center justify-between border-b border-border px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold">Research History</h3>
                <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
                  {sessions.length} saved sessions
                </p>
              </div>
              <button
                onClick={onClose}
                aria-label="Close history"
                className="grid size-8 place-items-center rounded-lg border border-border transition-colors hover:bg-accent"
              >
                <X className="size-4" />
              </button>
            </div>

            <div className="px-5 py-3">
              <div className="flex items-center gap-2 rounded-lg border border-border bg-background/60 px-3 py-2">
                <Search className="size-3.5 text-muted-foreground" />
                <input
                  value={q}
                  onChange={(e) => setQ(e.target.value)}
                  placeholder="Search past research…"
                  className="w-full bg-transparent text-xs outline-none placeholder:text-muted-foreground"
                />
              </div>
            </div>

            <div className="flex-1 space-y-2.5 overflow-y-auto px-5 pb-6">
              {filtered.map((s, i) => (
                <motion.button
                  key={s.task_id}
                  initial={{ opacity: 0, x: 16 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.04 }}
                  onClick={() => onSelect(s)}
                  className="w-full rounded-xl border border-border bg-background/50 p-4 text-left transition-colors hover:border-primary/50 hover:bg-accent/40"
                >
                  <div className="flex items-start gap-2">
                    <FileText className="mt-0.5 size-3.5 shrink-0 text-primary" />
                    <span className="text-[13px] font-medium leading-snug">{s.topic}</span>
                  </div>
                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${STATUS_CLS[s.status]}`}
                    >
                      {s.status}
                    </span>
                    <span className="font-mono text-[10px] text-muted-foreground">
                      {s.citation_count} citations
                    </span>
                    {s.has_warnings && <AlertTriangle className="size-3 text-warning" />}
                    <span className="ml-auto flex items-center gap-1 font-mono text-[10px] text-muted-foreground">
                      <Clock className="size-3" />
                      {new Date(s.timestamp).toLocaleDateString(undefined, {
                        month: "short",
                        day: "numeric",
                      })}
                    </span>
                  </div>
                </motion.button>
              ))}
              {filtered.length === 0 && (
                <p className="pt-8 text-center text-xs text-muted-foreground">
                  No sessions match your search.
                </p>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
