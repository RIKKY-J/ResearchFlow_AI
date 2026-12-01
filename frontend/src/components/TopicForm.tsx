import { useState } from "react";
import { motion } from "framer-motion";
import { Search, Sliders, ArrowRight, FlaskConical } from "lucide-react";

const PRESETS = [
  {
    title: "RAG Hallucination Mitigation Strategies",
    hint: "Grounding · verification · abstention",
  },
  {
    title: "Transformer Scalability & Attention Complexity",
    hint: "Sparse · linear · low-rank attention",
  },
  {
    title: "Direct Preference Optimization vs PPO in LLMs",
    hint: "Alignment · compute trade-offs",
  },
];

interface TopicFormProps {
  onSubmit: (topic: string, budget: number) => void;
  disabled?: boolean;
}

export function TopicForm({ onSubmit, disabled }: TopicFormProps) {
  const [topic, setTopic] = useState("");
  const [budget, setBudget] = useState(12);

  return (
    <section className="relative mx-auto w-full max-w-4xl px-4 pb-16 pt-14 sm:px-6 sm:pt-20">
      <motion.div
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 90, damping: 18 }}
        className="text-center"
      >
        <span className="inline-flex items-center gap-2 rounded-full border border-border bg-elevated/60 px-3 py-1 font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
          <FlaskConical className="size-3 text-active" />
          LangGraph Orchestration
        </span>
        <h1 className="mt-5 text-balance text-4xl font-semibold tracking-tight sm:text-5xl">
          Autonomous <span className="gradient-text">academic research</span>,
          <br className="hidden sm:block" /> synthesized end to end.
        </h1>
        <p className="mx-auto mt-4 max-w-xl text-pretty text-sm leading-relaxed text-muted-foreground">
          Seven cooperating agents plan, retrieve, analyze, and audit the literature — then return a
          publication-grade report with verified citations and honest confidence flags.
        </p>
      </motion.div>

      <motion.form
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 90, damping: 18, delay: 0.08 }}
        onSubmit={(e) => {
          e.preventDefault();
          if (topic.trim()) onSubmit(topic.trim(), budget);
        }}
        className="glass relative mt-10 rounded-2xl p-5 sm:p-6"
        style={{ boxShadow: "0 30px 80px -40px rgba(99,102,241,0.55)" }}
      >
        <div className="group flex items-center gap-3 rounded-xl border border-border bg-background/60 px-4 py-3 transition-colors focus-within:border-primary/60">
          <Search className="size-4 shrink-0 text-muted-foreground transition-colors group-focus-within:text-primary" />
          <input
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="Enter a research topic to investigate…"
            className="w-full bg-transparent text-[15px] outline-none placeholder:text-muted-foreground"
          />
        </div>

        <div className="mt-5 rounded-xl border border-border bg-background/40 px-4 py-3">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
              <Sliders className="size-3.5 text-violet" />
              LLM Call Budget
            </span>
            <span className="font-mono text-xs tabular-nums text-foreground">
              {budget} <span className="text-muted-foreground">calls</span>
            </span>
          </div>
          <input
            type="range"
            min={5}
            max={20}
            value={budget}
            onChange={(e) => setBudget(Number(e.target.value))}
            className="mt-3 h-1.5 w-full cursor-pointer appearance-none rounded-full outline-none [&::-webkit-slider-thumb]:size-4 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-primary-foreground [&::-webkit-slider-thumb]:shadow-[0_0_0_3px_var(--primary)]"
            style={{
              background: `linear-gradient(90deg, var(--primary), var(--violet) ${((budget - 5) / 15) * 100}%, color-mix(in oklab, var(--border) 100%, transparent) ${((budget - 5) / 15) * 100}%)`,
            }}
          />
          <div className="mt-1.5 flex justify-between font-mono text-[10px] text-muted-foreground">
            <span>5 · economical</span>
            <span>20 · exhaustive</span>
          </div>
        </div>

        <button
          type="submit"
          disabled={disabled || !topic.trim()}
          className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl px-5 py-3.5 text-sm font-semibold text-primary-foreground transition-all disabled:cursor-not-allowed disabled:opacity-40 enabled:hover:brightness-110"
          style={{ background: "var(--gradient-brand)", boxShadow: "var(--shadow-glow)" }}
        >
          Synthesize Research Report
          <ArrowRight className="size-4" />
        </button>
      </motion.form>

      <div className="mt-8">
        <p className="mb-3 text-center font-mono text-[10px] uppercase tracking-[0.2em] text-muted-foreground">
          One-click demo presets
        </p>
        <div className="grid gap-3 sm:grid-cols-3">
          {PRESETS.map((p, i) => (
            <motion.button
              key={p.title}
              type="button"
              disabled={disabled}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.15 + i * 0.07 }}
              whileHover={{ y: -3 }}
              onClick={() => onSubmit(p.title, budget)}
              className="glass rounded-xl p-4 text-left transition-colors hover:border-primary/50 disabled:opacity-40"
            >
              <div className="text-[13px] font-medium leading-snug">{p.title}</div>
              <div className="mt-2 font-mono text-[10px] text-muted-foreground">{p.hint}</div>
            </motion.button>
          ))}
        </div>
      </div>
    </section>
  );
}
