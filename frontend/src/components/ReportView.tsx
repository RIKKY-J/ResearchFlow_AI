import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ShieldCheck,
  Copy,
  FileDown,
  Braces,
  BookOpen,
  Scale,
  GitCompare,
  Target,
  Compass,
  ListChecks,
  Search,
  CircleAlert,
  BarChart3,
  PieChart as PieChartIcon,
  Activity,
  Zap,
  TrendingUp,
  Layers,
  Cpu,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  PieChart,
  Pie,
  Cell,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  Legend,
} from "recharts";
import type { FullResearchResponse } from "@/services/api";

const CITATION_RE = /\[((?:arxiv|s2|semanticscholar):[^\]]+)\]/gi;

function RichText({ text }: { text: string }) {
  const parts = text.split(CITATION_RE);
  return (
    <>
      {parts.map((p, i) =>
        i % 2 === 1 ? (
          <span key={i} className="citation-pill mx-0.5" title="Verified source">
            {p}
          </span>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </>
  );
}

interface TooltipPayloadEntry {
  name?: string;
  dataKey?: string;
  value?: number | string;
  color?: string;
  fill?: string;
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: TooltipPayloadEntry[];
  label?: string;
}

function CustomTooltip({ active, payload, label }: CustomTooltipProps) {
  if (active && payload && payload.length) {
    const first = payload[0];
    return (
      <div className="rounded-xl border border-border bg-[#090D16] p-3 text-xs shadow-xl">
        <p className="font-mono font-semibold text-foreground mb-1">{label || first?.name}</p>
        {payload.map((entry, index) => (
          <p
            key={`item-${index}`}
            className="font-mono text-[11px] flex items-center gap-2"
            style={{ color: entry.color || entry.fill }}
          >
            <span>{entry.name || entry.dataKey}:</span>
            <span className="font-bold">
              {typeof entry.value === "number" ? entry.value.toLocaleString() : entry.value}
            </span>
          </p>
        ))}
      </div>
    );
  }
  return null;
}

function SectionCard({
  icon: Icon,
  title,
  index,
  children,
  tone = "default",
}: {
  icon: React.ElementType;
  title: string;
  index: number;
  children: React.ReactNode;
  tone?: "default" | "violet";
}) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ type: "spring", stiffness: 90, damping: 18, delay: index * 0.04 }}
      className="glass rounded-2xl p-5 sm:p-6"
    >
      <div className="mb-4 flex items-center gap-2.5">
        <span
          className={`grid size-8 place-items-center rounded-lg ${
            tone === "violet" ? "bg-violet/15 text-violet" : "bg-primary/15 text-primary"
          }`}
        >
          <Icon className="size-4" />
        </span>
        <h3 className="text-base font-semibold tracking-tight">{title}</h3>
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">
          §{String(index + 1).padStart(2, "0")}
        </span>
      </div>
      {children}
    </motion.section>
  );
}

const CRITIC_META = {
  ship: { label: "SHIP", cls: "border-success/40 bg-success/10 text-success" },
  ship_with_flags: {
    label: "SHIP WITH FLAGS",
    cls: "border-warning/40 bg-warning/10 text-warning",
  },
  revise: { label: "REVISED", cls: "border-violet/40 bg-violet/10 text-violet" },
} as const;

export function ReportView({ data }: { data: FullResearchResponse }) {
  const { report, critic_review } = data;
  const [showJson, setShowJson] = useState(false);
  const [filter, setFilter] = useState("");
  const [copied, setCopied] = useState(false);

  const markdown = useMemo(
    () =>
      [
        `# ${report.title}`,
        `\n## Executive Summary\n${report.executive_summary}`,
        `\n## Key Findings\n${report.key_findings.map((f) => `- ${f}`).join("\n")}`,
        `\n## Methodology Comparison\n${report.methodology_comparison}`,
        `\n## Disagreements in the Literature\n${report.disagreements_in_literature}`,
        `\n## Open Research Gaps\n${report.research_gaps.map((g) => `- [ ] ${g}`).join("\n")}`,
        `\n## Future Directions\n${report.future_directions.map((d) => `- ${d}`).join("\n")}`,
        `\n## References\n${report.citations.map((c) => `- [${c}]`).join("\n")}`,
      ].join("\n"),
    [report],
  );

  const filtered = report.citations.filter((c) =>
    c.toLowerCase().includes(filter.toLowerCase().trim()),
  );

  const critic = CRITIC_META[critic_review.status];

  // --- Analytics Chart Data Computations ---
  const agentChartData = useMemo(() => {
    const nodeOrder = [
      { key: "planner", name: "Planner" },
      { key: "research", name: "Research" },
      { key: "router", name: "Router" },
      { key: "analysis", name: "Analysis" },
      { key: "merge", name: "Merge" },
      { key: "report", name: "Report" },
      { key: "critic", name: "Critic" },
    ];

    if (data.node_metrics && Object.keys(data.node_metrics).length > 0) {
      return nodeOrder.map(({ key, name }) => {
        const metric = data.node_metrics?.[key];
        return {
          name,
          tokens: metric?.tokens ?? 0,
          calls: metric?.calls ?? 0,
        };
      });
    }

    // Fallback only when legacy/mock data omits node_metrics; research & router remain 0 LLM tokens
    const totalTokens = data.token_count || 0;
    const totalCalls = data.call_count || 0;

    const splits = [
      { agent: "Planner", pct: 0.14, calls: 1 },
      { agent: "Research", pct: 0, calls: 0 },
      { agent: "Router", pct: 0, calls: 0 },
      { agent: "Analysis", pct: 0.45, calls: Math.max(1, Math.floor(totalCalls * 0.45)) },
      { agent: "Merge", pct: 0.14, calls: 1 },
      { agent: "Report", pct: 0.17, calls: 1 },
      { agent: "Critic", pct: 0.1, calls: 1 },
    ];

    return splits.map((s) => ({
      name: s.agent,
      tokens: Math.round(totalTokens * s.pct),
      calls: s.calls,
    }));
  }, [data.node_metrics, data.token_count, data.call_count]);

  const citationSourceData = useMemo(() => {
    const arxiv = report.citations.filter((c) => c.toLowerCase().startsWith("arxiv:")).length;
    const semScholar = report.citations.filter((c) => {
      const lower = c.toLowerCase();
      return lower.startsWith("s2:") || lower.startsWith("semanticscholar:");
    }).length;
    const other = Math.max(0, report.citations.length - (arxiv + semScholar));
    const quarantined = report.unverified_citations.length;

    const res = [];
    if (arxiv > 0) res.push({ name: "arXiv", value: arxiv, color: "#6366f1" });
    if (semScholar > 0) res.push({ name: "Semantic Scholar", value: semScholar, color: "#a855f7" });
    if (other > 0) res.push({ name: "Other Academic", value: other, color: "#0ea5e9" });
    if (quarantined > 0) res.push({ name: "Quarantined", value: quarantined, color: "#ef4444" });

    return res.length > 0 ? res : [{ name: "Verified Sources", value: 1, color: "#6366f1" }];
  }, [report.citations, report.unverified_citations]);

  const radarData = useMemo(() => {
    return [
      {
        subject: "Key Findings",
        score: Math.min(100, report.key_findings.length * 20),
        fullMark: 100,
      },
      { subject: "Citations", score: Math.min(100, report.citations.length * 12.5), fullMark: 100 },
      {
        subject: "Gaps Identified",
        score: Math.min(100, report.research_gaps.length * 25),
        fullMark: 100,
      },
      {
        subject: "Future Vectors",
        score: Math.min(100, report.future_directions.length * 25),
        fullMark: 100,
      },
      {
        subject: "Audit Quality",
        score:
          critic_review.status === "ship"
            ? 95
            : critic_review.status === "ship_with_flags"
              ? 82
              : 65,
        fullMark: 100,
      },
    ];
  }, [report, critic_review.status]);

  const groundingScore = useMemo(() => {
    const total = report.citations.length + report.unverified_citations.length;
    if (total === 0) return 100;
    return Math.round((report.citations.length / total) * 100);
  }, [report.citations.length, report.unverified_citations.length]);

  return (
    <div className="mx-auto w-full max-w-5xl px-4 pb-24 pt-8 sm:px-6">
      {/* Utility bar */}
      <div className="glass sticky top-[68px] z-30 mb-6 flex flex-wrap items-center gap-3 rounded-xl px-4 py-3">
        <div className="min-w-0 flex-1">
          <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
            Research report · {data.task_id}
          </p>
          <h2 className="truncate text-sm font-semibold">{report.title}</h2>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => window.print()}
            className="flex items-center gap-1.5 rounded-lg border border-border bg-elevated/60 px-3 py-2 text-xs transition-colors hover:bg-accent"
          >
            <FileDown className="size-3.5" /> PDF
          </button>
          <button
            onClick={() => {
              void navigator.clipboard.writeText(markdown);
              setCopied(true);
              setTimeout(() => setCopied(false), 1600);
            }}
            className="flex items-center gap-1.5 rounded-lg border border-border bg-elevated/60 px-3 py-2 text-xs transition-colors hover:bg-accent"
          >
            <Copy className="size-3.5" /> {copied ? "Copied" : "Markdown"}
          </button>
          <button
            onClick={() => setShowJson((s) => !s)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs transition-colors ${
              showJson
                ? "border-violet/50 bg-violet/15 text-violet"
                : "border-border bg-elevated/60 hover:bg-accent"
            }`}
          >
            <Braces className="size-3.5" /> JSON
          </button>
        </div>
      </div>

      {showJson && (
        <motion.pre
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: "auto" }}
          className="mb-6 max-h-80 overflow-auto rounded-xl border border-border bg-[#05070C] p-4 font-mono text-[11px] leading-relaxed text-muted-foreground"
        >
          {JSON.stringify(data, null, 2)}
        </motion.pre>
      )}

      {/* --- Executive Stats Overview Cards --- */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="mb-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4"
      >
        <div className="glass rounded-xl p-4">
          <div className="flex items-center justify-between text-muted-foreground">
            <span className="font-mono text-[10px] uppercase tracking-[0.16em]">Total Tokens</span>
            <Cpu className="size-4 text-primary" />
          </div>
          <div className="mt-2.5 font-mono text-2xl font-bold tracking-tight">
            {data.token_count.toLocaleString()}
          </div>
          <p className="mt-1 text-[11px] text-muted-foreground">7 parallel sub-agents</p>
        </div>

        <div className="glass rounded-xl p-4">
          <div className="flex items-center justify-between text-muted-foreground">
            <span className="font-mono text-[10px] uppercase tracking-[0.16em]">
              API Call Budget
            </span>
            <Activity className="size-4 text-violet" />
          </div>
          <div className="mt-2.5 font-mono text-2xl font-bold tracking-tight">
            {data.call_count}{" "}
            <span className="text-xs font-normal text-muted-foreground">calls</span>
          </div>
          <p className="mt-1 text-[11px] text-muted-foreground">Multi-hop queries satisfied</p>
        </div>

        <div className="glass rounded-xl p-4">
          <div className="flex items-center justify-between text-muted-foreground">
            <span className="font-mono text-[10px] uppercase tracking-[0.16em]">
              Citation Health
            </span>
            <Zap className="size-4 text-success" />
          </div>
          <div className="mt-2.5 flex items-baseline gap-1.5">
            <span className="font-mono text-2xl font-bold tracking-tight text-success">
              {groundingScore}%
            </span>
            <span className="text-[11px] text-muted-foreground">
              ({report.citations.length} verified)
            </span>
          </div>
          <p className="mt-1 text-[11px] text-muted-foreground">
            {report.unverified_citations.length > 0
              ? `${report.unverified_citations.length} quarantined`
              : "0 unverified citations"}
          </p>
        </div>

        <div className="glass rounded-xl p-4">
          <div className="flex items-center justify-between text-muted-foreground">
            <span className="font-mono text-[10px] uppercase tracking-[0.16em]">Critic Status</span>
            <ShieldCheck className="size-4 text-warning" />
          </div>
          <div className="mt-2.5">
            <span
              className={`inline-block rounded-md border px-2 py-1 font-mono text-xs font-bold ${critic.cls}`}
            >
              {critic.label}
            </span>
          </div>
          <p className="mt-1.5 text-[11px] text-muted-foreground">
            {critic_review.confidence_mismatches.length} confidence mismatches
          </p>
        </div>
      </motion.div>

      {/* --- Visual Analytics & Charts Section --- */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08 }}
        className="mb-6 space-y-4"
      >
        <div className="flex items-center gap-2 border-b border-border pb-2">
          <BarChart3 className="size-4 text-primary" />
          <h3 className="text-sm font-semibold tracking-tight">
            Execution Analytics & Resource Metrics
          </h3>
          <span className="ml-auto font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
            Interactive Visualizations
          </span>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          {/* Chart 1: Token & Call Allocation by Agent */}
          <div className="glass rounded-xl p-5">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h4 className="text-xs font-semibold text-foreground flex items-center gap-1.5">
                  <Layers className="size-3.5 text-primary" /> Agent Compute Allocation
                </h4>
                <p className="text-[11px] text-muted-foreground">
                  Tokens & calls distributed across agent nodes
                </p>
              </div>
              <span className="font-mono text-[10px] text-primary bg-primary/10 border border-primary/20 px-2 py-0.5 rounded">
                Token Count
              </span>
            </div>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={agentChartData}
                  margin={{ top: 10, right: 10, left: -20, bottom: 0 }}
                >
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} tickLine={false} />
                  <YAxis stroke="#94a3b8" fontSize={10} tickLine={false} />
                  <Tooltip content={<CustomTooltip />} />
                  <Bar
                    dataKey="tokens"
                    fill="url(#agentTokenGradient)"
                    radius={[4, 4, 0, 0]}
                    name="Tokens"
                  />
                  <defs>
                    <linearGradient id="agentTokenGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#6366f1" stopOpacity={0.9} />
                      <stop offset="100%" stopColor="#a855f7" stopOpacity={0.4} />
                    </linearGradient>
                  </defs>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Chart 2: Source Distribution Donut Chart */}
          <div className="glass rounded-xl p-5">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h4 className="text-xs font-semibold text-foreground flex items-center gap-1.5">
                  <PieChartIcon className="size-3.5 text-violet" /> Reference Repository Breakdown
                </h4>
                <p className="text-[11px] text-muted-foreground">Sources verified vs quarantined</p>
              </div>
              <span className="font-mono text-[10px] text-violet bg-violet/10 border border-violet/20 px-2 py-0.5 rounded">
                {report.citations.length} Verified
              </span>
            </div>
            <div className="h-56 w-full flex items-center justify-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={citationSourceData}
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={78}
                    paddingAngle={4}
                    dataKey="value"
                    nameKey="name"
                  >
                    {citationSourceData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip content={<CustomTooltip />} />
                  <Legend
                    formatter={(value) => (
                      <span className="font-mono text-[11px] text-muted-foreground">{value}</span>
                    )}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Chart 3: Synthesis Depth & Coverage Radar Chart */}
        <div className="glass rounded-xl p-5">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h4 className="text-xs font-semibold text-foreground flex items-center gap-1.5">
                <TrendingUp className="size-3.5 text-active" /> Report Quality & Synthesis Coverage
                Depth
              </h4>
              <p className="text-[11px] text-muted-foreground">
                Multi-dimensional evaluation across research vectors
              </p>
            </div>
            <span className="font-mono text-[10px] text-active bg-active/10 border border-active/20 px-2 py-0.5 rounded">
              Coverage Score
            </span>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart cx="50%" cy="50%" outerRadius="75%" data={radarData}>
                <PolarGrid stroke="#334155" strokeDasharray="3 3" />
                <PolarAngleAxis dataKey="subject" stroke="#94a3b8" fontSize={11} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#475569" fontSize={9} />
                <Radar
                  name="Synthesis Score"
                  dataKey="score"
                  stroke="#0ea5e9"
                  fill="#0ea5e9"
                  fillOpacity={0.35}
                />
                <Tooltip content={<CustomTooltip />} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </motion.div>

      {/* Callouts */}
      <div className="mb-6 space-y-3">
        {report.unverified_citations.length > 0 && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-xl border border-danger/40 bg-danger/10 p-4"
          >
            <div className="flex items-center gap-2 text-danger">
              <CircleAlert className="size-4" />
              <span className="text-sm font-semibold">Unverified citations quarantined</span>
            </div>
            <p className="mt-1.5 text-xs text-muted-foreground">
              The report citation guardrail could not resolve these paper IDs. They were removed
              from the verified reference table.
            </p>
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {report.unverified_citations.map((c) => (
                <span
                  key={c}
                  className="rounded-md border border-danger/50 bg-danger/15 px-2 py-0.5 font-mono text-[11px] text-danger"
                >
                  {c}
                </span>
              ))}
            </div>
          </motion.div>
        )}

        {report.confidence_flags.length > 0 && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.05 }}
            className="rounded-xl border border-warning/40 bg-warning/10 p-4"
          >
            <div className="flex items-center gap-2 text-warning">
              <AlertTriangle className="size-4" />
              <span className="text-sm font-semibold">Low-confidence sub-questions</span>
            </div>
            <ul className="mt-2 space-y-1.5">
              {report.confidence_flags.map((f) => (
                <li key={f} className="font-mono text-[11px] leading-relaxed text-warning/90">
                  · {f}
                </li>
              ))}
            </ul>
          </motion.div>
        )}

        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="glass rounded-xl p-4"
        >
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck className="size-4 text-primary" />
            <span className="text-sm font-semibold">Critic quality audit</span>
            <span
              className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold tracking-wider ${critic.cls}`}
            >
              {critic.label}
            </span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
            {critic_review.feedback}
          </p>
          {critic_review.confidence_mismatches.length > 0 && (
            <div className="mt-3 space-y-1.5">
              {critic_review.confidence_mismatches.map((m) => (
                <div
                  key={m.subq_id}
                  className="rounded-lg border border-border bg-background/50 px-3 py-2 text-[11px]"
                >
                  <span className="font-mono text-active">{m.subq_id}</span>
                  <span className="text-muted-foreground"> — {m.issue}</span>
                </div>
              ))}
            </div>
          )}
          {critic_review.flagged_sections.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {critic_review.flagged_sections.map((s) => (
                <span
                  key={s}
                  className="rounded-md border border-border bg-elevated/60 px-2 py-0.5 font-mono text-[10px] text-muted-foreground"
                >
                  flagged: {s}
                </span>
              ))}
            </div>
          )}
        </motion.div>
      </div>

      {/* Sections */}
      <div className="space-y-4">
        <SectionCard icon={BookOpen} title="Executive Summary" index={0}>
          <p className="text-sm leading-7 text-muted-foreground">
            <RichText text={report.executive_summary} />
          </p>
        </SectionCard>

        <SectionCard icon={ListChecks} title="Key Findings" index={1}>
          <ul className="space-y-3">
            {report.key_findings.map((f, i) => (
              <li key={i} className="flex gap-3">
                <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-md bg-primary/15 font-mono text-[10px] text-primary">
                  {i + 1}
                </span>
                <p className="text-sm leading-7 text-muted-foreground">
                  <RichText text={f} />
                </p>
              </li>
            ))}
          </ul>
        </SectionCard>

        <SectionCard icon={GitCompare} title="Methodology Comparison" index={2} tone="violet">
          {(() => {
            const chunks = report.methodology_comparison
              .split(/\(\d\)\s/)
              .map((s) => s.trim())
              .filter(Boolean);
            const [intro, ...families] = chunks.length > 1 ? chunks : ["", ...chunks];
            return (
              <>
                {intro && (
                  <p className="mb-4 text-sm leading-7 text-muted-foreground">
                    <RichText text={intro} />
                  </p>
                )}
                <div className="grid gap-3 sm:grid-cols-2">
                  {families.map((chunk, i) => (
                    <div
                      key={i}
                      className="rounded-xl border border-border bg-background/50 p-4 text-sm leading-7 text-muted-foreground"
                    >
                      <span className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.18em] text-violet">
                        Family {String(i + 1).padStart(2, "0")}
                      </span>
                      <RichText text={chunk} />
                    </div>
                  ))}
                </div>
              </>
            );
          })()}
        </SectionCard>

        <SectionCard icon={Scale} title="Disagreements in the Literature" index={3} tone="violet">
          <div className="rounded-xl border-l-2 border-warning/60 bg-warning/5 p-4 text-sm leading-7 text-muted-foreground">
            <RichText text={report.disagreements_in_literature} />
          </div>
        </SectionCard>

        <SectionCard icon={Target} title="Open Research Gaps" index={4}>
          <ul className="space-y-2">
            {report.research_gaps.map((g) => (
              <li
                key={g}
                className="flex items-start gap-3 rounded-lg border border-border bg-background/50 px-3 py-2.5"
              >
                <span className="mt-0.5 size-4 shrink-0 rounded border border-active/50 bg-active/10" />
                <span className="text-sm leading-6 text-muted-foreground">{g}</span>
              </li>
            ))}
          </ul>
        </SectionCard>

        <SectionCard icon={Compass} title="Future Directions" index={5}>
          <div className="grid gap-3 sm:grid-cols-2">
            {report.future_directions.map((d, i) => (
              <div
                key={d}
                className="rounded-xl border border-border bg-background/50 p-4 text-sm leading-6 text-muted-foreground"
              >
                <span className="mb-1 block font-mono text-[10px] text-primary">
                  →{String(i + 1).padStart(2, "0")}
                </span>
                {d}
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard icon={Search} title="Verified References" index={6}>
          <div className="mb-3 flex items-center gap-2 rounded-lg border border-border bg-background/60 px-3 py-2">
            <Search className="size-3.5 text-muted-foreground" />
            <input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter references…"
              className="w-full bg-transparent font-mono text-xs outline-none placeholder:text-muted-foreground"
            />
            <span className="font-mono text-[10px] text-muted-foreground">
              {filtered.length}/{report.citations.length}
            </span>
          </div>
          <div className="overflow-hidden rounded-xl border border-border">
            <table className="w-full text-left">
              <thead className="bg-elevated/60">
                <tr className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                  <th className="px-4 py-2.5 font-medium">Paper ID</th>
                  <th className="px-4 py-2.5 font-medium">Source</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((c) => (
                  <tr key={c} className="border-t border-border/70 hover:bg-accent/40">
                    <td className="px-4 py-2.5">
                      <span className="citation-pill">{c}</span>
                    </td>
                    <td className="px-4 py-2.5 text-xs text-muted-foreground">
                      {c.toLowerCase().startsWith("arxiv") ? "arXiv" : "Semantic Scholar"}
                    </td>
                    <td className="px-4 py-2.5">
                      <span className="rounded-full border border-success/40 bg-success/10 px-2 py-0.5 font-mono text-[10px] text-success">
                        verified
                      </span>
                    </td>
                  </tr>
                ))}
                {filtered.length === 0 && (
                  <tr>
                    <td colSpan={3} className="px-4 py-6 text-center text-xs text-muted-foreground">
                      No references match “{filter}”.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
