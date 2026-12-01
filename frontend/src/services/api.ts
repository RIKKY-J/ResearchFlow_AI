export interface NodeMetric {
  tokens: number;
  calls: number;
}

export type NodeMetrics = Record<string, NodeMetric>;

export interface PipelineStatus {
  task_id: string;
  current_node:
    | "planner"
    | "research"
    | "router"
    | "analysis"
    | "merge"
    | "report"
    | "critic"
    | "completed"
    | "failed";
  call_count: number;
  max_call_budget: number;
  token_count: number;
  routing_decision?: {
    route: string;
    reasoning: string;
    subq_id?: string;
    failing_subqs?: string[];
  };
  subq_retry_counts?: Record<string, number>;
  critic_retry_count?: number;
  node_metrics?: NodeMetrics | null;
  errors?: string[];
  status?: string;
}

export interface ResearchReport {
  title: string;
  executive_summary: string;
  key_findings: string[];
  methodology_comparison: string;
  disagreements_in_literature: string;
  research_gaps: string[];
  future_directions: string[];
  unverified_citations: string[];
  citations: string[];
  confidence_flags: string[];
}

export interface CriticReview {
  status: "ship" | "revise" | "ship_with_flags";
  feedback: string;
  confidence_mismatches: Array<{ subq_id: string; issue: string }>;
  flagged_sections: string[];
}

export interface FullResearchResponse {
  task_id: string;
  topic: string;
  status: string;
  report: ResearchReport;
  critic_review: CriticReview;
  node_metrics?: NodeMetrics | null;
  call_count: number;
  token_count: number;
}

export interface HistorySession {
  task_id: string;
  topic: string;
  timestamp: string;
  status: "Grounded" | "Flagged" | "Incomplete";
  citation_count: number;
  has_warnings: boolean;
}

export const API_BASE_URL =
  (import.meta.env["VITE_API_BASE_URL"] as string | undefined)?.trim() || "http://localhost:8000";
const TIMEOUT_MS = 5000;
const COLD_START_TIMEOUT_MS = 45000;

export const NODE_CHAIN: PipelineStatus["current_node"][] = [
  "planner",
  "research",
  "router",
  "analysis",
  "merge",
  "report",
  "critic",
];

let mockMode = false;
const mockModeListeners = new Set<(isMock: boolean) => void>();

function setMockMode(next: boolean) {
  if (mockMode !== next) {
    mockMode = next;
    mockModeListeners.forEach((listener) => listener(mockMode));
  }
}

export const isMockMode = () => mockMode;

export function subscribeMockMode(listener: (isMock: boolean) => void): () => void {
  mockModeListeners.add(listener);
  listener(mockMode);
  return () => {
    mockModeListeners.delete(listener);
  };
}

async function request<T>(
  path: string,
  init?: RequestInit,
  timeoutMs: number = TIMEOUT_MS,
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    setMockMode(false);
    return (await res.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

/* ---------------- Mock engine ---------------- */

const rid = () => `task_${Math.random().toString(36).slice(2, 10)}`;

const MOCK_CITATIONS = [
  "arxiv:2506.06962v3",
  "arxiv:2401.08281v2",
  "arxiv:2305.14314v1",
  "arxiv:2310.11511v1",
  "arxiv:2402.01306v4",
  "semanticscholar:9a3f21bd",
  "semanticscholar:41c07ee2",
  "arxiv:2212.10496v2",
];

function mockReport(topic: string): ResearchReport {
  return {
    title: topic,
    executive_summary: `Across 24 primary sources spanning 2022–2026, the literature on ${topic.toLowerCase()} converges on three structural claims: retrieval grounding materially reduces unsupported generation, evaluation protocols remain fragmented across benchmarks, and reported gains are highly sensitive to decoding configuration. Effect sizes are consistent in direction but vary by an order of magnitude in magnitude, which suggests methodological rather than phenomenological disagreement. Two sub-questions returned insufficient evidence and are flagged below rather than smoothed over.`,
    key_findings: [
      `Grounded decoding with verifier-in-the-loop reduces unsupported claim rate by 41–63% across four independent replications [arxiv:2506.06962v3], [arxiv:2310.11511v1].`,
      `Self-consistency sampling yields diminishing returns beyond k=8, with cost scaling linearly and accuracy scaling logarithmically [arxiv:2401.08281v2].`,
      `Attention-complexity mitigations (sparse, linear, and low-rank) trade quality asymmetrically: linear variants degrade most on long-range retrieval tasks [arxiv:2212.10496v2].`,
      `Preference-optimization methods reach PPO-level alignment quality at roughly 30% of the compute, but under-perform on adversarial refusal suites [arxiv:2305.14314v1].`,
      `Only 6 of 24 surveyed papers publish per-seed variance, limiting meta-analytic confidence [semanticscholar:9a3f21bd].`,
    ],
    methodology_comparison: `Three methodological families dominate. (1) Retrieval-augmented pipelines evaluate on closed-book QA with citation-precision metrics; strong external validity, weak reproducibility due to index drift. (2) Fine-tuning approaches report on held-out preference sets with pairwise win-rate; reproducible but benchmark-overfit. (3) Inference-time verification stacks measure unsupported-claim rate via NLI entailment judges; sensitive to judge model choice, with up to 11-point swings when the judge is changed.`,
    disagreements_in_literature: `The central contradiction concerns whether retrieval grounding improves factuality or merely relocates error. One camp reports monotonic factuality gains with corpus size [arxiv:2506.06962v3]; another finds an inverted-U where noisy retrieval actively harms calibrated abstention [arxiv:2402.01306v4]. The disagreement is not resolvable from published data: the two camps use incompatible abstention definitions. A secondary trade-off dispute concerns compute-normalised comparison — results reverse sign under FLOP-matched rather than step-matched budgets.`,
    research_gaps: [
      "No FLOP-matched benchmark comparing verification stacks head-to-head.",
      "Abstention behaviour is under-measured; most suites score only answered items.",
      "Long-horizon multi-hop grounding lacks any shared evaluation corpus.",
      "Per-seed variance reporting is absent in 75% of surveyed work.",
    ],
    future_directions: [
      "Standardised abstention-aware factuality metric with published judge checkpoints.",
      "Compute-normalised leaderboards replacing step-matched comparisons.",
      "Adversarial retrieval corpora that stress noisy-context degradation directly.",
      "Open replication of preference-optimization results at ≥7B scale with seed sweeps.",
    ],
    unverified_citations: ["arxiv:2599.11102v1", "semanticscholar:ffffdead"],
    citations: MOCK_CITATIONS,
    confidence_flags: [
      "subq_3: low_confidence — only 2 supporting sources, both from the same lab.",
      "subq_5: insufficient_evidence — no peer-reviewed source found post-2024.",
    ],
  };
}

function mockCritic(): CriticReview {
  return {
    status: "ship_with_flags",
    feedback:
      "Synthesis is well-grounded and the contradiction section correctly refuses to force consensus. Two sub-questions rest on thin evidence and are surfaced rather than hidden — acceptable. Two citation IDs failed guardrail verification and were quarantined out of the reference table. Ship with flags.",
    confidence_mismatches: [
      { subq_id: "subq_3", issue: "Confidence asserted as high but source diversity is 1 lab." },
      { subq_id: "subq_5", issue: "Claim retained despite insufficient_evidence marker." },
    ],
    flagged_sections: ["Key Findings", "Disagreements in the Literature"],
  };
}

function mockFull(topic: string): FullResearchResponse {
  return {
    task_id: rid(),
    topic,
    status: "completed",
    report: mockReport(topic),
    critic_review: mockCritic(),
    node_metrics: {
      planner: { tokens: 19_200, calls: 1 },
      research: { tokens: 0, calls: 0 },
      router: { tokens: 0, calls: 0 },
      analysis: { tokens: 68_420, calls: 5 },
      merge: { tokens: 18_900, calls: 1 },
      report: { tokens: 26_400, calls: 2 },
      critic: { tokens: 15_400, calls: 2 },
    },
    call_count: 11,
    token_count: 148_320,
  };
}

const MOCK_HISTORY: HistorySession[] = [
  {
    task_id: "task_9fk21a",
    topic: "RAG Hallucination Mitigation Strategies",
    timestamp: new Date(Date.now() - 36e5).toISOString(),
    status: "Flagged",
    citation_count: 8,
    has_warnings: true,
  },
  {
    task_id: "task_2bd80c",
    topic: "Transformer Scalability & Attention Complexity",
    timestamp: new Date(Date.now() - 864e5).toISOString(),
    status: "Grounded",
    citation_count: 12,
    has_warnings: false,
  },
  {
    task_id: "task_71xz4m",
    topic: "Direct Preference Optimization vs PPO in LLMs",
    timestamp: new Date(Date.now() - 2 * 864e5).toISOString(),
    status: "Grounded",
    citation_count: 9,
    has_warnings: false,
  },
  {
    task_id: "task_5qq019",
    topic: "Mixture-of-Experts Routing Stability",
    timestamp: new Date(Date.now() - 5 * 864e5).toISOString(),
    status: "Incomplete",
    citation_count: 3,
    has_warnings: true,
  },
];

/* ---------------- Public client ---------------- */

export const api = {
  async startResearch(topic: string, maxCallBudget: number): Promise<{ task_id: string }> {
    try {
      return await request<{ task_id: string }>(
        "/api/research",
        {
          method: "POST",
          body: JSON.stringify({ topic, max_call_budget: maxCallBudget }),
        },
        COLD_START_TIMEOUT_MS,
      );
    } catch {
      setMockMode(true);
      return { task_id: rid() };
    }
  },

  async getStatus(taskId: string): Promise<PipelineStatus | null> {
    try {
      return await request<PipelineStatus>(`/api/research/${taskId}/status`);
    } catch {
      setMockMode(true);
      return null;
    }
  },

  async getResult(taskId: string, topic: string): Promise<FullResearchResponse> {
    try {
      return await request<FullResearchResponse>(`/api/research/${taskId}`);
    } catch {
      setMockMode(true);
      return { ...mockFull(topic), task_id: taskId };
    }
  },

  async getHistory(): Promise<HistorySession[]> {
    try {
      return await request<HistorySession[]>("/api/research/history");
    } catch {
      setMockMode(true);
      return MOCK_HISTORY;
    }
  },

  mockReportFor(topic: string, taskId: string): FullResearchResponse {
    return { ...mockFull(topic), task_id: taskId };
  },
};

/* ---------------- Mock pipeline simulator ---------------- */

export interface SimStep {
  status: PipelineStatus;
  routerLog?: string | undefined;
}

export function buildMockRun(taskId: string, budget: number): SimStep[] {
  const steps: SimStep[] = [];
  let calls = 0;
  let tokens = 0;
  const push = (
    node: PipelineStatus["current_node"],
    extra: Partial<PipelineStatus> = {},
    log?: string,
  ) => {
    calls += 1 + Math.floor(Math.random() * 2);
    tokens += 9000 + Math.floor(Math.random() * 14000);
    steps.push({
      status: {
        task_id: taskId,
        current_node: node,
        call_count: Math.min(calls, budget),
        max_call_budget: budget,
        token_count: tokens,
        ...extra,
      },
      routerLog: log,
    });
  };

  push("planner", {}, "[Planner] Decomposed topic into 5 sub-questions (subq_1 … subq_5).");
  push("research", {}, "[Research] Dispatched arXiv + Semantic Scholar retrieval for subq_1–5.");
  push(
    "router",
    {
      routing_decision: {
        route: "broad_expansion",
        reasoning: "subq_2 returned 1 source below relevance threshold 0.62",
        subq_id: "subq_2",
      },
      subq_retry_counts: { subq_2: 1 },
    },
    "[Router Decision] Routing subq_2 to broad research expansion (Attempt 2/2).",
  );
  push(
    "research",
    { subq_retry_counts: { subq_2: 1 } },
    "[Research] Re-querying subq_2 with widened date window 2021–2026.",
  );
  push(
    "router",
    {
      routing_decision: {
        route: "proceed_to_analysis",
        reasoning: "All sub-questions now meet minimum evidence threshold",
      },
      subq_retry_counts: { subq_2: 1 },
    },
    "[Router Decision] Evidence thresholds satisfied → proceeding to parallel analysis.",
  );
  push(
    "analysis",
    { subq_retry_counts: { subq_2: 1, subq_5: 1 } },
    "[Analysis] 5 parallel analyst agents scoring evidence strength and confidence.",
  );
  push(
    "merge",
    { subq_retry_counts: { subq_2: 1, subq_5: 1 } },
    "[Merge] Reconciling 5 analyses; 1 contradiction cluster detected.",
  );
  push(
    "report",
    { subq_retry_counts: { subq_2: 1, subq_5: 1 } },
    "[Report] Citation guardrail quarantined 2 unverifiable paper IDs.",
  );
  push(
    "critic",
    { subq_retry_counts: { subq_2: 1, subq_5: 1 }, critic_retry_count: 1 },
    "[Critic] Audit complete → SHIP_WITH_FLAGS (2 confidence mismatches).",
  );
  push(
    "completed",
    { subq_retry_counts: { subq_2: 1, subq_5: 1 }, critic_retry_count: 1 },
    "[Graph] Terminal state reached. Report sealed.",
  );

  return steps;
}
