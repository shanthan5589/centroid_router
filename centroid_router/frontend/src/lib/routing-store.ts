import { useSyncExternalStore } from "react";

export interface AttemptInfo {
  model: string;
  provider?: string;
  litellm_model?: string;
  status: string;
  error?: string;
}

export interface GatewayMeta {
  decision: "PINNED_MODEL" | "ROUTED_CENTROID";
  mode: string;
  requested_model: string;
  selected_model: string;
  provider: string;
  provider_model: string;
  fallback_used: boolean;
  attempts: AttemptInfo[];
  total_latency_ms?: number;
  router_type?: string;
  cluster_id?: number;
  cluster_similarity?: number;
  lam?: number;
  cost_norm?: string;
  embed_ms?: number;
  route_ms?: number;
  expected_cluster_acc?: number | null;
  expected_cluster_cost_usd?: number | null;
  actual_cost_usd?: number | null;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

export interface AutoPreset {
  id: "auto-accurate" | "auto-cost-saving";
  name: string;
  description: string;
  lam: number;
}

export interface CandidateModel {
  id: string;
  available: boolean;
  healthStatus: "active" | "inactive" | "checking" | "unavailable";
  providers: string[];
}

const MODEL_DISPLAY_NAMES: Record<string, string> = {
  "gpt-5": "GPT-5",
  "gpt-5-chat": "GPT-5 Chat",
  "claude-sonnet-4": "Claude Sonnet 4",
  "gemini-2.5-pro": "Gemini 2.5 Pro",
  "gemini-2.5-flash": "Gemini 2.5 Flash",
  "deepseek-r1-0528": "DeepSeek R1 0528",
  "deepseek-v3.1-terminus": "DeepSeek V3.1 Terminus",
  "deepseek-v3-0324": "DeepSeek V3 0324",
  "qwen3-235b-a22b-thinking-2507": "Qwen3 235B A22B Thinking 2507",
  "qwen3-235b-a22b-2507": "Qwen3 235B A22B 2507",
  "kimi-k2-0905": "Kimi K2 0905",
  "glm-4.6": "GLM 4.6",
  "intern-s1": "Intern S1",
};

const PROVIDER_DISPLAY_NAMES: Record<string, string> = {
  openai: "OpenAI",
  openrouter: "OpenRouter",
  groq: "Groq",
  deepseek: "DeepSeek",
  modelscope: "ModelScope",
  intern: "InternLM",
  anthropic: "Anthropic",
  gemini: "Gemini",
};

export function getModelDisplayName(modelId: string): string {
  return MODEL_DISPLAY_NAMES[modelId] ?? modelId;
}

export function getProviderDisplayName(provider: string): string {
  const normalized = provider.trim().toLowerCase();
  return PROVIDER_DISPLAY_NAMES[normalized] ?? provider;
}

export function getModeDisplayName(mode: string): string {
  const normalized = mode.trim().toLowerCase();
  const preset = AUTO_PRESETS.find((p) => p.id === normalized);
  if (preset) return `Auto · ${preset.name}`;
  if (normalized === "auto" || normalized === "centroid-router") return "Auto";
  if (normalized === "pinned") return "Pinned";
  return mode;
}

export const AUTO_PRESETS: readonly AutoPreset[] = [
  {
    id: "auto-accurate",
    name: "Accurate",
    description: "Max accuracy",
    lam: 0.002121,
  },
  {
    id: "auto-cost-saving",
    name: "Cost Saving",
    description: "Lowest cost",
    lam: 0.075431,
  },
] as const;

const FRONTIER_MODEL_IDS = new Set([
  "claude-sonnet-4",
  "gemini-2.5-flash",
  "gemini-2.5-pro",
  "gpt-5",
  "gpt-5-chat",
]);

function getModelCompany(modelId: string): string {
  if (modelId.startsWith("gpt-")) return "openai";
  if (modelId.startsWith("claude-")) return "anthropic";
  if (modelId.startsWith("gemini-")) return "google";
  if (modelId.startsWith("deepseek-")) return "deepseek";
  if (modelId.startsWith("qwen")) return "qwen";
  if (modelId.startsWith("kimi-")) return "kimi";
  if (modelId.startsWith("glm-")) return "glm";
  if (modelId.startsWith("intern-")) return "intern";
  return modelId;
}

function sortCandidates(candidates: CandidateModel[]): CandidateModel[] {
  const activeCompanyCounts = new Map<string, number>();
  for (const cand of candidates) {
    if (!cand.available) continue;
    const company = getModelCompany(cand.id);
    activeCompanyCounts.set(company, (activeCompanyCounts.get(company) ?? 0) + 1);
  }

  return [...candidates].sort((a, b) => {
    const availDiff = Number(b.available) - Number(a.available);
    if (availDiff !== 0) return availDiff;

    const frontierDiff =
      Number(FRONTIER_MODEL_IDS.has(a.id)) - Number(FRONTIER_MODEL_IDS.has(b.id));
    if (frontierDiff !== 0) return frontierDiff;

    const companyA = getModelCompany(a.id);
    const companyB = getModelCompany(b.id);
    if (a.available) {
      const countDiff =
        (activeCompanyCounts.get(companyB) ?? 0) -
        (activeCompanyCounts.get(companyA) ?? 0);
      if (countDiff !== 0) return countDiff;
    }

    const companyDiff = companyA.localeCompare(companyB);
    if (companyDiff !== 0) return companyDiff;

    return getModelDisplayName(a.id).localeCompare(getModelDisplayName(b.id));
  });
}

const FALLBACK_CANDIDATES: CandidateModel[] = sortCandidates([
  {
    id: "deepseek-r1-0528",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "deepseek-v3-0324",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "deepseek-v3.1-terminus",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "glm-4.6",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "kimi-k2-0905",
    available: true,
    healthStatus: "checking",
    providers: ["groq", "openrouter"],
  },
  {
    id: "qwen3-235b-a22b-2507",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "qwen3-235b-a22b-thinking-2507",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "claude-sonnet-4",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "gemini-2.5-flash",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "gemini-2.5-pro",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "gpt-5",
    available: true,
    healthStatus: "checking",
    providers: ["openai", "openrouter"],
  },
  {
    id: "gpt-5-chat",
    available: true,
    healthStatus: "checking",
    providers: ["openrouter"],
  },
  {
    id: "intern-s1",
    available: false,
    healthStatus: "checking",
    providers: [],
  },
]);

interface RoutingStoreState {
  selectedModel: string;
  candidates: CandidateModel[];
  backendStatus: "loading" | "online" | "offline";
  healthStatusUpdatedAt: string | null;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ?? "";

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

let state: RoutingStoreState = {
  selectedModel: "auto-accurate",
  candidates: FALLBACK_CANDIDATES,
  backendStatus: "loading",
  healthStatusUpdatedAt: null,
};

const listeners = new Set<() => void>();

function emit(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function getRoutingState(): RoutingStoreState {
  return state;
}

export function setSelectedModel(modelId: string): void {
  if (state.selectedModel === modelId) return;
  state = { ...state, selectedModel: modelId };
  emit();
}

export function useRoutingStore(): RoutingStoreState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => state,
  );
}

let inflightFetch: Promise<void> | null = null;

export async function refreshModelsFromBackend(): Promise<void> {
  if (inflightFetch) return inflightFetch;
  inflightFetch = (async () => {
    try {
      const resp = await fetch(apiUrl("/v1/models"));
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload = (await resp.json()) as {
        data?: Array<{
          id: string;
          type?: string;
          available?: boolean;
          health_status?: "active" | "inactive" | "checking" | "unavailable";
          providers?: string[];
        }>;
        health_status_updated_at?: string | null;
      };
      const items = sortCandidates(
        (payload.data ?? [])
          .filter((item) => item.type === "candidate")
          .map((item) => ({
            id: item.id,
            available: Boolean(item.available),
            healthStatus:
              item.health_status === "active" ||
              item.health_status === "inactive" ||
              item.health_status === "checking" ||
              item.health_status === "unavailable"
                ? item.health_status
                : "unavailable",
            providers: item.providers ?? [],
          })),
      );

      state = {
        ...state,
        candidates: items,
        backendStatus: "online",
        healthStatusUpdatedAt:
          typeof payload.health_status_updated_at === "string"
            ? payload.health_status_updated_at
            : null,
      };
      emit();
    } catch {
      state = {
        ...state,
        candidates: state.candidates.map((candidate) => ({
          ...candidate,
          healthStatus: "checking",
        })),
        backendStatus: "offline",
        healthStatusUpdatedAt: null,
      };
      emit();
    } finally {
      inflightFetch = null;
    }
  })();
  return inflightFetch;
}
