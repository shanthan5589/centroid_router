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
  id: "auto-accurate" | "auto-balanced" | "auto-frugal";
  name: string;
  description: string;
  lam: number;
}

export interface CandidateModel {
  id: string;
  available: boolean;
  providers: string[];
}

export const AUTO_PRESETS: readonly AutoPreset[] = [
  {
    id: "auto-accurate",
    name: "Accurate",
    description: "Max accuracy · \u03bb=0.01",
    lam: 0.01,
  },
  {
    id: "auto-balanced",
    name: "Balanced",
    description: "Default. Best trade-off · \u03bb=0.10",
    lam: 0.1,
  },
  {
    id: "auto-frugal",
    name: "Cost Saving",
    description: "Lowest cost · \u03bb=1.00",
    lam: 1.0,
  },
] as const;

const FALLBACK_CANDIDATES: CandidateModel[] = [
  { id: "gpt-5", available: true, providers: ["openai", "openrouter"] },
  { id: "gpt-5-chat", available: true, providers: ["openrouter"] },
  { id: "claude-sonnet-4", available: true, providers: ["openrouter"] },
  { id: "gemini-2.5-pro", available: true, providers: ["openrouter"] },
  { id: "gemini-2.5-flash", available: true, providers: ["openrouter"] },
  { id: "deepseek-r1-0528", available: true, providers: ["openrouter"] },
  { id: "deepseek-v3.1-terminus", available: true, providers: ["openrouter"] },
  { id: "deepseek-v3-0324", available: true, providers: ["openrouter"] },
  { id: "qwen3-235b-a22b-thinking-2507", available: true, providers: ["openrouter"] },
  { id: "qwen3-235b-a22b-2507", available: true, providers: ["openrouter"] },
  { id: "kimi-k2-0905", available: true, providers: ["groq", "openrouter"] },
  { id: "glm-4.6", available: true, providers: ["openrouter"] },
  { id: "intern-s1", available: false, providers: [] },
];

interface RoutingStoreState {
  selectedModel: string;
  candidates: CandidateModel[];
  backendStatus: "loading" | "online" | "offline";
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ?? "";

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

let state: RoutingStoreState = {
  selectedModel: "auto-balanced",
  candidates: FALLBACK_CANDIDATES,
  backendStatus: "loading",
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
          providers?: string[];
        }>;
      };
      const items = (payload.data ?? [])
        .filter((item) => item.type === "candidate")
        .map((item) => ({
          id: item.id,
          available: Boolean(item.available),
          providers: item.providers ?? [],
        }))
        .sort((a, b) => Number(b.available) - Number(a.available));

      state = {
        ...state,
        candidates: items.length > 0 ? items : FALLBACK_CANDIDATES,
        backendStatus: "online",
      };
      emit();
    } catch {
      state = { ...state, backendStatus: "offline" };
      emit();
    } finally {
      inflightFetch = null;
    }
  })();
  return inflightFetch;
}
