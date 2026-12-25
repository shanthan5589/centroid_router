import {
  AlertCircleIcon,
  ArrowLeftIcon,
  ArrowRightIcon,
  BookOpenIcon,
  ExternalLinkIcon,
  FileJsonIcon,
  GithubIcon,
  InfoIcon,
  LayersIcon,
  Loader2Icon,
  MenuIcon,
  MoonIcon,
  PlayIcon,
  RocketIcon,
  RouteIcon,
  SlidersHorizontalIcon,
  SunIcon,
  TerminalIcon,
  type LucideIcon,
} from "lucide-react";
import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type FC,
  type ReactNode,
  type RefObject,
} from "react";
import {
  CodeTabs,
  CopyButton,
  type CodeTabItem,
} from "@/components/docs/code-block";
import {
  Callout,
  focusRing,
  InlineCode,
  SectionHeading,
  SubHeading,
} from "@/components/docs/primitives";
import { CentroidMark } from "@/components/icons/centroid-mark";
import {
  Sheet,
  SheetContent,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { useTheme } from "@/hooks/use-theme";
import {
  AUTO_PRESETS,
  apiUrl,
  getModelDisplayName,
  getProviderDisplayName,
  refreshModelsFromBackend,
  useRoutingStore,
  type AutoPreset,
} from "@/lib/routing-store";
import { cn } from "@/lib/utils";

interface DocsPageProps {
  onBackToChat: () => void;
}

interface RouteCandidateResult {
  model: string;
  net_score: number;
  avg_acc: number;
  avg_cost_usd: number;
  available: boolean;
  health_status: "active" | "inactive" | "checking" | "unavailable";
  providers: string[];
}

interface RouteDryRunResult {
  selected_model: string;
  selected_available_model: string | null;
  cluster_id: number;
  cluster_similarity: number;
  lam: number;
  cost_norm: string;
  embed_ms: number;
  route_ms: number;
  ranked_candidates: RouteCandidateResult[];
}

interface HealthInfo {
  status: string;
  version?: string;
  embed_model?: string;
  num_centroids?: number;
  cost_norm?: string;
  default_lam?: number;
  active_models?: string[];
  inactive_models?: string[];
}

const GITHUB_URL = "https://github.com/shanthan5589/centroid_router";
const FALLBACK_VERSION = "0.0.2";

const SECTION_IDS = [
  "overview",
  "api",
  "modes",
  "try-route",
  "endpoints",
  "environment-variables",
  "conclusion",
] as const;

type SectionId = (typeof SECTION_IDS)[number];
type PresetId = AutoPreset["id"];

interface NavItem {
  id: SectionId;
  label: string;
  icon: LucideIcon;
}

const NAV_GROUPS: ReadonlyArray<{
  label: string;
  items: readonly NavItem[];
}> = [
  {
    label: "Documentation",
    items: [
      { id: "overview", label: "Overview", icon: BookOpenIcon },
      { id: "api", label: "Quickstart", icon: RocketIcon },
      { id: "modes", label: "Routing Modes", icon: RouteIcon },
      { id: "try-route", label: "Routing Preview", icon: PlayIcon },
      { id: "endpoints", label: "API Reference", icon: TerminalIcon },
      {
        id: "environment-variables",
        label: "Environment variables",
        icon: SlidersHorizontalIcon,
      },
      { id: "conclusion", label: "Conclusion", icon: ArrowRightIcon },
    ],
  },
];

interface ResourceLink {
  label: string;
  href: string;
  icon: LucideIcon;
}

const PRESET_BEHAVIORS: Record<PresetId, string> = {
  "auto-accurate": "Prioritize accuracy in the matched cluster",
  "auto-cost-saving": "Prioritize lower cost while considering accuracy",
};

const ENV_ROWS = [
  {
    name: "CENTROID_DEFAULT_LAM",
    def: "0.10",
    desc: "Default λ for auto and pinned routing",
  },
  {
    name: "CENTROID_DEFAULT_COST_NORM",
    def: "global",
    desc: "Cost scaling mode: global or per cluster",
  },
  {
    name: "CENTROID_MAX_FALLBACKS",
    def: "3",
    desc: "Maximum candidate models tried, including the first",
  },
  {
    name: "CENTROID_REQUEST_TIMEOUT_S",
    def: "120",
    desc: "Upstream model request timeout, in seconds",
  },
  {
    name: "CENTROID_ARTIFACT_PATH",
    def: "artifacts/flagship_k32.npz",
    desc: "Saved routing artifact (.npz) path",
  },
  {
    name: "CENTROID_REGISTRY_PATH",
    def: "models_registry.yaml",
    desc: "Provider registry YAML path",
  },
  {
    name: "CENTROID_EMBED_MODEL",
    def: "BAAI/bge-small-en-v1.5",
    desc: "Embedding model name or local ONNX directory",
  },
  {
    name: "CENTROID_CORS_ORIGINS",
    def: "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    desc: "Comma-separated browser origins allowed to call the gateway",
  },
] as const;

interface EndpointDoc {
  method: "GET" | "POST";
  path: string;
  description: string;
  aliases?: readonly string[];
}

const ENDPOINTS: readonly EndpointDoc[] = [
  {
    method: "POST",
    path: "/v1/chat/completions",
    description:
      "OpenAI-compatible chat completions with streaming and per-request routing controls.",
  },
  {
    method: "GET",
    path: "/v1/models",
    aliases: ["/models"],
    description:
      "Returns routing presets and candidate model IDs, including availability and active providers.",
  },
  {
    method: "POST",
    path: "/route",
    description:
      "Returns ranked candidates, the winning cluster, and similarity for a prompt. Accepts routing and availability options.",
  },
  {
    method: "GET",
    path: "/health",
    aliases: ["/api/health"],
    description:
      "Reports gateway health, the loaded embedding model, and candidate availability.",
  },
];

const RESPONSE_HEADERS = [
  {
    name: "X-Centroid-Model",
    desc: "Selected candidate model ID",
  },
  {
    name: "X-Centroid-Provider-Model",
    desc: "Upstream provider model string",
  },
  {
    name: "X-Centroid-Cluster",
    desc: "Winning centroid cluster ID (routed requests only)",
  },
  {
    name: "X-Centroid-Similarity",
    desc: "Cosine similarity to the winning centroid",
  },
  {
    name: "X-Centroid-Lambda",
    desc: "Effective lambda used for selection",
  },
  {
    name: "X-Centroid-Route-Ms",
    desc: "Embedding and routing latency in milliseconds",
  },
  {
    name: "X-Centroid-Fallback",
    desc: "True when a fallback model or provider served the request",
  },
] as const;

function renderBreakableCommas(value: string) {
  return value.split(",").map((part, index) => (
    <Fragment key={`${part}-${index}`}>
      {index > 0 && ","}
      {index > 0 && <wbr />}
      {part}
    </Fragment>
  ));
}

function resolveGatewayBaseUrl(): string {
  const configured = (import.meta.env.VITE_API_BASE_URL as string | undefined)
    ?.trim()
    .replace(/\/+$/, "");
  if (configured) return `${configured}/v1`;
  if (typeof window === "undefined") return "http://localhost:8000/v1";
  if (window.location.port === "5173") return "http://localhost:8000/v1";
  return `${window.location.origin}/v1`;
}

function useActiveSection(
  containerRef: RefObject<HTMLDivElement | null>,
  ids: readonly SectionId[],
): SectionId {
  const [active, setActive] = useState<SectionId>(ids[0] ?? "overview");

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    let frame = 0;

    const update = () => {
      frame = 0;
      const containerTop = container.getBoundingClientRect().top;
      let current: SectionId = ids[0] ?? "overview";

      for (const id of ids) {
        const element = document.getElementById(id);
        if (!element) continue;
        if (element.getBoundingClientRect().top - containerTop <= 40) {
          current = id;
        } else {
          break;
        }
      }

      if (
        container.scrollHeight - container.scrollTop - container.clientHeight <
        24
      ) {
        current = ids[ids.length - 1] ?? current;
      }
      setActive(current);
    };

    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };

    container.addEventListener("scroll", onScroll, { passive: true });
    update();

    return () => {
      container.removeEventListener("scroll", onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, [containerRef, ids]);

  return active;
}

const SidebarNav: FC<{
  activeSection: SectionId;
  resources: readonly ResourceLink[];
  onNavigate: (id: SectionId) => void;
  onResourceNavigate?: () => void;
}> = ({ activeSection, resources, onNavigate, onResourceNavigate }) => (
  <nav aria-label="Documentation" className="space-y-6">
    {NAV_GROUPS.map((group) => (
      <div key={group.label} className="space-y-1">
        <div className="px-2.5 pb-1.5 font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
          {group.label}
        </div>
        {group.items.map((item) => {
          const Icon = item.icon;
          const active = item.id === activeSection;
          return (
            <a
              key={item.id}
              href={`#${item.id}`}
              aria-current={active ? "location" : undefined}
              onClick={(event) => {
                event.preventDefault();
                onNavigate(item.id);
              }}
              className={cn(
                "flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-sm transition-colors",
                focusRing,
                active
                  ? "bg-accent font-medium text-foreground"
                  : "text-muted-foreground hover:bg-accent/60 hover:text-foreground",
              )}
            >
              <Icon
                className={cn(
                  "size-4 shrink-0",
                  active ? "text-foreground" : "text-muted-foreground",
                )}
              />
              <span className="truncate">{item.label}</span>
            </a>
          );
        })}
      </div>
    ))}

    <div className="space-y-1">
      <div className="px-2.5 pb-1.5 font-mono text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
        Resources
      </div>
      {resources.map((resource) => {
        const Icon = resource.icon;
        return (
          <a
            key={resource.label}
            href={resource.href}
            target="_blank"
            rel="noreferrer"
            onClick={onResourceNavigate}
            className={cn(
              "flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-accent/60 hover:text-foreground",
              focusRing,
            )}
          >
            <span className="flex min-w-0 items-center gap-2">
              <Icon className="size-4 shrink-0" />
              <span className="truncate">{resource.label}</span>
            </span>
            <ExternalLinkIcon className="size-3.5 shrink-0 opacity-70" />
          </a>
        );
      })}
    </div>
  </nav>
);

function TableShell({ children }: { children: ReactNode }) {
  return (
    <div className="overflow-x-auto rounded-xl border border-border bg-card">
      {children}
    </div>
  );
}

function MethodLabel({ method }: { method: "GET" | "POST" }) {
  return (
    <span className="inline-flex h-5 w-10 shrink-0 items-center font-mono text-[10px] font-semibold tracking-wider text-muted-foreground">
      {method}
    </span>
  );
}

function ResultMetric({
  label,
  value,
  sub,
  monoSub = false,
}: {
  label: string;
  value: string;
  sub?: string;
  monoSub?: boolean;
}) {
  return (
    <div className="min-w-0">
      <dt className="font-mono text-[10px] font-medium tracking-wider text-muted-foreground uppercase">
        {label}
      </dt>
      <dd className="mt-1 text-sm leading-snug font-semibold break-words text-foreground">
        {value}
      </dd>
      {sub && (
        <dd
          className={cn(
            "mt-0.5 text-[11px] leading-snug break-words text-muted-foreground",
            monoSub && "font-mono",
          )}
        >
          {sub}
        </dd>
      )}
    </div>
  );
}

function formatRelativeUpdated(isoTimestamp: string | null): string | null {
  if (!isoTimestamp) return null;
  const parsedMs = Date.parse(isoTimestamp);
  if (Number.isNaN(parsedMs)) return null;
  const diffMs = Math.max(0, Date.now() - parsedMs);
  if (diffMs < 60_000) return "just now";
  if (diffMs < 3_600_000) return `${Math.floor(diffMs / 60_000)}m ago`;
  if (diffMs < 86_400_000) return `${Math.floor(diffMs / 3_600_000)}h ago`;
  return `${Math.floor(diffMs / 86_400_000)}d ago`;
}

export const DocsPage: FC<DocsPageProps> = ({ onBackToChat }) => {
  const { isDark, toggleTheme } = useTheme();
  const { candidates, backendStatus, healthStatusUpdatedAt } = useRoutingStore();
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const [testPrompt, setTestPrompt] = useState(
    "Prove that the square root of 2 is irrational.",
  );
  const [testPresetId, setTestPresetId] = useState<PresetId>("auto-accurate");
  const [onlyAvailable, setOnlyAvailable] = useState(false);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeError, setRouteError] = useState<string | null>(null);
  const [routeResult, setRouteResult] = useState<RouteDryRunResult | null>(
    null,
  );

  const scrollRef = useRef<HTMLDivElement>(null);
  const activeSection = useActiveSection(scrollRef, SECTION_IDS);
  const hasCheckingModels = candidates.some(
    (candidate) => candidate.healthStatus === "checking",
  );

  useEffect(() => {
    void refreshModelsFromBackend();
    let cancelled = false;
    fetch(apiUrl("/health"))
      .then((res) => (res.ok ? (res.json() as Promise<HealthInfo>) : null))
      .then((data) => {
        if (!cancelled && data) setHealth(data);
      })
      .catch(() => {
        // Health fetch failures surface through backendStatus.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const refreshIntervalMs =
      backendStatus === "online" && hasCheckingModels ? 1_000 : 30_000;
    const modelRefreshTimer = window.setInterval(() => {
      void refreshModelsFromBackend();
    }, refreshIntervalMs);
    return () => window.clearInterval(modelRefreshTimer);
  }, [backendStatus, hasCheckingModels]);

  const baseUrl = resolveGatewayBaseUrl();
  const activeCount = candidates.filter(
    (candidate) => candidate.healthStatus === "active",
  ).length;
  const lastUpdatedLabel = formatRelativeUpdated(healthStatusUpdatedAt);
  const version = health?.version ?? FALLBACK_VERSION;
  const defaultLam = health?.default_lam ?? 0.1;

  const resources: ResourceLink[] = [
    {
      label: "Swagger UI",
      href: apiUrl("/api/docs"),
      icon: BookOpenIcon,
    },
    {
      label: "ReDoc",
      href: apiUrl("/api/redoc"),
      icon: LayersIcon,
    },
    {
      label: "OpenAPI JSON",
      href: apiUrl("/api/openapi.json"),
      icon: FileJsonIcon,
    },
    {
      label: "GitHub",
      href: GITHUB_URL,
      icon: GithubIcon,
    },
  ];

  const statusLabel =
    backendStatus === "online"
      ? "Gateway online"
      : backendStatus === "offline"
        ? "Gateway offline"
        : "Checking gateway";
  const statusDot =
    backendStatus === "online"
      ? "bg-emerald-500"
      : backendStatus === "offline"
        ? "bg-red-500"
        : "bg-muted-foreground/60";

  const quickstartPrompt = "Explain K-Means clustering in one sentence.";
  const quickstartModel = "auto-accurate";

  const pythonSnippet = `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="unused",
)

response = client.chat.completions.create(
    model="${quickstartModel}",
    messages=[
        {
            "role": "user",
            "content": "${quickstartPrompt}",
        }
    ],
)
print(response.choices[0].message.content)`;

  const tsSnippet = `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${baseUrl}",
  apiKey: "unused",
});

const response = await client.chat.completions.create({
  model: "${quickstartModel}",
  messages: [
    {
      role: "user",
      content: "${quickstartPrompt}",
    },
  ],
});

console.log(response.choices[0]?.message?.content);`;

  const curlSnippet = `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${quickstartModel}",
    "messages": [
      {
        "role": "user",
        "content": "${quickstartPrompt}"
      }
    ]
  }'`;

  const codeTabs: readonly CodeTabItem[] = [
    {
      id: "python",
      label: "Python",
      language: "python",
      code: pythonSnippet,
    },
    {
      id: "typescript",
      label: "TypeScript",
      language: "typescript",
      code: tsSnippet,
    },
    {
      id: "curl",
      label: "cURL",
      language: "bash",
      code: curlSnippet,
    },
  ];

  const sdkInstallTabs: readonly CodeTabItem[] = [
    {
      id: "python",
      label: "Python",
      language: "bash",
      code: "python -m pip install openai",
    },
    {
      id: "node",
      label: "Node.js",
      language: "bash",
      code: "npm install openai",
    },
  ];

  const runDryRoute = async () => {
    const trimmed = testPrompt.trim();
    if (!trimmed || routeLoading) return;
    const preset = AUTO_PRESETS.find((item) => item.id === testPresetId);
    setRouteLoading(true);
    setRouteError(null);
    try {
      const resp = await fetch(apiUrl("/route"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: trimmed,
          lam: preset?.lam ?? defaultLam,
          only_available: onlyAvailable,
        }),
      });
      if (!resp.ok) {
        const err = (await resp.json().catch(() => ({}))) as {
          detail?: string;
        };
        throw new Error(err.detail || `Request failed (${resp.status})`);
      }
      const data = (await resp.json()) as RouteDryRunResult;
      setRouteResult(data);
    } catch (err) {
      setRouteResult(null);
      const message = err instanceof Error ? err.message : "";
      setRouteError(
        message && message !== "Failed to fetch" && message !== "Load failed"
          ? message
          : "Could not reach the backend. Check that the gateway is running.",
      );
    } finally {
      setRouteLoading(false);
    }
  };

  const selectedCandidate = routeResult
    ? routeResult.ranked_candidates.find(
        (candidate) => candidate.model === routeResult.selected_model,
      )
    : undefined;
  const selectedUnavailable =
    routeResult !== null && selectedCandidate?.available === false;
  const fallbackCallable = routeResult?.selected_available_model ?? null;
  const navigateToSection = (id: SectionId) => {
    const container = scrollRef.current;
    const section = document.getElementById(id);
    if (container && section) {
      const containerTop = container.getBoundingClientRect().top;
      const sectionTop = section.getBoundingClientRect().top;
      const scrollMarginTop =
        Number.parseFloat(window.getComputedStyle(section).scrollMarginTop) || 0;
      const top = Math.max(
        0,
        container.scrollTop + sectionTop - containerTop - scrollMarginTop,
      );
      container.scrollTo({ top, behavior: "smooth" });
      window.history.replaceState(null, "", `#${id}`);
    }
    setMobileNavOpen(false);
  };

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-background text-foreground">
      <a
        href="#docs-content"
        className={cn(
          "sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:bg-primary focus:px-3 focus:py-1.5 focus:text-xs focus:font-medium focus:text-primary-foreground",
          focusRing,
        )}
      >
        Skip to content
      </a>

      <header className="z-40 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-border bg-background px-3 md:px-6">
        <div className="flex min-w-0 items-center gap-1.5 sm:gap-2.5">
          <Sheet open={mobileNavOpen} onOpenChange={setMobileNavOpen}>
            <SheetTrigger asChild>
              <button
                type="button"
                aria-label="Open documentation navigation"
                className={cn(
                  "inline-flex size-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground lg:hidden",
                  focusRing,
                )}
              >
                <MenuIcon className="size-4" />
              </button>
            </SheetTrigger>
            <SheetContent side="left" className="w-72 p-0">
              <SheetTitle className="flex h-14 shrink-0 items-center gap-2 border-b border-border px-4 text-left text-sm font-semibold">
                <CentroidMark className="gap-2 [&_svg]:h-5 [&_svg]:w-5 [&_span]:text-sm" />
                <span className="font-normal text-muted-foreground">Docs</span>
              </SheetTitle>
              <div className="flex-1 overflow-y-auto overscroll-y-contain px-3 py-4">
                <SidebarNav
                  activeSection={activeSection}
                  resources={resources}
                  onNavigate={navigateToSection}
                  onResourceNavigate={() => setMobileNavOpen(false)}
                />
              </div>
            </SheetContent>
          </Sheet>

          <button
            type="button"
            onClick={onBackToChat}
            aria-label="Back to Centroid Router chat"
            className={cn(
              "flex min-w-0 items-center rounded-lg py-1 pr-1 transition-opacity hover:opacity-80",
              focusRing,
            )}
          >
            <CentroidMark className="gap-2 [&_svg]:h-6 [&_svg]:w-6 [&_span]:text-[14px] [&_span]:font-semibold sm:[&_span]:text-[15px]" />
          </button>
          <span className="hidden h-4 w-px bg-border sm:block" />
          <span className="hidden items-center gap-1.5 text-sm font-medium text-muted-foreground sm:inline-flex">
            <BookOpenIcon className="size-3.5" />
            Docs
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
          <span className="hidden items-center gap-1.5 text-[11px] text-muted-foreground md:inline-flex">
            <span className={cn("size-1.5 rounded-full", statusDot)} />
            {statusLabel}
          </span>

          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noreferrer"
            aria-label="View source on GitHub"
            className={cn(
              "hidden size-8 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground sm:inline-flex",
              focusRing,
            )}
          >
            <GithubIcon className="size-4" />
          </a>

          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            title={isDark ? "Switch to light mode" : "Switch to dark mode"}
            className={cn(
              "inline-flex size-8 items-center justify-center rounded-lg border border-border bg-card text-muted-foreground transition-colors hover:bg-accent hover:text-foreground",
              focusRing,
            )}
          >
            {isDark ? (
              <SunIcon className="size-4" />
            ) : (
              <MoonIcon className="size-4" />
            )}
          </button>

          <button
            type="button"
            onClick={onBackToChat}
            className={cn(
              "inline-flex h-8 items-center gap-1.5 rounded-lg bg-primary px-3 text-xs font-medium text-primary-foreground transition-opacity hover:opacity-90",
              focusRing,
            )}
          >
            <ArrowLeftIcon className="size-3.5" />
            <span className="hidden sm:inline">Back to Chat</span>
            <span className="sm:hidden">Chat</span>
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <aside className="hidden w-56 shrink-0 overflow-y-auto overscroll-y-contain border-r border-border bg-muted/20 px-3 py-6 lg:block">
          <SidebarNav
            activeSection={activeSection}
            resources={resources}
            onNavigate={navigateToSection}
          />
        </aside>

          <div
            ref={scrollRef}
            className="min-w-0 flex-1 overflow-y-auto overscroll-y-contain scroll-smooth"
          >
            <div className="mx-auto w-full max-w-4xl px-4 py-8 pb-12 sm:px-6 md:px-8 lg:py-10">
              <main id="docs-content" className="space-y-16 sm:space-y-14">
                {/* Overview */}
            <section
              id="overview"
              aria-labelledby="overview-title"
              className="scroll-mt-6 space-y-6"
            >
              <div className="space-y-2">
                <div className="font-mono text-[11px] text-muted-foreground">
                  v{version}
                </div>
                <h1
                  id="overview-title"
                  className="text-3xl font-semibold tracking-tight text-foreground sm:text-4xl"
                >
                  Gateway &amp; API Reference
                </h1>
                <p className="max-w-2xl text-base leading-7 text-muted-foreground">
                  Centroid Router exposes an OpenAI-compatible HTTP gateway
                  that routes each prompt to the best-fit model using K-Means
                  clustering over prompt embeddings.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <a
                  href="#api"
                  onClick={(event) => {
                    event.preventDefault();
                    navigateToSection("api");
                  }}
                  className={cn(
                    "inline-flex h-9 items-center gap-2 rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground transition-opacity hover:opacity-90",
                    focusRing,
                  )}
                >
                  Quickstart
                  <ArrowRightIcon className="size-4" />
                </a>
                <a
                  href={apiUrl("/api/docs")}
                  target="_blank"
                  rel="noreferrer"
                  className={cn(
                    "inline-flex h-9 items-center gap-2 rounded-lg border border-border bg-card px-4 text-sm font-medium text-foreground transition-colors hover:bg-accent",
                    focusRing,
                  )}
                >
                  Swagger UI
                  <ExternalLinkIcon className="size-3.5 text-muted-foreground" />
                </a>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-[10px] font-medium tracking-wider text-muted-foreground uppercase">
                  Base URL
                </span>
                <span className="inline-flex max-w-full items-center gap-0.5 rounded-lg border border-border bg-muted/40 py-0.5 pr-0.5 pl-2.5">
                  <code
                    className="min-w-0 truncate font-mono text-xs text-foreground select-all"
                    title={baseUrl}
                  >
                    {baseUrl}
                  </code>
                  <CopyButton
                    value={baseUrl}
                    label="Copy base URL"
                    copiedLabel="Copied"
                    iconOnly
                    className="size-6 shrink-0 rounded-md"
                  />
                </span>
              </div>
            </section>

            {/* Quickstart */}
            <section
              id="api"
              aria-labelledby="api-title"
              className="scroll-mt-6 space-y-5"
            >
              <SectionHeading
                id="api"
                title="Quickstart"
                subtitle="Use the gateway Base URL above and choose a routing preset as the model."
              />
              <div className="space-y-6">
                <div className="space-y-3">
                  <SubHeading
                    title="Install the OpenAI SDK"
                    description="Install the SDK for your language. cURL needs no package install."
                  />
                  <CodeTabs
                    items={sdkInstallTabs}
                    ariaLabel="SDK installation commands"
                  />
                </div>
                <div className="space-y-3">
                  <SubHeading
                    title="Send a chat completion"
                    description="The examples send the same request in each client."
                  />
                  <CodeTabs items={codeTabs} ariaLabel="Client examples" />
                </div>
              </div>
            </section>

            {/* Routing modes */}
            <section
              id="modes"
              aria-labelledby="modes-title"
              className="scroll-mt-6 space-y-5"
            >
              <SectionHeading
                id="modes"
                title="Routing Modes & Models"
                subtitle="Model value and its behaviour"
              />

              <TableShell>
                <table className="w-full border-collapse text-left max-sm:block">
                  <thead className="border-b border-border bg-muted/50 text-[11px] tracking-wider text-muted-foreground uppercase max-sm:sr-only">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Model value</th>
                      <th className="px-4 py-2.5 font-medium">Behavior</th>
                      <th className="px-4 py-2.5 text-right font-medium">Lambda</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border text-sm max-sm:block">
                    {AUTO_PRESETS.map((preset) => (
                      <tr
                        key={preset.id}
                        className="max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_auto] max-sm:items-center max-sm:gap-x-3 max-sm:gap-y-2 max-sm:px-4 max-sm:py-4"
                      >
                        <td className="px-4 py-2.5 whitespace-nowrap max-sm:col-start-1 max-sm:row-start-1 max-sm:flex max-sm:flex-wrap max-sm:items-center max-sm:gap-1.5 max-sm:p-0 max-sm:whitespace-normal">
                          <InlineCode>{preset.id}</InlineCode>
                        </td>
                        <td className="px-4 py-2.5 text-muted-foreground max-sm:col-span-2 max-sm:col-start-1 max-sm:row-start-2 max-sm:p-0 max-sm:text-xs max-sm:leading-relaxed">
                          {PRESET_BEHAVIORS[preset.id]}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono text-xs text-muted-foreground tabular-nums max-sm:col-start-2 max-sm:row-start-1 max-sm:p-0">
                          <span className="text-muted-foreground sm:hidden">
                            Lambda{" "}
                          </span>
                          {preset.lam}
                        </td>
                      </tr>
                    ))}
                    <tr className="max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_auto] max-sm:items-center max-sm:gap-x-3 max-sm:gap-y-2 max-sm:px-4 max-sm:py-4">
                      <td className="px-4 py-2.5 whitespace-nowrap max-sm:col-start-1 max-sm:row-start-1 max-sm:flex max-sm:flex-wrap max-sm:items-center max-sm:gap-1.5 max-sm:p-0 max-sm:whitespace-normal">
                        <InlineCode>auto</InlineCode>{" "}
                        <span className="text-xs text-muted-foreground">/</span>{" "}
                        <InlineCode>centroid-router</InlineCode>
                      </td>
                      <td className="px-4 py-2.5 text-muted-foreground max-sm:col-span-2 max-sm:col-start-1 max-sm:row-start-2 max-sm:p-0 max-sm:text-xs max-sm:leading-relaxed">
                        Route using the server default{" "}
                        <InlineCode>CENTROID_DEFAULT_LAM</InlineCode>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-xs text-muted-foreground tabular-nums max-sm:col-start-2 max-sm:row-start-1 max-sm:p-0">
                        <span className="text-muted-foreground sm:hidden">
                          Lambda{" "}
                        </span>
                        {defaultLam}
                      </td>
                    </tr>
                    <tr className="max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_auto] max-sm:items-center max-sm:gap-x-3 max-sm:gap-y-2 max-sm:px-4 max-sm:py-4">
                      <td className="px-4 py-2.5 whitespace-nowrap max-sm:col-start-1 max-sm:row-start-1 max-sm:flex max-sm:flex-wrap max-sm:items-center max-sm:gap-1.5 max-sm:p-0 max-sm:whitespace-normal">
                        <InlineCode>&lt;model-id&gt;</InlineCode>{" "}
                        <span className="text-xs text-muted-foreground">
                          from <InlineCode>/models</InlineCode>
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-muted-foreground max-sm:col-span-2 max-sm:col-start-1 max-sm:row-start-2 max-sm:p-0 max-sm:text-xs max-sm:leading-relaxed">
                        Bypass routing and pin the request directly to that
                        model
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono text-xs text-muted-foreground max-sm:col-start-2 max-sm:row-start-1 max-sm:p-0">
                        <span className="text-muted-foreground sm:hidden">
                          Lambda{" "}
                        </span>
                        —
                      </td>
                    </tr>
                  </tbody>
                </table>
              </TableShell>

              <p className="text-sm leading-relaxed text-muted-foreground">
                <InlineCode>λ</InlineCode> (lambda) controls the cost penalty:
                lower values favor accuracy; higher values favor lower cost.
                Active models have passed the latest scheduled inference check
                through at least one configured provider.
              </p>

              <div className="overflow-hidden rounded-xl border border-border bg-card">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-muted/50 px-4 py-2.5">
                  <h3 className="text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
                    Candidate pool
                  </h3>
                  <span className="font-mono text-[11px] text-muted-foreground">
                    {activeCount} active / {candidates.length} total
                    {lastUpdatedLabel ? (
                      <span
                        title={
                          healthStatusUpdatedAt
                            ? new Date(healthStatusUpdatedAt).toLocaleString()
                            : undefined
                        }
                      >
                        {" · "}Updated {lastUpdatedLabel}
                      </span>
                    ) : null}
                  </span>
                </div>
                <div
                  className="grid grid-flow-row grid-cols-1 gap-x-8 px-4 sm:grid-flow-col sm:grid-cols-2"
                  style={{
                    gridTemplateRows: `repeat(${Math.max(1, Math.ceil(candidates.length / 2))}, minmax(0, auto))`,
                  }}
                >
                  {candidates.map((cand, index) => {
                    const statusUnavailable =
                      backendStatus === "offline" ||
                      cand.healthStatus === "unavailable";
                    const statusLabel =
                      statusUnavailable
                        ? "Unavailable"
                        : cand.healthStatus === "checking"
                          ? "Checking"
                          : cand.healthStatus === "active"
                            ? "Active"
                            : "Inactive";
                    const statusColor =
                      statusUnavailable || cand.healthStatus === "checking"
                        ? "text-muted-foreground"
                        : cand.healthStatus === "active"
                          ? "text-emerald-600 dark:text-emerald-400"
                          : "text-red-600 dark:text-red-400";
                    const statusDot =
                      statusUnavailable || cand.healthStatus === "checking"
                        ? "bg-muted-foreground"
                        : cand.healthStatus === "active"
                          ? "bg-emerald-500"
                          : "bg-red-500";
                    return (
                      <div
                        key={cand.id}
                        className={cn(
                          "flex min-w-0 items-start justify-between gap-3 border-b border-border py-2.5 max-sm:py-3",
                          (index === Math.ceil(candidates.length / 2) - 1 ||
                            index === candidates.length - 1) && "sm:border-b-0",
                          "max-sm:last:border-b-0",
                        )}
                      >
                        <div className="min-w-0">
                          <div
                            className={cn(
                              "truncate text-sm font-medium",
                              cand.available
                                ? "text-foreground"
                                : "text-muted-foreground",
                            )}
                            title={getModelDisplayName(cand.id)}
                          >
                            {getModelDisplayName(cand.id)}
                          </div>
                          <div
                            className="truncate font-mono text-[11px] text-muted-foreground"
                            title={cand.id}
                          >
                            {cand.id}
                          </div>
                        </div>
                        <div className="flex max-w-[50%] shrink-0 flex-col items-end gap-1 text-right">
                          {cand.providers.length > 0 ? (
                            <span className="text-[10px] leading-relaxed text-muted-foreground">
                              {cand.providers
                                .map(getProviderDisplayName)
                                .join(" → ")}
                            </span>
                          ) : (
                            <span className="text-[10px] text-muted-foreground">
                              No providers configured
                            </span>
                          )}
                          <span
                            className={cn(
                              "inline-flex items-center gap-1 text-[10px]",
                              statusColor,
                            )}
                          >
                            <span
                              aria-hidden="true"
                              className={cn("size-1.5 rounded-full", statusDot)}
                            />
                            {statusLabel}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>

            {/* Dry-run tester */}
            <section
              id="try-route"
              aria-labelledby="try-route-title"
              className="scroll-mt-6 space-y-5"
            >
              <SectionHeading
                id="try-route"
                title="Routing Preview"
                subtitle="Preview candidate rankings without an upstream LLM call."
              />

              <form
                onSubmit={(event) => {
                  event.preventDefault();
                  void runDryRoute();
                }}
                className="space-y-3 rounded-xl border border-border bg-card p-4 max-sm:space-y-4"
              >
                <div className="flex items-center gap-2">
                  <MethodLabel method="POST" />
                  <code className="font-mono text-xs text-foreground">
                    /route
                  </code>
                </div>

                <div className="space-y-1.5">
                  <label
                    htmlFor="dry-run-prompt"
                    className="text-xs font-medium text-foreground"
                  >
                    Prompt
                  </label>
                  <textarea
                    id="dry-run-prompt"
                    rows={3}
                    value={testPrompt}
                    onChange={(event) => setTestPrompt(event.target.value)}
                    onKeyDown={(event) => {
                      if (
                        (event.metaKey || event.ctrlKey) &&
                        event.key === "Enter"
                      ) {
                        event.preventDefault();
                        void runDryRoute();
                      }
                    }}
                    placeholder="Enter a prompt to route..."
                    className={cn(
                      "w-full resize-y rounded-lg border border-input bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:border-ring focus:outline-none",
                      focusRing,
                    )}
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {AUTO_PRESETS.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        aria-pressed={testPresetId === preset.id}
                        title={preset.description}
                        onClick={() => setTestPresetId(preset.id)}
                        className={cn(
                          "inline-flex h-8 items-center rounded-lg border px-3 text-xs font-medium transition-colors",
                          testPresetId === preset.id
                            ? "border-foreground bg-primary text-primary-foreground"
                            : "border-border bg-card text-muted-foreground hover:bg-accent hover:text-foreground",
                          focusRing,
                        )}
                      >
                        Auto · {preset.name}
                      </button>
                    ))}
                    <label
                      htmlFor="only-available"
                      className="inline-flex cursor-pointer items-center gap-2 pl-1 text-xs text-muted-foreground select-none"
                    >
                      <input
                        id="only-available"
                        type="checkbox"
                        checked={onlyAvailable}
                        onChange={(event) =>
                          setOnlyAvailable(event.target.checked)
                        }
                        className="size-3.5 cursor-pointer accent-foreground"
                      />
                      Only configured keys
                    </label>
                  </div>

                  <button
                    type="submit"
                    disabled={routeLoading || !testPrompt.trim()}
                    className={cn(
                      "inline-flex h-8 items-center gap-1.5 rounded-lg bg-primary px-3.5 text-xs font-medium text-primary-foreground transition-opacity hover:opacity-90 disabled:pointer-events-none disabled:opacity-40",
                      focusRing,
                    )}
                  >
                    {routeLoading ? (
                      <Loader2Icon className="size-3.5 animate-spin" />
                    ) : (
                      <PlayIcon className="size-3.5" />
                    )}
                    <span>{routeLoading ? "Routing…" : "Test /route"}</span>
                  </button>
                </div>
              </form>

              <div aria-live="polite" className="space-y-3">
                {routeError && (
                  <div role="alert">
                    <Callout
                      tone="danger"
                      icon={AlertCircleIcon}
                      title="Routing request failed"
                    >
                      {routeError}
                    </Callout>
                  </div>
                )}

                {routeResult && (
                  <div className="space-y-4 rounded-xl border border-border bg-card p-4">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-foreground">
                        Routing decision
                      </h3>
                      <span className="font-mono text-[11px] text-muted-foreground">
                        Top {Math.min(routeResult.ranked_candidates.length, 5)} of{" "}
                        {routeResult.ranked_candidates.length} candidates
                      </span>
                    </div>

                    <dl className="grid grid-cols-2 gap-x-4 gap-y-4 border-y border-border py-4 sm:gap-x-6">
                      <ResultMetric
                        label="Selected model"
                        value={getModelDisplayName(routeResult.selected_model)}
                        sub={routeResult.selected_model}
                        monoSub
                      />
                      <ResultMetric
                        label="Cluster match"
                        value={`#${routeResult.cluster_id} · ${routeResult.cluster_similarity.toFixed(3)}`}
                        sub="cosine similarity"
                      />
                      <ResultMetric
                        label="Routing latency"
                        value={`${(routeResult.embed_ms + routeResult.route_ms).toFixed(2)} ms`}
                        sub={`embed ${routeResult.embed_ms.toFixed(2)} ms · route ${routeResult.route_ms.toFixed(2)} ms`}
                      />
                      <ResultMetric
                        label="Routing parameters"
                        value={`λ ${routeResult.lam}`}
                        sub={`cost_norm: ${routeResult.cost_norm}`}
                      />
                    </dl>

                    {selectedUnavailable && (
                      <Callout tone="warning" icon={InfoIcon}>
                        {getModelDisplayName(routeResult.selected_model)} has no
                        configured key.
                        {fallbackCallable
                          ? ` Routed chat requests will fall back to ${getModelDisplayName(fallbackCallable)}.`
                          : " No candidate models currently have keys configured."}
                      </Callout>
                    )}

                    <div className="overflow-x-auto rounded-lg border border-border">
                      <table className="w-full border-collapse text-left text-xs max-sm:block">
                        <caption className="sr-only">
                          Ranked candidate models for the test prompt
                        </caption>
                        <thead className="border-b border-border bg-muted/50 font-mono text-[10px] tracking-wider text-muted-foreground uppercase max-sm:sr-only">
                          <tr>
                            <th className="px-3 py-2 font-medium">Model</th>
                            <th className="px-3 py-2 text-right font-medium">
                              Net score
                            </th>
                            <th className="px-3 py-2 text-right font-medium">
                              Est. acc
                            </th>
                            <th className="px-3 py-2 text-right font-medium">
                              Est. cost
                            </th>
                            <th className="px-3 py-2 text-right font-medium">
                              Status
                            </th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border max-sm:block">
                          {routeResult.ranked_candidates
                            .slice(0, 5)
                            .map((candidate) => {
                              const selected =
                                candidate.model === routeResult.selected_model;
                              return (
                                <tr
                                  key={candidate.model}
                                  className={cn(
                                    "max-sm:grid max-sm:grid-cols-3 max-sm:items-center max-sm:gap-x-2 max-sm:gap-y-3 max-sm:px-3 max-sm:py-4",
                                    selected && "bg-accent/50",
                                  )}
                                >
                                  <td className="px-3 py-2 max-sm:col-span-2 max-sm:col-start-1 max-sm:row-start-1 max-sm:p-0">
                                    <div className="font-medium text-foreground">
                                      {getModelDisplayName(candidate.model)}
                                    </div>
                                    <div className="font-mono text-[10px] text-muted-foreground">
                                      {candidate.model}
                                    </div>
                                  </td>
                                  <td className="px-3 py-2 text-right font-mono text-foreground tabular-nums max-sm:col-start-1 max-sm:row-start-2 max-sm:p-0 max-sm:text-left">
                                    <span className="hidden font-sans text-[10px] font-medium tracking-wider text-muted-foreground uppercase max-sm:block">
                                      Net score
                                    </span>
                                    {candidate.net_score.toFixed(4)}
                                  </td>
                                  <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums max-sm:col-start-2 max-sm:row-start-2 max-sm:p-0 max-sm:text-left">
                                    <span className="hidden font-sans text-[10px] font-medium tracking-wider text-muted-foreground uppercase max-sm:block">
                                      Est. acc
                                    </span>
                                    {(candidate.avg_acc * 100).toFixed(1)}%
                                  </td>
                                  <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums max-sm:col-start-3 max-sm:row-start-2 max-sm:p-0 max-sm:text-left">
                                    <span className="hidden font-sans text-[10px] font-medium tracking-wider text-muted-foreground uppercase max-sm:block">
                                      Est. cost
                                    </span>
                                    ${candidate.avg_cost_usd.toFixed(5)}
                                  </td>
                                  <td className="px-3 py-2 text-right font-mono max-sm:col-start-3 max-sm:row-start-1 max-sm:p-0">
                                    <span
                                      className={cn(
                                        candidate.health_status === "active"
                                          ? "text-emerald-700 dark:text-emerald-400"
                                          : candidate.health_status ===
                                              "inactive"
                                            ? "text-red-700 dark:text-red-400"
                                            : "text-muted-foreground",
                                      )}
                                    >
                                      {candidate.health_status === "active"
                                        ? "Active"
                                        : candidate.health_status === "inactive"
                                          ? "Inactive"
                                          : candidate.health_status ===
                                              "unavailable"
                                            ? "Unavailable"
                                            : "Checking"}
                                    </span>
                                  </td>
                                </tr>
                              );
                            })}
                        </tbody>
                      </table>
                    </div>

                  </div>
                )}
              </div>
            </section>

            {/* Endpoints & telemetry */}
            <section
              id="endpoints"
              aria-labelledby="endpoints-title"
              className="scroll-mt-6 space-y-5"
            >
              <SectionHeading
                id="endpoints"
                title="Endpoints & Telemetry"
                subtitle="HTTP routes and routing metadata exposed by the gateway."
              />

              <div className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-card">
                {ENDPOINTS.map((endpoint) => (
                  <div
                    key={`${endpoint.method} ${endpoint.path}`}
                    className="flex flex-col gap-2.5 px-4 py-4 sm:flex-row sm:gap-4 sm:py-3"
                  >
                    <div className="flex shrink-0 flex-wrap items-center gap-2 sm:w-64">
                      <MethodLabel method={endpoint.method} />
                      <code className="font-mono text-xs text-foreground">
                        {endpoint.path}
                      </code>
                      {endpoint.aliases?.map((alias) => (
                        <span
                          key={alias}
                          className="font-mono text-[11px] text-muted-foreground"
                        >
                          ({alias})
                        </span>
                      ))}
                    </div>
                    <p className="min-w-0 text-sm leading-relaxed text-muted-foreground">
                      {endpoint.description}
                    </p>
                  </div>
                ))}
              </div>

              <div className="space-y-3">
                <SubHeading title="Response headers" />
                <TableShell>
                  <table className="w-full border-collapse text-left max-sm:block">
                    <thead className="border-b border-border bg-muted/50 text-[11px] tracking-wider text-muted-foreground uppercase max-sm:sr-only">
                      <tr>
                        <th className="px-4 py-2.5 font-medium">Header</th>
                        <th className="px-4 py-2.5 font-medium">Description</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border text-sm max-sm:block">
                      {RESPONSE_HEADERS.map((header) => (
                        <tr
                          key={header.name}
                          className="max-sm:flex max-sm:flex-col max-sm:gap-1.5 max-sm:px-4 max-sm:py-4"
                        >
                          <td className="px-4 py-2.5 whitespace-nowrap max-sm:p-0">
                            <code className="font-mono text-xs text-foreground">
                              {header.name}
                            </code>
                          </td>
                          <td className="px-4 py-2.5 text-muted-foreground max-sm:p-0 max-sm:text-xs">
                            {header.desc}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </TableShell>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  Structured metadata is also included in the{" "}
                  <InlineCode>gateway_meta</InlineCode> object of non-streaming
                  JSON responses and the final SSE chunk.
                </p>
              </div>

              <div className="grid grid-cols-1 gap-x-8 gap-y-4 border-t border-border pt-4 md:grid-cols-2">
                <div className="space-y-1">
                  <h3 className="text-sm font-semibold text-foreground">
                    Authentication
                  </h3>
                  <p className="text-sm leading-relaxed text-muted-foreground">
                    Provider API keys are configured on the server, usually in{" "}
                    <InlineCode>.env</InlineCode>. The gateway does not check
                    client bearer tokens. SDKs that require an API key can use
                    any non-empty placeholder; the gateway uses its server-side
                    provider keys.
                  </p>
                </div>
                <div className="space-y-1">
                  <h3 className="text-sm font-semibold text-foreground">
                    Request requirements
                  </h3>
                  <p className="text-sm leading-relaxed text-muted-foreground">
                    Send at least one non-empty <InlineCode>user</InlineCode>{" "}
                    message. The gateway forwards <InlineCode>messages</InlineCode>,{" "}
                    <InlineCode>temperature</InlineCode>,{" "}
                    <InlineCode>max_tokens</InlineCode>, and{" "}
                    <InlineCode>stream</InlineCode> to the selected provider.
                  </p>
                </div>
              </div>
            </section>

            <section
              id="environment-variables"
              aria-labelledby="environment-variables-title"
              className="scroll-mt-6 space-y-5"
            >
              <SectionHeading
                id="environment-variables"
                title="Environment variables"
                subtitle="Backend settings and defaults."
              />
              <TableShell>
                <table className="w-full border-collapse text-left max-sm:block">
                  <thead className="border-b border-border bg-muted/50 text-[11px] tracking-wider text-muted-foreground uppercase max-sm:sr-only">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Variable</th>
                      <th className="px-4 py-2.5 font-medium">Default</th>
                      <th className="px-4 py-2.5 font-medium">Description</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border text-sm max-sm:block">
                    {ENV_ROWS.map((row) => (
                      <tr
                        key={row.name}
                        className="max-sm:flex max-sm:flex-col max-sm:gap-1.5 max-sm:px-4 max-sm:py-4"
                      >
                        <td className="px-4 py-2.5 align-top font-mono text-xs whitespace-nowrap text-foreground max-sm:whitespace-normal max-sm:break-words max-sm:p-0">
                          {row.name}
                        </td>
                        <td
                          className="max-w-[14rem] px-4 py-2.5 align-top font-mono text-xs text-muted-foreground max-sm:max-w-none max-sm:p-0"
                          title={row.def}
                        >
                          <span className="text-muted-foreground/80 sm:hidden">
                            Default:{" "}
                          </span>
                          <span className="break-words">
                            {renderBreakableCommas(row.def)}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 align-top text-muted-foreground max-sm:p-0">
                          {row.desc}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </TableShell>
            </section>

            <section
              id="conclusion"
              aria-labelledby="conclusion-title"
              className="scroll-mt-6 space-y-4"
            >
              <SectionHeading
                id="conclusion"
                title="Conclusion"
                subtitle="Centroid Router routes OpenAI-compatible chat requests to candidate models."
              />
              <p className="text-sm leading-relaxed text-muted-foreground">
                Choose a preset focused on accuracy or cost-saving for automatic
                routing, or specify a model ID to pin the request.
              </p>
            </section>

              </main>

              <footer className="mt-14 flex flex-col gap-2 border-t border-border pt-6 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
                <p>Centroid Router</p>
                <a
                  href="#overview"
                  onClick={(event) => {
                    event.preventDefault();
                    navigateToSection("overview");
                  }}
                  className={cn(
                    "rounded-sm transition-colors hover:text-foreground",
                    focusRing,
                  )}
                >
                  Back to top
                </a>
              </footer>
            </div>
          </div>
        </div>
      </div>
    );
  };
