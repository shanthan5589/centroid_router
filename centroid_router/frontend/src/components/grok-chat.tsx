import {
  ActionBarPrimitive,
  AuiIf,
  AttachmentPrimitive,
  ComposerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAuiState,
  useMessageTiming,
} from "@assistant-ui/react";
import {
  ArrowUpIcon,
  BookOpenIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  Coins,
  CopyIcon,
  CpuIcon,
  GithubIcon,
  Mic,
  PencilIcon,
  RefreshCwIcon,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  XIcon,
} from "lucide-react";
import { useEffect, useState, type FC } from "react";
import { CloneThreadShell } from "@/components/clone-thread-shell";
import { CentroidMark } from "@/components/icons/centroid-mark";
import { MarkdownText } from "@/components/assistant-ui/markdown-text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useAttachmentSrc } from "@/hooks/use-attachment-src";
import {
  AUTO_PRESETS,
  getModeDisplayName,
  getModelDisplayName,
  getProviderDisplayName,
  refreshModelsFromBackend,
  setSelectedModel,
  useRoutingStore,
  type GatewayMeta,
} from "@/lib/routing-store";

export const GrokChat: FC<{ onOpenDocs?: () => void }> = ({
  onOpenDocs,
}) => {
  return (
    <CloneThreadShell onOpenDocs={onOpenDocs}>
      <ThreadPrimitive.Root className="relative flex h-full flex-col items-stretch bg-[#fdfdfd] px-4 dark:bg-[#141414]">
        {onOpenDocs && (
          <div className="absolute top-3 right-4 z-10 inline-flex items-center gap-1.5">
            <a
              href="https://github.com/shanthan5589/centroid_router"
              target="_blank"
              rel="noreferrer"
              aria-label="Centroid Router on GitHub"
              title="Centroid Router on GitHub"
              className="inline-flex size-8 items-center justify-center rounded-full border border-[#e5e5e5] bg-[#f8f8f8] text-[#6b6b6b] transition-colors hover:bg-[#f0f0f0] hover:text-[#0d0d0d] dark:border-[#2a2a2a] dark:bg-[#212121] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white"
            >
              <GithubIcon className="size-4" />
            </a>
            <a
              href="/docs"
              onClick={(e) => {
                e.preventDefault();
                onOpenDocs();
              }}
              className="inline-flex h-8 items-center gap-1.5 rounded-full border border-[#e5e5e5] bg-[#f8f8f8] px-3 text-xs font-medium text-[#6b6b6b] transition-colors hover:bg-[#f0f0f0] hover:text-[#0d0d0d] dark:border-[#2a2a2a] dark:bg-[#212121] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white"
            >
              <BookOpenIcon className="size-3.5" />
              <span>API &amp; Docs</span>
            </a>
          </div>
        )}
        <AuiIf condition={(s) => s.thread.isEmpty}>
          <div className="flex h-full flex-col items-center justify-center">
            <CentroidMark className="mb-6 h-10 text-[#0d0d0d] dark:text-white" />
            <Composer />
          </div>
        </AuiIf>

        <AuiIf condition={(s) => s.thread.isEmpty === false}>
          <ThreadPrimitive.Viewport className="flex grow flex-col overflow-y-auto pt-16 pb-6">
            <ThreadPrimitive.Messages>
              {() => <ChatMessage />}
            </ThreadPrimitive.Messages>
          </ThreadPrimitive.Viewport>
          <Composer />
          <p className="mx-auto w-full max-w-3xl pb-2 text-center text-xs text-[#9a9a9a]">
            Centroid Router can make mistakes. Verify important information.
          </p>
        </AuiIf>
      </ThreadPrimitive.Root>
    </CloneThreadShell>
  );
};

const Composer: FC = () => {
  const isEmpty = useAuiState((s) => s.composer.isEmpty);
  const isRunning = useAuiState((s) => s.thread.isRunning);

  return (
    <ComposerPrimitive.Root
      className="group/composer mx-auto mb-3 w-full max-w-3xl"
      data-empty={isEmpty}
      data-running={isRunning}
    >
      <div className="overflow-hidden rounded-4xl bg-[#f8f8f8] ring-1 ring-[#e5e5e5] transition-shadow ring-inset focus-within:ring-[#d0d0d0] dark:bg-[#212121] dark:ring-[#2a2a2a] dark:focus-within:ring-[#3a3a3a]">
        <AuiIf condition={(s) => s.composer.attachments.length > 0}>
          <div className="flex flex-row flex-wrap gap-2 px-4 pt-3">
            <ComposerPrimitive.Attachments>
              {() => <GrokAttachment />}
            </ComposerPrimitive.Attachments>
          </div>
        </AuiIf>

        <div className="flex items-end gap-1 p-2">
          <ComposerPrimitive.AddAttachment className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-[#0d0d0d] outline-none transition-colors hover:bg-[#f0f0f0] focus-visible:outline-none dark:text-white dark:hover:bg-[#2a2a2a]">
            <PaperclipIcon />
          </ComposerPrimitive.AddAttachment>

          <ComposerPrimitive.Input
            placeholder="What do you want to know?"
            minRows={1}
            className="my-2 h-6 max-h-100 min-w-0 flex-1 resize-none bg-transparent text-base leading-6 text-[#0d0d0d] outline-none placeholder:text-[#9a9a9a] dark:text-white dark:placeholder:text-[#6b6b6b]"
          />

          <CentroidModelPicker />

          <div className="relative mb-0.5 h-9 w-9 shrink-0 rounded-full bg-[#0d0d0d] text-white dark:bg-white dark:text-[#0d0d0d]">
            <button
              type="button"
              className="absolute inset-0 flex items-center justify-center rounded-full outline-none transition-all duration-300 ease-out focus-visible:outline-none group-data-[empty=false]/composer:scale-0 group-data-[empty=false]/composer:opacity-0 group-data-[running=true]/composer:scale-0 group-data-[running=true]/composer:opacity-0"
              aria-label="Voice mode"
            >
              <Mic width={18} height={18} />
            </button>

            <ComposerPrimitive.Send className="absolute inset-0 flex items-center justify-center rounded-full outline-none transition-all duration-300 ease-out focus-visible:outline-none group-data-[empty=true]/composer:scale-0 group-data-[empty=true]/composer:opacity-0 group-data-[running=true]/composer:scale-0 group-data-[running=true]/composer:opacity-0">
              <ArrowUpIcon width={18} height={18} />
            </ComposerPrimitive.Send>

            <ComposerPrimitive.Cancel className="absolute inset-0 flex items-center justify-center rounded-full outline-none transition-all duration-300 ease-out focus-visible:outline-none group-data-[running=false]/composer:scale-0 group-data-[running=false]/composer:opacity-0">
              <Square width={14} height={14} fill="currentColor" />
            </ComposerPrimitive.Cancel>
          </div>
        </div>
      </div>
    </ComposerPrimitive.Root>
  );
};

function PaperclipIcon() {
  return (
    <svg
      width={18}
      height={18}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="m16 6-8.414 8.586a2 2 0 0 0 2.829 2.829l8.414-8.586a4 4 0 1 0-5.657-5.657l-8.379 8.551a6 6 0 1 0 8.485 8.485l8.379-8.551" />
    </svg>
  );
}

const PRESET_ICONS = {
  "auto-accurate": Sparkles,
  "auto-cost-saving": Coins,
} as const;

const CentroidModelPicker: FC = () => {
  const { selectedModel, candidates } = useRoutingStore();
  const [showMoreModels, setShowMoreModels] = useState(false);

  useEffect(() => {
    void refreshModelsFromBackend();
  }, []);

  const matchedPreset = AUTO_PRESETS.find((p) => p.id === selectedModel);
  const matchedCandidate = candidates.find((c) => c.id === selectedModel);

  const CurrentIcon = matchedPreset
    ? PRESET_ICONS[matchedPreset.id]
    : CpuIcon;
  const triggerLabel = matchedPreset
    ? getModeDisplayName(matchedPreset.id)
    : getModelDisplayName(matchedCandidate?.id ?? selectedModel);
  const renderCandidateItems = (compact = false) =>
    candidates.map((cand) => {
      const isSelected = cand.id === selectedModel;
      return (
        <DropdownMenuItem
          key={cand.id}
          disabled={!cand.available}
          onClick={() => cand.available && setSelectedModel(cand.id)}
          className={`flex items-center gap-2.5 ${compact ? "py-1" : "py-1.5"}`}
        >
          <span className="flex size-3.5 shrink-0 items-center justify-center text-[#0d0d0d] dark:text-white">
            {isSelected ? <CheckIcon className="size-3.5" /> : null}
          </span>
          <span className="min-w-0 flex-1 truncate text-sm text-foreground">
            {getModelDisplayName(cand.id)}
          </span>
        </DropdownMenuItem>
      );
    });

  return (
    <DropdownMenu
      onOpenChange={(open) => {
        if (open) void refreshModelsFromBackend();
        else setShowMoreModels(false);
      }}
    >
      <DropdownMenuTrigger
        aria-label={`Selected mode: ${triggerLabel}`}
        className="mb-0.5 flex h-9 shrink-0 items-center gap-2 rounded-full px-2.5 text-[#0d0d0d] outline-none hover:bg-[#f0f0f0] focus:outline-none focus-visible:outline-none dark:text-white dark:hover:bg-[#2a2a2a]"
      >
        <CurrentIcon width={18} height={18} className="shrink-0" />
        <div className="hidden items-center gap-1 overflow-hidden transition-[max-width,opacity] duration-300 group-data-[empty=false]/composer:max-w-0 group-data-[empty=false]/composer:opacity-0 group-data-[empty=true]/composer:max-w-44 group-data-[empty=true]/composer:opacity-100 sm:flex">
          <span className="truncate text-sm font-semibold whitespace-nowrap">
            {triggerLabel}
          </span>
          <ChevronDownIcon width={16} height={16} className="shrink-0" />
        </div>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        side="bottom"
        className="min-w-60 max-sm:overflow-x-hidden max-sm:overflow-y-auto"
      >
        {showMoreModels ? (
          <>
            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                setShowMoreModels(false);
              }}
              className="gap-2 text-sm font-medium text-foreground"
            >
              <ChevronLeftIcon className="size-4" />
              <span>Back to modes</span>
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            {renderCandidateItems(true)}
          </>
        ) : (
          <>
            {AUTO_PRESETS.map((preset) => {
              const Icon = PRESET_ICONS[preset.id];
              const isSelected = preset.id === selectedModel;
              return (
                <DropdownMenuItem
                  key={preset.id}
                  onClick={() => setSelectedModel(preset.id)}
                  className="flex items-start gap-3"
                >
                  <span className="mt-0.5 flex size-4 items-center justify-center text-[#0d0d0d] dark:text-white">
                    {isSelected ? (
                      <CheckIcon className="size-4" />
                    ) : (
                      <Icon width={14} height={14} />
                    )}
                  </span>
                  <span className="flex flex-1 flex-col">
                    <span className="text-sm text-foreground">
                      {preset.name}
                    </span>
                    <span className="text-xs text-muted-foreground">
                      {preset.description}
                    </span>
                  </span>
                </DropdownMenuItem>
              );
            })}

            <DropdownMenuSeparator />

            <DropdownMenuItem
              onSelect={(event) => {
                event.preventDefault();
                setShowMoreModels(true);
              }}
              className="text-sm text-foreground sm:hidden"
            >
              <span>More models</span>
              <ChevronRightIcon className="ml-auto size-4 text-[#6b6b6b] dark:text-[#9a9a9a]" />
            </DropdownMenuItem>

            <DropdownMenuSub>
              <DropdownMenuSubTrigger className="hidden text-sm text-foreground sm:flex">
                <span>More models</span>
              </DropdownMenuSubTrigger>
              <DropdownMenuSubContent className="min-w-72">
                {renderCandidateItems()}
              </DropdownMenuSubContent>
            </DropdownMenuSub>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
};

const ChatMessage: FC = () => {
  return (
    <MessagePrimitive.Root className="group/message relative mx-auto mb-2 flex w-full max-w-3xl flex-col pb-0.5">
      <AuiIf condition={(s) => s.message.role === "user"}>
        <div className="flex flex-col items-end">
          <div className="relative max-w-[90%] rounded-3xl rounded-br-lg border border-[#e5e5e5] bg-[#f0f0f0] px-4 py-3 text-[#0d0d0d] dark:border-[#2a2a2a] dark:bg-[#1a1a1a] dark:text-white">
            <div className="prose prose-sm max-w-none font-sans dark:prose-invert prose-p:my-0 wrap-break-word text-[#0d0d0d] dark:text-white">
              <MessagePrimitive.Parts>
                {({ part }) => {
                  if (part.type === "text") return <MarkdownText />;
                  return null;
                }}
              </MessagePrimitive.Parts>
            </div>
          </div>
          <div className="mt-1 flex h-8 items-center justify-end gap-0.5 opacity-0 transition-opacity group-focus-within/message:opacity-100 group-hover/message:opacity-100">
            <ActionBarPrimitive.Root className="flex items-center gap-0.5">
              <ActionBarPrimitive.Edit className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <PencilIcon width={16} height={16} />
              </ActionBarPrimitive.Edit>
              <ActionBarPrimitive.Copy className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <CopyIcon width={16} height={16} />
              </ActionBarPrimitive.Copy>
            </ActionBarPrimitive.Root>
          </div>
        </div>
      </AuiIf>

      <AuiIf condition={(s) => s.message.role === "assistant"}>
        <div className="flex flex-col items-start">
          <div className="w-full max-w-none">
            <div className="prose prose-sm max-w-none font-sans dark:prose-invert prose-li:my-1 prose-ol:my-1 prose-p:my-2 prose-ul:my-1 wrap-break-word text-[#0d0d0d] dark:text-[#e5e5e5]">
              <MessagePrimitive.Parts>
                {({ part }) => {
                  if (part.type === "text") return <MarkdownText />;
                  return null;
                }}
              </MessagePrimitive.Parts>
            </div>
            <MessagePrimitive.Error>
              <ErrorPrimitive.Root className="mt-2 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-200">
                <ErrorPrimitive.Message className="line-clamp-3" />
              </ErrorPrimitive.Root>
            </MessagePrimitive.Error>
          </div>
          <div className="mt-1 flex h-8 w-full items-center justify-start gap-0.5 opacity-0 transition-opacity group-focus-within/message:opacity-100 group-hover/message:opacity-100">
            <ActionBarPrimitive.Root className="-ml-2 flex items-center gap-0.5">
              <ActionBarPrimitive.Reload className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <RefreshCwIcon width={16} height={16} />
              </ActionBarPrimitive.Reload>
              <ActionBarPrimitive.Copy className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <CopyIcon width={16} height={16} />
              </ActionBarPrimitive.Copy>
              <ActionBarPrimitive.FeedbackPositive className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <ThumbsUp width={16} height={16} />
              </ActionBarPrimitive.FeedbackPositive>
              <ActionBarPrimitive.FeedbackNegative className="flex h-8 w-8 items-center justify-center rounded-full text-[#6b6b6b] transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white">
                <ThumbsDown width={16} height={16} />
              </ActionBarPrimitive.FeedbackNegative>
              <MessageTimingDisplay />
              <CentroidTelemetryDisplay />
            </ActionBarPrimitive.Root>
          </div>
        </div>
      </AuiIf>
    </MessagePrimitive.Root>
  );
};

const formatTime = (ms: number | undefined) => {
  if (ms === undefined) return null;
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
};

const formatMs = (ms: number | undefined) => {
  if (ms === undefined) return "\u2014";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
};

const formatUsd = (usd: number | null | undefined) => {
  if (usd === null || usd === undefined) return "\u2014";
  if (usd === 0) return "$0.00";
  if (usd < 0.0001) return `$${usd.toFixed(6)}`;
  return `$${usd.toFixed(4)}`;
};

const MessageTimingDisplay: FC = () => {
  const timing = useMessageTiming();
  if (!timing?.totalStreamTime) return null;

  const totalTimeText = formatTime(timing.totalStreamTime);
  if (!totalTimeText) return null;

  return (
    <div className="group/timing relative">
      <button
        type="button"
        className="ml-1 flex h-auto items-center justify-center rounded-md px-1.5 py-0.5 font-mono text-xs text-[#6b6b6b] tabular-nums transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white"
      >
        {totalTimeText}
      </button>
      <div className="pointer-events-none absolute bottom-full left-0 z-10 mb-2 scale-95 rounded-lg border border-[#e5e5e5] bg-white px-3 py-2 opacity-0 shadow-md transition-all group-hover/timing:pointer-events-auto group-hover/timing:scale-100 group-hover/timing:opacity-100 dark:border-[#2a2a2a] dark:bg-[#1a1a1a]">
        <div className="grid min-w-[140px] gap-1.5 text-xs">
          {timing.firstTokenTime !== undefined && (
            <div className="flex items-center justify-between gap-4">
              <span className="text-[#6b6b6b] dark:text-[#9a9a9a]">
                First token
              </span>
              <span className="font-mono text-[#0d0d0d] tabular-nums dark:text-white">
                {formatMs(timing.firstTokenTime)}
              </span>
            </div>
          )}
          <div className="flex items-center justify-between gap-4">
            <span className="text-[#6b6b6b] dark:text-[#9a9a9a]">Total</span>
            <span className="font-mono text-[#0d0d0d] tabular-nums dark:text-white">
              {formatMs(timing.totalStreamTime)}
            </span>
          </div>
          {timing.tokensPerSecond !== undefined && (
            <div className="flex items-center justify-between gap-4">
              <span className="text-[#6b6b6b] dark:text-[#9a9a9a]">Speed</span>
              <span className="font-mono text-[#0d0d0d] tabular-nums dark:text-white">
                {timing.tokensPerSecond.toFixed(1)} tok/s
              </span>
            </div>
          )}
          {timing.totalChunks > 0 && (
            <div className="flex items-center justify-between gap-4">
              <span className="text-[#6b6b6b] dark:text-[#9a9a9a]">Chunks</span>
              <span className="font-mono text-[#0d0d0d] tabular-nums dark:text-white">
                {timing.totalChunks}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

const CentroidTelemetryDisplay: FC = () => {
  const meta = useAuiState(
    (s) =>
      (s.message.metadata?.custom as { centroidMeta?: GatewayMeta } | undefined)
        ?.centroidMeta,
  );
  if (!meta) return null;

  const hasActualCost = meta.actual_cost_usd != null;
  const displayCost = hasActualCost
    ? meta.actual_cost_usd
    : meta.expected_cluster_cost_usd;

  return (
    <div className="group/route relative">
      <button
        type="button"
        className="ml-1 flex h-auto items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-xs text-[#6b6b6b] tabular-nums transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:bg-[#2a2a2a] dark:hover:text-white"
      >
        <span>{getModelDisplayName(meta.selected_model)}</span>
        {meta.fallback_used && (
          <span className="text-[10px] opacity-75">· fallback</span>
        )}
      </button>
      <div className="pointer-events-none absolute bottom-full left-0 z-10 mb-2 scale-95 rounded-lg border border-[#e5e5e5] bg-white px-3 py-2 opacity-0 shadow-md transition-all group-hover/route:pointer-events-auto group-hover/route:scale-100 group-hover/route:opacity-100 dark:border-[#2a2a2a] dark:bg-[#1a1a1a]">
        <div className="grid min-w-[240px] gap-1.5 text-xs">
          <div className="flex items-center justify-between gap-4">
            <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
              Model
            </span>
            <span className="font-mono whitespace-nowrap text-[#0d0d0d] dark:text-white">
              {getModelDisplayName(meta.selected_model)}
            </span>
          </div>
          {meta.provider && (
            <div className="flex items-center justify-between gap-4">
              <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
                Provider
              </span>
              <span className="font-mono whitespace-nowrap text-[#0d0d0d] dark:text-white">
                {getProviderDisplayName(meta.provider)}
              </span>
            </div>
          )}
          <div className="flex items-center justify-between gap-4">
            <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
              Mode
            </span>
            <span className="font-mono whitespace-nowrap text-[#0d0d0d] tabular-nums dark:text-white">
              {getModeDisplayName(meta.mode)}
            </span>
          </div>
          {displayCost != null && (
            <div className="flex items-center justify-between gap-4">
              <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
                {hasActualCost ? "Actual cost" : "Est. cost"}
              </span>
              <span className="font-mono whitespace-nowrap text-[#0d0d0d] tabular-nums dark:text-white">
                {formatUsd(displayCost)}
              </span>
            </div>
          )}
          {meta.usage && (
            <div className="flex items-center justify-between gap-4">
              <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
                Tokens
              </span>
              <span className="font-mono whitespace-nowrap text-[#0d0d0d] tabular-nums dark:text-white">
                {meta.usage.total_tokens ||
                  meta.usage.prompt_tokens + meta.usage.completion_tokens}{" "}
                ({meta.usage.prompt_tokens} in · {meta.usage.completion_tokens}{" "}
                out)
              </span>
            </div>
          )}
          {meta.fallback_used && (
            <div className="flex items-center justify-between gap-4">
              <span className="whitespace-nowrap text-[#6b6b6b] dark:text-[#9a9a9a]">
                Fallback
              </span>
              <span className="font-mono whitespace-nowrap text-[#0d0d0d] dark:text-white">
                {meta.attempts?.length
                  ? `Yes (${meta.attempts.length} attempts)`
                  : "Yes"}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

const GrokAttachment: FC = () => {
  const src = useAttachmentSrc();

  return (
    <AttachmentPrimitive.Root className="group/attachment relative">
      <div className="flex h-12 items-center gap-2 overflow-hidden rounded-xl border border-[#e5e5e5] bg-[#f0f0f0] p-0.5 transition-colors hover:border-[#d0d0d0] dark:border-[#2a2a2a] dark:bg-[#252525] dark:hover:border-[#3a3a3a]">
        <AuiIf condition={(s) => s.attachment.type === "image"}>
          {src ? (
            <img
              className="h-full w-12 rounded-[9px] object-cover"
              alt="Attachment"
              src={src}
            />
          ) : (
            <div className="flex h-full w-12 items-center justify-center rounded-[9px] bg-[#e5e5e5] text-[#6b6b6b] dark:bg-[#3a3a3a] dark:text-[#9a9a9a]">
              <AttachmentPrimitive.unstable_Thumb className="text-xs" />
            </div>
          )}
        </AuiIf>
        <AuiIf condition={(s) => s.attachment.type !== "image"}>
          <div className="flex h-full w-12 items-center justify-center rounded-[9px] bg-[#e5e5e5] text-[#6b6b6b] dark:bg-[#3a3a3a] dark:text-[#9a9a9a]">
            <AttachmentPrimitive.unstable_Thumb className="text-xs" />
          </div>
        </AuiIf>
      </div>
      <AttachmentPrimitive.Remove className="absolute -top-1.5 -right-1.5 flex h-6 w-6 scale-50 items-center justify-center rounded-full border border-[#e5e5e5] bg-white text-[#6b6b6b] opacity-0 transition-all group-hover/attachment:scale-100 group-hover/attachment:opacity-100 hover:bg-[#f5f5f5] hover:text-[#0d0d0d] dark:border-[#3a3a3a] dark:bg-[#1a1a1a] dark:text-[#9a9a9a] dark:hover:bg-[#252525] dark:hover:text-white">
        <XIcon width={14} height={14} />
      </AttachmentPrimitive.Remove>
    </AttachmentPrimitive.Root>
  );
};
