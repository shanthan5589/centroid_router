import {
  ThreadListItemPrimitive,
  ThreadListPrimitive,
  useAuiState,
} from "@assistant-ui/react";
import { ArchiveIcon, PlusIcon, SearchIcon } from "lucide-react";
import type { ComponentProps, FC } from "react";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { cn } from "@/lib/utils";

export const ThreadListRoot: FC<ComponentProps<"div">> = ({
  className,
  children,
  ...props
}) => (
  <ThreadListPrimitive.Root
    className={cn("flex flex-col gap-1.5 text-foreground", className)}
    {...props}
  >
    {children}
  </ThreadListPrimitive.Root>
);

export const ThreadListNew: FC<{
  className?: string;
  labelClassName?: string;
}> = ({ className, labelClassName }) => (
  <ThreadListPrimitive.New asChild>
    <button
      type="button"
      data-slot="aui_thread-list-new"
      className={cn(
        "flex h-9 items-center justify-start rounded-lg text-sm font-medium text-foreground transition-colors hover:bg-accent",
        className,
      )}
    >
      <PlusIcon className="size-4 shrink-0" />
      <span className={cn("truncate whitespace-nowrap", labelClassName)}>
        New Thread
      </span>
    </button>
  </ThreadListPrimitive.New>
);

export const ThreadListSearch: FC<{
  value: string;
  onValueChange: (val: string) => void;
}> = ({ value, onValueChange }) => (
  <div className="relative my-1">
    <SearchIcon className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
    <input
      type="search"
      value={value}
      onChange={(e) => onValueChange(e.target.value)}
      placeholder="Search chats..."
      aria-label="Search chats"
      className="h-8 w-full rounded-lg border border-border bg-background pr-2.5 pl-8 text-xs text-foreground outline-none placeholder:text-muted-foreground focus:border-ring"
    />
  </div>
);

const ThreadListItem: FC<{ searchQuery?: string }> = ({ searchQuery = "" }) => {
  const title = useAuiState(
    (s) => (s.threadListItem as { title?: string }).title || "New Chat",
  );
  if (
    searchQuery &&
    !title.toLowerCase().includes(searchQuery.trim().toLowerCase())
  ) {
    return null;
  }

  return (
    <ThreadListItemPrimitive.Root className="group flex items-center gap-1 rounded-lg transition-colors hover:bg-accent data-[active]:bg-accent">
      <ThreadListItemPrimitive.Trigger
        data-slot="aui_thread-list-item-trigger"
        className="flex min-w-0 flex-1 items-center px-2.5 py-2 text-start text-sm text-foreground"
      >
        <span className="truncate">
          <ThreadListItemPrimitive.Title fallback="New Chat" />
        </span>
      </ThreadListItemPrimitive.Trigger>
      <ThreadListItemPrimitive.Archive asChild>
        <TooltipIconButton
          tooltip="Archive thread"
          side="right"
          className="mr-1 size-7 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100 hover:text-foreground"
        >
          <ArchiveIcon className="size-3.5" />
        </TooltipIconButton>
      </ThreadListItemPrimitive.Archive>
    </ThreadListItemPrimitive.Root>
  );
};

export const ThreadListItems: FC<{
  searchQuery?: string;
  className?: string;
  "aria-hidden"?: boolean;
  inert?: boolean;
}> = ({ searchQuery = "", className, ...rest }) => (
  <div className={cn("flex flex-col gap-0.5", className)} {...rest}>
    <ThreadListPrimitive.Items>
      {() => <ThreadListItem searchQuery={searchQuery} />}
    </ThreadListPrimitive.Items>
  </div>
);

export const ThreadList: FC = () => (
  <ThreadListRoot>
    <ThreadListNew className="w-full gap-2 px-2.5" />
    <ThreadListItems />
  </ThreadListRoot>
);
