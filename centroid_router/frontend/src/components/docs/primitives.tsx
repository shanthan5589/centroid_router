import { LinkIcon, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export const focusRing =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background";

export function InlineCode({ children }: { children: ReactNode }) {
  return (
    <code className="font-mono text-[0.9em] text-foreground">
      {children}
    </code>
  );
}

export function SectionHeading({
  id,
  title,
  subtitle,
}: {
  id: string;
  title: string;
  subtitle: string;
}) {
  return (
    <div className="space-y-1.5">
      <div className="group flex items-center gap-2">
        <h2
          id={`${id}-title`}
          className="text-2xl font-semibold tracking-tight text-foreground"
        >
          {title}
        </h2>
        <a
          href={`#${id}`}
          aria-label={`Link to ${title}`}
          className={cn(
            "rounded-md p-1 text-muted-foreground opacity-60 transition-opacity hover:text-foreground focus-visible:opacity-100 sm:opacity-0 sm:group-hover:opacity-100 sm:focus-visible:opacity-100",
            focusRing,
          )}
        >
          <LinkIcon className="size-4" />
        </a>
      </div>
      <p className="max-w-2xl text-sm leading-relaxed text-muted-foreground">
        {subtitle}
      </p>
    </div>
  );
}

export function SubHeading({
  title,
  description,
}: {
  title: string;
  description?: string;
}) {
  return (
    <div className="space-y-1">
      <h3 className="text-base font-semibold tracking-tight text-foreground">
        {title}
      </h3>
      {description && (
        <p className="text-sm leading-relaxed text-muted-foreground">
          {description}
        </p>
      )}
    </div>
  );
}

const BADGE_TONES = {
  default: "border-border bg-muted/60 text-muted-foreground",
  success:
    "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  info: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
  danger: "border-red-500/30 bg-red-500/10 text-red-700 dark:text-red-300",
} as const;

export function Badge({
  children,
  tone = "default",
  className,
}: {
  children: ReactNode;
  tone?: keyof typeof BADGE_TONES;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[11px] leading-4 font-medium",
        BADGE_TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

const CALLOUT_TONES = {
  default: {
    wrapper: "border-border bg-muted/50 text-muted-foreground",
    icon: "text-muted-foreground",
  },
  info: {
    wrapper: "border-sky-500/25 bg-sky-500/[0.06] text-muted-foreground",
    icon: "text-sky-600 dark:text-sky-400",
  },
  success: {
    wrapper:
      "border-emerald-500/25 bg-emerald-500/[0.06] text-muted-foreground",
    icon: "text-emerald-600 dark:text-emerald-400",
  },
  warning: {
    wrapper: "border-amber-500/30 bg-amber-500/10 text-amber-900 dark:text-amber-200",
    icon: "text-amber-600 dark:text-amber-400",
  },
  danger: {
    wrapper: "border-red-500/30 bg-red-500/10 text-red-800 dark:text-red-200",
    icon: "text-red-600 dark:text-red-400",
  },
} as const;

export function Callout({
  icon: Icon,
  title,
  tone = "default",
  children,
}: {
  icon?: LucideIcon;
  title?: string;
  tone?: keyof typeof CALLOUT_TONES;
  children: ReactNode;
}) {
  const styles = CALLOUT_TONES[tone];
  return (
    <div
      className={cn(
        "flex gap-3 rounded-xl border px-4 py-3.5 text-sm",
        styles.wrapper,
      )}
    >
      {Icon && (
        <Icon className={cn("mt-0.5 size-4 shrink-0", styles.icon)} />
      )}
      <div className="min-w-0 space-y-1">
        {title && (
          <div className="font-medium text-foreground">{title}</div>
        )}
        <div className="leading-relaxed">{children}</div>
      </div>
    </div>
  );
}
