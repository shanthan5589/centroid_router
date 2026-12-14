import type { FC } from "react";
import { cn } from "@/lib/utils";

export const CentroidMark: FC<{ className?: string }> = ({ className }) => (
  <div className={cn("inline-flex items-center gap-3 select-none", className)}>
    <svg
      viewBox="0 0 36 36"
      fill="none"
      className="h-9 w-9 shrink-0"
      aria-hidden="true"
    >
      <circle cx="18" cy="18" r="14" stroke="currentColor" strokeWidth="2.2" />
      <circle cx="18" cy="18" r="4" fill="currentColor" />
      <circle cx="28" cy="11" r="2.2" fill="currentColor" opacity="0.7" />
      <circle cx="9" cy="24" r="2.2" fill="currentColor" opacity="0.7" />
      <path
        d="M18 18L26.5 12.2M18 18L10.5 23"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        opacity="0.55"
      />
    </svg>
    <span className="text-[28px] font-semibold tracking-tight leading-none">
      CentroidRouter
    </span>
  </div>
);
