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
      <path
        d="M16.5 18H26.5"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.38"
      />
      <path
        d="M16.5 18L26 25.8"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        opacity="0.38"
      />
      <path
        d="M10.5 18H16.5L26 10.2"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="8" cy="18" r="3" fill="currentColor" opacity="0.75" />
      <circle cx="27.5" cy="9" r="3.6" fill="currentColor" />
      <circle cx="28" cy="18" r="2.2" fill="currentColor" opacity="0.48" />
      <circle cx="27.5" cy="27" r="2.2" fill="currentColor" opacity="0.48" />
    </svg>
    <span className="text-[28px] leading-none font-semibold tracking-tight whitespace-nowrap">
      Centroid Router
    </span>
  </div>
);
