import "@assistant-ui/react-markdown/styles/dot.css";
import "katex/dist/katex.min.css";

import {
  MarkdownTextPrimitive,
  memoizeMarkdownComponents,
  useIsMarkdownCodeBlock,
  type CodeHeaderProps,
  type SyntaxHighlighterProps,
} from "@assistant-ui/react-markdown";
import { CheckIcon, CopyIcon } from "lucide-react";
import { memo, useRef, useState, type ComponentProps, type FC } from "react";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { cn } from "@/lib/utils";

function useCopyToClipboard(duration = 2000) {
  const [isCopied, setIsCopied] = useState(false);

  const copyToClipboard = (value: string) => {
    if (!value) return;
    navigator.clipboard.writeText(value).then(() => {
      setIsCopied(true);
      window.setTimeout(() => setIsCopied(false), duration);
    });
  };

  return { isCopied, copyToClipboard };
}

const CodeHeader: FC<CodeHeaderProps> = ({ language, code }) => {
  const { isCopied, copyToClipboard } = useCopyToClipboard();

  return (
    <div className="flex items-center justify-between rounded-t-xl border border-[#e5e5e5] bg-[#f4f4f4] px-3.5 py-1.5 text-xs text-[#6b6b6b] dark:border-[#2a2a2a] dark:bg-[#1e1e1e] dark:text-[#9a9a9a]">
      <span className="font-mono lowercase">{language || "text"}</span>
      <button
        type="button"
        onClick={() => copyToClipboard(code)}
        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 transition-colors hover:bg-[#e5e5e5] hover:text-[#0d0d0d] dark:hover:bg-[#2a2a2a] dark:hover:text-white"
        aria-label="Copy code"
      >
        {isCopied ? (
          <CheckIcon className="size-3.5" />
        ) : (
          <CopyIcon className="size-3.5" />
        )}
      </button>
    </div>
  );
};

const SyntaxHighlighter: FC<SyntaxHighlighterProps> = ({ code }) => (
  <pre className="m-0 overflow-x-auto rounded-t-none rounded-b-xl border border-t-0 border-[#e5e5e5] bg-[#fafafa] p-3.5 text-[13px] leading-relaxed text-[#0d0d0d] dark:border-[#2a2a2a] dark:bg-[#181818] dark:text-[#e5e5e5]">
    <code>{code}</code>
  </pre>
);

function MarkdownTable({
  className,
  children,
  ...props
}: ComponentProps<"table">) {
  const ref = useRef<HTMLTableElement>(null);
  const { isCopied, copyToClipboard } = useCopyToClipboard();

  const copy = () => {
    const table = ref.current;
    if (!table) return;
    const rows = [...table.querySelectorAll("tr")].map((row) =>
      [...row.querySelectorAll("th, td")].map((cell) =>
        (cell.textContent ?? "").replace(/\s+/g, " ").trim(),
      ),
    );
    if (rows.length === 0) return;
    const width = Math.max(...rows.map((r) => r.length));
    const pad = (row: string[]) =>
      `| ${Array.from({ length: width }, (_, i) => row[i] ?? "").join(" | ")} |`;
    const [header, ...body] = rows;
    copyToClipboard(
      [
        pad(header!),
        `| ${Array.from({ length: width }, () => "---").join(" | ")} |`,
        ...body.map(pad),
      ].join("\n"),
    );
  };

  return (
    <figure className="my-3 rounded-xl border border-[#e5e5e5] dark:border-[#2a2a2a]">
      <div className="flex h-8 items-center justify-between border-b border-[#e5e5e5] bg-[#f4f4f4] px-3 rounded-t-xl dark:border-[#2a2a2a] dark:bg-[#1e1e1e]">
        <span className="font-mono text-[11px] text-[#6b6b6b] dark:text-[#9a9a9a]">
          table
        </span>
        <button
          type="button"
          onClick={copy}
          aria-label="Copy table as markdown"
          className="grid size-6 place-items-center rounded text-[#6b6b6b] transition-colors hover:text-[#0d0d0d] dark:text-[#9a9a9a] dark:hover:text-white"
        >
          {isCopied ? (
            <CheckIcon className="size-3.5" />
          ) : (
            <CopyIcon className="size-3.5" />
          )}
        </button>
      </div>
      <div className="overflow-x-auto">
        <table
          ref={ref}
          className={cn(
            "w-full border-separate border-spacing-0 text-[13px]",
            className,
          )}
          {...props}
        >
          {children}
        </table>
      </div>
    </figure>
  );
}

const defaultComponents = memoizeMarkdownComponents({
  CodeHeader,
  SyntaxHighlighter,
  h1: ({ className, ...props }) => (
    <h1
      className={cn(
        "mt-5 mb-2 scroll-m-20 text-xl font-semibold first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h2: ({ className, ...props }) => (
    <h2
      className={cn(
        "mt-5 mb-2 scroll-m-20 text-lg font-semibold first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  h3: ({ className, ...props }) => (
    <h3
      className={cn(
        "mt-4 mb-1.5 scroll-m-20 text-base font-semibold first:mt-0 last:mb-0",
        className,
      )}
      {...props}
    />
  ),
  p: ({ className, ...props }) => (
    <p
      className={cn("my-2 leading-relaxed first:mt-0 last:mb-0", className)}
      {...props}
    />
  ),
  a: ({ className, ...props }) => (
    <a
      target="_blank"
      rel="noreferrer"
      className={cn(
        "text-foreground underline underline-offset-2 hover:opacity-80",
        className,
      )}
      {...props}
    />
  ),
  blockquote: ({ className, ...props }) => (
    <blockquote
      className={cn(
        "my-3 border-s-2 border-muted-foreground/30 ps-4 text-muted-foreground",
        className,
      )}
      {...props}
    />
  ),
  ul: ({ className, ...props }) => (
    <ul
      className={cn("my-1.5 ms-4 list-disc [&>li]:my-0.5", className)}
      {...props}
    />
  ),
  ol: ({ className, ...props }) => (
    <ol
      className={cn("my-1.5 ms-4 list-decimal [&>li]:my-0.5", className)}
      {...props}
    />
  ),
  table: ({ className, ...props }) => (
    <MarkdownTable className={className} {...props} />
  ),
  th: ({ className, ...props }) => (
    <th
      className={cn(
        "border-b border-border px-3 py-1.5 text-start font-medium",
        className,
      )}
      {...props}
    />
  ),
  td: ({ className, ...props }) => (
    <td
      className={cn("border-b border-border px-3 py-1.5 text-start", className)}
      {...props}
    />
  ),
  pre: ({ className, ...props }) => (
    <pre
      className={cn(
        "my-3 overflow-x-auto rounded-xl border border-border bg-muted/40 p-3.5 text-[13px] leading-relaxed",
        className,
      )}
      {...props}
    />
  ),
  code: function Code({ className, ...props }) {
    const isCodeBlock = useIsMarkdownCodeBlock();
    return (
      <code
        className={cn(
          !isCodeBlock &&
            "rounded-md bg-muted px-1.5 py-0.5 font-mono text-[0.85em]",
          className,
        )}
        {...props}
      />
    );
  },
});

const remarkPlugins = [remarkGfm, remarkMath];
const rehypePlugins = [rehypeKatex];

const MarkdownTextImpl: FC = () => (
  <MarkdownTextPrimitive
    remarkPlugins={remarkPlugins}
    rehypePlugins={rehypePlugins}
    className="aui-md [&_.katex-display]:overflow-x-auto [&_.katex-display]:overflow-y-hidden [&_.katex-display]:py-1"
    components={defaultComponents}
  />
);

export const MarkdownText = memo(MarkdownTextImpl);
