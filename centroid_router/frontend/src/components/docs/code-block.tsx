import { CheckIcon, CopyIcon } from "lucide-react";
import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FC,
  type KeyboardEvent,
} from "react";
import { cn } from "@/lib/utils";
import { focusRing } from "@/components/docs/primitives";

async function copyTextToClipboard(text: string) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall through to the legacy copy path.
    }
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.select();
  const copied = document.execCommand("copy");
  textarea.remove();
  if (!copied) throw new Error("Copy failed");
}

export function CopyButton({
  value,
  label = "Copy",
  copiedLabel = "Copied",
  iconOnly = false,
  variant = "ghost",
  className,
}: {
  value: string;
  label?: string;
  copiedLabel?: string;
  iconOnly?: boolean;
  variant?: "ghost" | "outline";
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const timeoutRef = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timeoutRef.current), []);

  const handleCopy = async () => {
    if (!value) return;
    try {
      await copyTextToClipboard(value);
      setCopied(true);
      window.clearTimeout(timeoutRef.current);
      timeoutRef.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard access can be denied by the browser; fail quietly.
    }
  };

  const Icon = copied ? CheckIcon : CopyIcon;

  return (
    <button
      type="button"
      onClick={() => void handleCopy()}
      aria-label={copied ? copiedLabel : label}
      title={copied ? copiedLabel : label}
      className={cn(
        "inline-flex items-center justify-center gap-1.5 rounded-lg text-xs font-medium transition-colors",
        iconOnly ? "size-7" : "h-8 px-2.5",
        variant === "outline"
          ? "border border-border bg-card text-foreground hover:bg-accent"
          : "text-muted-foreground hover:bg-accent hover:text-foreground",
        focusRing,
        className,
      )}
    >
      <Icon
        className={cn(
          "size-3.5",
          copied && "text-emerald-600 dark:text-emerald-400",
        )}
      />
      {!iconOnly && <span>{copied ? copiedLabel : label}</span>}
    </button>
  );
}

type TokenKind =
  | "plain"
  | "comment"
  | "string"
  | "keyword"
  | "number"
  | "property"
  | "function";

interface Token {
  text: string;
  kind: TokenKind;
}

const KEYWORDS: Record<string, ReadonlySet<string>> = {
  python: new Set([
    "from",
    "import",
    "def",
    "return",
    "for",
    "in",
    "if",
    "else",
    "elif",
    "while",
    "with",
    "as",
    "class",
    "True",
    "False",
    "None",
    "await",
    "async",
    "pass",
    "try",
    "except",
  ]),
  typescript: new Set([
    "import",
    "from",
    "export",
    "default",
    "const",
    "let",
    "var",
    "async",
    "await",
    "new",
    "return",
    "type",
    "interface",
    "function",
    "if",
    "else",
    "for",
    "of",
    "in",
    "class",
    "true",
    "false",
    "null",
    "undefined",
  ]),
  bash: new Set(["curl", "docker", "npm", "uvicorn"]),
};
KEYWORDS.javascript = KEYWORDS.typescript;

const SLASH_COMMENT_PATTERN =
  /(\/\/[^\n]*)|("(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`)|(\b\d+(?:\.\d+)?\b)|([A-Za-z_$][\w$]*)/g;
const HASH_COMMENT_PATTERN =
  /(#[^\n]*)|("(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`)|(\b\d+(?:\.\d+)?\b)|([A-Za-z_$][\w$]*)/g;

const SLASH_LANGUAGES = new Set(["typescript", "javascript", "ts", "js", "tsx", "jsx"]);

const TOKEN_CLASSES: Record<TokenKind, string> = {
  plain: "",
  comment: "text-muted-foreground italic",
  string: "text-emerald-700 dark:text-emerald-400",
  keyword: "text-violet-600 dark:text-violet-400",
  number: "text-amber-700 dark:text-amber-400",
  property: "text-sky-700 dark:text-sky-400",
  function: "text-blue-700 dark:text-blue-400",
};

const EMPTY_KEYWORDS: ReadonlySet<string> = new Set();

function tokenizeLine(
  line: string,
  keywords: ReadonlySet<string>,
  pattern: RegExp,
): Token[] {
  const tokens: Token[] = [];
  pattern.lastIndex = 0;
  let cursor = 0;
  let match: RegExpExecArray | null;

  while ((match = pattern.exec(line)) !== null) {
    if (match.index > cursor) {
      tokens.push({ text: line.slice(cursor, match.index), kind: "plain" });
    }
    const [raw, comment, stringLiteral, numberLiteral, identifier] = match;
    if (comment !== undefined) {
      tokens.push({ text: raw, kind: "comment" });
    } else if (stringLiteral !== undefined) {
      const rest = line.slice(pattern.lastIndex);
      tokens.push({
        text: raw,
        kind: /^\s*:(?!\/\/|\d)/.test(rest) ? "property" : "string",
      });
    } else if (numberLiteral !== undefined) {
      tokens.push({ text: raw, kind: "number" });
    } else if (identifier !== undefined) {
      if (keywords.has(identifier)) {
        tokens.push({ text: raw, kind: "keyword" });
      } else {
        const rest = line.slice(pattern.lastIndex);
        if (/^\s*:(?!\/\/|\d)/.test(rest)) {
          tokens.push({ text: raw, kind: "property" });
        } else if (/^\s*\(/.test(rest)) {
          tokens.push({ text: raw, kind: "function" });
        } else {
          tokens.push({ text: raw, kind: "plain" });
        }
      }
    }
    cursor = pattern.lastIndex;
  }

  if (cursor < line.length) {
    tokens.push({ text: line.slice(cursor), kind: "plain" });
  }
  return tokens;
}

function highlightCode(code: string, language: string): Token[] {
  const normalized = language.toLowerCase();
  const keywords = KEYWORDS[normalized] ?? EMPTY_KEYWORDS;
  const pattern = SLASH_LANGUAGES.has(normalized)
    ? SLASH_COMMENT_PATTERN
    : HASH_COMMENT_PATTERN;
  const lines = code.split("\n");
  const tokens: Token[] = [];

  lines.forEach((line, index) => {
    tokens.push(...tokenizeLine(line, keywords, pattern));
    if (index < lines.length - 1) {
      tokens.push({ text: "\n", kind: "plain" });
    }
  });

  return tokens;
}

export function HighlightedCode({
  code,
  language,
  className,
}: {
  code: string;
  language: string;
  className?: string;
}) {
  const tokens = useMemo(() => highlightCode(code, language), [code, language]);

  return (
    <pre
      tabIndex={0}
      className={cn(
        "m-0 overflow-x-auto bg-card p-4 font-mono text-[13px] leading-relaxed text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none focus-visible:ring-inset max-sm:overflow-x-hidden max-sm:whitespace-pre-wrap max-sm:[overflow-wrap:anywhere] max-sm:p-3 max-sm:text-xs",
        className,
      )}
    >
      <code>
        {tokens.map((token, index) =>
          token.kind === "plain" ? (
            token.text
          ) : (
            <span key={index} className={TOKEN_CLASSES[token.kind]}>
              {token.text}
            </span>
          ),
        )}
      </code>
    </pre>
  );
}

export function CodeBlock({
  code,
  language,
  title,
  className,
}: {
  code: string;
  language: string;
  title?: string;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "overflow-hidden rounded-xl border border-border bg-card",
        className,
      )}
    >
      <div className="flex h-10 items-center justify-between border-b border-border bg-muted/60 px-3">
        <span className="font-mono text-[11px] text-muted-foreground">
          {title ?? language.toLowerCase()}
        </span>
        <CopyButton
          value={code}
          label={`Copy ${language} code`}
          copiedLabel="Copied"
          iconOnly
        />
      </div>
      <HighlightedCode code={code} language={language} />
    </div>
  );
}

export interface CodeTabItem {
  id: string;
  label: string;
  language: string;
  code: string;
}

export const CodeTabs: FC<{
  items: readonly CodeTabItem[];
  ariaLabel: string;
}> = ({ items, ariaLabel }) => {
  const baseId = useId();
  const [activeId, setActiveId] = useState(items[0]?.id ?? "");
  const active = items.find((item) => item.id === activeId) ?? items[0];

  if (!active) return null;

  const handleKeyDown = (
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    if (
      event.key !== "ArrowLeft" &&
      event.key !== "ArrowRight" &&
      event.key !== "Home" &&
      event.key !== "End"
    ) {
      return;
    }
    event.preventDefault();
    let nextIndex = index;
    if (event.key === "ArrowLeft") {
      nextIndex = (index - 1 + items.length) % items.length;
    } else if (event.key === "ArrowRight") {
      nextIndex = (index + 1) % items.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else {
      nextIndex = items.length - 1;
    }
    const nextItem = items[nextIndex];
    setActiveId(nextItem.id);
    document.getElementById(`${baseId}-tab-${nextItem.id}`)?.focus();
  };

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card">
      <div className="flex items-center justify-between gap-2 border-b border-border bg-muted/60 pr-2 pl-1">
        <div
          role="tablist"
          aria-label={ariaLabel}
          className="flex items-center max-sm:min-w-0 max-sm:flex-1 max-sm:overflow-x-auto"
        >
          {items.map((item, index) => {
            const selected = item.id === active.id;
            return (
              <button
                key={item.id}
                id={`${baseId}-tab-${item.id}`}
                type="button"
                role="tab"
                aria-selected={selected}
                aria-controls={`${baseId}-panel-${item.id}`}
                tabIndex={selected ? 0 : -1}
                onClick={() => setActiveId(item.id)}
                onKeyDown={(event) => handleKeyDown(event, index)}
                className={cn(
                  "relative flex h-10 items-center px-3 text-xs font-medium transition-colors after:absolute after:inset-x-3 after:bottom-0 after:h-0.5 after:rounded-full max-sm:shrink-0 max-sm:whitespace-nowrap",
                  selected
                    ? "text-foreground after:bg-foreground"
                    : "text-muted-foreground after:bg-transparent hover:text-foreground",
                  focusRing,
                )}
              >
                {item.label}
              </button>
            );
          })}
        </div>
        <CopyButton
          value={active.code}
          label={`Copy ${active.label} example`}
          copiedLabel="Copied"
          iconOnly
        />
      </div>
      <div
        id={`${baseId}-panel-${active.id}`}
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${active.id}`}
      >
        <HighlightedCode code={active.code} language={active.language} />
      </div>
    </div>
  );
};
