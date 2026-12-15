import type { ChatModelAdapter } from "@assistant-ui/react";
import { apiUrl, getRoutingState, type GatewayMeta } from "@/lib/routing-store";

type OpenAIMessageContent =
  | string
  | Array<
      | { type: "text"; text: string }
      | { type: "image_url"; image_url: { url: string } }
    >;

function serializeMessageContent(msg: {
  content: ReadonlyArray<{ type: string; text?: string; image?: string }>;
  attachments?: ReadonlyArray<{
    content?: ReadonlyArray<{ type: string; text?: string; image?: string }>;
  }>;
}): OpenAIMessageContent {
  const textParts: string[] = [];
  const imageUrls: string[] = [];

  for (const part of msg.content) {
    if (part.type === "text" && part.text) {
      textParts.push(part.text);
    } else if (part.type === "image" && part.image) {
      imageUrls.push(part.image);
    }
  }

  for (const att of msg.attachments ?? []) {
    for (const part of att.content ?? []) {
      if (part.type === "text" && part.text) {
        textParts.push(part.text);
      } else if (part.type === "image" && part.image) {
        imageUrls.push(part.image);
      }
    }
  }

  const joined = textParts.join("\n\n").trim();
  if (imageUrls.length === 0) {
    return joined || " ";
  }

  const rich: Array<
    | { type: "text"; text: string }
    | { type: "image_url"; image_url: { url: string } }
  > = [];
  if (joined) rich.push({ type: "text", text: joined });
  for (const url of imageUrls) {
    rich.push({ type: "image_url", image_url: { url } });
  }
  return rich;
}

function metaFromHeaders(
  headers: Headers,
  requestedModel: string,
): GatewayMeta | null {
  const model = headers.get("X-Centroid-Model");
  if (!model) return null;

  const clusterRaw = headers.get("X-Centroid-Cluster");
  const simRaw = headers.get("X-Centroid-Similarity");
  const lamRaw = headers.get("X-Centroid-Lambda");
  const routeMsRaw = headers.get("X-Centroid-Route-Ms");

  return {
    decision: clusterRaw !== null ? "ROUTED_CENTROID" : "PINNED_MODEL",
    mode: clusterRaw !== null ? requestedModel : "pinned",
    requested_model: requestedModel,
    selected_model: model,
    provider: headers.get("X-Centroid-Provider-Model")?.split("/")[0] ?? "",
    provider_model: headers.get("X-Centroid-Provider-Model") ?? model,
    fallback_used: headers.get("X-Centroid-Fallback") === "true",
    attempts: [],
    cluster_id: clusterRaw !== null ? Number(clusterRaw) : undefined,
    cluster_similarity: simRaw !== null ? Number(simRaw) : undefined,
    lam: lamRaw !== null ? Number(lamRaw) : undefined,
    route_ms: routeMsRaw !== null ? Number(routeMsRaw) : undefined,
  };
}

export const centroidModelAdapter: ChatModelAdapter = {
  async *run({ messages, abortSignal }) {
    const requestedModel = getRoutingState().selectedModel;

    const apiMessages = messages
      .filter((m) => m.role === "user" || m.role === "assistant" || m.role === "system")
      .map((m) => ({
        role: m.role,
        content: serializeMessageContent(
          m as unknown as {
            content: ReadonlyArray<{ type: string; text?: string; image?: string }>;
            attachments?: ReadonlyArray<{
              content?: ReadonlyArray<{ type: string; text?: string; image?: string }>;
            }>;
          },
        ),
      }));

    const response = await fetch(apiUrl("/v1/chat/completions"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: requestedModel,
        messages: apiMessages,
        stream: true,
      }),
      signal: abortSignal,
    });

    if (!response.ok) {
      let detail = `Gateway error (${response.status})`;
      try {
        const errJson = (await response.json()) as { detail?: string; error?: { message?: string } };
        detail = errJson.detail || errJson.error?.message || detail;
      } catch {
        const txt = await response.text().catch(() => "");
        if (txt) detail = txt;
      }
      throw new Error(detail);
    }

    let centroidMeta = metaFromHeaders(response.headers, requestedModel);
    let accumulated = "";

    const contentType = response.headers.get("content-type") ?? "";
    if (!contentType.includes("text/event-stream")) {
      const jsonPayload = (await response.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
        gateway_meta?: GatewayMeta;
        usage?: GatewayMeta["usage"];
      };
      accumulated = jsonPayload.choices?.[0]?.message?.content ?? "";
      if (jsonPayload.gateway_meta) {
        centroidMeta = {
          ...jsonPayload.gateway_meta,
          usage: jsonPayload.usage ?? jsonPayload.gateway_meta.usage,
        };
      }
      yield {
        content: [{ type: "text", text: accumulated }],
        metadata: centroidMeta ? { custom: { centroidMeta } } : undefined,
      };
      return;
    }

    if (!response.body) {
      throw new Error("Response stream body is empty.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const dataStr = line.slice(5).trim();
        if (!dataStr || dataStr === "[DONE]") continue;

        let parsed: {
          error?: { message?: string };
          choices?: Array<{ delta?: { content?: string } }>;
          gateway_meta?: GatewayMeta;
          usage?: GatewayMeta["usage"];
        };
        try {
          parsed = JSON.parse(dataStr);
        } catch {
          continue;
        }

        if (parsed.error) {
          throw new Error(parsed.error.message || "Upstream provider stream failed.");
        }

        const delta = parsed.choices?.[0]?.delta?.content;
        if (delta) {
          accumulated += delta;
        }

        if (parsed.gateway_meta) {
          centroidMeta = {
            ...parsed.gateway_meta,
            usage: parsed.usage ?? parsed.gateway_meta.usage,
          };
        } else if (parsed.usage && centroidMeta) {
          centroidMeta = { ...centroidMeta, usage: parsed.usage };
        }

        if (delta || parsed.gateway_meta || parsed.usage) {
          yield {
            content: [{ type: "text", text: accumulated }],
            metadata: centroidMeta ? { custom: { centroidMeta } } : undefined,
          };
        }
      }
    }
  },
};
