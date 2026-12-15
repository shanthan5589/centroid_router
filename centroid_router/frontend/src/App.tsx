import {
  AssistantRuntimeProvider,
  CompositeAttachmentAdapter,
  InMemoryThreadListAdapter,
  SimpleImageAttachmentAdapter,
  SimpleTextAttachmentAdapter,
  createSimpleTitleAdapter,
  useLocalRuntime,
  useRemoteThreadListRuntime,
  type RemoteThreadListAdapter,
} from "@assistant-ui/react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { GrokChat } from "@/components/grok-chat";
import { centroidModelAdapter } from "@/lib/centroid-adapter";

type AssistantStreamChunk =
  ReturnType<RemoteThreadListAdapter["generateTitle"]> extends Promise<
    ReadableStream<infer Chunk>
  >
    ? Chunk
    : never;

const baseThreadListAdapter = new InMemoryThreadListAdapter();
const titleAdapter = createSimpleTitleAdapter();

const threadListAdapter: RemoteThreadListAdapter = {
  list: () => baseThreadListAdapter.list(),
  rename: (remoteId, newTitle) => baseThreadListAdapter.rename(remoteId, newTitle),
  updateCustom: (remoteId, custom) =>
    baseThreadListAdapter.updateCustom(remoteId, custom),
  archive: (remoteId) => baseThreadListAdapter.archive(remoteId),
  unarchive: (remoteId) => baseThreadListAdapter.unarchive(remoteId),
  delete: (remoteId) => baseThreadListAdapter.delete(remoteId),
  initialize: (threadId, options) =>
    baseThreadListAdapter.initialize(threadId, options),
  fetch: (threadId) => baseThreadListAdapter.fetch(threadId),
  async generateTitle(remoteId, messages) {
    const title = await titleAdapter.generateTitle(messages);
    await baseThreadListAdapter.rename(remoteId, title);
    return new ReadableStream<AssistantStreamChunk>({
      start(controller) {
        controller.enqueue({
          path: [0],
          type: "part-start",
          part: { type: "text" },
        });
        controller.enqueue({
          path: [0],
          type: "text-delta",
          textDelta: title,
        });
        controller.enqueue({
          path: [0],
          type: "part-finish",
        });
        controller.close();
      },
    });
  },
};

function useCentroidThreadRuntime() {
  return useLocalRuntime(centroidModelAdapter, {
    adapters: {
      attachments: new CompositeAttachmentAdapter([
        new SimpleImageAttachmentAdapter(),
        new SimpleTextAttachmentAdapter(),
      ]),
    },
  });
}

export function App() {
  const runtime = useRemoteThreadListRuntime({
    runtimeHook: useCentroidThreadRuntime,
    adapter: threadListAdapter,
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TooltipProvider delayDuration={300}>
        <div className="h-dvh w-screen overflow-hidden">
          <GrokChat />
        </div>
      </TooltipProvider>
    </AssistantRuntimeProvider>
  );
}

export default App;
