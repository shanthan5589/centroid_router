import {
  AssistantRuntimeProvider,
  CompositeAttachmentAdapter,
  SimpleImageAttachmentAdapter,
  SimpleTextAttachmentAdapter,
  useLocalRuntime,
} from "@assistant-ui/react";
import { TooltipProvider } from "@/components/ui/tooltip";
import { GrokChat } from "@/components/grok-chat";
import { centroidModelAdapter } from "@/lib/centroid-adapter";

export function App() {
  const runtime = useLocalRuntime(centroidModelAdapter, {
    adapters: {
      attachments: new CompositeAttachmentAdapter([
        new SimpleImageAttachmentAdapter(),
        new SimpleTextAttachmentAdapter(),
      ]),
    },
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
