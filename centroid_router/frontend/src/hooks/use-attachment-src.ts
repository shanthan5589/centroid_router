import { useEffect, useState } from "react";
import { useAuiState } from "@assistant-ui/react";

export function useAttachmentSrc(): string | undefined {
  const file = useAuiState((s) => (s.attachment as { file?: File }).file);
  const content = useAuiState(
    (s) =>
      (s.attachment as { content?: Array<{ type?: string; image?: string }> })
        .content,
  );

  const imagePart = content?.find((c) => c.type === "image" && c.image)?.image;
  const [objectUrl, setObjectUrl] = useState<string | undefined>(undefined);

  useEffect(() => {
    if (imagePart || !file || !file.type.startsWith("image/")) {
      setObjectUrl(undefined);
      return;
    }
    const url = URL.createObjectURL(file);
    setObjectUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file, imagePart]);

  return imagePart ?? objectUrl;
}
