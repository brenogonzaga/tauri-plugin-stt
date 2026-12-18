import { useCallback, useEffect, useState } from "react";
import {
  installModel,
  listModels,
  onDownloadProgress,
  removeModel,
  setActiveModel,
  unloadModel,
  type WhisperModelsResponse,
} from "tauri-plugin-stt-api";
import type { Attempt } from "./useAttempt";

export type Models = ReturnType<typeof useModels>;

/** The Whisper models of a desktop app. Mobile has none to manage. */
export function useModels(attempt: Attempt, report: (error: unknown) => void) {
  const [catalogue, setCatalogue] = useState<WhisperModelsResponse | null>(null);
  const [showLarge, setShowLarge] = useState(false);
  /** Percentage downloaded, by model id. */
  const [downloads, setDownloads] = useState<Record<string, number>>({});

  const refresh = useCallback(
    () => listModels(showLarge).then(setCatalogue, report),
    [showLarge, report],
  );
  useEffect(() => void refresh(), [refresh]);

  useEffect(() => {
    const subscription = onDownloadProgress(({ modelId, status, progress = 0 }) =>
      setDownloads(({ [modelId]: _, ...others }) =>
        status === "downloading" ? { ...others, [modelId]: progress } : others,
      ),
    );
    subscription.catch(report);
    return () => void subscription.then((unlisten) => unlisten(), () => {});
  }, [report]);

  const change = (action: () => Promise<void>) => attempt(action).then(refresh);

  return {
    catalogue,
    downloads,
    showLarge,
    setShowLarge,
    install: (id: string) => change(() => installModel(id)),
    /** Also cancels a download. */
    remove: (id: string) => change(() => removeModel(id)),
    activate: (id: string) => change(() => setActiveModel(id)),
    unload: () => attempt(unloadModel),
  };
}
