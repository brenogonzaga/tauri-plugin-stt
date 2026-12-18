import { useCallback, useEffect, useState } from "react";
import {
  checkPermission,
  isAvailable,
  onError,
  onResult,
  onStateChange,
  requestPermission,
  startListening,
  stopListening,
  type AvailabilityResponse,
  type ListenConfig,
  type PermissionResponse,
  type RecognitionState,
} from "tauri-plugin-stt-api";
import type { Attempt } from "./useAttempt";

export interface Transcript {
  id: number;
  text: string;
  confidence?: number;
  alternatives?: string[];
  /** The utterance itself, when the plugin sends it along (desktop only). */
  audio?: string;
}

export type Recognizer = ReturnType<typeof useRecognizer>;

/**
 * Mirrors the plugin's state through its events, so a session that ends on
 * its own (a pause in the speech, `maxDuration`, an unplugged microphone)
 * updates the UI just like one the user stopped.
 */
export function useRecognizer(attempt: Attempt, report: (error: unknown) => void) {
  const [state, setState] = useState<RecognitionState>("idle");
  const [partial, setPartial] = useState("");
  const [transcripts, setTranscripts] = useState<Transcript[]>([]);
  const [availability, setAvailability] = useState<AvailabilityResponse | null>(null);
  const [permission, setPermission] = useState<PermissionResponse | null>(null);

  const refresh = useCallback(
    () =>
      attempt(async () => {
        setAvailability(await isAvailable());
        setPermission(await checkPermission());
      }),
    [attempt],
  );

  // Access can also be granted in the system settings while the app is away.
  useEffect(() => {
    void refresh();
    document.addEventListener("visibilitychange", refresh);
    return () => document.removeEventListener("visibilitychange", refresh);
  }, [refresh]);

  useEffect(() => {
    const subscriptions = Promise.all([
      onStateChange((event) => {
        setState(event.state);
        if (event.state === "idle") setPartial("");
      }),
      onResult((result) => {
        if (!result.isFinal) return setPartial(result.transcript);
        setPartial("");
        setTranscripts((previous) => [
          {
            id: previous.length,
            text: result.transcript,
            confidence: result.confidence,
            alternatives: result.alternatives,
            audio: result.audioData && `data:audio/wav;base64,${result.audioData}`,
          },
          ...previous,
        ]);
      }),
      onError(report),
    ]);
    // A page that was reloaded, or recreated by Android, may have left a
    // session behind; its transcript still arrives here.
    subscriptions.then(() => stopListening()).catch(report);

    return () => {
      subscriptions.then(
        (unlisteners) => unlisteners.forEach((unlisten) => unlisten()),
        () => {},
      );
    };
  }, [report]);

  return {
    state,
    partial,
    transcripts,
    availability,
    permission,
    refresh,
    start: (config: ListenConfig) => attempt(() => startListening(config)),
    stop: () => attempt(stopListening),
    clear: () => setTranscripts([]),
    askPermission: () => attempt(async () => setPermission(await requestPermission())),
  };
}
