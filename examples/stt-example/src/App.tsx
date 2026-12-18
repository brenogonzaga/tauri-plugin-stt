import { useEffect, useState } from "react";
import type { ListenConfig, PermissionResponse } from "tauri-plugin-stt-api";
import "./App.css";
import { ModelsCard } from "./ModelsCard";
import { RecognizerCard, TranscriptsCard } from "./RecognizerCard";
import { SettingsCard } from "./SettingsCard";
import { Card } from "./ui";
import { useAttempt } from "./useAttempt";
import { useModels } from "./useModels";
import { useRecognizer } from "./useRecognizer";

export default function App() {
  const { error, report, dismiss, attempt } = useAttempt();
  const recognizer = useRecognizer(attempt, report);
  const models = useModels(attempt, report);
  const [config, setConfig] = useState<ListenConfig>({ interimResults: true });

  const { refresh, permission } = recognizer;
  const activeModel = models.catalogue?.active;
  const isDesktop = Boolean(models.catalogue?.models.length);
  const isBusy = recognizer.state !== "idle";

  // Desktop can only listen while a model is installed.
  useEffect(() => void refresh(), [refresh, activeModel]);

  return (
    <div className="page">
      <header className="header">
        <div className="header-inner">
          <h1 className="header-title">Speech to Text</h1>
          <p className="header-subtitle">
            Whisper on desktop, the system recognizer on iOS and Android
          </p>
        </div>
      </header>

      <main className="main">
        {error && (
          <div className="alert alert-error" role="alert">
            <span>{error}</span>
            <button className="alert-close" aria-label="Dismiss" onClick={dismiss}>
              ×
            </button>
          </div>
        )}
        <PermissionCard permission={permission} onRequest={recognizer.askPermission} />
        <RecognizerCard recognizer={recognizer} onStart={() => recognizer.start(config)} />
        <TranscriptsCard transcripts={recognizer.transcripts} onClear={recognizer.clear} />
        {isDesktop && <ModelsCard models={models} locked={isBusy} />}
        <SettingsCard
          config={config}
          onChange={setConfig}
          isDesktop={isDesktop}
          activeModel={activeModel}
          locked={isBusy}
          report={report}
        />
      </main>
    </div>
  );
}

function PermissionCard(props: { permission: PermissionResponse | null; onRequest: () => void }) {
  if (!props.permission) return null;
  const { microphone, speechRecognition } = props.permission;
  if (microphone === "granted" && speechRecognition === "granted") return null;
  const isRefused = microphone === "denied" || speechRecognition === "denied";

  return (
    <Card title="Microphone access" aside={<span className="badge badge--orange">Not granted</span>}>
      {isRefused ? (
        <p className="hint">
          Access was refused. Enable the microphone and speech recognition for this app in the
          system settings.
        </p>
      ) : (
        <button className="btn btn-primary" onClick={props.onRequest}>
          Request permission
        </button>
      )}
    </Card>
  );
}
