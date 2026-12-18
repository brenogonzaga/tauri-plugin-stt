import { useEffect, useState } from "react";
import {
  getSupportedLanguages,
  type ListenConfig,
  type SupportedLanguage,
} from "tauri-plugin-stt-api";
import { Card, Checkbox } from "./ui";

export function SettingsCard(props: {
  config: ListenConfig;
  onChange: (config: ListenConfig) => void;
  isDesktop: boolean;
  /** The languages on offer depend on the model. */
  activeModel?: string;
  locked: boolean;
  report: (error: unknown) => void;
}) {
  const { config, onChange, isDesktop, activeModel, report } = props;
  const [languages, setLanguages] = useState<SupportedLanguage[]>([]);
  const set = (change: Partial<ListenConfig>) => onChange({ ...config, ...change });

  useEffect(() => {
    getSupportedLanguages().then(
      (response) => setLanguages(response.languages.filter((l) => l.installed !== false)),
      report,
    );
  }, [activeModel, report]);

  const isKnown = languages.some((language) => language.code === config.language);

  return (
    <Card title="Settings">
      <fieldset className="settings" disabled={props.locked}>
        <label className="field">
          <span className="field-label">Language</span>
          <select
            className="input"
            value={isKnown ? config.language : ""}
            onChange={(event) => set({ language: event.target.value || undefined })}
          >
            <option value="">{isDesktop ? "Detect automatically" : "Device language"}</option>
            {languages.map((language) => (
              <option key={language.code} value={language.code}>
                {language.name}
              </option>
            ))}
          </select>
        </label>

        <label className="field">
          <span className="field-label">Stop after (seconds, 0 = no limit)</span>
          <input
            className="input"
            type="number"
            min={0}
            value={(config.maxDuration ?? 0) / 1000}
            onChange={(event) =>
              set({ maxDuration: Math.max(0, event.target.valueAsNumber || 0) * 1000 })
            }
          />
        </label>

        {isDesktop ? (
          <Checkbox
            label="Keep the audio"
            hint="Lets you play the utterance back"
            checked={config.includeAudio ?? true}
            onChange={(includeAudio) => set({ includeAudio })}
          />
        ) : (
          <>
            <label className="field">
              <span className="field-label">Alternative transcripts</span>
              <input
                className="input"
                type="number"
                min={0}
                value={config.maxAlternatives ?? 0}
                onChange={(event) =>
                  set({ maxAlternatives: Math.max(0, event.target.valueAsNumber || 0) })
                }
              />
            </label>
            <Checkbox
              label="Interim results"
              hint="Shows the words as they are recognized"
              checked={config.interimResults ?? false}
              onChange={(interimResults) => set({ interimResults })}
            />
            <Checkbox
              label="Continuous"
              hint="Keeps listening after each sentence"
              checked={config.continuous ?? false}
              onChange={(continuous) => set({ continuous })}
            />
            <Checkbox
              label="On this device"
              hint="Works offline when the language allows it"
              checked={config.onDevice ?? false}
              onChange={(onDevice) => set({ onDevice })}
            />
          </>
        )}
      </fieldset>
    </Card>
  );
}
