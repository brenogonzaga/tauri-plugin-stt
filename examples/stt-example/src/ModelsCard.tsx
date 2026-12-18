import type { WhisperModelInfo } from "tauri-plugin-stt-api";
import { Card, Checkbox } from "./ui";
import type { Models } from "./useModels";

const formatMb = (mb: number) =>
  mb < 1000 ? `${Math.round(mb)} MB` : `${(mb / 1024).toFixed(1)} GB`;

export function ModelsCard({ models, locked }: { models: Models; locked: boolean }) {
  const { catalogue } = models;
  if (!catalogue) return null;

  return (
    <Card
      title="Whisper models"
      aside={
        <button className="btn btn-ghost btn-sm" onClick={models.unload} disabled={locked}>
          Free memory
        </button>
      }
    >
      <ul className="list">
        {catalogue.models.map((model) => (
          <ModelRow
            key={model.id}
            model={model}
            progress={models.downloads[model.id]}
            locked={locked}
            models={models}
          />
        ))}
      </ul>
      <Checkbox
        label="Show large models"
        hint={`${formatMb(catalogue.totalDiskBytes / 1024 ** 2)} used, ${formatMb(catalogue.systemMemoryMb)} of memory`}
        checked={models.showLarge}
        onChange={models.setShowLarge}
      />
    </Card>
  );
}

function ModelRow(props: {
  model: WhisperModelInfo;
  progress?: number;
  locked: boolean;
  models: Models;
}) {
  const { model, progress, locked, models } = props;
  const isDownloading = progress !== undefined;

  return (
    <li className="list-row">
      <div className="model">
        <span className="model-name">
          {model.displayName}
          {model.active && <span className="badge badge--green">Active</span>}
          {model.recommended && <span className="badge">Recommended</span>}
        </span>
        <span className="hint">
          {formatMb(model.sizeMb)}, {model.tier}
          {!model.fitsInMemory && `, needs ${formatMb(model.requiredMemoryMb)} of memory`}
        </span>
        {isDownloading && (
          <div className="meter">
            <div className="meter-fill" style={{ width: `${progress}%` }} />
          </div>
        )}
      </div>
      <div className="actions">
        {!model.installed && !isDownloading && (
          <button
            className="btn btn-secondary btn-sm"
            aria-label={`Install ${model.displayName}`}
            disabled={!model.fitsInMemory}
            onClick={() => models.install(model.id)}
          >
            Install
          </button>
        )}
        {isDownloading && (
          <button
            className="btn btn-ghost btn-sm"
            aria-label={`Cancel ${model.displayName}`}
            onClick={() => models.remove(model.id)}
          >
            {progress}% · Cancel
          </button>
        )}
        {model.installed && !model.active && (
          <button
            className="btn btn-secondary btn-sm"
            aria-label={`Use ${model.displayName}`}
            disabled={locked}
            onClick={() => models.activate(model.id)}
          >
            Use
          </button>
        )}
        {model.installed && (
          <button
            className="btn btn-ghost btn-sm"
            aria-label={`Delete ${model.displayName}`}
            disabled={locked}
            onClick={() => models.remove(model.id)}
          >
            Delete
          </button>
        )}
      </div>
    </li>
  );
}
