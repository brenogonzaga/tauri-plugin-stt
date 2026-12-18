import { Card } from "./ui";
import type { Recognizer, Transcript } from "./useRecognizer";

const STATE_LABEL = { idle: "Idle", listening: "Listening", processing: "Transcribing" };
const STATE_BADGE = { idle: "gray", listening: "red", processing: "orange" };

export function RecognizerCard(props: { recognizer: Recognizer; onStart: () => void }) {
  const { recognizer, onStart } = props;
  const { state, partial, availability, permission } = recognizer;
  const isReady = availability?.available && permission?.microphone === "granted";

  return (
    <section className="card">
      <div className="rec-panel">
        <div className={`rec-circle rec-circle--${state}`} aria-hidden>
          🎙
        </div>
        <span className={`badge badge--${STATE_BADGE[state]}`}>{STATE_LABEL[state]}</span>
        <p className="partial" aria-live="polite">
          {partial || (availability?.available === false && availability.reason)}
        </p>
        {state === "listening" ? (
          <button className="btn btn-primary" onClick={recognizer.stop}>
            Stop
          </button>
        ) : (
          <button
            className="btn btn-record"
            onClick={onStart}
            disabled={!isReady || state === "processing"}
          >
            Start listening
          </button>
        )}
      </div>
    </section>
  );
}

export function TranscriptsCard(props: { transcripts: Transcript[]; onClear: () => void }) {
  if (props.transcripts.length === 0) return null;

  return (
    <Card
      title="Transcripts"
      aside={
        <button className="btn btn-ghost btn-sm" onClick={props.onClear}>
          Clear
        </button>
      }
    >
      <ul className="list">
        {props.transcripts.map((transcript) => (
          <li key={transcript.id} className="transcript">
            <p>{transcript.text}</p>
            {transcript.confidence !== undefined && (
              <p className="hint">{Math.round(transcript.confidence * 100)}% confident</p>
            )}
            {transcript.alternatives && (
              <p className="hint">Or: {transcript.alternatives.join(" / ")}</p>
            )}
            {transcript.audio && <audio className="player" controls src={transcript.audio} />}
          </li>
        ))}
      </ul>
    </Card>
  );
}
