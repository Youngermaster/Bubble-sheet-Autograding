import { useState } from "react";
import { gradeSheets } from "./api";
import { FilePicker } from "./components/FilePicker";
import { ResultCard } from "./components/ResultCard";
import type { GradeResponse } from "./types";

export default function App() {
  const [keyFiles, setKeyFiles] = useState<File[]>([]);
  const [studentFiles, setStudentFiles] = useState<File[]>([]);
  const [points, setPoints] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<GradeResponse | null>(null);

  const ready = keyFiles.length === 1 && studentFiles.length > 0 && !busy;

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setData(await gradeSheets(keyFiles[0], studentFiles, points));
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
      setData(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="app">
      <header className="masthead">
        <h1>Bubble Sheet Autograding</h1>
        <p>
          Upload the answered sheet with the correct answers, then the students&rsquo; sheets. The
          layout is detected automatically — any bubble sheet, any number of questions.
        </p>
      </header>

      <section className="inputs">
        <FilePicker
          label="Answer key"
          hint="Drop the professor's answered sheet"
          files={keyFiles}
          onChange={setKeyFiles}
        />
        <FilePicker
          label="Student sheets"
          hint="Drop one or more student sheets"
          multiple
          files={studentFiles}
          onChange={setStudentFiles}
        />
      </section>

      <section className="controls">
        <label>
          Points per question
          <input
            type="number"
            min={0.25}
            step={0.25}
            value={points}
            onChange={(event) => setPoints(Number(event.target.value) || 1)}
          />
        </label>
        <button className="primary" disabled={!ready} onClick={run} type="button">
          {busy ? "Grading…" : `Grade ${studentFiles.length || ""} sheet(s)`}
        </button>
      </section>

      {error && <p className="error">{error}</p>}

      {data && (
        <section className="results">
          <div className="keybar">
            <h2>Answer key</h2>
            <p className="muted">
              {Object.keys(data.key.answers).length} question(s) detected on{" "}
              {data.template.choices.join("")} sheets
            </p>
            <ul className="keylist">
              {Object.entries(data.key.answers).map(([question, choice]) => (
                <li key={question}>
                  <span>{question}</span>
                  <strong>{choice}</strong>
                </li>
              ))}
            </ul>
          </div>

          {data.results.map((result) => (
            <ResultCard
              key={result.source}
              result={result}
              overlay={data.overlays[result.source]}
            />
          ))}
        </section>
      )}
    </div>
  );
}
