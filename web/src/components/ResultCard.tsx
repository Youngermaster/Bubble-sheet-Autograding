import { useState } from "react";
import type { SheetResult } from "../types";

interface Props {
  result: SheetResult;
  overlay?: string;
}

const STATUS_LABEL: Record<string, string> = {
  correct: "correct",
  incorrect: "wrong",
  blank: "blank",
  multi: "multi",
};

export function ResultCard({ result, overlay }: Props) {
  const [showSheet, setShowSheet] = useState(false);
  const flagged = result.questions.filter(
    (question) => question.status === "blank" || question.status === "multi",
  );

  return (
    <article className="card">
      <header className="card-head">
        <div>
          <h3>{result.source}</h3>
          <p className="muted">
            {result.correct}/{result.total} correct · {result.points} of {result.max_points} points
            · aligned by {result.alignment.method}
          </p>
        </div>
        <div className="score" data-tone={result.percentage >= 50 ? "good" : "bad"}>
          {result.percentage.toFixed(0)}%
        </div>
      </header>

      {flagged.length > 0 && (
        <p className="flagged">
          Needs review: {flagged.map((question) => `Q${question.number}`).join(", ")}
        </p>
      )}

      <ol className="questions">
        {result.questions.map((question) => (
          <li key={question.number} className={`q ${question.status}`}>
            <span className="qnum">{question.number}</span>
            <span className="qmark">{question.marked.join("") || "—"}</span>
            {question.status !== "correct" && <span className="qexp">{question.expected}</span>}
            <span className="qstatus">{STATUS_LABEL[question.status]}</span>
          </li>
        ))}
      </ol>

      {overlay && (
        <>
          <button className="link" type="button" onClick={() => setShowSheet((open) => !open)}>
            {showSheet ? "hide" : "show"} annotated sheet
          </button>
          {showSheet && <img className="overlay" alt={`${result.source} graded`} src={overlay} />}
        </>
      )}
    </article>
  );
}
