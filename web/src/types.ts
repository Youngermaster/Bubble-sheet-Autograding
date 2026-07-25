export type QuestionStatus = "correct" | "incorrect" | "blank" | "multi";

export interface QuestionResult {
  number: number;
  expected: string;
  marked: string[];
  status: QuestionStatus;
  confidence: number;
  points: number;
}

export interface Alignment {
  method: string;
  inliers: number;
  matches: number;
  page_detected: boolean;
}

export interface SheetResult {
  source: string;
  template: string;
  alignment: Alignment;
  questions: QuestionResult[];
  total: number;
  correct: number;
  incorrect: number;
  blank: number;
  multi: number;
  points: number;
  max_points: number;
  percentage: number;
}

export interface AnswerKey {
  name: string;
  template: string;
  answers: Record<string, string>;
}

export interface TemplateSummary {
  name: string;
  choices: string[];
  questions: unknown[];
}

export interface GradeResponse {
  key: AnswerKey;
  key_overlay: string;
  template: TemplateSummary;
  results: SheetResult[];
  overlays: Record<string, string>;
}
