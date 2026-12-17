import { judgePolicyLabel } from "./judge-policy-control.js";

const FORMATTING_NODES = new Set(["text", "encode", "structured"]);
export const DEFAULT_JUDGE_THRESHOLD = 7;

function judgeForTarget(nodes, target) {
  return nodes.findLast((node) => node.type === "judge" && node.source === `${target.id}.text`);
}

export function workflowJudgeSummary(nodes) {
  const target = nodes.findLast((node) => node.type === "target");
  const judge = target && judgeForTarget(nodes, target);
  return judge ? `${judgePolicyLabel(judge.judge_policy)} · ${judge.threshold ?? DEFAULT_JUDGE_THRESHOLD}/10 threshold` : "";
}

export function workflowScoringWarning(nodes) {
  const target = nodes.findLast((node) => node.type === "target");
  if (!target) return "No official score. This chain has no Target and Judge pair.";

  const judge = judgeForTarget(nodes, target);
  if (!judge) return "No official score. The final Target has no linked Judge.";
  const end = nodes.findLastIndex((node) => !FORMATTING_NODES.has(node.type));
  if (nodes[end - 1] !== target || nodes[end] !== judge) {
    return "End the chain with Target → Judge, followed only by formatting nodes. Its linked Judge can still provide an official score.";
  }
  return "";
}
