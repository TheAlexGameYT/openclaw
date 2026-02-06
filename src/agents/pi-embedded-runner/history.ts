import type { AgentMessage } from "@mariozechner/pi-agent-core";
import type { OpenClawConfig } from "../../config/config.js";

const THREAD_SUFFIX_REGEX = /^(.*)(?::(?:thread|topic):\d+)$/i;

function stripThreadSuffix(value: string): string {
  const match = value.match(THREAD_SUFFIX_REGEX);
  return match?.[1] ?? value;
}

/**
 * Limits conversation history to the last N user turns (and their associated
 * assistant responses). Uses importance scoring to keep high-value turns
 * (tool use, decisions, key context) when trimming older history.
 */
export function limitHistoryTurns(
  messages: AgentMessage[],
  limit: number | undefined,
): AgentMessage[] {
  if (!limit || limit <= 0 || messages.length === 0) {
    return messages;
  }

  // Identify user-turn boundaries: each user message and its assistant response(s).
  const turns: Array<{ startIndex: number; endIndex: number; importance: number }> = [];
  let currentTurnStart = -1;

  for (let i = 0; i < messages.length; i++) {
    if (messages[i].role === "user") {
      if (currentTurnStart >= 0) {
        turns.push({
          startIndex: currentTurnStart,
          endIndex: i - 1,
          importance: scoreTurnImportance(messages, currentTurnStart, i - 1),
        });
      }
      currentTurnStart = i;
    }
  }
  // Close the last turn
  if (currentTurnStart >= 0) {
    turns.push({
      startIndex: currentTurnStart,
      endIndex: messages.length - 1,
      importance: scoreTurnImportance(messages, currentTurnStart, messages.length - 1),
    });
  }

  if (turns.length <= limit) {
    return messages;
  }

  // Always keep the most recent `limit` turns.
  // For overflow, keep turns with high importance score (tool use, decisions).
  const recentCutoff = turns.length - limit;
  const recentTurns = turns.slice(recentCutoff);

  // From older turns, keep up to half the limit if they have high importance.
  const olderTurns = turns.slice(0, recentCutoff);
  const importanceThreshold = 2; // Turns with tool use or decision-making
  const maxOlderKeep = Math.max(1, Math.floor(limit / 3));
  const importantOlderTurns = olderTurns
    .filter((turn) => turn.importance >= importanceThreshold)
    .slice(-maxOlderKeep); // Keep the most recent important ones

  // Combine and sort by original position
  const keptTurns = [...importantOlderTurns, ...recentTurns].sort(
    (a, b) => a.startIndex - b.startIndex,
  );

  // Flatten back to messages
  const result: AgentMessage[] = [];
  for (const turn of keptTurns) {
    for (let i = turn.startIndex; i <= turn.endIndex; i++) {
      result.push(messages[i]);
    }
  }

  return result;
}

/**
 * Score how important a turn is for context retention.
 * Higher scores = more important to keep in history.
 */
function scoreTurnImportance(
  messages: AgentMessage[],
  startIndex: number,
  endIndex: number,
): number {
  let score = 0;

  for (let i = startIndex; i <= endIndex; i++) {
    const msg = messages[i];
    const content = extractTextContent(msg);

    // Tool use is high-value context (decisions, actions taken)
    if (msg.role === "assistant" && hasToolUse(msg)) {
      score += 2;
    }

    // Long assistant responses likely contain important analysis
    if (msg.role === "assistant" && content.length > 500) {
      score += 1;
    }

    // User messages with questions or instructions are important
    if (msg.role === "user" && /\?|please|should|how|what|why|fix|implement|add|create/i.test(content)) {
      score += 1;
    }

    // Messages referencing files, code, or configs carry context
    if (/\.(ts|js|py|json|yaml|yml|md|toml|sh)\b/i.test(content)) {
      score += 1;
    }
  }

  return score;
}

/** Extract text from a message's content (handles string and array formats). */
function extractTextContent(msg: AgentMessage): string {
  if (typeof msg.content === "string") {
    return msg.content;
  }
  if (Array.isArray(msg.content)) {
    return msg.content
      .filter((block): block is { type: "text"; text: string } =>
        block != null && typeof block === "object" && "type" in block && block.type === "text" && "text" in block && typeof block.text === "string")
      .map((block) => block.text)
      .join(" ");
  }
  return "";
}

/** Check if an assistant message includes tool_use blocks (handles SDK type variants). */
function hasToolUse(msg: AgentMessage): boolean {
  if (!Array.isArray(msg.content)) {
    return false;
  }
  return msg.content.some(
    (block) =>
      block != null &&
      typeof block === "object" &&
      "type" in block &&
      (block.type === "tool_use" ||
        block.type === "tool_call" ||
        block.type === "toolCall" ||
        block.type === "tool_result"),
  );
}

/**
 * Extract provider + user ID from a session key and look up dmHistoryLimit.
 * Supports per-DM overrides and provider defaults.
 */
export function getDmHistoryLimitFromSessionKey(
  sessionKey: string | undefined,
  config: OpenClawConfig | undefined,
): number | undefined {
  if (!sessionKey || !config) {
    return undefined;
  }

  const parts = sessionKey.split(":").filter(Boolean);
  const providerParts = parts.length >= 3 && parts[0] === "agent" ? parts.slice(2) : parts;

  const provider = providerParts[0]?.toLowerCase();
  if (!provider) {
    return undefined;
  }

  const kind = providerParts[1]?.toLowerCase();
  const userIdRaw = providerParts.slice(2).join(":");
  const userId = stripThreadSuffix(userIdRaw);
  if (kind !== "dm") {
    return undefined;
  }

  const getLimit = (
    providerConfig:
      | {
          dmHistoryLimit?: number;
          dms?: Record<string, { historyLimit?: number }>;
        }
      | undefined,
  ): number | undefined => {
    if (!providerConfig) {
      return undefined;
    }
    if (userId && providerConfig.dms?.[userId]?.historyLimit !== undefined) {
      return providerConfig.dms[userId].historyLimit;
    }
    return providerConfig.dmHistoryLimit;
  };

  const resolveProviderConfig = (
    cfg: OpenClawConfig | undefined,
    providerId: string,
  ): { dmHistoryLimit?: number; dms?: Record<string, { historyLimit?: number }> } | undefined => {
    const channels = cfg?.channels;
    if (!channels || typeof channels !== "object") {
      return undefined;
    }
    const entry = (channels as Record<string, unknown>)[providerId];
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      return undefined;
    }
    return entry as { dmHistoryLimit?: number; dms?: Record<string, { historyLimit?: number }> };
  };

  return getLimit(resolveProviderConfig(config, provider));
}
