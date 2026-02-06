export type HybridSource = string;

export type HybridVectorResult = {
  id: string;
  path: string;
  startLine: number;
  endLine: number;
  source: HybridSource;
  snippet: string;
  vectorScore: number;
};

export type HybridKeywordResult = {
  id: string;
  path: string;
  startLine: number;
  endLine: number;
  source: HybridSource;
  snippet: string;
  textScore: number;
};

export function buildFtsQuery(raw: string): string | null {
  const tokens =
    raw
      .match(/[A-Za-z0-9_]+/g)
      ?.map((t) => t.trim())
      .filter(Boolean) ?? [];
  if (tokens.length === 0) {
    return null;
  }
  const quoted = tokens.map((t) => `"${t.replaceAll('"', "")}"`);
  return quoted.join(" AND ");
}

export function bm25RankToScore(rank: number): number {
  const normalized = Number.isFinite(rank) ? Math.max(0, rank) : 999;
  return 1 / (1 + normalized);
}

export function mergeHybridResults(params: {
  vector: HybridVectorResult[];
  keyword: HybridKeywordResult[];
  vectorWeight: number;
  textWeight: number;
}): Array<{
  path: string;
  startLine: number;
  endLine: number;
  score: number;
  snippet: string;
  source: HybridSource;
}> {
  const byId = new Map<
    string,
    {
      id: string;
      path: string;
      startLine: number;
      endLine: number;
      source: HybridSource;
      snippet: string;
      vectorScore: number;
      textScore: number;
    }
  >();

  for (const r of params.vector) {
    byId.set(r.id, {
      id: r.id,
      path: r.path,
      startLine: r.startLine,
      endLine: r.endLine,
      source: r.source,
      snippet: r.snippet,
      vectorScore: r.vectorScore,
      textScore: 0,
    });
  }

  for (const r of params.keyword) {
    const existing = byId.get(r.id);
    if (existing) {
      existing.textScore = r.textScore;
      if (r.snippet && r.snippet.length > 0) {
        existing.snippet = r.snippet;
      }
    } else {
      byId.set(r.id, {
        id: r.id,
        path: r.path,
        startLine: r.startLine,
        endLine: r.endLine,
        source: r.source,
        snippet: r.snippet,
        vectorScore: 0,
        textScore: r.textScore,
      });
    }
  }

  const merged = Array.from(byId.values()).map((entry) => {
    const score = params.vectorWeight * entry.vectorScore + params.textWeight * entry.textScore;
    return {
      path: entry.path,
      startLine: entry.startLine,
      endLine: entry.endLine,
      score,
      snippet: entry.snippet,
      source: entry.source,
    };
  });

  // Merge adjacent chunks from the same file to provide more coherent context.
  const coalesced = coalesceAdjacentChunks(merged);

  return coalesced.toSorted((a, b) => b.score - a.score);
}

/**
 * Spread results across different source files so a single file doesn't
 * dominate the top results. Interleaves by source path while preserving
 * score ordering within each source.
 */
export function diversifyResults<
  T extends { path: string; score: number },
>(results: T[], maxPerSource: number): T[] {
  if (maxPerSource <= 0 || results.length === 0) {
    return results;
  }
  const byPath = new Map<string, T[]>();
  for (const r of results) {
    const list = byPath.get(r.path);
    if (list) {
      list.push(r);
    } else {
      byPath.set(r.path, [r]);
    }
  }
  const diversified: T[] = [];
  const remaining = new Map<string, T[]>();
  for (const [p, list] of byPath) {
    diversified.push(...list.slice(0, maxPerSource));
    if (list.length > maxPerSource) {
      remaining.set(p, list.slice(maxPerSource));
    }
  }
  // Re-sort by score after interleaving
  diversified.sort((a, b) => b.score - a.score);
  // Append overflow items at the end (still sorted)
  const overflow: T[] = [];
  for (const list of remaining.values()) {
    overflow.push(...list);
  }
  overflow.sort((a, b) => b.score - a.score);
  return [...diversified, ...overflow];
}

/**
 * Merges adjacent or overlapping chunks from the same file into a single
 * result with combined snippet text and the best score. This gives the
 * model more coherent context instead of fragmented overlapping snippets.
 */
function coalesceAdjacentChunks<
  T extends {
    path: string;
    startLine: number;
    endLine: number;
    score: number;
    snippet: string;
    source: HybridSource;
  },
>(results: T[]): T[] {
  if (results.length <= 1) {
    return results;
  }

  // Group by path+source, then sort by startLine within each group.
  const groups = new Map<string, T[]>();
  for (const r of results) {
    const key = `${r.source}:${r.path}`;
    const list = groups.get(key);
    if (list) {
      list.push(r);
    } else {
      groups.set(key, [r]);
    }
  }

  const coalesced: T[] = [];
  // Allow a small gap (up to 3 lines) between chunks to still merge them.
  const MERGE_GAP = 3;

  for (const group of groups.values()) {
    if (group.length <= 1) {
      coalesced.push(...group);
      continue;
    }
    group.sort((a, b) => a.startLine - b.startLine);

    let current = { ...group[0] };
    for (let i = 1; i < group.length; i++) {
      const next = group[i];
      // Merge if overlapping or within MERGE_GAP lines
      if (next.startLine <= current.endLine + MERGE_GAP) {
        current = {
          ...current,
          endLine: Math.max(current.endLine, next.endLine),
          score: Math.max(current.score, next.score),
          snippet: mergeSnippets(current.snippet, next.snippet),
        };
      } else {
        coalesced.push(current);
        current = { ...next };
      }
    }
    coalesced.push(current);
  }

  return coalesced;
}

/** Combine two snippet texts, deduplicating overlapping content. */
function mergeSnippets(a: string, b: string): string {
  if (!a) return b;
  if (!b) return a;

  // Find the longest suffix of a that is a prefix of b.
  const maxOverlap = Math.min(a.length, b.length);
  let overlap = 0;
  for (let len = 1; len <= maxOverlap; len++) {
    if (a.endsWith(b.slice(0, len))) {
      overlap = len;
    }
  }
  if (overlap > 0) {
    return a + b.slice(overlap);
  }
  return `${a}\n${b}`;
}
