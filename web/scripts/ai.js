import { legalMoves, applyMove } from './engine.js';

export const EVAL_WEIGHTS = {
  WIN: 100000,
  MAN: 100,
  KING: 175,
  ROW_ADVANCEMENT: 4,
  LAYER_ADVANCEMENT: 6,
  MOBILITY: 3
};

export const AI_DIFFICULTIES = {
  easy: {
    label: 'Easy',
    maxDepth: 2,
    maxTimeMs: 3000,
    weakMoveChance: 0.55,
    scoreTolerance: 60
  },
  medium: {
    label: 'Medium',
    maxDepth: 4,
    maxTimeMs: 3000,
    weakMoveChance: 0.2,
    scoreTolerance: 25
  },
  hard: {
    label: 'Hard',
    maxDepth: 8,
    maxTimeMs: 3000,
    weakMoveChance: 0,
    scoreTolerance: 0
  },
  expert: {
    label: 'Expert',
    maxDepth: 64,
    maxTimeMs: 3000,
    weakMoveChance: 0,
    scoreTolerance: 0
  }
};

const MAX_QUIESCENCE_PLY = 24;
const FORCED_WIN_THRESHOLD = EVAL_WEIGHTS.WIN - 1000;

function moveKey(move) {
  const pathStr = move.path.map(p => `${p.l},${p.r},${p.c}`).join('>');
  return `${move.from.l},${move.from.r},${move.from.c}->${pathStr}`;
}

function orderMoves(moves, pvMoveKey = null) {
  if (moves.length <= 1) return moves;
  return [...moves].sort((a, b) => {
    if (pvMoveKey) {
      const aIsPv = moveKey(a) === pvMoveKey ? 1 : 0;
      const bIsPv = moveKey(b) === pvMoveKey ? 1 : 0;
      if (aIsPv !== bIsPv) return bIsPv - aIsPv;
    }
    return b.captures.length - a.captures.length;
  });
}

export function evaluate(state, currentMobility = null) {
  const { size, layers, board, currentPlayer } = state;
  const opponent = currentPlayer === 'r' ? 'b' : 'r';

  let myScore = 0;
  let oppScore = 0;
  let myPieces = 0;
  let oppPieces = 0;

  for (let l = 0; l < layers; l++) {
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const piece = board[l][r][c];
        if (!piece) continue;

        let value = piece.king ? EVAL_WEIGHTS.KING : EVAL_WEIGHTS.MAN;

        if (!piece.king) {
          if (piece.c === 'r') {
            value += (size - 1 - r) * EVAL_WEIGHTS.ROW_ADVANCEMENT;
            if (layers > 1) {
              value += (layers - 1 - l) * EVAL_WEIGHTS.LAYER_ADVANCEMENT;
            }
          } else {
            value += r * EVAL_WEIGHTS.ROW_ADVANCEMENT;
            if (layers > 1) {
              value += l * EVAL_WEIGHTS.LAYER_ADVANCEMENT;
            }
          }
        }

        if (piece.c === currentPlayer) {
          myPieces++;
          myScore += value;
        } else {
          oppPieces++;
          oppScore += value;
        }
      }
    }
  }

  if (myPieces === 0) return -EVAL_WEIGHTS.WIN;
  if (oppPieces === 0) return EVAL_WEIGHTS.WIN;

  const myMobility = currentMobility !== null ? currentMobility : legalMoves(state).length;
  const oppMobility = legalMoves({ size, layers, board, currentPlayer: opponent }).length;

  return (myScore - oppScore) + (myMobility - oppMobility) * EVAL_WEIGHTS.MOBILITY;
}

function hasAnyPieces(board, size, layers, color) {
  for (let l = 0; l < layers; l++) {
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        const piece = board[l][r][c];
        if (piece && piece.c === color) return true;
      }
    }
  }
  return false;
}

function negamax(state, depth, alpha, beta, ply, ctx) {
  ctx.nodes++;
  if ((ctx.nodes & 511) === 0 && performance.now() >= ctx.deadline) {
    ctx.timedOut = true;
    return 0;
  }

  const opponent = state.currentPlayer === 'r' ? 'b' : 'r';
  if (!hasAnyPieces(state.board, state.size, state.layers, opponent)) {
    return EVAL_WEIGHTS.WIN - ply;
  }

  const moves = legalMoves(state);
  if (moves.length === 0) {
    return -EVAL_WEIGHTS.WIN + ply;
  }

  const capturesForced = moves[0].captures.length > 0;

  // Past the depth limit, keep searching while captures are forced.
  if (depth <= 0 && (!capturesForced || ply >= ctx.maxQuiescencePly)) {
    return evaluate(state, moves.length);
  }

  const ordered = orderMoves(moves);
  let best = -Infinity;

  for (const move of ordered) {
    const nextState = applyMove(state, move);
    const nextDepth = depth > 0 ? depth - 1 : 0;
    const score = -negamax(nextState, nextDepth, -beta, -alpha, ply + 1, ctx);

    if (ctx.timedOut) return 0;

    if (score > best) best = score;
    if (score > alpha) alpha = score;
    if (alpha >= beta) break;
  }

  return best;
}

function selectMoveForDifficulty(scoredMoves, settings, rng = Math.random) {
  const sorted = [...scoredMoves].sort((a, b) => b.score - a.score);
  const bestScore = sorted[0].score;
  const ties = sorted.filter(entry => entry.score === bestScore);

  const weakMoveChance = settings.weakMoveChance ?? 0;
  const scoreTolerance = settings.scoreTolerance ?? 0;

  if (weakMoveChance <= 0 || sorted.length === 1) {
    return ties[Math.floor(rng() * ties.length)].move;
  }

  if (rng() < weakMoveChance) {
    const nonLosing = sorted.filter(entry => entry.score > -FORCED_WIN_THRESHOLD);
    const poolBase = nonLosing.length > 1 ? nonLosing : sorted;

    if (scoreTolerance > 0) {
      const withinTolerance = poolBase.filter(entry => bestScore - entry.score <= scoreTolerance);
      const weaker = poolBase.filter(entry => entry.score < bestScore);

      // Easy (higher weakMoveChance) prefers genuinely weaker moves when available;
      // Medium (lower weakMoveChance) varies among close alternatives within tolerance.
      if (weakMoveChance >= 0.5 && weaker.length > 0) {
        const weakerPool = weaker.slice(0, Math.min(weaker.length, 4));
        return weakerPool[Math.floor(rng() * weakerPool.length)].move;
      }

      if (withinTolerance.length > 1) {
        const alternatives = withinTolerance.filter(entry => entry.score < bestScore);
        if (alternatives.length > 0) {
          return alternatives[Math.floor(rng() * alternatives.length)].move;
        }
      }

      if (weaker.length > 0) {
        return weaker[0].move;
      }
    }
  }

  return ties[Math.floor(rng() * ties.length)].move;
}

export function chooseMove(state, difficultyOrConfig = 'medium', rng = Math.random) {
  const startTime = performance.now();
  const settings = typeof difficultyOrConfig === 'string'
    ? (AI_DIFFICULTIES[difficultyOrConfig] || AI_DIFFICULTIES.medium)
    : { ...AI_DIFFICULTIES.medium, ...difficultyOrConfig };

  const rootMoves = legalMoves(state);
  if (rootMoves.length === 0) {
    return {
      move: null,
      depthReached: 0,
      positionsSearched: 0,
      timeMs: performance.now() - startTime
    };
  }

  if (rootMoves.length === 1) {
    return {
      move: rootMoves[0],
      depthReached: 1,
      positionsSearched: 1,
      timeMs: performance.now() - startTime
    };
  }

  const maxTimeMs = Math.min(settings.maxTimeMs ?? 3000, 3000);
  const maxDepth = Number.isFinite(settings.maxDepth) ? Math.max(1, settings.maxDepth) : 64;
  const deadline = startTime + maxTimeMs;

  const ctx = {
    nodes: 0,
    deadline,
    timedOut: false,
    maxQuiescencePly: MAX_QUIESCENCE_PLY
  };

  let completedDepth = 0;
  let completedScoredMoves = null;
  let pvMoveKey = null;

  for (let depth = 1; depth <= maxDepth; depth++) {
    if (depth > 1 && performance.now() >= deadline) {
      break;
    }

    ctx.timedOut = false;
    ctx.maxQuiescencePly = depth + MAX_QUIESCENCE_PLY;

    const orderedRoot = orderMoves(rootMoves, pvMoveKey);
    const currentScored = [];
    let alpha = -Infinity;
    const beta = Infinity;

    for (const move of orderedRoot) {
      const nextState = applyMove(state, move);
      // Use full window for Easy/Medium so non-best moves keep accurate scores for variance selection;
      // use (alpha - 1) for Hard/Expert so alpha-beta still prunes losing moves while preserving exact ties.
      const searchAlpha = (settings.weakMoveChance ?? 0) > 0
        ? -Infinity
        : (alpha === -Infinity ? -Infinity : alpha - 1);
      const score = -negamax(nextState, depth - 1, -beta, -searchAlpha, 1, ctx);

      if (ctx.timedOut) break;

      currentScored.push({ move, score });
      if (score > alpha) alpha = score;
    }

    if (ctx.timedOut) {
      break;
    }

    completedDepth = depth;
    completedScoredMoves = currentScored;

    const bestEntry = currentScored.reduce((a, b) => (b.score > a.score ? b : a));
    pvMoveKey = moveKey(bestEntry.move);

    // Stop deepening once a forced win is found (shortest win is already discovered at this depth)
    if (bestEntry.score >= FORCED_WIN_THRESHOLD) {
      break;
    }
  }

  const chosenMove = completedScoredMoves
    ? selectMoveForDifficulty(completedScoredMoves, settings, rng)
    : rootMoves[Math.floor(rng() * rootMoves.length)];

  return {
    move: chosenMove,
    depthReached: completedDepth,
    positionsSearched: ctx.nodes,
    timeMs: performance.now() - startTime
  };
}
