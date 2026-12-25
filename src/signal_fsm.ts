import type { SignalConfig, SignalState } from "./types.js";

export function assertValidSignalConfig(config: SignalConfig): void {
  if (!Number.isInteger(config.numPhases) || config.numPhases < 1) {
    throw new RangeError(`numPhases must be a positive integer, got ${config.numPhases}`);
  }
  if (!Number.isInteger(config.minGreenSeconds) || config.minGreenSeconds < 1) {
    throw new RangeError(`minGreenSeconds must be >= 1, got ${config.minGreenSeconds}`);
  }
  if (!Number.isInteger(config.decisionIntervalSeconds) || config.decisionIntervalSeconds < 1) {
    throw new RangeError(
      `decisionIntervalSeconds must be >= 1, got ${config.decisionIntervalSeconds}`,
    );
  }
  if (!Number.isInteger(config.yellowSeconds) || config.yellowSeconds < 1) {
    throw new RangeError(`yellowSeconds must be >= 1, got ${config.yellowSeconds}`);
  }
  if (
    config.maxGreenSeconds !== undefined &&
    (!Number.isInteger(config.maxGreenSeconds) || config.maxGreenSeconds < config.minGreenSeconds)
  ) {
    throw new RangeError(
      `maxGreenSeconds (${config.maxGreenSeconds}) must be >= minGreenSeconds (${config.minGreenSeconds})`,
    );
  }
}

export function createInitialSignalState(initialPhase = 0): SignalState {
  return {
    mode: "GREEN",
    phase: initialPhase,
    pendingPhase: initialPhase,
    greenElapsedSeconds: 0,
    yellowRemainingSeconds: 0,
    totalSwitches: 0,
  };
}

export function isDecisionDue(state: SignalState, config: SignalConfig): boolean {
  if (state.mode !== "GREEN") {
    return false;
  }
  if (state.greenElapsedSeconds < config.minGreenSeconds) {
    return false;
  }
  return (
    (state.greenElapsedSeconds - config.minGreenSeconds) % config.decisionIntervalSeconds === 0
  );
}

export function isMaxGreenReached(state: SignalState, config: SignalConfig): boolean {
  if (config.maxGreenSeconds === undefined || state.mode !== "GREEN") {
    return false;
  }
  return state.greenElapsedSeconds >= config.maxGreenSeconds;
}

export function requestSwitch(
  state: SignalState,
  nextPhase: number,
  config: SignalConfig,
): SignalState {
  if (!Number.isInteger(nextPhase) || nextPhase < 0 || nextPhase >= config.numPhases) {
    throw new RangeError(`nextPhase ${nextPhase} out of range [0, ${config.numPhases})`);
  }
  if (!isDecisionDue(state, config) && !isMaxGreenReached(state, config)) {
    return state;
  }
  if (nextPhase === state.phase) {
    return state;
  }

  return {
    mode: "YELLOW",
    phase: state.phase,
    pendingPhase: nextPhase,
    greenElapsedSeconds: state.greenElapsedSeconds,
    yellowRemainingSeconds: config.yellowSeconds,
    totalSwitches: state.totalSwitches + 1,
  };
}

export function tickSignal(state: SignalState): SignalState {
  if (state.mode === "YELLOW") {
    const nextRem = state.yellowRemainingSeconds - 1;
    if (nextRem <= 0) {
      return {
        mode: "GREEN",
        phase: state.pendingPhase,
        pendingPhase: state.pendingPhase,
        greenElapsedSeconds: 0,
        yellowRemainingSeconds: 0,
        totalSwitches: state.totalSwitches,
      };
    }
    return {
      ...state,
      yellowRemainingSeconds: nextRem,
    };
  }

  return {
    ...state,
    greenElapsedSeconds: state.greenElapsedSeconds + 1,
  };
}
