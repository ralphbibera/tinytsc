export type SignalMode = "GREEN" | "YELLOW";

export interface SignalConfig {
  readonly numPhases: number;
  readonly minGreenSeconds: number;
  readonly decisionIntervalSeconds: number;
  readonly yellowSeconds: number;
  readonly maxGreenSeconds?: number;
}

export interface SignalState {
  readonly mode: SignalMode;
  readonly phase: number;
  readonly pendingPhase: number;
  readonly greenElapsedSeconds: number;
  readonly yellowRemainingSeconds: number;
  readonly totalSwitches: number;
}

export interface TraceEvent {
  readonly step: number;
  readonly mode: SignalMode;
  readonly phase: number;
  readonly greenElapsedSeconds: number;
  readonly yellowRemainingSeconds: number;
  readonly switchedTo: number | null;
}
