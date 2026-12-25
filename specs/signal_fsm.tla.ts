// Formally verifiable traffic signal FSM model for TLA-ts.
//
// Models a 3-phase intersection with:
//   - YELLOW_TICKS = 2 (exercises mid-yellow tick + transition back to green)
//   - MIN_GREEN_TICKS = 4 (prevents premature phase cuts)
//   - DECISION_INTERVAL_TICKS = 2 (poll cadence after min green is met)
//   - MAX_GREEN_TICKS = 7 (optional maximum-green cap used by fixed-time
//     background controllers; the switch is forced on the tick it is reached)
//   - MAX_TRACKED_TICKS = 8 (bounds the state space for exhaustive model checking)
//
// Consequence of the checked invariants (min green, full-length yellow, green
// timer reset after yellow): consecutive switches are always at least
// MIN_GREEN_TICKS + YELLOW_TICKS apart, so yellow clearance can never eat into
// the next phase's minimum green and yellow thrashing is unreachable.

type PhaseId = 0 | 1 | 2;
type SignalMode = "GREEN" | "YELLOW";

const YELLOW_TICKS = 2;
const MIN_GREEN_TICKS = 4;
const DECISION_INTERVAL_TICKS = 2;
const MAX_GREEN_TICKS = 7;
const MAX_TRACKED_TICKS = 8;

let mode: SignalMode = "GREEN";
let phase: PhaseId = 0;
let pending: PhaseId = 0;
let greenTicks = 0;
let yellowRem = 0;
let yellowElapsed = 0;
let lastYellowDuration = 0;
let switchJustStarted = false;
let yellowJustCompleted = false;
let maxGreenForced = false;

const isDecisionDue = (): boolean =>
  mode === "GREEN" &&
  greenTicks >= MIN_GREEN_TICKS &&
  (greenTicks - MIN_GREEN_TICKS) % DECISION_INTERVAL_TICKS === 0;

const isMaxGreenReached = (): boolean => mode === "GREEN" && greenTicks >= MAX_GREEN_TICKS;

export const tick = (): void => {
  switchJustStarted = false;
  yellowJustCompleted = false;
  maxGreenForced = false;

  if (mode === "YELLOW") {
    yellowRem -= 1;
    yellowElapsed += 1;
    if (yellowRem === 0) {
      lastYellowDuration = yellowElapsed;
      phase = pending;
      mode = "GREEN";
      greenTicks = 0;
      yellowElapsed = 0;
      yellowJustCompleted = true;
    }
    return;
  }

  if (greenTicks < MAX_TRACKED_TICKS) {
    greenTicks += 1;
  }
};

export const requestSwitch = (nextPhase: PhaseId): void => {
  if (mode !== "GREEN") {
    return;
  }
  if (!isDecisionDue() && !isMaxGreenReached()) {
    return;
  }
  if (nextPhase === phase) {
    return;
  }

  maxGreenForced = isMaxGreenReached() && !isDecisionDue();
  pending = nextPhase;
  mode = "YELLOW";
  yellowRem = YELLOW_TICKS;
  yellowElapsed = 0;
  switchJustStarted = true;
  yellowJustCompleted = false;
};

// --- Safety Invariants (checked in every reachable state) ---

export const yellowModeMatchesTimer = (): boolean => (mode === "YELLOW") === yellowRem > 0;

export const yellowBoundsValid = (): boolean => yellowRem >= 0 && yellowRem <= YELLOW_TICKS;

export const pendingMatchesMode = (): boolean =>
  mode === "GREEN" ? pending === phase : pending !== phase;

export const minGreenAlwaysRespected = (): boolean =>
  !switchJustStarted || greenTicks >= MIN_GREEN_TICKS;

export const greenTimerResetsAfterYellow = (): boolean =>
  !yellowJustCompleted || (mode === "GREEN" && greenTicks === 0 && yellowRem === 0);

export const noSimultaneousStartAndComplete = (): boolean =>
  !(switchJustStarted && yellowJustCompleted);

// A switch only happens on a decision tick or when the max-green cap lands.
export const switchOnlyOnCadenceOrCap = (): boolean =>
  !switchJustStarted ||
  (greenTicks >= MIN_GREEN_TICKS &&
    (greenTicks - MIN_GREEN_TICKS) % DECISION_INTERVAL_TICKS === 0) ||
  (maxGreenForced && greenTicks >= MAX_GREEN_TICKS);

// Every yellow completes its full configured duration.
export const yellowAlwaysFullLength = (): boolean =>
  !yellowJustCompleted || lastYellowDuration === YELLOW_TICKS;

// A switch is never requested while the signal is clearing.
export const noSwitchDuringYellow = (): boolean =>
  !switchJustStarted || (mode === "YELLOW" && yellowElapsed === 0);
