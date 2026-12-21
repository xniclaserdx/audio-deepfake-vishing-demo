const state = {
  condition: "mixed",
  sample: null,
  round: 0,
  guess: null,
  locked: false,
  score: {
    rounds: 0,
    user: 0,
    ai: 0,
  },
};

const hasSamples = window.GAME_HAS_SAMPLES !== false;

const audio = document.querySelector("#audio-player");
const playButton = document.querySelector("#play-button");
const newRoundButton = document.querySelector("#new-round-button");
const revealButton = document.querySelector("#reveal-button");
const resultPanel = document.querySelector("#result-panel");
const roundCondition = document.querySelector("#round-condition");
const signalVisual = document.querySelector(".signal-visual");
const verdict = document.querySelector("#verdict");
const actualLabel = document.querySelector("#actual-label");
const aiLabel = document.querySelector("#ai-label");
const fakeScore = document.querySelector("#fake-score");
const roundsPlayed = document.querySelector("#rounds-played");
const userScore = document.querySelector("#user-score");
const aiScore = document.querySelector("#ai-score");
const currentGuess = document.querySelector("#current-guess");

function labelText(label) {
  return label === "real" ? "Real" : "Fake";
}

function setGuess(guess) {
  if (!state.sample || state.locked) return;
  state.guess = guess;
  currentGuess.textContent = labelText(guess);
  revealButton.disabled = false;

  document.querySelectorAll(".guess-button").forEach((button) => {
    button.classList.toggle("selected", button.dataset.guess === guess);
  });
}

function updateControls() {
  playButton.disabled = !state.sample;
  revealButton.disabled = !state.sample || !state.guess || state.locked;
  document.querySelectorAll(".guess-button").forEach((button) => {
    button.disabled = !state.sample || state.locked;
  });
}

function resetRoundUi() {
  state.sample = null;
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  state.guess = null;
  state.locked = false;
  updateControls();
  currentGuess.textContent = "-";
  resultPanel.classList.add("hidden");
  verdict.textContent = "Noch keine Auswertung";
  actualLabel.textContent = "-";
  aiLabel.textContent = "-";
  fakeScore.textContent = "-";
  document.querySelectorAll(".guess-button").forEach((button) => button.classList.remove("selected"));
}

async function loadRound() {
  if (!hasSamples) {
    roundCondition.textContent = "Keine Samples konfiguriert";
    return;
  }

  const round = ++state.round;
  resetRoundUi();
  roundCondition.textContent = "Lade Runde...";
  try {
    const response = await fetch(`/api/round?condition=${encodeURIComponent(state.condition)}`, {
      cache: "no-store",
    });
    if (!response.ok) throw new Error(response.statusText);
    const sample = await response.json();
    if (round !== state.round) return;
    state.sample = sample;
  } catch {
    if (round === state.round) roundCondition.textContent = "Konnte keine Runde laden";
    return;
  }

  updateControls();
  audio.src = state.sample.audio_url;
  audio.load();
  roundCondition.textContent = `${state.sample.condition_title}: ${state.sample.condition_description}`;
}

async function revealRound() {
  if (!state.sample || !state.guess || state.locked) return;
  state.locked = true;
  updateControls();

  const round = state.round;
  let result;
  try {
    const response = await fetch("/api/reveal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: state.sample.id, guess: state.guess }),
    });
    if (!response.ok) throw new Error(response.statusText);
    result = await response.json();
  } catch {
    if (round !== state.round) return;
    state.locked = false;
    updateControls();
    verdict.textContent = "Auswertung fehlgeschlagen. Bitte erneut versuchen.";
    resultPanel.classList.remove("hidden");
    return;
  }

  if (round !== state.round) return;
  state.score.rounds += 1;
  state.score.user += result.user_correct ? 1 : 0;
  state.score.ai += result.ai_correct ? 1 : 0;
  updateScoreboard();

  verdict.textContent = result.verdict;
  actualLabel.textContent = labelText(result.actual_label);
  aiLabel.textContent = labelText(result.ai_prediction);
  fakeScore.textContent = `${result.fake_probability_percent}%`;
  resultPanel.classList.remove("hidden");
}

function updateScoreboard() {
  roundsPlayed.textContent = state.score.rounds;
  userScore.textContent = state.score.user;
  aiScore.textContent = state.score.ai;
}

playButton.addEventListener("click", async () => {
  if (!audio.src) return;
  audio.currentTime = 0;
  const round = state.round;
  try {
    await audio.play();
  } catch {
    if (round === state.round) roundCondition.textContent = "Audio konnte nicht abgespielt werden.";
  }
});

audio.addEventListener("play", () => signalVisual.classList.add("playing"));
audio.addEventListener("pause", () => signalVisual.classList.remove("playing"));
audio.addEventListener("ended", () => signalVisual.classList.remove("playing"));

newRoundButton.addEventListener("click", loadRound);
revealButton.addEventListener("click", revealRound);

document.querySelectorAll(".guess-button").forEach((button) => {
  button.addEventListener("click", () => setGuess(button.dataset.guess));
});

document.querySelectorAll(".condition-button").forEach((button) => {
  button.addEventListener("click", () => {
    state.condition = button.dataset.condition;
    document.querySelectorAll(".condition-button").forEach((candidate) => {
      candidate.classList.toggle("active", candidate === button);
    });
    loadRound();
  });
});

if (hasSamples) {
  loadRound();
} else {
  roundCondition.textContent = "Keine Samples konfiguriert";
}
