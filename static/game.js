const state = {
  condition: "mixed",
  sample: null,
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
  if (state.locked) return;
  state.guess = guess;
  currentGuess.textContent = labelText(guess);
  revealButton.disabled = false;

  document.querySelectorAll(".guess-button").forEach((button) => {
    button.classList.toggle("selected", button.dataset.guess === guess);
  });
}

function resetRoundUi() {
  state.guess = null;
  state.locked = false;
  revealButton.disabled = true;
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

  resetRoundUi();
  roundCondition.textContent = "Lade Runde...";
  const response = await fetch(`/api/round?condition=${encodeURIComponent(state.condition)}`);
  if (!response.ok) {
    roundCondition.textContent = "Konnte keine Runde laden";
    return;
  }

  state.sample = await response.json();
  audio.src = state.sample.audio_url;
  audio.load();
  roundCondition.textContent = `${state.sample.condition_title}: ${state.sample.condition_description}`;
}

async function revealRound() {
  if (!state.sample || !state.guess || state.locked) return;
  state.locked = true;
  revealButton.disabled = true;

  const response = await fetch("/api/reveal", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      sample_id: state.sample.id,
      guess: state.guess,
    }),
  });

  if (!response.ok) {
    verdict.textContent = "Auswertung fehlgeschlagen";
    resultPanel.classList.remove("hidden");
    return;
  }

  const result = await response.json();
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
  await audio.play();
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
