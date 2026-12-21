const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

function startGame() {
  const elements = {};
  function element(selector) {
    return elements[selector] ??= {
      classList: { add() {}, remove() {}, toggle() {} },
      pause() {}, load() {}, removeAttribute(name) { delete this[name]; },
      addEventListener(event, handler) { this[event] = handler; },
    };
  }
  const guess = element(".guess-button");
  guess.dataset = { guess: "real" };
  const requests = [];
  vm.runInNewContext(readFileSync(require.resolve("../static/game.js"), "utf8"), {
    window: {},
    document: {
      querySelector: element,
      querySelectorAll: selector => selector === ".guess-button" ? [guess] : [],
    },
    fetch: () => new Promise((resolve, reject) => {
      requests.push({ respond: data => resolve({ ok: true, json: async () => data }), reject });
    }),
  });
  return { element, requests, guess, next: element("#new-round-button"), reveal: element("#reveal-button") };
}

test("late loads and reveals cannot replace a newer round or change its score", async () => {
  const { element, requests, guess, next, reveal } = startGame();
  const second = next.click();
  requests[1].respond({ id: "b", audio_url: "/b" });
  await second;
  requests[0].respond({ id: "a", audio_url: "/a" });
  await new Promise(setImmediate);
  assert.equal(element("#audio-player").src, "/b");
  guess.click();
  const pending = reveal.click();
  const third = next.click();
  assert.equal(guess.disabled, true);
  requests[3].respond({ id: "c", audio_url: "/c" });
  await third;
  requests[2].respond({ user_correct: true });
  await pending;
  assert.equal(element("#rounds-played").textContent, undefined);
  assert.equal(reveal.disabled, true);
});

test("failed reveal can be retried and scored once", async () => {
  const { element, requests, guess, reveal } = startGame();
  requests[0].respond({ id: "a", audio_url: "/a" });
  await new Promise(setImmediate);
  guess.click();
  const first = reveal.click();
  requests[1].reject(new Error("offline"));
  await first;
  assert.equal(reveal.disabled, false);
  const retry = reveal.click();
  requests[2].respond({ user_correct: true, ai_correct: false });
  await retry;
  await reveal.click();
  assert.equal(requests.length, 3);
  assert.equal(element("#rounds-played").textContent, 1);
  assert.equal(element("#user-score").textContent, 1);
});
