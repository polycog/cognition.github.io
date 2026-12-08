// ui.js: Blocks World's one custom visual. Draws the stacks for <div data-render="blocks">.
//
// It reads state that the Python actions set:
//   stage          the contract being edited ({start, goal}: stacks, bottom to top), previewed at the start
//   plan_problem   the contract a plan was found for
//   plan_frames    [{label, stacks, block?, src?, dst?}, ...]  (the template's player steps through it)
//   frame          the current frame index (written by the player)
//
// Each block is one element, built once per contract; between frames only its position
// changes, so CSS transitions move it. A single step forward also lifts the moving block
// clear of the stacks, slides it across and drops it (Web Animations).
import { renderer } from "../../template/webdemo.js";

// Okabe–Ito: distinct for the common kinds of colour blindness; the letter carries the meaning,
// the colour only helps tracking. [fill, text] with the text colour chosen for contrast.
const COLORS = [
  ["#E69F00", "#1b1b1b"], ["#56B4E9", "#1b1b1b"], ["#009E73", "#1b1b1b"], ["#F0E442", "#1b1b1b"],
  ["#0072B2", "#ffffff"], ["#D55E00", "#1b1b1b"], ["#CC79A7", "#1b1b1b"], ["#000000", "#ffffff"],
];

renderer("blocks", (el, state) => {
  const frames = state.plan_frames;
  const problem = frames && state.plan_problem ? state.plan_problem : state.stage;

  if (!problem?.start?.length) {
    if (el._key !== "empty") {
      el._key = "empty";
      el.innerHTML = `<p class="bw-empty">Set up the start and the goal, then plan. The search runs here, in this tab.</p>`;
    }
    return;
  }

  const key = JSON.stringify([problem.start, problem.goal]);
  if (el._key !== key) {
    el._key = key;
    el._shown = null;
    build(el, problem);
  }

  const i = frames ? Math.min(state.frame ?? 0, frames.length - 1) : null;
  const frame = frames ? frames[i] : null;
  update(el, problem, frame ? frame.stacks : problem.start, frame, i);
});

function build(el, problem) {
  const blocks = problem.start.flat().sort();
  const cols = problem.start.length;
  const color = Object.fromEntries(blocks.map((b, i) => [b, COLORS[i % COLORS.length]]));

  el.innerHTML = `
    <p class="bw-caption"></p>
    <div class="bw-stage">
      <div class="bw-main-stage">${area(cols, blocks.length + 1)}</div>
      <div class="bw-goal"><p class="bw-goal-label">Goal</p>${area(cols, Math.max(1, ...problem.goal.map((s) => s.length)))}</div>
    </div>
    <p class="bw-legend"><i></i>in its final position</p>`;

  const [main, goal] = el.querySelectorAll(".bw-area");
  for (const b of blocks) main.append(tile(b, color[b]));
  problem.goal.forEach((stack, x) => stack.forEach((b, y) => {
    const t = tile(b, color[b]);
    place(t, x, y);
    goal.append(t);
  }));
}

function area(cols, rows) {
  const labels = Array.from({ length: cols }, (_, i) => `<span>${i + 1}</span>`).join("");
  return `<div class="bw-area" style="--cols:${cols};--rows:${rows}"></div><div class="bw-table" style="--cols:${cols}">${labels}</div>`;
}

function tile(letter, [fill, ink]) {
  const t = document.createElement("div");
  t.className = "bw-block";
  t.dataset.block = letter;
  t.textContent = letter;
  t.style.setProperty("--fill", fill);
  t.style.setProperty("--ink", ink);
  return t;
}

function place(t, x, y) {
  t.style.setProperty("--x", x);
  t.style.setProperty("--y", y);
}

// how many blocks at the bottom of each stack already match the goal (they never move again)
function homeBlocks(stacks, goal) {
  const home = new Set();
  stacks.forEach((stack, x) => {
    for (let y = 0; y < stack.length && stack[y] === goal[x]?.[y]; y++) home.add(stack[y]);
  });
  return home;
}

function update(el, problem, stacks, frame, index) {
  const main = el.querySelector(".bw-main-stage .bw-area");
  const rows = Number(main.style.getPropertyValue("--rows"));
  const home = homeBlocks(stacks, problem.goal);
  const stepForward = index != null && el._shown === index - 1 && frame?.block;
  el._shown = index;

  for (const t of main.querySelectorAll(".bw-block")) {
    const b = t.dataset.block;
    const x = stacks.findIndex((s) => s.includes(b));
    const y = stacks[x].indexOf(b);
    const moving = stepForward && frame.block === b;
    t.classList.toggle("is-moving", !!moving);
    t.classList.toggle("is-home", home.has(b) && index != null);
    if (moving && !matchMedia("(prefers-reduced-motion: reduce)").matches) lift(t, frame, y, rows);
    place(t, x, y);
  }

  el.querySelectorAll(".bw-main-stage .bw-table span").forEach((s, i) => {
    s.classList.toggle("is-src", frame?.src === i);
    s.classList.toggle("is-dst", frame?.dst === i);
  });

  const n = stacks.length;
  el.querySelector(".bw-caption").textContent =
    index == null ? `Previewing the start: ${n === 1 ? "one stack" : `${n} stacks`}, goal on the right`
    : index === 0 ? "Start"
    : `Step ${index}: ${frame.label}`;

  el.setAttribute(
    "aria-label",
    `${index == null || index === 0 ? "Start" : `After step ${index}`}: ` +
      stacks.map((s, i) => `stack ${i + 1} ${s.length ? s.join(" ") : "empty"}`).join(", ")
  );
}

// up out of the source stack, across above everything, down onto the destination
function lift(t, frame, yTo, rows) {
  const ms = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--wd-step-ms")) || 420;
  const yFrom = Number(t.style.getPropertyValue("--y"));
  const top = rows - 1;
  const at = (x, y) => ({
    left: `calc(${x} * var(--col) + (var(--col) - var(--tile)) / 2)`,
    bottom: `calc(${y} * var(--tile))`,
  });
  t.animate(
    [at(frame.src, yFrom), at(frame.src, top), at(frame.dst, top), at(frame.dst, yTo)],
    { duration: ms * 1.6, easing: "ease-in-out" }
  );
}
