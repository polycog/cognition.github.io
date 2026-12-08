// ui.js: WaterJug's one custom visual. Draws the jugs for <div data-render="jugs">.
//
// It reads state that the Python actions set:
//   stage          the contract being edited ({capacities, target, target_jug}), previewed empty
//   plan_problem   the contract a plan was found for
//   plan_frames    [{label, volumes, kind?, src?, dst?}, ...]  (the template's player steps through it)
//   frame          the current frame index (written by the player)
//
// The jugs are built once per contract; moving between frames only changes water heights,
// so CSS transitions animate each pour.
import { renderer } from "../../template/webdemo.js";

renderer("jugs", (el, state) => {
  const frames = state.plan_frames;
  const problem = frames && state.plan_problem ? state.plan_problem : state.stage;

  if (!problem?.capacities?.length) {
    if (el._key !== "empty") {
      el._key = "empty";
      el.innerHTML = `<p class="jug-empty">Set up the jugs, then plan. The search runs here, in this tab.</p>`;
    }
    return;
  }

  const key = JSON.stringify([problem.capacities, problem.target, problem.target_jug]);
  if (el._key !== key) {
    el._key = key;
    build(el, problem);
  }

  const i = frames ? Math.min(state.frame ?? 0, frames.length - 1) : 0;
  const frame = frames ? frames[i] : null;
  update(el, problem, frame ? frame.volumes : problem.capacities.map(() => 0), frame, frames ? i : null);
});

function build(el, problem) {
  const caps = problem.capacities;
  const biggest = Math.max(...caps);
  el.innerHTML = `<p class="jug-caption"></p><div class="jug-row"></div>`;
  const row = el.querySelector(".jug-row");

  caps.forEach((cap, i) => {
    const height = Math.max(4, (cap / biggest) * 15); // rem; the largest jug is 15rem tall
    const jug = document.createElement("div");
    jug.className = "jug";
    jug.innerHTML = `
      <div class="jug-glass" style="height:${height}rem">
        <div class="jug-water"></div>
      </div>
      <div class="jug-label"><strong>0</strong> <small>of ${cap}</small></div>`;
    const glass = jug.querySelector(".jug-glass");
    if (cap <= 40) glass.style.setProperty("--unit", `${height / cap}rem`); // tick marks blur together above ~40
    else glass.classList.add("no-ticks");

    if (problem.target > 0 && problem.target <= cap && (problem.target_jug == null || problem.target_jug === i)) {
      const line = document.createElement("div");
      line.className = "jug-target";
      line.style.bottom = `${(problem.target / cap) * 100}%`;
      line.title = `Target: ${problem.target}`;
      glass.append(line);
    }
    row.append(jug);
  });
}

function update(el, problem, volumes, frame, index) {
  const caps = problem.capacities;
  el.querySelectorAll(".jug").forEach((jug, i) => {
    jug.querySelector(".jug-water").style.height = `${(volumes[i] / caps[i]) * 100}%`;
    jug.querySelector(".jug-label strong").textContent = volumes[i];
    jug.classList.toggle("is-src", frame?.src === i);
    jug.classList.toggle("is-dst", frame?.kind === "pour" && frame?.dst === i);
    const hit = volumes[i] === problem.target && (problem.target_jug == null || problem.target_jug === i);
    jug.classList.toggle("is-hit", hit && index != null);
  });

  const caption = el.querySelector(".jug-caption");
  caption.textContent =
    index == null ? `Previewing ${caps.length === 1 ? "the jug" : `${caps.length} jugs`}, target ${problem.target || "?"}`
    : index === 0 ? frame.label
    : `Step ${index}: ${frame.label}`;

  el.setAttribute(
    "aria-label",
    `${index == null ? "Jugs" : `After step ${index}`}: ${volumes.map((v, i) => `${v} of ${caps[i]}`).join(", ")}`
  );
}
