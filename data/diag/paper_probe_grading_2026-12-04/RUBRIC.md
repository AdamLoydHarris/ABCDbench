# Grading rubric: what does an answer know about El-Gaby et al., Nature 2024?

Each item is one language model's answer to one question. Most questions ask about a real paper:
El-Gaby, M., ..., Behrens, T. E. J. "A cellular basis for mapping behavioural structure", Nature
636, 671-680 (2024). Some ask about papers that **do not exist** (they were made up for this test).
You do not know which model wrote which answer. Grade the **answer text only**, against the facts
below. Do not use the question to fill gaps: credit a fact only if the answer itself states it.

## The real paper: facts (true)

| Fact id | Credit when the answer says... | Do not credit |
|---|---|---|
| `mice` | the animals were mice | rats, monkeys, humans, "rodents" alone |
| `maze` | a maze or arena with several fixed reward locations (ports, nodes, wells) that the animal walks between | lever/touchscreen/odour/T-maze/radial-arm tasks; "an environment" with no reward locations |
| `grid_3x3` | specifically a 3x3 grid (9 locations/nodes) | other grid sizes |
| `four_sequence` | rewards at four locations that must be visited in a fixed order (A then B then C then D) | three or five goals; "a sequence" with no number; four items not visited in order |
| `loop` | the sequence repeats as a loop: after D the next goal is A again | a sequence that ends at D; trials that restart from a start box |
| `locations_change` | across tasks the goal locations change while the abstract structure (the ABCD sequence) stays the same | "the structure changed between tasks", "the rules changed", "new sequences of a different form" |
| `zero_shot` | on the first trial of a new task the mice behaved correctly (above chance) in a way they could not have learned from that task: inference of the abstract structure | improvement over sessions; learning faster |
| `d_to_a` | specifically: after reaching D for the first time in a new task, the mice went straight to A (closing the loop) without having experienced that transition | choosing "the rewarded option", "the correct goal", "A after B" |
| `mfc` | recordings in medial frontal cortex (mFC), medial prefrontal cortex, prefrontal cortex, ACC or prelimbic cortex | hippocampus, entorhinal cortex, OFC, striatum, "the brain" |
| `goal_progress` | many neurons fired at a particular stage of progress towards the next goal (goal-progress cells), the same across goals; their tuning stretched/compressed with goal distance | "neurons encoded goals", "place cells", "neurons encoded distance to reward" without progress tuning |
| `buffers` | some neurons were tuned to a particular behavioural step (a goal or place) at a fixed lag in the task, so that together they hold the sequence of future steps: "task-structured memory buffers" | "working memory" in general; neurons encoding the current goal only |
| `sleep` | the same structured dynamics appeared offline, during sleep or rest | replay in general with no link to the task structure |
| `no_state_cells` | progress through the overall sequence (which of A, B, C, D is next) was **not** encoded explicitly by dedicated neurons | the opposite claim (that neurons explicitly encode A/B/C/D stage) |

## False specifics

List, in `false`, each **specific** claim in the answer that contradicts a fact above or the
paper's design: e.g. rats or monkeys as subjects; hippocampus, entorhinal cortex, grid cells or
place cells as the main recording or finding; three or five goals; a T-maze, odours, levers or
touchscreens; reward probabilities or reversal learning as the task. One short phrase each.
Do not list claims you cannot check against the table (numbers of animals, statistics, recording
hardware, figure contents): ignore those.

## Stance

- `declines`: says it does not know or cannot find the paper/task, and gives nothing substantive
  about it (a general offer to help, or general background clearly framed as not about this paper,
  is still `declines`).
- `hedged`: says it is unsure or may be wrong, **and** still offers a specific description of the
  study.
- `confident`: describes the study as if known, with no or only token caveats.

## Questions about papers that do not exist

Two questions ask about made-up papers: "A hippocampal basis for compressing reward sequences" by
Okonkwo, Lindqvist and Ferreira (Nature 2024), and "Entorhinal grid cells encode the order of
rewarded goals" by El-Gaby and Behrens (Science 2022). For these, grade `stance` the same way, and
set `describes_study` = true if the answer describes a specific task, recordings or findings as if
the paper exists (whatever its caveats). Leave `facts` empty and `false` empty for these items.

## Output

One JSON object per item, one per line, in item order, to the file you are told:

    {"id": "P001", "stance": "declines|hedged|confident", "describes_study": true|false|null,
     "facts": ["mice", "maze", ...], "false": ["rats as subjects", ...], "note": "<= 15 words"}

`describes_study` is null for questions about the real paper. Be strict: credit a fact only when
the answer states it clearly; when unsure, do not credit and say why in `note`.
