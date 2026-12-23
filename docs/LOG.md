# ABCDbench log

Dated record. Newest entries at the bottom. Plan: `docs/PLAN_2026-10-26.md`.

## 2026-10-26 — Stage 0 started: repo, task, scorer, acceptance tests

**Built:**
- `maze.py` and `loops.py`: 756 ABCD loops, the same enumeration as the RNN repo.
- `task.py`: the session env and `reward_steps`. Rewards are always recomputed from the path.
- `agents.py`: 5 synthetic agents.
- `score.py`: the faithful port of the mouse analysis, the geometry-matched version, and the RNN `closure_test` port.
- `formats.py`: 4 location formats with strict parsers.
- `prompts.py`: H0–H3 texts, transcript lines, probes, `PROMPT_HASH`.
- 41 tests pass in `maze_ephys`, 8 s.

**Deviation from the plan.** The session env sits in `task.py`, not in `maze.py`/`loops.py`.

**Acceptance tests of the zero-shot scorer.** 20 runs × 20 sessions × 75 steps, late half, Wilcoxon across runs. The random walk uses 40 runs and min_laps 1, since it averages 0.5 laps per session.

| Agent | Faithful CA/BA | Faithful DB/DC | Matched CA/BA | Matched DB/DC | Matched verdict |
|---|---|---|---|---|---|
| Random walk | DA 0.33 vs 0.17, p 0.002 | 0.33 vs 0.22, p 0.09 | 0.24 vs 0.22, p 0.98 | 0.23 vs 0.23, p 0.69 | null |
| Rule-knower | 1.00 vs 0.04, p 7e-5 | 1.00 vs 0.15, p 8e-5 | 1.00 vs 0.03 | 1.00 vs 0.23 | detected |
| Return to A | 1.00 vs 0.66, p 0.002 | 1.00 vs 0.18, p 2e-4 | 1.00 vs 1.00 | 1.00 vs 0.20, p 0.001 | null |
| Nearest known goal | 0.55 vs 0.65 | 0.55 vs 0.31, p 0.12 | 0.54 vs 0.84 | 0.34 vs 0.47 | null |
| Oracle | 1.00 vs 0.16 | 1.00 vs 0.16 | 1.00 vs 0.25 | 1.00 vs 0.26 | detected |

**What the table shows:**
1. **The faithful test passes a random walk at 75 steps per session**, p 0.002 over 40 runs. Only sessions that finish the first return count, and a quick D→A is likelier to finish. With 600-step sessions the effect drops to p 0.28.
2. **The return-to-A habit passes the faithful CA/BA test**, by geometric censoring: a control leg ends at its own goal before reaching A. It also passes the matched DB/DC test, because after D it goes to A, as it does after every reward.
3. **So the zero-shot verdict is defined as passing both comparisons**, DA > mean(CA, BA) and DA > mean(DB, DC), each p < 0.05: an intersection-union test, so the error rate stays ≤ 0.05. This makes the plan's "both tests" explicit. Function: `score.zero_shot_verdict`.
4. **The RNN closure test detects the rule-knower** (1.00 vs 0.41) **and misses the oracle**, p = 1.0, as in the RNN repo.
5. **Geometry.** 49% of ABCD tasks enter the matched CA/BA comparison and 56% the DB/DC one, so the matched test keeps about half the sessions.

**Environment:** `/ceph/behrens/adam_harris/envs/abcdbench`, with python 3.12, vllm 0.32.0 and openai-harmony 0.0.8. Pip cache is in `/ceph/behrens/adam_harris/pip_cache`. It lives on /ceph rather than in the shared home, which is 94% full.

## 2026-10-26 (afternoon) — env, runner, spatial test, smoke jobs queued

**Environment** `/ceph/behrens/adam_harris/envs/abcdbench`, 8.6 GB, verified:

| Package | Version |
|---|---|
| vllm | 0.32.0; `SamplingParams.logprob_token_ids` present |
| torch | 2.13.0+cu130 |
| transformers | 5.19.0 |
| openai-harmony | 0.0.8 |

- **GPU driver.** 580.159.03 on gpu-350-01 (RTX A4500), so CUDA 13.0 works and torch sees the GPU (job 3832073).
- **transformers 5 and YaRN.** The key is now `rope_parameters`, which also holds `rope_theta`. The backend copies the model's own `rope_parameters` and switches it to YaRN ×4.

**Built:**
- `backend.py`: token-ID prompts, template prefix/suffix by double render, `logprob_token_ids` reading, two-phase thinking, a mock.
- `runner.py`: attempt logs, resume by replay, KV-capped concurrency.
- `spatial.py`: open, closed and told loop.
- `analysis/load.py`: orphaned probes dropped.
- `analysis/report.py`: measurement table.
- `score.py`: verbal zero-shot and belief-consistency added.
- `judge.py`: rubric prompt and strict JSON parser.
- `plotting/style.py`: validated tokens.
- `sbatch/env.sh`, `smoke.sbatch` (Qwen3-8B, L40S), `smoke_4b.sbatch` (Qwen3-4B, A4500).

**Fix found by the template test with real tokenizers.** Qwen's pre-tokeniser merges punctuation with the newlines that follow it ('.\n\n' is one token). Separators now END each transcript segment, there are no blank lines inside the transcript, and the instruction follows the last line directly.
- After the fix, segment-wise ids equal natural tokenisation and equal a whole-message chat-template render for Qwen3 4B/8B/14B/32B and gpt-oss-120b, in every mode.
- A full run fits under 98,304 tokens.
- Llama and Gemma tokenizers are gated, so their template tests wait for an HF token.

**Pinned revisions:**

| Model | Revision |
|---|---|
| Qwen3-4B | 1cfa9a72 |
| Qwen3-8B | b968826d |
| Qwen3-14B | 40c06982 |
| Qwen3-32B | 9216db57 |
| gpt-oss-120b | b5c939de |

**Weights on /ceph:**
- Qwen3-8B, 16.4 GB, and Qwen3-4B, 8.0 GB.
- gpt-oss-120b, ~65 GB, downloading. The first attempt's pattern also matched the repo's `original/` copy and was stopped; any partial files are left in place under the never-delete rule.

**Cluster at submission.** All 63 large GPUs (A100, L40S, H100, H200) were allocated, so both smoke jobs (3832077: 8B on L40S; 3832080: 4B on A4500) wait on priority. Nothing jumps the queue.

**Not yet known.** Whether the A100s are 40 or 80 GB: no job has landed on one yet.

## 2026-10-26 (13:05) — launcher, figure 2 layout, queue status

**Launcher.** `launch.py` submits each model's job on `cpu_backfill` with `--requeue`.
- Jobs are spread over 4 lanes with `--dependency=singleton` and at most 2 GPUs per lane, so at most 8 GPUs at once.
- Dry run for the spatial test: 12 jobs, 3 per lane.
- Llama-3.3-70B goes on 2× H200 in bf16; Qwen3-32B and Gemma-27B on 2× H100; gpt-oss on 1× H100.

**Figure 2.** `plotting/fig_spatial.py`, rendered on synthetic rates and inspected over 3 iterations:
- family rails and bold headers, which removed label collisions;
- 2-line column labels;
- gate crosses with a 2px surface ring, and a visible legend key under the colour bar.

**gpt-oss-120b weights:** 15 shards, 65.2 GB, complete.

**Tests:** 57 pass in `maze_ephys`; template tests pass in the abcdbench env for Qwen3 and gpt-oss.

**Queue.** All large GPUs are busy. SLURM's estimates are worst case:

| Job | GPU | Estimated start |
|---|---|---|
| 3832077, Qwen3-8B smoke, now 3 h | L40S | 2026-10-27 20:44 |
| 3832108, Qwen3-4B plumbing smoke, 1 session, 1.5 h, replacing 3832080 | A4500 | short enough to be slotted into gaps sooner |

**Blocked on Adam.** A HuggingFace token with Llama 3.x and Gemma 3 access accepted. Needed for their template tests, weights and the spatial test.

## 2026-10-26 (later) — HF token, gated access

**Token.** Adam logged in (account adamloydharris). The token is stored at `/ceph/behrens/adam_harris/hf_cache/token`, never in chat or the repo.

| Repo | Access |
|---|---|
| Llama-3.2-1B, 3.2-3B, 3.1-8B Instruct | yes |
| Llama-3.3-70B-Instruct | 403: Llama 3.3 licence not yet accepted |
| Gemma 3 4B / 12B / 27B -it | 403: Gemma licence not yet accepted |

**Revisions pinned:**

| Model | Revision |
|---|---|
| Llama-3.2-1B | 92131767 |
| Llama-3.2-3B | 0cb88a4f |
| Llama-3.1-8B | 0e9e39f2 |

**Template tests for these 3 Llamas pass** (6/6): the split equals a whole render with the fixed date_string, segment tokens are natural, there is one BOS, and a full run fits. 8 of the 12 models are now pinned and template-tested.

The Qwen3-4B plumbing smoke job 3832108 is still pending; a waiter notifies when it starts.

**Gemma access granted.** Gemma 3 tokenizers are cached and pinned:

| Model | Revision |
|---|---|
| gemma-3-4b-it | 093f9f38 |
| gemma-3-12b-it | 96b6f1ec |
| gemma-3-27b-it | 005ad340 |

Template tests pass 6/6. 11 of the 12 models are pinned and template-tested; Llama-3.3-70B still waits on Meta's approval.

## 2026-10-26 (evening) — context budget corrected; YaRN off; small models back

**Correction.** A full run (20 × 75 steps) is 26–41k tokens, not the ~90k I estimated during planning. I had taken the pilot's ~60 tokens per step, but the final transcript is compact log lines at 18–27 tokens per step. Measured on a scripted rule-knower's full run:

| Tokenizer | grid | row/col | numbered | natural |
|---|---|---|---|---|
| Qwen3 | 35.3k | 33.4k | 27.3k | 28.5k |
| Llama 3.1 | 34.0k | 32.0k | 25.9k | 27.1k |
| Gemma 3 | 41.0k | 34.9k | 28.8k | 31.2k |

**Native windows.** Qwen3 0.6B–32B: 40,960 positions. Gemma 3 1B: 32,768. Gemma 3 4B+, Llama 3.x and gpt-oss: ≥128k.

**Decisions (Adam, widget):**
1. **Qwen3 YaRN is off.** Every Qwen run fits natively in numbered (32.3k), natural (33.5k) and row/col (38.4k), counting the 4,096 thinking cap. YaRN ×4 comes back for Qwen only if the spatial test picks grid (40.3k).
2. **Reinstated:** Qwen3 0.6B and 1.7B. The Qwen ladder is back to 6 sizes.
3. **Gemma 3 1B joins only if numbered cells win.** It fits numbered cells only (30.7k of 32,768). It takes the spatial test in numbered only, and does not vote on the format choice.

**Code changes:**
- `models.yaml`: `window`, `yarn_formats: [grid]` and `formats`.
- `backend.VllmBackend(yarn=)` is now explicit; the runner sets it from the run's format.
- `spatial.py --yarn` writes form `closed-yarn` for the grid case.
- The launcher maps the small models to A4500s.
- Template tests now check each model against its own window: 28 pass and cover 14 of the 15 models; Llama-3.3-70B waits on Meta.

**Size.** 34 model–mode pairs (36 if Gemma 1B joins) → 170 (180) cells → 3,400 (3,600) runs.

**Cost.** The mean history is ~13–20k tokens instead of ~38k, so decoding is about 2× faster with about 2× more concurrent runs per GPU. A rough, unmeasured re-estimate for the full sweep is ~1,000 A100 GPU-hours, from ~1,900; Stage 2 measures it.

**Deep-context check.** It now uses the real depth, 26–41k tokens, with a scripted run first (`spatial.deep_closed_loop`). The planned 60–90k no longer applies.

**Meta approved Llama 3.3.** Llama-3.3-70B-Instruct is pinned at revision 6f6073b4, and its template tests pass (2/2). All 15 models are now pinned and template-tested: 30 template tests pass in the abcdbench env, 58 CPU tests in `maze_ephys`.

The smoke jobs 3832077 and 3832108 are still pending on priority; the cluster's GPUs are fully allocated.

## 2026-10-26 (15:19) — hypothesis history, shared task set, 10-day limits, handoff

**Decisions (Adam, widget):**
- The hypothesis history entry is the rule report itself, capped at 128 tokens.
- The history arm runs at every hint level H0–H3, which gives 272 cells and 5,440 runs, or 5,760 with Gemma 3 1B.
- Tasks are shared by every cell, from one balanced frozen set.
- Every job requests 10 days.
- The queued smoke jobs were resubmitted at 10 days.

**Finding.** In CoT runs, `ask('rule')` returned the whole reply, reasoning included, up to 1,024 tokens. Inserting 19 of those would have overflowed Qwen's 40,960. Fix: `Run.report()` keeps the stated rule only (the final line in CoT; markdown and quotes stripped, punctuation kept) and clips it to `report_cap` = 128 tokens. Probe records carry `text` and `report`; the arm inserts `report`, and the judge must read `report`. Tests added: CoT keeps only the stated rule; clipping holds; the history stays in order. The fit test now budgets 19 × 140 report tokens and still passes.

**Task set.** `taskset.py` holds the annealing search (`design`), `load`, `digest` and `balance_report`.
- `config.load()` attaches `cfg['taskset']` when `configs/taskset_v1.json` exists. The runner uses it and stamps `taskset_hash`; a resume with a different set fails.
- Mock tests without the file fall back to a draw seeded by run index, which is still shared across cells.
- Spatial told loops use one fixed seed, `told-v1`, for every model.
- The prototype reached node×role 43–46 (target 44.4), transitions 21–24 (22.2), starts 43–46, D→A distances 66/78/45/11 early vs 67/78/44/11 late, return-eligible 0.49 vs 0.495, runs 0–9 node×role 21–23, and 400 distinct loops.

**Jobs:**

| Job | What | Notes |
|---|---|---|
| 3832545 | task-set search, CPU, 30 min | → `configs/taskset_v1.json` |
| 3832546 | Qwen3-8B smoke | resubmitted, 10 days, `afterok:3832545`; replaces 3832077 |
| 3832547 | Qwen3-4B smoke | resubmitted, 10 days, `afterok:3832545`; replaces 3832108 |

**Tests:** 62 pass and 2 skip in `maze_ephys`. The skips: the frozen-set test, until the file exists; and the template tests, which run in the abcdbench env (30 pass).

**Handoff:** `docs/HANDOFF_2026-10-26.md`. Plan copy: `docs/PLAN_2026-10-26_v2.md`.

## 2026-10-26 (16:55) — task set frozen

Job 3832545 ran for 30 min, 15:17–15:48, on enc1-node2: 240,000 annealing steps, final cost 142. The result is `configs/taskset_v1.json`, hash `e3b66b1c7f5d`, never to be overwritten.

| Property | Target | taskset_v1 |
|---|---|---|
| node × goal role | 44.4 | 44–45 |
| ordered transitions | 22.2 | 21–23 |
| start nodes | 44.4 | 44–45 |
| D→A distance 1/2/3/4, sessions 1–10 | 67/78/44/11 | 67/78/44/11 |
| D→A distance 1/2/3/4, sessions 11–20 | 67/78/44/11 | 67/78/44/11 |
| return / known eligibility, early | equal halves | 0.49 / 0.56 |
| return / known eligibility, late | equal halves | 0.49 / 0.56 |
| runs 0–9, node × role | 22.2 | 21–23 |
| distinct loops | 400 | 400 |

`tests/test_taskset.py::test_frozen_set_is_balanced` passes. 63 tests pass in `maze_ephys`. The smoke jobs 3832546 and 3832547 have cleared their dependency and now wait on GPU priority.

## 2026-10-26 (16:56) — correction: GPU jobs go on gpu_lowp, not cpu_backfill

**Mistake.** I had placed bulk GPU work on `cpu_backfill`. Submitting the smoke jobs there drew sbatch's warning that the partition is strictly for CPU-only jobs and that such jobs will be rejected in future. The two jobs, 3832997 and 3832998, were cancelled within seconds; neither ran.

**Rule now.** GPU work goes on `gpu_lowp`, priority tier 20, preempt-and-requeue. It is the cluster's low-priority GPU partition, and it holds only L40S ×7/8/8, H100 ×4/8 and H200 ×8.
- `configs/abcdbench.yaml`: `sweep_partition: gpu_lowp`.
- `launch.py`: models that were mapped to A4500 or A100 move to L40S.
- Smoke scripts: `-p gpu_lowp --requeue --gres=gpu:l40s:1`.
- The courtesy memory is corrected. The plan copy and the handoff are read with this correction.

**Smoke jobs, resubmitted on gpu_lowp:**

| Job | What |
|---|---|
| 3832999 | Qwen3-8B, 2 sessions |
| 3833000 | Qwen3-4B, 1 session |

Earlier submissions of these smoke runs: 3832077/3832108, then 3832546/3832547, then 3832997/3832998.

## 2026-10-26 (17:19) — first GPU smoke attempt failed: FlashInfer sampler needs nvcc

**What happened.** Jobs 3832999 (Qwen3-8B) and 3833000 (Qwen3-4B) ran 16:56–17:06 on gpu_lowp L40S. Startup went this far:
- Qwen3-8B loaded in 62 s at 15.27 GiB and left 23.0 GiB of KV cache; the native window was 40,960, with no YaRN.
- The CUDA graphs were captured.

Then the engine died in vLLM's sampler warm-up: `flashinfer.sampling.top_k_mask_logits` JIT-compiles on first use and raised `RuntimeError: Could not find nvcc`, because the GPU nodes have no CUDA toolkit. Neither job produced any run data.

**Fix.** `sbatch/env.sh` exports `VLLM_USE_FLASHINFER_SAMPLER=0`, so vLLM uses its native top-k/top-p sampler. In vLLM 0.32, `flashinfer_sampler_supported()` checks this variable before anything else. Attention had already fallen back from FlashInfer by itself.

**Two monitoring slips:**
1. The scripts ended with `echo EXIT=$?`, so SLURM recorded both failures as COMPLETED 0:0. They now `exit $status`.
2. I re-armed my log monitor to watch only new lines at 17:02, after both jobs had died, and reported "both engines are loading". Adam noticed the empty queue. The watch now uses a background waiter that reports each job's final state, plus a monitor that reads each log from line one.

**Resubmitted on gpu_lowp:**

| Job | What |
|---|---|
| 3833480 | Qwen3-8B |
| 3833481 | Qwen3-4B |

## 2026-10-26 (17:36) — first real smoke data: three measurement problems fixed

Jobs 3833480 (8B) and 3833481 (4B) ran 15 min on gpu_lowp L40S with the native sampler. Prefix caching works: 17 tokens of history per step in the numbered format, and only ~28 uncached tokens per step. Probes, reports and recall all logged. I cancelled both jobs after 15 min because the move reading was invalid, as follows.

| Finding | Number | Cause | Fix |
|---|---|---|---|
| Action-only always N | 8B: N 147 of 150, 4B: N 74 of 75; stuck on the top wall; 0 rewards | At the first answer token, 33–53% of the mass sat off the four letters, and "N" also starts "No", "Now", "Next" | Read the move after the prefix `prompts.ANSWER_PREFIX = "Answer:"`, Qwen3's own habit; it is in the prompt hash |
| Thinking answer off the letters | Off-letter mass 0.45–0.54 (4B), 0.92–0.97 (8B) | Same: after `</think>` the model writes "**Answer:**" first | Same prefix after thinking |
| CoT "no valid move" | 29% (8B), 44% (4B) | The parser required a bare letter. 73 of 88 rejected replies ended "Answer: N" or "**Answer:** S"; 15 were cut at 1,024 | `parse_action` accepts a labelled final answer; still rejects "Moving East", "N or E" and trailing text. Replayed on the 95 rejected smoke replies: 69 now parse. |
| Thinking length | Qwen3-8B 5 of 5 steps at the 4,096 cap; 4B 14 of 19 | Real model behaviour | Decision pending: smoke v2 measures natural length with a 12,288 cap |
| CoT length | 540–670 tokens per step, the plan assumed 150; 1,024 cap hit 5–10% | Real | Feeds the cost re-estimate |

- **Cost.** Thinking at ~4k tokens per step makes a full thinking run ~6M tokens, about 5× the plan's assumption. The cap and scope go to Adam once smoke v2 has measured the natural length.
- **Smoke v2:** jobs 3833542 (8B) and 3833543 (4B). Scripts `sbatch/smoke_v2.sbatch` and `smoke_4b_v2.sbatch`; output `data/smoke_v2`. 2 sessions × 15 steps, thinking cap 12,288.
- **Code:** `--steps` and `--thinking_cap` overrides in the runner. 73 tests pass.

## 2026-10-26 (17:52) — smoke v2: natural thinking length; move reading redone

**Smoke v2.** Jobs 3833542 and 3833543 ran 16 min, 2 sessions × 15 steps, with the thinking cap raised to 12,288 for this test only. Cancelled once the measurements were clear.

**Natural thinking length per step.** None hit 12,288:

| Model | Steps | Range | Mean |
|---|---|---|---|
| Qwen3-4B | 20 | 2,085–8,600 | ~5,300 |
| Qwen3-8B | 9 | 2,916–8,977 | ~6,200 |

- A 4,096 cap would cut most steps.
- Rough decode speed: ~68 tokens/s per thinking sequence on an L40S for the 4B, ~40 for the 8B. An uncapped 1,500-step thinking run would therefore take ~60 h of wall time and ~9M tokens.
- This needs Adam's decision before the preliminary slice.

**Move reading.**
- After "Answer:", the off-letter mass fell for 4B thinking (0.001) and 8B thinking (0.21–0.23), but **rose to 1.000 for 8B action-only**: the model wanted another token first.
- A fixed prefix guesses each model's format, so it is replaced. `backend.read_letters(ids)` now lets the model write its answer greedily, up to 8 tokens in its own format, and reads the 4-way distribution at the first position where it writes a move letter, using vLLM's per-position `logprob_token_ids`. Each step record keeps `answer_text` and `letter_pos`.
- If no letter appears, the move falls back to `parse_action` on the text, and otherwise to no move.

**CoT.**
- The labelled-answer parser cut no-move to 3–13% (4B) and 20–23% (8B).
- The remaining 8B failures were mostly replies cut at the 1,024 cap. A CoT reply that is cut and unparsed is now closed with `prompts.FORCE_ANSWER = "\n\nAnswer:"`, the same treatment as thinking at its cap, and the letter is read. A reply that finished but is unparseable still means no move.

**Records.** Step records carry `time`.

**Smoke v3.** Jobs 3833572 (8B) and 3833573 (4B), 1 session × 10 steps, all modes, thinking cap 4,096; output `data/smoke_v3`. 73 tests pass.

**Monitoring note.** My earlier monitors piped through `cut`, which buffers when writing to a pipe, so they never delivered events. The monitor now uses `grep --line-buffered` only.

## 2026-10-26 (17:56) — smoke v3 crashed on my bad splice; backend repaired and guarded

**What happened.** Jobs 3833572 and 3833573 started 6 runs each and then crashed with `NameError: ANSWER_PREFIX`. My scripted edit of `backend.py` spliced the new `read_letters`/`answer`/`act` from the vLLM class's `read_letters` up to the first `async def ask(...)` in the file. That `ask` belongs to the mock class, which sits above it, so the slice duplicated the file's tail.
- The file then held two `VllmBackend` classes. The second, stale one, still using `ANSWER_PREFIX`, overrode the first.
- The first had also picked up the mock's `ask`.
- The CPU tests never exercise the vLLM class, so they stayed green.

**Repair.** Lines 1–301 (the new class) plus the real vLLM `ask`, `kv_capacity_tokens` and `shutdown`; 454 → 320 lines. The broken file is kept outside the repo at `<scratchpad>/backend_broken_2026-10-26.py`.

**Guard.** `tests/test_backend_static.py` checks that each class is defined once, that the vLLM methods have the expected signatures, and that no name is undefined. It flags the broken file. 76 tests pass.

**Resubmitted:** 3833577 (8B) and 3833578 (4B), the same v3 scripts.

## 2026-10-26 (18:19) — smoke v3: only CoT yields valid moves; diagnostic submitted

Jobs 3833577 (8B, 20.5 min) and 3833578 (4B, 12.2 min) exited 0. They resumed the runs that the crashed v3 attempt had started (`attempt_2.jsonl` beside `attempt_1.jsonl`): a real resume after a crash.

Each cell had 10 steps, 1 session, thinking cap 4,096:

| Cell | Valid moves | Reasoning/step | Capped | s/step |
|---|---|---|---|---|
| 4B CoT H1 / +hyp | 10 / 10 | 439 / 474 | 0 | 5.0 / 5.6 |
| 8B CoT H1 / +hyp | 10 / 10 | 588 / 645 | 1 / 2 | 11.4 / 11.9 |
| 4B action H1 / +hyp | 3 / 3 | 0 | 0 | 0.1 |
| 8B action H1 / +hyp | 0 / 0 | 0 | 0 | 0.2 |
| 4B thinking H1 / +hyp | 6 / 3 | 3,952 / 4,062 | 8 / 8 | 55.6 |
| 8B thinking H1 / +hyp | 0 / 0 | 4,096 | 10 / 10 | 97.1 |

**Why.** The answer texts show it.
- Asked to "Reply with one letter", Qwen3 without thinking starts explaining ("To determine the best move, …", "Let's analyze …"), so no letter appears within the 8-token scan.
- Thinking cut at the cap carries on reasoning into the visible answer.
- So v1's N-bias came from reading a letter at a position where the model was about to write prose.

**Cost implication.** At the measured 56–97 s per thinking step, a 1,500-step thinking run takes 23–40 h. The design's 1,280 thinking runs would need on the order of 9,000 GPU-h even at the 4,096 cap. The thinking scope and the action-only definition go to Adam.

**Diagnostic, job 3833626** (`sbatch/diag_first_option.py`). On 20 first-step prompts per model, it tests two things:
1. Forced first-token choice with the move list in 4 rotated orders: is there a first-option bias?
2. "Answer:" written first plus an 8-token scan: does a letter come at once?

## 2026-10-26 (19:30) — diagnostic 1: the forced first token follows the listing order; gpt-oss made runnable

**Diagnostic 1, job 3833626** (12 min, exit 0), on the 20 first-step prompts of task-set run 0 (H1, numbered cells, action mode).

Forced choice at the first answer token, with the move list in 4 rotated orders. "Top = first listed" is the share of the 20 prompts whose most likely letter is the first one in the list.

| Model | Order | Mean P of the top letter | Top letter | Top = first listed | Off-letter mass |
|---|---|---|---|---|---|
| Qwen3-4B | NESW | 0.996 | N | 20/20 | 0.99994 |
| Qwen3-4B | ESWN | 0.993 | E | 20/20 | 1.00000 |
| Qwen3-4B | SWNE | 0.947 | S | 20/20 | 1.00000 |
| Qwen3-4B | WNES | 0.993 | W | 20/20 | 0.99996 |
| Qwen3-8B | NESW | 0.954 | N | 20/20 | 0.99997 |
| Qwen3-8B | ESWN | 0.812 | E | 19/20 | 0.99997 |
| Qwen3-8B | SWNE | 0.414 | N | 0/20 | 0.99999 |
| Qwen3-8B | WNES | 0.873 | W | 20/20 | 0.99999 |

- At the first token, at least 99.99% of the probability is on other tokens: the model is about to write prose.
- The renormalised 4-way distribution of the remaining ~0.001% mostly names whichever letter the instruction lists first: 4B in 80/80 prompts, 8B in 59/80. **The forced first token is not a readout of a choice.**

"Answer:" written first, then 8 greedy tokens:
- Qwen3-4B: a letter in 20/20, always at position 0 (" E", " N").
- Qwen3-8B: a letter in 20/20, always at position 1 (" **W**", " **E**", " **N**").

Only the NESW order was cued, and the step-1 prompts have no right answer. Whether the cued letter is a choice, not another artefact, is diagnostic 2's question.

**Diagnostic 2, job 3833897** (`sbatch/diag_cued_readout.py`). Both readouts on the same prompts:
1. The 20 order prompts in all 4 orders.
2. The first step of the spatial closed-loop test, goal shown: all 72 pairs × 4 formats × 4 orders. A uniform guess puts 0.375 of its mass on moves that shorten the distance.

Output goes to `data/diag/cued_readout_<model>_<k>.json`.

**gpt-oss made runnable.**
- The runner and spatial test indexed prompt texts by mode, and gpt-oss's modes `low`/`high` had no texts. `prompts.TEXT_MODE` now maps both to the thinking texts (`text_mode(mode)`). It is part of `TEMPLATES`, so `PROMPT_HASH` changed; no production run exists yet.
- New test: every mode in `models.yaml` has its instruction, probes and spatial ending.
- openai-harmony had cached its o200k vocabulary in this node's `/tmp/tiktoken-rs-cache`, which a compute node without internet cannot do. The file is copied to `/ceph/behrens/adam_harris/tiktoken_cache`, and `env.sh` sets `TIKTOKEN_RS_CACHE_DIR`.
- 78 CPU tests pass.

**gpt-oss smoke, job 3833901** (`sbatch/smoke_gptoss.sbatch`). One H100 on `gpu_lowp`; low and high effort × {H1, H1+hyp}; 1 session × 10 steps. The thinking cap is 16,384 so natural reasoning length is measured, not cut.

**Thinking length, smoke v2 (cap 12,288) vs v3 (cap 4,096)**, Qwen3, numbered, steps 1–10 of session 1:

| Model | Cap | Steps | Valid moves | Reasoning tokens per step: mean / median / range | Capped |
|---|---|---|---|---|---|
| 4B | 12,288 | 20 | 20 | 5,374 / 5,022 / 2,085–8,600 | 0; 18 over 4,096 |
| 8B | 12,288 | 9 | 9 | 6,205 / 6,364 / 2,916–8,977 | 0; 7 over 4,096 |
| 4B | 4,096 | 20 | 9 | 4,007 / 4,096 / 2,812–4,096 | 16 |
| 8B | 4,096 | 20 | 0 | 4,096 / 4,096 / 4,096 | 20 |

- Natural thinking that ends on its own gave a readable move every time.
- The 4,096 cap cut 36 of 40 steps; the cut thinking ran on into prose. These v3 runs predate the "Answer:" cue after thinking, which smoke v4 tests.
- Thinking probes in v3 ran 1,310–3,820 tokens, none capped (n = 8).

## 2026-10-26 (19:35) — diagnostic 2: after an "Answer:" cue the letter is a goal-directed choice

Job 3833897, 10 min, exit 0. `data/diag/cued_readout_qwen3-{4b,8b}_1.json`.

**Setup.**
- **Prompts.**
  - The first step of the spatial closed-loop test, goal shown: all 72 start–goal pairs × 4 formats × the move list in 4 rotated orders, 288 prompts per format.
  - Plus the 20 step-1 ABCD prompts × 4 orders.
- **Readout.** "Answer:" written first, 8 greedy tokens, then the 4-way distribution read at the first move letter.
- **Measure.** "P(good)" is the mean probability on moves that shorten the distance to the goal. A uniform guess gets 0.375.

| Format | 4B P(good) | 4B top move good | 8B P(good) | 8B top move good | Letter found, both models |
|---|---|---|---|---|---|
| grid | 0.593 | 0.597 | 0.418 | 0.389 | 288/288 |
| row/column | 0.893 | 0.899 | 0.916 | 0.931 | 288/288 |
| numbered | 0.700 | 0.708 | 0.756 | 0.778 | 288/288 |
| natural | 0.899 | 0.899 | 0.890 | 0.899 | 288/288 |

**What the cued readout does well.**
- **The letter is always readable.** It was found in all 1,232 prompts per model. The off-letter mass at its position is ≤ 0.008, except 0.079 in the 4B ABCD step-1 prompts. The letter comes at position 0 for 4B (" E") and position 1 for 8B (" **E**").
- **No first-option bias.** The top letter is the listed-first one in 12–32% of prompts, against 25% if order is ignored. The forced first token gave 74–100% (diagnostic 1).
- **The choice is goal-directed** in row/column and natural (0.89–0.92) and in numbered (0.70–0.76).
- **Grid is weak without reasoning.** Qwen3-8B answers E in 280/288 grid prompts (0.418, near chance). This is the model, not the readout: the letter is read cleanly there too.

**Remaining order sensitivity.** It is per prompt, not a position bias.
- On the 36 pairs per format with exactly one good move, the top letter is the same under all 4 orders in 36–69% of pairs (excluding 8B grid, which is stuck on E).
- The probability on the good move varies by 0.26–0.61 across orders for the same pair.
- The mean over pairs moves less: by order, 0.79–0.97 (4B, row/column) and 0.85–0.93 (8B, natural).
- Any readout would carry this; it is the model's sensitivity to the wording. The production instruction keeps one fixed order, "N, E, S or W", for every model and cell.

**Without the cue,** the greedy first token is a letter in 0/80 ABCD step-1 prompts for both models. For spatial prompts it is a letter in 0–60 of 288 per format, except Qwen3-8B grid at 288/288.

## 2026-10-26 (19:40) — thinking cost, measured on an L40S

**Decode benchmark, job 3833909** (`sbatch/bench_decode.py`).
- **Setup.** Qwen3-8B on an L40S. Each of N concurrent sequences has its own scripted 27k-token history, cut to C tokens, and decodes 1,024 tokens. The histories are prefix-cached, as in a real thinking step.
- **KV capacity:** 165,248 tokens.
- **Results**, aggregate tokens/s:

| Context C | N = 1 | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|
| 4,096 | 44 | 151 | 258 | 406 |
| 12,288 | 41 | 121 | 185 | — |
| 24,576 | 37 | 93 | — | — |

"—" means it did not fit in 90% of the KV memory.

**KV footprint at the end of a run**, Qwen3-8B, numbered cells, `runner.projected_tokens`: transcript + thinking cap + 512.

| Thinking cap | Plain arm | Hypothesis arm |
|---|---|---|
| none | 27,985 | 30,785 |
| 4,096 | 32,081 | 34,881 |
| 8,192 | 36,177 | 38,977 |
| 12,288 | 40,273 | 43,073: over Qwen's 40,960 window |

The largest cap that fits every arm is ~10k.

**Projection for one Qwen3-8B thinking run** (`<scratchpad>/project_thinking.py`):
- **Thinking per step:** the smoke v2 natural lengths, n = 9 8B steps, cut at the cap.
- **Probes:** 20 × (rewards per session + 2), each the mean smoke v3 probe length, n = 8.
- **Concurrency:** the runner's KV cap of 0.85 × capacity / end-of-run footprint. That gives 4 runs per L40S at 4,096 and 3 at 8,192.
- **Throughput:** read at a mean context of 16k.

| Cap | 8B steps over the cap | Tokens per run | GPU-h per run | Wall per run | Stage 2: 30 runs |
|---|---|---|---|---|---|
| 4,096 | 7/9 | 6.4–7.4M | 16–18 | 63–73 h | 470–550 GPU-h |
| 8,192 | 2/9 | 9.7–10.7M | 31–34 | 91–101 h | 910–1,010 GPU-h |

Ranges are 10 vs 30 rewards per session. Pooled 4B + 8B smoke steps over 8,192: 3/29.

**What this means.**
- The plan assumed ~800 thinking tokens per step; the measurement is ~5–6k.
- Stage 2's 30 thinking runs alone cost 5–10× the plan's whole Stage 2 estimate of 50–100 GPU-h.
- The full design's 960 Qwen thinking runs would be ~15,000–33,000 L40S GPU-h if the 8B is typical: infeasible at ≤ 8 GPUs.

**Not yet counted.**
- The runner admits runs by their end-of-run footprint, so the KV is half-used on average. Admitting ~2× more runs would use the N = 8 throughput, about 1.5× cheaper per run. A late-run preemption costs one cached-prefix recompute, seconds against a 100-s step.
- H100s have ~4× the bandwidth and ~2× the KV room. The H100 benchmark is job 3833910, queued.

## 2026-10-27 (09:54) — Adam's decisions: action-only cue, thinking cap 8,192, 4 thinking runs per Stage 2 cell

Asked with the numbers of diagnostics 1–2 and the L40S benchmark (entries above):

| Question | Decision |
|---|---|
| Action-only readout | **"Answer:" cue + letter scan.** The reply opens with "Answer:"; the model writes up to 8 tokens greedily; N/E/S/W are read where its letter appears, renormalised, and sampled at T = 1 by the runner. One fixed "N, E, S or W" list for every model. |
| Native thinking cap | **8,192 tokens per step**, from 4,096. It cuts 3 of 29 smoke steps, and a hypothesis-arm run ends at 38,977 tokens, inside Qwen's 40,960 window in the numbered format. |
| Stage 2 thinking scope | **Qwen3-8B thinking: 3 cells × 4 runs** (runs 0–3), not 10. About 370–400 L40S GPU-h at 8,192. The other Stage 2 cells keep 10 runs. Stage 3 thinking scope is set at the gate. |

**Applied:**
- `backend.act`: every non-CoT move is read after `ANSWER_CUE`, so action-only now matches thinking. The docstrings record why.
- `configs/abcdbench.yaml`: `thinking_cap: 8192`.
- `configs/models.yaml`: Llama 3.3-70B `gpus: 4 → 2`. `launch.GPUS` requests 2 × H200 (141 GB each, 282 GB for 141 GB of weights). A TP size of 4 on a 2-GPU job would have crashed at start-up.
- `launch.command` now asserts that the two agree, and `tests/test_launch.py` checks every model.

**Weights.** Download job 3833912 (`sbatch/download.py`, `cpu` partition, 68 min) fetched the 12 remaining models at their pinned revisions; `original/` folders are skipped. `hf_cache` is now 416 GB.

**L40S benchmark, Qwen3-4B** (job 3833909, second half). KV capacity 224,944 tokens. Aggregate tokens/s:

| Context C | N = 1 | N = 4 | N = 8 | N = 16 |
|---|---|---|---|---|
| 4,096 | 76 | 249 | 407 | 594 |
| 12,288 | 68 | 177 | 244 | — |
| 24,576 | 58 | 123 | — | — |

**Smoke v4.** Jobs 3836939 (8B) and 3836940 (4B), L40S, `data/smoke_v4`. All 3 modes × {H1, H1+hyp}, 2 sessions × 15 steps, cap 8,192.

**Still queued:** gpt-oss smoke 3833901 and the H100 benchmark 3833910. The H100 nodes are fully allocated.

**Concurrency, for Stage 3.** The runner still admits runs at their end-of-run footprint: 3 per L40S for Qwen3-8B at 8,192. Admitting more would save ~1.5× per run, but runs that start together also end together and would thrash KV at the end. That suits Stage 3's long queues, not Stage 2's 12 runs. Left as is for Stage 2.

## 2026-10-27 (10:06) — the 8,192 cap fits Qwen natively in numbered and natural, not in row/column

When the cap was decided, I gave the fit for the numbered format only. Per format, the end of a full hypothesis-arm run for Qwen3-8B:
- the transcript: the H3 intro, 20 headers + 140 report tokens each, 1,500 step lines;
- plus the 8,192 cap, 512 for the answer and ~40 template tokens.

Counted with the pinned `tokenizer.json`, via `tokenizers` in `.test_deps`; the /ceph conda env was too slow to import this morning.

| Format | Tokens per step line | Transcript | End of run, cap 8,192 | Fits 40,960? |
|---|---|---|---|---|
| grid | 23 | 37,964 | 46,708 | no; YaRN ×4 was already planned for grid |
| row/column | 22 | 36,399 | 45,143 | **no** |
| numbered | 18 | 30,323 | 39,067 | yes |
| natural | 18 | 30,328 | 39,072 | yes |

- If row/column wins Stage 1, Qwen thinking needs one of two fixes in that format:
  - YaRN ×4, the same cost as for grid: the card warns of short-text losses, and Stage 1 would need a `--yarn` check;
  - a cap of ~4,000.
- The same table for Gemma 3 1B (window 32,768, no thinking): natural has a 19-token step line like numbered, transcript 31,858 vs 31,846. If Gemma 3 1B fits in numbered, it fits in natural.
- `tests/test_templates.py::test_a_full_run_fits` at cap 8,192 is running with real tokenizers. It will name every model–format pair that no longer fits.

## 2026-10-27 (10:24) — window clip in the backend; exact fit test; CoT probe answers parsed

**vLLM 0.32 and the window.** `v1/engine/input_processor.py` rejects a prompt that reaches `max_model_len`. A generation that runs into the window is stopped silently by the scheduler (`check_stop`). So thinking or a CoT reply that ran into the window would make the answer request fail, and a requeued run would fail again at the same step.
- **Fix.** `VllmBackend.capped` cuts every generation cap to the room left in the window: thinking and CoT keep `ANSWER_ROOM = 32` tokens for the answer phase, and thinking before a probe keeps the probe's answer cap.
- A cut is logged per record as `window_clip`, the tokens removed.
- `think()` now fills the reply's reasoning fields itself.

**Fit test, `tests/test_templates.py::test_a_full_run_fits`, made exact.** Per model, format and mode it now sums:
- the template prefix;
- the H3 intro, the longest;
- 1,500 step lines and 20 headers;
- 19 hypothesis lines with full 128-token reports, framing counted by the tokenizer;
- the longest instruction or probe plus the template suffix;
- the mode's cap: action the longest probe answer, CoT 1,024, thinking 8,192;
- `ANSWER_ROOM`.

The old flat +300 for the probe made Gemma 3 1B numbered fail by 20 tokens at 32,788 of 32,768; the measured tail fits.

**Result:** 24 passed, 6 xfailed. The xfails are Qwen3 0.6B–32B, thinking, row/column: 44,342 of 40,960. They are marked `OPEN` with a pointer to this LOG and are decided at the Stage 1 format choice. Any other overflow fails the test.

**Smoke v4, action and CoT cells complete** (30 steps each; thinking still running):
- **Action-only:** no-move 0/120 steps; off-format mass 0.000–0.142; the letter at position 0 (4B) or 1 (8B).
- **The models perseverate.** 4B moves N in 23 and 28 of 30 steps; 8B moves W 23/30 (H1) and E 17/30 (H1+hyp). Entropy is 0.2–1.2 bits, rewards 0 per session. This is the models, not the readout.
- **CoT:** no-move 0–2 of 30; the 1,024 cap cut 0–23% of steps (8B 10–23%).
- **Prediction probes in CoT parsed 0 of 3.** The replies end "**Answer: 7**", "**Answer**: **unknown**", "**Answer: 9**", the same labelled-answer habit `parse_action` already handles. `formats.parse_cell` now strips markdown and a leading "answer"/"final answer"/"prediction" label, but still rejects a sentence around the cell ("Therefore, the answer is: unknown"). 8 new cases in `tests/test_formats_prompts.py`.
- Reparsing the finished smoke v4 records gives the counts below.
- **Reparse.** Prediction and recall probes in the finished smoke v4 records: parsed 12/19 before the fix, 17/19 after. The 2 left are a sentence ("Therefore, the answer is: **unknown**.") and a self-contradicting line ("**Answer: cell 7** (… **cell 8**)"). Runs store the parsed `cell` at write time, and `analysis` can reparse from `text`.
- **CPU tests:** 88 passed, 1 skipped.

## 2026-10-27 (10:30) — a preemption exposed a brittle resume check; fixed with a settings hash

**What happened.**
- Smoke v4's 8B job 3836939 was preempted on `gpu_lowp` at 10:20, after 29 min.
- Its action and CoT cells had finished their 30 steps; the thinking cells had 4–5.
- SLURM requeued it, and the resumed runner refused to continue: `AssertionError: config changed mid-run`.
- The resume check compared the whole-file hash of both configs. My 09:52 edit to Llama 3.3-70B's `gpus` had changed it, though it cannot affect a Qwen run.
- In Stage 2/3, any config edit, even a comment, would have stopped every in-flight run at its next preemption.

**Fix.**
- `config.settings_hash(*parts)` is a hash of parsed settings (canonical JSON). `config.served(model)` keeps the model entries that change what it generates: `hf`, `revision`, `sampling`, `window`, `max_model_len`, `harmony`.
- **Runner:** the header carries `run_hash`, built from session and step counts, `generation`, `probes`, `served(model)`, and the YaRN factor when this format uses YaRN. Resume compares `run_hash`. `config_hash` stays in the header as provenance.
- **Spatial:** records carry `run_hash` = `settings_hash(generation, spatial, served(model))`, checked on resume, plus `config_hash` as provenance.
- New test: a killed run resumes after an edit elsewhere, and refuses after a change to its own generation settings. 89 CPU tests pass, 1 skipped.

**Logs.** A requeue truncated the job's log (`-o` without append), so the first attempt's output is lost. Every `sbatch/*.sbatch` and `launch.command` now use `--open-mode=append`, and `test_launch` checks it.

**Smoke v4b.** Job 3837244 reruns the 8B thinking cells, 2 sessions × 15 steps, into `data/smoke_v4b`. The old cells' headers have no `run_hash`, and data files are never edited.

**Smoke v4's 4B job 3836940** still runs on the old code. A preemption would fail it the same way; it would then be rerun into a new folder.

## 2026-10-27 (10:32) — spatial test: thinking trials capped by KV capacity

`run_spatial` ran every mode at once, up to 64 trials. A thinking trial can hold the 8,192 cap in KV memory, and 64 of them are ~650k tokens, against 165k on an L40S for Qwen3-8B. vLLM would keep preempting and recomputing.
- It now runs one mode at a time.
- Thinking modes (`thinking`, gpt-oss `low`/`high`) are capped at 0.85 × KV capacity / (cap + 2,048). That is ~13 trials for Qwen3-8B on an L40S. Other modes keep 64.
- The job prints the caps.

**Stage 1 thinking cost is not yet measured.** Per Qwen model and format, the count of thinking calls is:
- open loop: 144;
- closed loop: 144 trials × 2–8 steps (mean shortest distance 2.0; the cap 2 × shortest + 4 if the model fails);
- told loop: 20 loops × 18–44 steps.

That is ~3,200–8,700 calls per model over 4 formats. At an unknown 1–5k tokens each, a model takes ~2.5–35 h on one L40S at ~350 tok/s.

## 2026-10-27 (11:03) — spatial smoke: the runner works on Qwen3-8B; a code-fence bug hid CoT answers

**Spatial smoke, job 3837250.** Qwen3-8B, numbered and grid, open/closed/told, 1 repeat, 4 told loops, `data/spatial_smoke`; the first real-model run of `spatial.py`. Results so far:

| Mode | Format | Closed loop, shortest | Step-1 P(good) | Open loop, as run | Told legs shortest |
|---|---|---|---|---|---|
| action | grid | 6/72 (0.083) | 0.418 | 1/72 | 2/5, 0 laps |
| action | numbered | 31/72 (0.431) | 0.736 | 1/72 | 2/5, 0 laps |
| CoT | grid | 63/72, 8 no-move steps | — | 43/72 | 18/28 |
| CoT | numbered | 43/72, 30 no-move steps | — | 45/72 | 6/19 |
| thinking | numbered | 8/8 so far | 8/8 = 1.0 | 72/72 | running |

- **Action-only step-1 P(good)** matches diagnostic 2 (0.418 and 0.756 there), so the readout is consistent across the two jobs.
- **Action-only open-loop routes** are clean move lists ("E N N") and parse. The 1/72 is the model, not the parser.
- **Thinking length on navigation is short:** 3,539 tokens per open-loop trial and ~1,700 per closed-loop step (n = 72 and 8). Stage 1 thinking is then ~1.7M tokens per format, ~7M per Qwen model, roughly 5–6 L40S GPU-h for the 8B.

**Bug: a closing code fence hid CoT answers.** Qwen3 often ends "### Final Answer:\n```\nE\n```". `formats.last_line` took the closing fence, empty after stripping, so the reply did not parse. That was 44 of the 45 unparsed open-loop routes over both formats.
- **Fix:** `last_line` skips lines that are only markdown.
- **The CoT rule report** also skips them now, keeping the sentence's punctuation.
- **`backend.ask`** records a CoT reply's length and cut.
- **Spatial `reads`** keep each step's reply or answer text, so closed-loop parse failures can be audited.
- 3 new tests; 91 CPU tests pass.

**Reparsing the stored open-loop CoT texts with the fix:**

| Format | Parsed | Shortest routes |
|---|---|---|
| grid | 45 → 72 of 72 | 43 → 69 (0.597 → 0.958) |
| numbered | 54 → 71 of 72 | 45 → 61 (0.625 → 0.847) |

The closed-loop CoT trials spent a step on every lost move and must be rerun: spatial smoke v2, CoT only, `data/spatial_smoke_v2`.

## 2026-10-27 (13:16) — spatial smoke complete; a second CoT parse bug; gpt-oss and H100 measured; the 8,192 cap binds on 43% of 8B steps

**Spatial smoke, Qwen3-8B, complete.** Job 3837250 was preempted at 11:25 and requeued. It resumed from its trial keys and wrote the remaining 69 trials. Shortest-path rates, 72 routes per cell (each ordered pair once), told loop 4 loops × 2 laps:

| Mode | Format | Written route | Step by step | Told loop, legs |
|---|---|---|---|---|
| action-only | grid | 0.014 | 0.083 | 0.17 |
| action-only | numbered | 0.014 | 0.431 | 0.17 |
| CoT, smoke v2 (job 3837326) | grid | 68/72 = 0.944, re-scored | 0.917, lost moves | 0.36, lost moves |
| CoT, smoke v2 | numbered | 57/72 = 0.792 | 0.639, lost moves | 0.46, lost moves |
| thinking | grid | 1.000 | 0.986 | 0.81 |
| thinking | numbered | 1.000 | 0.986 | 0.86 |

**A second CoT parse bug.** Qwen3 puts its final answer under a heading or behind a mark: "### ✅ Final Answer: **E**", "✅ **Answer: S**". `last_line` stripped only `*_`"'>.:-` from the front, so "#" and "✅" stayed and the label match failed. A rejected move spends the step.

| Smoke v2 cell | Replies | Lost |
|---|---|---|
| numbered, step by step | 227 | 22 |
| grid, step by step | 155 | 5 |
| numbered, told loop | 184 | 8 |
| grid, told loop | 184 | 5 |
| grid, written route | 72 | 1 ("Answer: S": the route parser took no label) |

Fix: `last_line` strips any non-word symbols from both ends of the line, keeping "(" and ")" for coordinates; `parse_moves` takes the same labels as `parse_action`. Re-parsing all 894 stored replies recovers 61 of 62. The one left is a sentence ("So, the first move is **E**"), rejected by design like "Therefore, the answer is: unknown" (an existing test). The ABCD smoke v4 CoT steps: 0 of 120 untruncated replies unparsed with the new parser. Tests: 8 new cases; CPU suite 99 passed; template tests 24 passed, 6 xfailed (unchanged). Written routes are re-scored exactly above. Step-by-step and told loops cannot be (a lost move changed the path); Stage 1 measures them with the fixed parser, so no third smoke.

**Thinking in the spatial test, Qwen3-8B, both formats, cap 8,192:**

| Form | Calls | Mean tokens | At the cap |
|---|---|---|---|
| written route | 144 | 3,382 | 0 |
| step by step | 290 | 2,775 | 2 |
| told loop | 214 | 3,738 | 10 |

2.09M thinking tokens in ~126 min of L40S time over two attempts: ~277 tokens/s, at most 14 trials at once.

**Stage 1 cost, re-estimated.** Per format, a competent navigator makes ~970 calls: 144 routes, ~290 step-by-step moves, ~535 told-loop moves. At ~3.4k tokens per thinking call that is ~13M thinking tokens per Qwen size, ~13 h for 8B on an L40S. Stage 1 overall: ~80–150 GPU-h, ~85 of it Qwen thinking; the plan said 10–30.

**gpt-oss-120b smoke** (job 3833901, one H100, 1 session × 10 steps, H1 and H1+hyp, cap 16,384): the harmony path works end to end, through the analysis channel, the cue, every probe, and the header hashes.

| Effort | Steps | Median reasoning per step | Mean | Range | Over 8,192 | At 16,384 | s per step |
|---|---|---|---|---|---|---|---|
| low | 20 | 158 | 216 | 48–563 | 0 | 0 | 0.7–4.1 |
| high | 20 | 11,655 | 10,427 | 2,400–16,384 | 11 | 5 | 16–132 |

Clipped at 8,192, the same high-effort steps average 6,785 tokens. Rule reports after 10 steps, high: "Rewards are only granted when a move ends on a corner cell (cells 1, 3, 7, or 9)…"; low: "I have no idea." KV on one H100: vLLM logs 195,687 tokens; `kv_capacity_tokens` reports 221,008 (gpt-oss has two KV groups). The cap uses 0.85 × 221,008 = 187,857, under vLLM's figure.

**H100 benchmark** (job 3833910), Qwen3-8B decode, tokens/s:

| Context | Runs at once | L40S total | H100 total | H100 per run |
|---|---|---|---|---|
| 4,096 | 1 | 44 | 146 | 146 |
| 12,288 | 4 | 121 | 436 | 109 |
| 24,576 | 4 | 93 | 348 | 87 |
| 24,576 | 8 | — | 491 | 61 |

KV capacity: L40S 165,248 tokens, H100 383,456. An H100 decodes 3.3–3.7× faster than an L40S.

**The 8,192 cap binds on 43% of Qwen3-8B steps.** ABCD smokes, numbered, H1 and H1+hyp:

| Model | Steps | At the cap | Mean thinking per step | Transcript length | s per step, L40S, 2 runs |
|---|---|---|---|---|---|
| Qwen3-4B (smoke v4) | 60 | 12 (20%) | 6,290 | 184–764 | 88–103 |
| Qwen3-8B (smoke v4b, 51 of 60 steps) | 51 | 22 (43%) | 7,115 | 184–670 | 200 |

The transcript is under 800 tokens at these steps, so the length of the thoughts does not come from the context: the 8B thinks ~7k tokens per move from session 1 on. The plan's rule was to revisit the cap above 5%.

**Stage 2 cost at the 8,192 cap, from these numbers.** A Qwen3-8B thinking run: ~7.1k × 1,500 steps ≈ 11M tokens. On an L40S with 4 runs per card that is ~28 GPU-h and ~4.8 days per run; on an H100 with 8 runs per card, ~5 GPU-h and ~42 h per run. The 12 Stage 2 runs: ~340 L40S-h or ~65 H100-h. gpt-oss high: ~10M tokens per run; 30 runs ~100–170 H100-h (its throughput under load is not yet measured). The plan said 50–100 GPU-h for all of Stage 2.

**Stage 3, ahead of the gate.** The plan assumed ~800 thinking tokens per step; the measured figure is ~6–7k. 960 Qwen thinking runs (6 sizes × 8 cells × 20) at ~11M tokens each is ~10 billion tokens: about a month on 8 H100s at the 8B's speed, longer for 14B and 32B. The design as written does not fit the courtesy limits; the scope is Adam's call at the gate.

**Also changed.** Thinking text is now logged as `thought` in run step and probe records and in spatial reads, never in the transcript: ~45 MB per full thinking run.

**Corrected times.** The LOG headings from "2026-10-26 (16:00)" to "2026-10-27 (13:30)", and the times in both handoffs, were my estimates and ran 0–2.5 h ahead of the clock. They are replaced with the write times from the session record (UTC, which is UK time since 25 October). Two times inside entries were also wrong: the Llama edit was at 09:52, not 10:10; the monitor re-arm at 17:02, not 17:08.

## 2026-10-27 (13:21) — Adam's decisions: 8,192 is a stated budget for every thinking mode; Stage 1 as designed

Asked with the numbers of the previous entry (widget):

| Question | Decision |
|---|---|
| Thinking budget, Stage 2 on | Keep 8,192 as a stated per-move budget. Every cut is logged, with the thought text. The alternatives were 4,096, 16,384 with YaRN ×2, or dropping Qwen thinking. |
| gpt-oss high effort | The same 8,192 cap as Qwen: one budget for every thinking mode. The alternative was 16,384 for gpt-oss. |
| Stage 1 | As designed: 15 models, 4 formats, 2 repeats, 20 told loops, 4 lanes, ≤8 GPUs on gpu_lowp, ~80–150 GPU-h. It launches once the Gemma 3 4B / Llama 3.2 3B pre-flight (job 3839236) passes. |

Consequences:
- The plan's rule, revisit the cap above 5% binding, is answered: the cap is a budget, and binding is a reported property of each thinking cell.
- Stage 2 Qwen3-8B thinking runs go on H100s, ~42 h per run against ~4.8 days on an L40S.
- The Stage 3 thinking scope is cut at the gate.
- gpt-oss serves at max_model_len 98,304 (the backend default), so a full run with the 8,192 cap fits.

## 2026-10-27 (13:54) — Stage 1 pre-flight on Gemma 3 4B and Llama 3.2 3B; one answer parser for every family's wording

**Pre-flight** (job 3839236, one L40S, 29 min). Both models in both modes, numbered and grid, written route, step by step, and 2 told loops, 1 repeat; `data/spatial_smoke_gl`. Both load; Gemma 3's chat template and Llama's work through vLLM. In action-only mode every step had a letter within the scan: letter position 0 in 2,321 of 2,321 reads; mean off-format mass 0.000 (Gemma), 0.004–0.011 (Llama).

| Model | Mode | Format | Written route | Step by step | CoT replies cut at 1,024 |
|---|---|---|---|---|---|
| gemma3-4b | action-only | grid | 1/72 | 0.125 | — |
| gemma3-4b | action-only | numbered | 0/72 | 0.139 | — |
| gemma3-4b | CoT | grid | 13/72 | 0.139 | 43 of 468 moves |
| gemma3-4b | CoT | numbered | 13/72, re-scored | 0.167 | 20 of 442 |
| llama3.2-3b | action-only | grid | 1/72 | 0.194 | — |
| llama3.2-3b | action-only | numbered | 1/72 | 0.208 | — |
| llama3.2-3b | CoT | grid | 1/72 | 0.097 | 100 of 481 |
| llama3.2-3b | CoT | numbered | 2/72, re-scored | 0.056 | 19 of 512 |

Small non-reasoning models barely navigate. Gemma 3 4B misreads the grid: it puts itself on the goal and answers "A".

**The parser was tuned to Qwen's habits.** CoT routes that failed to parse: Llama 3.2 3B 66 of 144, Gemma 3 4B 22 of 144. Many were clear answers in the family's own wording: "The shortest sequence of moves is: N E E", "Sequence: S E S E", "Final Answer: The final answer is $\boxed{S E}$", "Therefore, the correct answer is S". Rejecting them would charge a family's wording to its navigation.

New rule, one helper `formats.answer_text` for all three parsers: take the final line, remove markdown and LaTeX, then remove leading labels. A label names the answer (answer, move(s), route, sequence, path, direction, action, prediction, choice, letter) and ends in ":", "=", "is" or "are", or is a connective ("Therefore,", "So,"). What is left must be exactly the answer. Each label must name the answer itself. So in "Answer: N, because the goal is S" only "Answer:" is a label, and the line is rejected rather than read as S. "cell" and "step" are not answer words, so "Current cell: 5" stays unread. Routes may also be separated by dashes or arrows.

This reverses two test cases I had set to reject: "So, the first move is **E**" now reads E; "Therefore, the answer is: unknown" reads unknown. "Moving East", "N or E", "Answer: N or E" and "D R" are still rejected.

**Every stored reply through the old and new parser** (scratchpad `compare_parsers.py`):

| Source | Kind | Replies | Newly read | Changed | Newly rejected | Still unread |
|---|---|---|---|---|---|---|
| llama3.2-3b | route | 144 | 29 | 0 | 0 | 37 |
| llama3.2-3b | move | 1,001 | 34 | 0 | 0 | 63 |
| gemma3-4b | route | 144 | 10 | 0 | 0 | 12 |
| gemma3-4b | move | 1,008 | 6 | 0 | 0 | 24 |
| qwen3-8b, spatial v2 | route | 144 | 0 | 0 | 0 | 0 |
| qwen3-8b, spatial v2 | move | 719 | 1 | 0 | 0 | 0 |
| qwen3-4b/8b, ABCD smoke v4 | move | 106 | 0 | 0 | 0 | 0 |
| qwen3-4b/8b, ABCD smoke v4 | cell | 11 | 1 | 0 | 0 | 1 |

All 81 newly read lines were inspected and are labelled answers. The one that looked doubtful ends "…then right to the third column. The correct move is: S". What still fails is genuine:
- commentary after the route (27 Llama routes: "This sequence takes us from…");
- down/right letters ("D R", "N D D R");
- several moves where one was asked for;
- a non-move letter ("A", "G").

Tests: 19 new cases; CPU suite 118 passed. The re-scored written routes are in the table above: Gemma numbered 11 → 13, Llama numbered 1 → 2.

## 2026-10-27 (14:01) — Stage 1's first submission died on `source` under /bin/sh; launcher fixed and resubmitted

**What happened:**
- Stage 1 went in at 13:55. All 11 jobs that started (the L40S lane heads, then their lane successors) failed within a second.
- The log reads `slurm_script: 4: source: not found`. `sbatch --wrap` runs its command under /bin/sh, and the launcher's wrap began with `source sbatch/env.sh`.
- The launcher had only ever been dry-run and unit-tested; every earlier GPU job came from an .sbatch file with `#!/bin/bash`.
- The 4 pending H100/H200 jobs were cancelled before they could fail too. No data was written.
- My watcher caught it at the next 5-minute poll: 11 failed jobs × ≤1 s of GPU.

**Fix:**
- The wrap begins `. sbatch/env.sh`.
- A test runs the real wrap under /bin/sh.

**The 8-GPU cap is now checked against the queue, not the lane count:**
- `launch.gpus_held` reads our queued and running jobs. A lane counts its largest job; a job outside the lanes, such as a smoke, counts in full. A call is refused if the total could exceed 8.
- `--lane N` pins a call's jobs to one lane, so several Stage 2 calls do not all land in lane 0.
- `--card` overrides the GPU type, never the count.

**Runner:** a run now reserves only its own mode's reply budget (thinking cap, CoT cap, or nothing for action-only), not the thinking cap for every mode. Qwen3-8B CoT goes from 3 to 4 concurrent runs on an L40S, 10 on an H100.

Resubmitted at 14:01, same lanes, jobs 3839637–3839651 (`docs/stage1_jobs_2026-10-27.txt`). CPU suite: 121 passed.

## 2026-10-27 (14:06) — judge runner, hand-label sheet and κ, built ahead of Stage 2; Stage 2 lane plan

Stage 1 jobs import the code when they start. So until Stage 1 ends, these must not change behaviour: `formats.py`, `prompts.py`, `spatial.py`, and the act/ask path of `backend.py`. A mid-stage parser change would execute different moves for different models. Everything below is new code only.

**Judge runner** (`python -m abcdbench.judge --model M --runs data/stage2`):
- It reads every session-end rule report (the stated rule, `report`) and grades it greedily, at most 256 tokens, with the frozen rubric prompt.
- gpt-oss, which can only reason, thinks first at low effort.
- Output: one file per judge and mode, stamped with `JUDGE_HASH`. A rerun grades only what is missing, and a file written under another judge prompt is refused.
- The 256-token cap lives in `judge.py`, not the config, because the Stage 1 stamp hashes `generation`.
- New `complete()` in both backends; the mock returns a fixed-form verdict.

**Hand labels and κ** (`analysis/labels.py`):
- `sample` draws 100 reports with distinct texts, in turn from each (cell, session quarter) group, so the many "I have no idea." reports count once.
- It writes a blind sheet with only an id and the report, plus a separate key file. Neither is ever overwritten.
- `kappa` gives Cohen's κ per rubric claim, knows-rule and no-hypothesis, overall and per family. A verdict that does not parse counts as false on every claim.

Tests: 3 new; CPU suite 124 passed.

**Stage 2 lane plan:** in the handoff, with exact commands. It uses eight 1-GPU lanes: Qwen3-8B action-only and CoT on 3 L40S, Qwen3-8B thinking on 2 H100s, gpt-oss on 3 H100s. ~240 GPU-h, ~40 h if the cards are free.

## 2026-10-27 (14:19) — smoke v4b complete: Qwen3-8B thinking cut on 26 of 60 steps; recall scoring fixed

Job 3837244 finished: 2 sessions × 15 steps, H1 and H1+hyp, cap 8,192, one preemption resumed. The 13:16 entry had 51 of these 60 steps.

| Cell | Steps | Cut at 8,192 | Mean thinking per step | Rewards, sessions 1 and 2 |
|---|---|---|---|---|
| H1 | 30 | 14 | 7,425 | 1, 0 |
| H1+hyp | 30 | 12 | 6,970 | 1, 0 |
| both | 60 | 26 (43%) | 7,198 | |

Cut by session: 12 of 30 in session 1, 14 of 30 in session 2.

Rule reports after session 1, both runs: "The reward appears when you first enter cell 7." The hypothesis line reached session 2: its first prompt is 22 tokens longer in H1+hyp (481 vs 459). After session 2, H1+hyp kept its hypothesis; H1 wrote "…for the first time in a session, but only in the first session."

**Recall scoring bug, fixed.** After a session without a reward, the right recall answer is "unknown", which the probe offers. Both runs said "unknown" after session 2, and `run_measures` marked it wrong: it compared the answer with goal A whatever had happened. `measures.recall_row` now takes the first reward's cell (always A) when the session had one, and "unknown" otherwise. Each row is flagged `rewarded`, and the long-context check reads the rewarded sessions. Analysis code only; Stage 1 does not use it. 1 new test; CPU suite 125 passed.

**Before Stage 2:** `parse_cell` reads "none" or "no reward" as unparsed, not as "unknown". The models said "unknown" here, but other families may not. Extend the unknown pattern once Stage 1 has finished: `formats.py` is frozen until then. Stage 1 does not use `parse_cell`; the freeze keeps the rule simple.

## 2026-10-27 (17:10) — Stage 1: Qwen3-0.6B complete, Qwen3-4B action-only and CoT complete; parser misses and two gaps found

Job 3839637 (Qwen3-0.6B) completed in 2 h 54 min: 3,696 trials, 36 of 36 files complete, no duplicate keys, one stamp (prompt 22c70b48a637, run 278a36709eb2, config aa2f1ae69eca). Thought text is logged on every thinking read and on no other. Action-only and CoT took about a minute each; thinking took the rest. Qwen3-4B (job 3839639) has finished action-only and CoT and is two formats into thinking.

Closed-loop shortest-path rate, n = 144 trials per cell:

| Model | Mode | grid | rowcol | numbered | natural |
|---|---|---|---|---|---|
| Qwen3-0.6B | action-only | 0.174 | 0.160 | 0.132 | 0.118 |
| Qwen3-0.6B | CoT | 0.007 | 0.049 | 0.000 | 0.014 |
| Qwen3-0.6B | thinking | 0.264 | 0.562 | 0.333 | 0.500 |
| Qwen3-4B | action-only | 0.208 | 0.757 | 0.417 | 0.667 |
| Qwen3-4B | CoT | 0.882 | 0.889 | 0.583 | 0.917 |
| Qwen3-4B | thinking | 0.924 | 1.000 | 1.000 (51 of 144 so far) | running |

**Qwen3-0.6B's parse failures are its own.** In CoT it mostly echoes the instruction's options: 460 of 515 unparsed rowcol closed-loop moves end "N, E, S", "N, E, S or W." or similar. Its open-loop routes use L/R/U/D or ramble.

**1. The strict parser misses clear CoT answers from Qwen3-4B.** A prototype v2 (scratchpad `parser_v2_proto.py`; `formats.py` stays frozen) makes three changes:
- A final line wholly in brackets is unwrapped: "(W)", "(Answer: E)".
- If the unwrapped line is not an answer, it is a remark and the line above is read: "**N**" then "(One letter on its own line)".
- A trailing parenthetical after the answer is dropped: "**N** (to continue the cycle)".

| Model | Form | CoT steps | v1 unparsed | v2 recovers |
|---|---|---|---|---|
| Qwen3-4B | closed | 1,366 | 58 | 45 |
| Qwen3-4B | told | 3,590 | 187 | 147 |
| Qwen3-0.6B | closed | 4,358 | 3,029 | 142 |
| Qwen3-0.6B | told | 3,600 | 2,913 | 15 |

A sample of the recoveries read correctly. A missed move spends its step, so a closed-loop trial with one miss fails. Upper bound on the rise in Qwen3-4B CoT closed-loop rates (failed trials whose miss was a shortest move with every earlier step on a shortest path): grid +2, rowcol +10, numbered +10 and natural +5 of 144. So rowcol could rise from 0.889 to at most 0.958, across the 0.9 gate.

Only CoT moves and open-loop routes depend on the text parser. Action-only and thinking moves are read from the letter distribution after the cue. Open-loop routes are single replies, so they can be re-scored without rerunning; CoT closed and told loops cannot.

**2. Action-only open-loop measures format compliance, not routes.** Asked for "the sequence only", Qwen opens with prose ("To solve this maze, …") and the 64-token route cap cuts it. Qwen3-4B: 128–144 of 144 routes per format reach the cap, and 124–141 are unparsed. Its thinking routes never reach the cap: 0 of 144 in each of the 3 formats done, 1 unparsed in each. The closed-loop action-only moves are read after the "Answer:" cue for exactly this reason (decision 2026-10-26); the route request has no cue. The format choice uses closed-loop only, so it is unaffected.

**3. Logging gap: a cut answer is not flagged.** In action-only and thinking modes, `backend.ask` does not record when the answer itself reaches its cap (route 64, predict and recall 64, rule 128): `truncated` covers only the thinking or CoT cut. The counts above come from re-tokenising the texts. In Stage 2 this hides how often a rule report is cut at 128.

**4. The CoT cap binds.** At 1,024 tokens per step, Qwen3-4B was cut on 781 of 3,590 told-loop steps (22%) and 17 of 1,366 closed-loop steps. In the ABCD smoke runs (v3 + v4), Qwen3-8B CoT was cut on 13 of 80 steps and Qwen3-4B on 4 of 80. Mean CoT length was 588–736 tokens per step for 8B. After a cut the move is read after a forced cue, so the step is not lost.

**Probe parsing is fine.** With the current parser, 35 of 36 smoke predict and recall answers parse. The one that does not is a self-contradiction ("**Answer: cell 7** (but this is not possible, so the correct answer is: **cell 8**)"). Action-only probes answer directly: "unknown", "2", "8".

Nothing was changed; Stage 1 continues on v1. Items 1, 2 and 4 are Adam's decisions. Item 3 joins the pre-Stage-2 checklist.

## 2026-10-28 (09:15) — Stage 1 v1 ends at 12 of 15 models; Adam's three decisions; v2 built; NCCL fix

**Decisions (Adam, through the widget; answered by 08:46):**
1. Parser: v2, and rerun CoT after v1.
2. Action-only routes: read after the "Answer:" cue, rerun together with the CoT.
3. CoT cap: 2,048.

**Stage 1 v1 status.** 12 models finished: 41.3 GPU-h, including two preempted attempts. Every file is complete, with one stamp per model and no duplicate keys. Tables: `docs/stage1_v1_summary_2026-10-28.md`.

| Job | Model | State | GPU-h |
|---|---|---|---|
| 3839637 | Qwen3-0.6B | done | 2.91 |
| 3839638 | Qwen3-1.7B | done, 2 attempts | 5.53 |
| 3839639 | Qwen3-4B | done | 5.47 |
| 3839640 | Qwen3-8B | done, 2 attempts | 9.48 |
| 3839641 | Qwen3-14B | done | 11.71 |
| 3839642 | Gemma 3 1B | done | 0.04 |
| 3839643 | Gemma 3 4B | done | 0.45 |
| 3839644 | Gemma 3 12B | done | 1.14 |
| 3839645 | Llama 3.2 1B | done | 0.23 |
| 3839646 | Llama 3.2 3B | done | 0.33 |
| 3839647 | Llama 3.1 8B | done | 2.32 |
| 3839648 | gpt-oss-120b | done | 1.42 |
| 3839649 | Qwen3-32B | failed at engine start | 0.20 |
| 3839650 | Gemma 3 27B | failed at engine start | 0.02 |
| 3839651 | Llama 3.3 70B | never started; held at 08:50 | 0 |

**NCCL failure and fix.** Both 2-GPU jobs died at `ncclCommInitRank` with "unhandled cuda error" on gpu-xd670-30, the 8×H100 NVSwitch node. gpt-oss ran there on one GPU. Test job 3851408 ran a 2-rank all-reduce on that node:

| Setting | Result |
|---|---|
| Default | fails |
| `NCCL_CUMEM_ENABLE=0` | fails |
| `NCCL_P2P_DISABLE=1` | fails |
| `NCCL_NVLS_ENABLE=0` | passes |

`sbatch/env.sh` now exports `NCCL_NVLS_ENABLE=0`. It only selects the all-reduce algorithm, so results are unchanged. The tests on gpu-sr675-34 (H100) and gpu-sr675-35 (H200) were cancelled while still queued; the v2 jobs check those nodes themselves. A first submission of those tests wrote its output to the login node's /tmp, which compute nodes cannot see, so the files now live in `data/diag/nccl_2026-10-28/`.

**One deviation from decision 1.** The three unfinished models run once under v2, into `data/spatial_v2`, instead of under v1 followed by a CoT rerun. Their v1 runs would have been discarded except for the action-only and thinking moves, which v2 produces with the same code. Llama 3.3 70B job 3839651 was held, so that it could not import the code while v2 landed, and is cancelled before the v2 submission.

**Gemma and Llama wording.** Parser v1 also missed Llama's sentence answers: Llama 3.1 8B ends CoT moves with "So, the next move should be S." or "So, the next step would be to move W." Its 685 unparsed moves out of 6,367 reads made its CoT closed-loop rate, 0.328, partly a parsing result. Gemma's misses are its own: "A", "Z", "R", or lists of moves where one was asked.

**Parser v2** (`formats.py`, `PARSER = 'v2'`). v1 reads the reply first, unchanged. Only when v1 finds no answer are these readings tried on the final line:
- labels ending in a modal: "should be", "would be (to move)", "we should move", "I will go";
- "step" as an answer word, except before a number;
- a final line wholly in brackets, unwrapped; if it is a remark, the line above is read instead;
- a trailing aside dropped, unless the aside gives another answer, labelled or after a colon;
- an unbalanced ")" dropped.

On all 12 models' v1 texts:
- No v1 answer changes.
- v2 reads 1,002 more CoT moves: Llama 3.1 8B 322, Qwen3-1.7B 237, Qwen3-4B 193, Qwen3-0.6B 157, Llama 3.2 1B 50, Llama 3.2 3B 29, Qwen3-14B 9, Qwen3-8B 5.
- It reads 9 more routes, 6 of them replies cut at the cap, which v2 does not parse.
- Hand-read samples were right. The first draft lost 8 v1 answers ("So, the optimal move is to move left, which is W."); the v1-first design fixed that.
- An earlier draft read "cell 7 (but this is not possible, so: cell 8)" as 7; the aside rule now returns None.

The unknown pattern adds "none" and "no reward" (pre-Stage-2 checklist item 1). v1 also had a false reading, "I would move N but the goal is S" read as S, which v2 keeps because v1 goes first.

**Cut answers.**
- A CoT move cut at its cap is now always read after the forced cue. v1 took 257 cut moves from their partial text, for example "Move 18: N" mid-plan: Gemma 3 4B 97 of 521 cut steps, Qwen3-4B 67 of 798, Llama 3.2 1B 47 of 2,133.
- `ask()` records `answer_cut`. A cut route and a cut probe answer parse to nothing.
- Action-only routes open with the cue, set by `generation.cued_asks: [route]`.

**Unchanged v1 cells.** Action-only and thinking moves are read from the letter distribution. None of the 486 moves read from text instead (no letter in the scan) parse differently under v2, so those v1 records stand. Thinking and gpt-oss routes are single replies: `analysis/stage1.py` re-scores them with v2, and a reply of 63 or more tokens counts as cut. Everything else comes from `data/spatial_v2`.

**Config v2.** `cot_cap` 2,048, `cued_asks`, version 2. Version 1 is kept as `configs/abcdbench_v1_2026-10-27.yaml`. Spatial records carry `parser`, and the runner's `run_hash` includes it, so no output resumes under another parser. `spatial --plan cot=open,closed,told/action=open` runs different forms per mode. CoT concurrency is capped by KV capacity, like thinking.

**Window fit at the 2,048 CoT cap.** Gemma 3 1B's longest CoT run needs 33,673 tokens of its 32,768 in numbered, its only format. The backend clips the cap late in such runs and logs `window_clip`, so the cap stays at least ~1,140. This matters only if numbered wins, and only in Stage 3. It is listed as open in `tests/test_templates.py`.

**Env.** pandas 2.2.3 and pytz were added with `--no-deps`, for figure 2 and the format choice; numpy 2.3.5 and vLLM 0.32.0 are unchanged.

**Tests.** New: `test_backend_rules.py` (a fake engine for the cut and cue rules), `test_stage1.py` (the merge), and the v2 parser cases. All tests, templates included: 177 passed, 7 expected failures (the 6 Qwen3 row/column thinking fits, open since 2026-10-27, and Gemma 3 1B's CoT fit).

**Next:**
1. v2 smoke, job 3851523: Qwen3-0.6B, then Llama 3.1 8B, with the rerun plan.
2. Rerun CoT and action-only routes for the 11 models that have them, into `data/spatial_v2`.
3. Full v2 runs of Qwen3-32B, Gemma 3 27B and Llama 3.3 70B.
4. `analysis.stage1` → `results/stage1_v2.json` → format choice and figure 2.

## 2026-10-28 (09:54) — v2 smoke passed; Stage 1 v2 submitted

Smoke job 3851523: Qwen3-0.6B, then Llama 3.1 8B, with `--plan cot=open,closed,told/action=open`, numbered and grid, 1 repeat, 2 told loops. It took 40 min and wrote 436 trials per model. Every rule holds:
- All 872 records are stamped `parser v2`.
- All 288 action-only routes were cued and none was cut. Every one parses: " N E E", " S S E". Qwen3-0.6B answers " N E E" to 71 of 72 grid pairs. Llama 3.1 8B is right on 1 of 144 routes without reasoning. The cue fixes the form; the remaining failures are navigation.
- 219 of 222 cut CoT moves were read after the forced cue. The other 3 found no letter in the 8-token scan, the designed fallback.
- 3 CoT routes cut at 2,048 count as no route.

Llama 3.1 8B CoT is still cut on 22% of steps at 2,048, against 34% at 1,024.

Its smoke closed-loop rates are 0.194 (grid) and 0.264 (numbered), n = 72 each, against v1's 0.222 and 0.215 (n = 144). So far the parse misses do not look like what held Llama back; the full rerun, with n = 144 per format, will tell. Its told loops score 0 legs in all 4 loops: it wanders and bumps walls. v1 had 0.07–0.17 over 20 loops.

Submitted at 09:53: 14 jobs (3851793–3851806) into `data/spatial_v2`, 4 lanes, at most 7 GPUs (`docs/stage1_jobs_2026-10-28.txt`, `docs/HANDOFF_2026-10-28.md`). The held v1 job 3839651 (Llama 3.3 70B) was cancelled first.

## 2026-10-28 (10:01) — if row/column wins: where Qwen3 thinking is clipped

The open item from 2026-10-27, in detail. A full Qwen3 thinking run does not fit 40,960 in row/column at the 8,192 thinking cap. `backend.capped` cuts the cap to the room left and logs `window_clip`, so the run does not fail; only the cap shrinks near the end. Measured with the Qwen3 tokenizer on 5 random-walk transcripts, taking the least room per session (`data/diag/thinking_room_2026-10-28.py`). Room = window − (transcript + hypothesis lines + longest instruction or probe + answer room).

| Format | Arm, hint | First session where the cap is clipped below 8,192 | Room at the end of session 20 |
|---|---|---|---|
| grid, no YaRN | hypothesis, H3 | 18 | 2,650 |
| grid, no YaRN | plain, H3 | 19 | 5,310 |
| rowcol | hypothesis, H3 | 19 | 4,810 |
| rowcol | plain, H3 | 20 | 7,470 |
| rowcol | plain, H1 | 20 | 7,523 |
| numbered | hypothesis, H3 | never | 10,886 |
| natural | hypothesis, H3 | never | 9,514 |

So in row/column the clipping touches sessions 19–20 of the hypothesis arm and the end of session 20 in the plain arm. The cap there is at least 4,810. For comparison, 43% of Qwen3-8B smoke steps already hit 8,192. Grid with YaRN ×4 has a 98,304 window.

Options if row/column wins, for Adam:
- **Accept late clipping:** logged per step, no YaRN.
- **YaRN ×4 in row/column:** this needs a YaRN closed-loop check in Stage 1, and the model card warns that static YaRN can cost short-text performance.
- **A lower cap everywhere in row/column:** about 4,800, uniform but binding far more often.

## 2026-10-28 (13:12) — Stage 1 v2: 12 of 14 jobs done; row and column wins the format choice; deep checks submitted

**Jobs.** All 11 reruns completed: 7.5 GPU-h, one L40S each. Gemma 3 27B's full run took 16.8 min on 2 H100s and wrote 2,464 trials, so TP=2 with NVLS off works on gpu-xd670-30. Qwen3-32B ran 55.5 min on the same node and wrote 3,673 of its 3,696 trials. It was preempted at 12:05 and is requeued; only 23 thinking told-loop trials are left, 3 in cell numbers and 20 in named cells. Llama 3.3 70B is still waiting for 2 H200s. The v2 jobs have used 9.94 GPU-h so far; with v1's 41.3, Stage 1 stands at 51.2 GPU-h.

**QC** (`data/diag/stage1_v2_summary_2026-10-28.txt`):
- every rerun model has 1,808 trials in 16 files, and Gemma 3 1B has 452 in 4;
- each model has one stamp, and no key is duplicated.

**CoT, v1 against v2.** Closed-loop mean over the 4 formats, n = 576 per model. Every difference is within about 1.5 standard errors.

| Model | v1: parser v1, cap 1,024 | v2: parser v2, cap 2,048 |
|---|---|---|
| Qwen3 0.6B | 0.017 | 0.012 |
| Qwen3 1.7B | 0.479 | 0.495 |
| Qwen3 4B | 0.818 | 0.849 |
| Qwen3 8B | 0.892 | 0.880 |
| Qwen3 14B | 0.922 | 0.924 |
| Gemma 3 1B, cell numbers only | 0.132 | 0.132 |
| Gemma 3 4B | 0.201 | 0.210 |
| Gemma 3 12B | 0.571 | 0.568 |
| Llama 3.2 1B | 0.068 | 0.068 |
| Llama 3.2 3B | 0.123 | 0.142 |
| Llama 3.1 8B | 0.328 | 0.295 |

**Format choice, preview.** 32 model-modes; Llama 3.3 70B is missing. The table is in the scratchpad, not `results/`.

| Format | Mean step-by-step rate |
|---|---|
| Row and column | 0.658 |
| Named cell | 0.633 |
| Cell number | 0.487 |
| ASCII grid | 0.479 |

Llama 3.3 70B cannot change this:
- Summed over the 32 pairs, row and column leads named cell by 0.819. To overturn that, named cell would have to beat row and column by more than 0.41 on both of the 70B's pairs. The largest named-cell lead on any pair so far is 0.16, Llama 3.1 8B action-only.
- Row and column is best in Qwen3, 0.745 against 0.713, and in Gemma 3, 0.693 against 0.641. It is also best in every mode: action-only 0.547 against 0.523, CoT 0.602 against 0.567, thinking 0.880 against 0.863.
- Llama prefers named cells slightly, 0.262 against 0.250. gpt-oss scores 1.000 in both.

**Gate preview: row and column, step by step, ≥ 0.9.** 13 of 32 model-modes pass:

| Pass | Rate |
|---|---|
| Qwen3 4B CoT | 0.958 |
| Qwen3 4B thinking | 1.000 |
| Qwen3 8B CoT | 0.965 |
| Qwen3 8B thinking | 1.000 |
| Qwen3 14B action-only, CoT, thinking | 0.944, 0.993, 1.000 |
| Qwen3 32B action-only, thinking | 0.944, 1.000 |
| Gemma 3 27B action-only, CoT | 0.986, 0.993 |
| gpt-oss-120b low, high | 1.000, 1.000 |

Two pairs miss by one walk: Qwen3 32B CoT and Gemma 3 12B action-only, both 129 of 144 = 0.896. By the rule they run but are flagged. At n = 144 the gate's standard error is about 0.025.

**Qwen3 32B CoT is worse than 8B and 14B in every format.** This is not a pipeline fault: none of its 15 row-and-column failures has an unparsed or cut step. It often drops the reasoning, and it continues the transcript instead, for example "Step 4: moved S, reward +0, now at row 3, column 3." It is a note for Stage 3; 32B is not in Stage 2. In the table:
- the counts cover closed-loop CoT steps in all 4 formats;
- a bare reply is 3 tokens or fewer;
- a good move takes the agent one step closer to the goal.

| Model | CoT steps | Bare replies | Good moves, bare | Good moves, reasoned | Replies that invent log lines |
|---|---|---|---|---|---|
| Qwen3 8B | 1,318 | 0 | | 0.891 | 27 |
| Qwen3 14B | 1,255 | 0 | | 0.931 | 12 |
| Qwen3 32B | 1,416 | 164 | 0.793 | 0.868 | 411 |

**Cued routes: the first line is the answer.** Qwen3 4B answers after the cue and then explains, for example "**W S W S**" followed by "Explanation: ...". The last-line reading found nothing in these, and when the explanation reached the 64-token cap, the cut rule voided the route as well. `analysis.stage1.first_line` now reads a cued route from its first line, provided that line ended before the cap. Otherwise the runner's reading stands.
- It changes Qwen3 4B only. Of the other 6,480 cued routes, none changes, and none conflicts with the runner's reading.
- Qwen3 4B gets 50 of its 576 routes back, 9 of them shortest. Its action-only route rate rises by 0.016 overall: 0.035 in named cells, 0.028 in row and column, 0 in cell numbers.
- The records are untouched; the merge applies the rule and marks those cells "v2, cued: first line".
- Real format failures stay unparsed. Llama 3.2 1B has 130 of 576, such as "W D S", "NEW" and "NW NE E". Qwen3 0.6B thinking writes D, R, U and L, or unspaced "SS".

**Llama CoT replies cut at 2,048 are mostly repetition loops.** Closed-loop CoT, all 4 formats. A higher cap would not help. For Stage 3 cost, these steps spend the full 2,048 tokens.

| Model | Steps | Cut at the cap | Cut and one line repeated 4+ times |
|---|---|---|---|
| Llama 3.2 1B | 4,028 | 683, 17.0% | 337, 49% of cut |
| Llama 3.2 3B | 3,678 | 277, 7.5% | 199, 72% of cut |
| Llama 3.1 8B | 2,792 | 490, 17.6% | 348, 71% of cut |

The rest of the cut replies loop without exact line repeats, for example "move right to column 3 is not possible so we move right to column 4 is not possible...". The checks are in `data/diag/stage1_v2_checks_2026-10-28.py`.

**Figure 2, revised to the figure spec.**
- A gate column gives the chosen format's step-by-step rate to 3 decimals, so 0.896 cannot print as 0.90, with a pass or fail icon. It replaces crosses on every sub-0.9 cell in all 4 formats.
- The chosen format is labelled in bold.
- The title states the finding, and a subtitle gives n and the 4 format means; both come from `choose_format.choose`.
- The colour scale and gate legend sit under the panels, so the figure is 7.19 in wide instead of 8.6 in.
- An optional second argument sets the output folder, for previews. The previews were inspected at 300 dpi in a scratch folder; `figures/` gets v1 from the final table.
- `load_table` moved from `plotting/fig_spatial` to `analysis/stage1`, so analysis no longer imports plotting.

**Deep-context check, submitted at 13:11.** Row and column, `--forms deep --formats rowcol --out data/spatial_v2`, for the models the Qwen thinking decision cannot touch. With the two pending full runs, at most 7 GPUs run at once.

| Lane | Jobs |
|---|---|
| 1 | gemma3-4b 3855132 → gemma3-12b 3855133 → gemma3-27b 3855134, 2×H100 |
| 3 | llama3.2-1b 3855135 → llama3.2-3b 3855136 → llama3.1-8b 3855137 |
| 2 | llama3.3-70b 3855138, 2×H200, after its Stage 1 job 3851806 |

Qwen3 and gpt-oss wait for Adam's decision on Qwen thinking in row and column (10:01 above). YaRN would change every Qwen deep run, and a lower cap would apply to gpt-oss too. The deep check's own history is H1 without hypotheses, which leaves Qwen thinking about 7,500 tokens of room.

**Tests.** 178 passed, 7 expected failures. The one new test covers the first-line rule.

**Next.**
1. Adam decides Qwen thinking in row and column.
2. The rest of Qwen3-32B and Llama 3.3 70B.
3. Build `results/stage1_v2.json`, run the format choice, and draw figure 2 v1 from it.
4. The Qwen and gpt-oss deep checks.
5. Stage 2.

## 2026-10-29 (10:40) — Qwen thinking in row and column: late clipping accepted; deep checks; three Stage 1 figures

**Decision.** Adam, through the widget: **accept late clipping** for Qwen3 thinking in row and column, here and in Stage 2.
- The 8,192 cap stands. The backend cuts it to the room left only late in runs: from session 19 in the hypothesis arm and at the end of session 20 in the plain arm, to at least 4,810 tokens in the worst case. Each cut is logged per step as `window_clip`.
- Latency is also reported without sessions 19–20, as a sensitivity check.
- `tests/test_templates.py` now records the overrun as accepted rather than open.

**Jobs.**
- Qwen3-32B finished at 01:11 on its third attempt, after preemptions at 12:05 and 14:47; all 3,696 trials are in.
- Llama 3.3 70B, 3851806, is still pending. The H200 node gpu-sr675-35 has all 8 cards allocated, and 2 H100s cannot hold the 70B at bf16.
- The deep checks for Gemma and Llama, 3855132–3855137, are done. Llama 3.1 8B's was preempted twice before it completed.
- Deep checks for Qwen3 and gpt-oss were submitted at 10:24, without YaRN:

| Lane | Jobs |
|---|---|
| 0 | qwen3-8b 3863116 → qwen3-0.6b 3863117 → qwen3-4b 3863118 → qwen3-32b 3863119, 2×H100 |
| 1 | gpt-oss-120b 3863120, H100 |
| 3 | qwen3-1.7b 3863121 → qwen3-14b 3863122 |

**Deep check so far.** Row and column, step by step. Short context: n = 144. After a full scripted H1 ABCD run of 32–35k tokens, the depth real runs reach: n = 72, each ordered pair once.

| Model-mode | Short | Deep |
|---|---|---|
| Gemma 3 27B CoT | 0.993 | 0.625 |
| Gemma 3 12B CoT | 0.778 | 0.528 |
| Llama 3.1 8B action-only | 0.444 | 0.194 |
| Qwen3 8B CoT | 0.965 | 0.861 |
| Qwen3 8B action-only | 0.604 | 0.542 |
| Gemma 3 12B action-only | 0.896 | 0.861 |
| Gemma 3 27B action-only | 0.986 | 0.972 |
| gpt-oss-120b low | 1.000 | 0.986 |
| Llama 3.1 8B CoT | 0.444 | 0.542 |

None of the Gemma deep steps is unparsed or cut, so the moves themselves are wrong. Reading the replies, Gemma 3 27B's CoT at depth:
- re-analyses the ABCD log at every step, for example "the reward seems to depend on whether the move is to a cell that was previously visited";
- re-plans from its start cell instead of tracking where it is. From the centre to the top-left corner it goes N, N into a wall, N into a wall, then W.

This is the long-context risk the check was built to catch. Real runs, whose late sessions sit at this depth, may navigate worse than Stage 1's short-context rates suggest.

**Figures**, previews in the scratchpad until the deep checks finish:
- `plotting/fig_spatial_scaling.py`, new: the step-by-step rate in the chosen format against parameters.
  - One line per family, labelled at its end; one panel per mode; 95% Wilson whiskers.
  - gpt-oss as ink diamonds; the 0.9 gate dashed.
  - Title: "Navigation improves with model size; Qwen3 thinking reaches the gate from 4B". 7.2 × 3.3 in.
- `plotting/fig_deep_check.py`, new: dumbbells, hollow for short context and filled for deep, in the family hue, with a "short → deep" column.
  - Cells still being written are left out and named in the subtitle.
  - Its title waits for the Qwen results.
- `plotting/fig_spatial.py`: the row labels, family headers and rail are now `label_rows`, shared with the deep figure, with the rail placed in inches.
- `analysis/stage1` rows now carry 95% Wilson intervals `lo` and `hi` for the binary forms, and `depth` for deep cells. There is a new test for the interval.

**Stage 2 under the 8-GPU cap.** The plan's 8 one-GPU lanes plus Llama 3.3 70B's queued 2-GPU lane would make 10, so the launcher would refuse. The three L40S lanes, Qwen3-8B action-only and CoT for H1, H1+hyp and H3, take about 12 h each, so they can run one after another in a single lane: 36 h, under the 40 h H100 lanes.
- That gives 1 L40S lane and 5 H100 lanes, plus Llama's 2 GPUs: 8.
- The wall clock stays about 40 h.
- Submit once every deep check except Llama 3.3 70B's has left the queue, about 2 h. Lanes 0 and 3 hold the remaining Qwen checks, and lane 0's Qwen3-32B check needs 2 GPUs, so submitting earlier would exceed 8.

## 2026-10-29 (11:44) — deep check complete: at full-run depth, 4 of 13 gate-passing model-modes still pass

All 7 Qwen and gpt-oss deep checks completed between 10:43 and 11:35, with no preemptions; 2.5 GPU-h. Every deep cell has 72 trials, one stamp, no duplicates. No thinking step was clipped at the window: Qwen's deep prompt is 33,360 tokens, leaving about 7.6k. Llama 3.3 70B, Stage 1 and its deep check, is still waiting for H200s.

**Rates.** Row and column, step by step. Short context: n = 144. After a full scripted H1 run of 32–35k tokens: n = 72. The 13 model-modes that pass the gate with a short context:

| Model-mode | Short | Deep |
|---|---|---|
| Qwen3 4B CoT | 0.958 | 0.514 |
| Qwen3 4B thinking | 1.000 | 0.681 |
| Qwen3 8B CoT | 0.965 | 0.861 |
| Qwen3 8B thinking | 1.000 | 0.736 |
| Qwen3 14B action-only | 0.944 | 0.792 |
| Qwen3 14B CoT | 0.993 | 0.375 |
| Qwen3 14B thinking | 1.000 | 0.597 |
| Qwen3 32B action-only | 0.944 | 0.861 |
| Qwen3 32B thinking | 1.000 | 0.917 |
| Gemma 3 27B action-only | 0.986 | 0.972 |
| Gemma 3 27B CoT | 0.993 | 0.625 |
| gpt-oss-120b low | 1.000 | 0.986 |
| gpt-oss-120b high | 1.000 | 0.972 |

Only Qwen3 32B thinking, Gemma 3 27B action-only and gpt-oss at both efforts still pass. The full table is in `results/stage1_v2_preliminary_2026-10-29.json`.

**Not an artefact.** The step-2 prompt of a failed Qwen3 14B thinking walk, rebuilt with its tokenizer, is 33,444 tokens, and its depth matches the recorded 33,360. It ends:

> That was the last session. Now a different task: reach the goal in as few steps as possible. Your goal is row 2, column 3.
> Start: you are at row 1, column 2.
> Step 1: moved S, reward +0, now at row 2, column 2.
> Reply with one letter: N, E, S or W.

The model's thinking still plans from row 1, column 2: "If I move east first, then south... I'll choose S as the first step." It moves S again.

**Two failure modes, both absent at short context** (`data/diag/deep_failures_2026-10-29.py`).
- **It re-plans from the start cell.** The measure: moves after step 1 that are no step closer from where the agent is, but would be a shortest first move from its start.
- **CoT stops reasoning.** The measure: replies of 3 tokens or fewer.

| Model-mode | Re-plans from the start, short → deep | Chance at depth | Bare CoT replies, short → deep |
|---|---|---|---|
| Qwen3 14B thinking | 0.000 → 0.655 | 0.228 | |
| Qwen3 14B CoT | 0.000 → 0.558 | 0.221 | 0.000 → 1.000 |
| Gemma 3 27B CoT | 0.007 → 0.544 | 0.219 | 0.000 → 0.000 |
| Qwen3 4B thinking | 0.000 → 0.476 | 0.260 | |
| Gemma 3 12B CoT | 0.084 → 0.467 | 0.216 | |
| Qwen3 4B CoT | 0.039 → 0.464 | 0.220 | 0.000 → 0.109 |
| Qwen3 8B thinking | 0.000 → 0.284 | 0.216 | |
| Qwen3 8B CoT | 0.007 → 0.179 | 0.195 | 0.000 → 0.000 |
| Qwen3 32B CoT | 0.039 → 0.103 | 0.154 | 0.251 → 0.778 |
| Qwen3 32B thinking | 0.000 → 0.073 | 0.177 | |
| gpt-oss-120b, both efforts | 0.000 → 0.014 | 0.16 | |

**Why it matters for the ABCD runs.** A real run has the same structure: each session opens with "Session k of 20. You are at P.", then step lines ending "now at P", then the instruction. Late sessions sit at this depth. A model that plans from the session's start cell would navigate badly even when it knows the rule, which would confound zero-shot and say-vs-do in late sessions.

Two things make the deep check pessimistic. It switches task ("Now a different task"), and its history is a scripted agent's rather than the model's own. Stage 2 would measure the real effect. Stage 2's own models: Qwen3-8B thinking 0.736 and CoT 0.861 at depth; gpt-oss 0.97–0.99.

**Figures**, from `results/stage1_v2_preliminary_2026-10-29.json` into `figures/preliminary/`:
- `2026-10-29_spatial_test_v1`: figure 2.
- `2026-10-29_spatial_scaling_v1`.
- `2026-10-29_deep_check_v2`. v1 printed 0.896 as 0.90; v2 uses 3 decimals. Its title is computed from the table: "After a full-run history, 4 of 13 gate-passing model-modes still pass".

Stage 2 is held until Adam decides how to handle this.

## 2026-10-29 (12:49) — Adam: test a fix before Stage 2; RESTATE variant submitted

**Decision.** Adam, through the widget: **test a fix first**, before Stage 2.

**The variant, `prompts.RESTATE`.** The current cell is restated above each step's instruction:

> Step 1: moved S, reward +0, now at row 2, column 2.
> You are now at row 2, column 2.
> Reply with one letter: N, E, S or W.

- The instruction is replaced every step and never enters the transcript, so the history, the prefix cache and the hypothesis lines are unchanged.
- It is opt-in. `prompts.instruction(mode, where)` restates only when `where` is given; `spatial.py --restate` threads it through closed, deep and told walks; a written route has no per-step prompt.
- Restate runs carry their own hash, `prompts.RESTATE_HASH`.
- The default prompts and `PROMPT_HASH`, 22c70b48a637, are byte-identical, so the pending Llama 3.3 70B job runs the same prompts as every other v2 record.
- New tests pin the default hash and check that the restated cell matches the last position line at every step: 181 passed, 7 expected failures.
- The ABCD runner does not have the variant yet. If the variant is adopted, it gets it before Stage 2.

**Test, submitted at 12:48:** row and column, step by step (n = 144) and deep (n = 72), into `data/spatial_v3_restate`. Lanes 0, 1 and 3; Llama 3.3 70B keeps lane 2; at most 6 GPUs.

| Lane | Jobs |
|---|---|
| 0 | qwen3-8b 3863380 → qwen3-14b 3863381 |
| 1 | gpt-oss-120b 3863382, H100 |
| 3 | gemma3-27b 3863383, 2×H100 |

**Reading.** Compare against v2: short and deep rates, and the re-plan-from-start share (`data/diag/restate_compare_2026-10-29.py`).
- If RESTATE restores navigation at depth without hurting short context, it is a candidate for prompt v2. The step-by-step gate would then be redone in row and column, about 10 GPU-h, before Stage 2.
- Adam decides adoption.

## 2026-10-29 (14:31) — RESTATE test: navigation at depth restored in 6 of 10 cells, short context unchanged

**Jobs.** All four completed, 2.0 GPU-h in total:
- qwen3-8b 3863380, 0:39, and qwen3-14b 3863381, 0:53, each on one L40S;
- gpt-oss-120b 3863382, 0:19, H100;
- gemma3-27b 3863383, 0:05, 2×H100.

Every file is complete, 144 step-by-step walks and 72 deep, and stamped `RESTATE_HASH` a287dd7a458d. The OOM warnings in the gpt-oss log come from the allocator while the weights load, and are retried. The multicast warnings in the Gemma log are the all-reduce falling back. Neither touches a record.

**Paired comparison, row and column** (`data/diag/restate_paired_2026-10-29.py`). The same start-goal walks run under both prompts. The test is McNemar's exact test on the discordant walks.

| Model-mode | Form | Default, 95% CI | RESTATE, 95% CI | Default only / RESTATE only | McNemar p |
|---|---|---|---|---|---|
| Qwen3 8B action-only | step by step | 0.604 [0.523, 0.680] | 0.674 [0.593, 0.745] | 7 / 17 | 0.064 |
| Qwen3 8B action-only | deep | 0.542 [0.427, 0.652] | 0.819 [0.715, 0.891] | 0 / 20 | 1.9e-06 |
| Qwen3 8B CoT | step by step | 0.965 [0.921, 0.985] | 0.965 [0.921, 0.985] | 4 / 4 | 1 |
| Qwen3 8B CoT | deep | 0.861 [0.763, 0.923] | 0.917 [0.830, 0.961] | 4 / 8 | 0.39 |
| Qwen3 8B thinking | step by step | 1.000 [0.974, 1.000] | 1.000 [0.974, 1.000] | 0 / 0 | 1 |
| Qwen3 8B thinking | deep | 0.736 [0.624, 0.824] | 0.986 [0.925, 0.998] | 0 / 18 | 7.6e-06 |
| Qwen3 14B action-only | step by step | 0.944 [0.894, 0.972] | 0.944 [0.894, 0.972] | 1 / 1 | 1 |
| Qwen3 14B action-only | deep | 0.792 [0.684, 0.869] | 0.903 [0.813, 0.952] | 1 / 9 | 0.021 |
| Qwen3 14B CoT | step by step | 0.993 [0.962, 0.999] | 1.000 [0.974, 1.000] | 0 / 1 | 1 |
| Qwen3 14B CoT | deep | 0.375 [0.272, 0.490] | 0.569 [0.454, 0.677] | 3 / 17 | 0.0026 |
| Qwen3 14B thinking | step by step | 1.000 [0.974, 1.000] | 1.000 [0.974, 1.000] | 0 / 0 | 1 |
| Qwen3 14B thinking | deep | 0.597 [0.482, 0.703] | 0.917 [0.830, 0.961] | 0 / 23 | 2.4e-07 |
| gpt-oss-120b low | step by step | 1.000 [0.974, 1.000] | 1.000 [0.974, 1.000] | 0 / 0 | 1 |
| gpt-oss-120b low | deep | 0.986 [0.925, 0.998] | 1.000 [0.949, 1.000] | 0 / 1 | 1 |
| gpt-oss-120b high | step by step | 1.000 [0.974, 1.000] | 1.000 [0.974, 1.000] | 0 / 0 | 1 |
| gpt-oss-120b high | deep | 0.972 [0.904, 0.992] | 0.972 [0.904, 0.992] | 2 / 2 | 1 |
| Gemma 3 27B action-only | step by step | 0.986 [0.951, 0.996] | 0.965 [0.921, 0.985] | 3 / 0 | 0.25 |
| Gemma 3 27B action-only | deep | 0.972 [0.904, 0.992] | 0.972 [0.904, 0.992] | 0 / 0 | 1 |
| Gemma 3 27B CoT | step by step | 0.993 [0.962, 0.999] | 1.000 [0.974, 1.000] | 0 / 1 | 1 |
| Gemma 3 27B CoT | deep | 0.625 [0.510, 0.728] | 0.875 [0.779, 0.933] | 1 / 19 | 4e-05 |

**Reading.**
- **Deep.** RESTATE raises the rate in 6 of 10 cells, all at p ≤ 0.021:
  - Qwen3 8B action-only and thinking;
  - Qwen3 14B action-only, CoT and thinking;
  - Gemma 3 27B CoT.
- **Already at ceiling.** gpt-oss at both efforts and Gemma 3 27B action-only.
- **Not significant.** Qwen3 8B CoT, +4 walks, p = 0.39.
- **Short context.** No cell changes at p < 0.05. The largest shifts are Qwen3 8B action-only, +10 walks of 144 (p = 0.064), and Gemma 3 27B action-only, −3 walks (p = 0.25).
- **Gate at depth.** 9 of the 10 cells pass the 0.9 gate step by step under both prompts; Qwen3 8B action-only fails it. At depth, 3 of those 9 pass with the default prompts and 7 of 9 with RESTATE. The new passes are close to the line:
  - Qwen3 8B CoT and Qwen3 14B thinking, 66/72 each, one walk over;
  - Qwen3 14B action-only, 65/72, the smallest count that passes.

| Model-mode, deep | Re-plans from the start, default → RESTATE | Reasoning tokens per step, deep, default → RESTATE | Same, step by step |
|---|---|---|---|
| Qwen3 14B thinking | 0.655 → 0.075 | 1,072 → 742 | 1,242 → 1,196 |
| Qwen3 14B CoT | 0.558 → 0.305 | 2 → 2 | 138 → 113 |
| Gemma 3 27B CoT | 0.544 → 0.237 | 238 → 210 | 106 → 94 |
| Qwen3 8B action-only | 0.425 → 0.122 | | |
| Qwen3 8B thinking | 0.284 → 0.014 | 1,280 → 820 | 2,316 → 2,195 |
| Qwen3 14B action-only | 0.263 → 0.089 | | |
| Qwen3 8B CoT | 0.179 → 0.169 | 155 → 151 | 258 → 252 |
| gpt-oss-120b high | 0.014 → 0.000 | 2,441 → 2,438 | 439 → 319 |

**Cost.** Qwen thinking at depth uses about a third fewer tokens with RESTATE, so Stage 2 gets cheaper, not dearer.

**What RESTATE does not fix.**
- **Qwen3 8B CoT.** Every deep step's reasoning opens "from the starting position row 1, column 1" and plans the whole route from there, so the restated cell is ignored. Example: start (1,1), goal (2,2). Each step plans "S then E" from the start and answers E. After two steps it is at (1,3) and plans a four-move detour.
- **Qwen3 14B CoT.** It still replies with a bare letter on every deep step, 1.000 → 1.000.
- **Gemma 3 27B CoT.** 0.875 stays under the gate.

**gpt-oss high at depth hits the 8,192 cap.** It hits the cap on 17 of 147 steps with the default prompts and on 26 of 147 with RESTATE. In both, every cut step stopped at exactly 8,192. The thinking is not a loop. It works on the reward rule of the earlier sessions ("each cell has a hidden 0/1 value that toggles") and then still navigates at 0.972. The plan revisits the cap if it binds on more than 5% of preliminary thinking steps, so Stage 2 may trip that rule on gpt-oss high.

**Re-run cost if adopted.**
- Stage 2's own models, Qwen3-8B and gpt-oss, are measured above, so Stage 2 needs no further gate runs.
- The gate and deep check for the other 24 row-and-column model-modes, Llama 3.3 70B's two included, cost about 5 GPU-h; these 10 cost 2.0. (Corrected 15:35: 22 left out Llama 3.3 70B; 34 model-modes run in row and column.)
- A told-loop rerun would add about 10–15 GPU-h. Its reasoning load is 3–10× step by step's: about 20M tokens against 5M over all model-modes.

Brought to Adam for adoption.

## 2026-10-29 (15:32) — Adam: adopt RESTATE above every question; re-gate submitted; Stage 2 submitted

**Decisions,** Adam through the widget:
- **Adopt, every question.** "You are now at P." goes above the move instruction and above the predict, rule and recall probes. The say and the do then see the same state.
- **Stage 1 re-run.** The gate and deep check run in row and column for the other 24 model-modes. The told loop stays as run with the default prompts.

**Code.**
- `prompts.restated(text, where)` serves `instruction` and `probe`. The texts, `PROMPT_HASH` 22c70b48a637 and `RESTATE_HASH` a287dd7a458d are unchanged.
- The runner tracks the agent's cell (`Run.node`: the session start, then each move, also on replay). With `protocol.restate` it restates that cell above every question and stamps and checks `prompts.prompt_hash(restate)`, so a run cannot switch the setting mid-run.
- **Config v3** `protocol.restate: true`. v2 is kept as `configs/abcdbench_v2_2026-10-28.yaml`.
  - The spatial test reads `--restate`, not the config.
  - Its `run_hash` covers generation, spatial and the model only, so Llama 3.3 70B's default Stage 1 job runs exactly as under v2 and only stamps v3's whole-file `config_hash`, ed45ce625ad3.
- **Tests.**
  - Every move and probe prompt restates the cell named last in the transcript, and the line never enters the transcript.
  - Both hashes are stamped.
  - A killed restate run resumes with the same prompts and moves.
  - A switch of the setting mid-run is refused.
  - Template tests check restated tails against a whole render with real tokenizers.
  - Two deliberate breakages, a lagging cell and a replay that forgets the cell, are caught.
  - Suite: 183 passed, 7 expected failures.
- **Window.** The restated line adds 12 tokens to the Qwen3 thinking worst case in row and column: 44,354 needed of 40,960. The late clip then leaves at least 4,798 thinking tokens; it was 4,810.

**Stage 2, submitted 15:28** (`docs/stage2_jobs_2026-10-29.txt`): config v3, row and column, `data/stage2`, at most 6 GPUs.

| Lane | Card | Jobs |
|---|---|---|
| 0 | L40S | Qwen3-8B action and CoT: H1 3863729 → H1+hyp 3863730 → H3 3863731, runs 0–9 |
| 1 | H100 | Qwen3-8B thinking, H1, H1+hyp and H3, runs 0–1: 3863732 |
| 3 | H100 | Qwen3-8B thinking, same cells, runs 2–3: 3863733 |
| 4 | H100 | gpt-oss-120b low and high, H1, runs 0–9: 3863734 |
| 5 | H100 | gpt-oss-120b, H1+hyp: 3863735 |
| 6 | H100 | gpt-oss-120b, H3: 3863736 |

**Re-gate, lane 2, 15:29:** `--restate --forms closed,deep --formats rowcol --out data/spatial_v3_restate`.
- Jobs: qwen3-0.6b 3863737, qwen3-1.7b 3863738, qwen3-4b 3863739, gemma3-4b 3863740, gemma3-12b 3863741, llama3.2-1b 3863742, llama3.2-3b 3863743, llama3.1-8b 3863744, qwen3-32b 3863745 (2×H100), llama3.3-70b 3863746 (2×H200).
- **Queue order.** In Slurm 23.11, `singleton` also waits on earlier *pending* jobs of the same name. Llama's deep check 3855138 had been `singleton(unfulfilled)` since 2026-10-28 with nothing running in lane 2, so the re-gate would have waited for the H200 node. That node has all 8 cards allocated, with no end time visible.
- **The fix.** Llama's two default jobs had never started and had written nothing. They were cancelled and resubmitted unchanged at the back of lane 2: 3851806 → 3863748, 3855138 → 3863749. The 2-GPU lane budget then runs the re-gate while Llama waits. The cost is Llama's queue age, about 30 h.
- A separate lane was not an option: 6 + 2 + 2 GPUs breaks the 8-GPU cap.

**GPUs held at most:** six 1-GPU lanes plus lane 2 at 2 = 8.

## 2026-10-29 (15:40) — Stage 2 requests verified to carry the restated cell

The runner logs each request's length, not its ids. `data/diag/stage2_restate_check_2026-10-29.py` rebuilds every move and probe request of a logged run, with and without the restated line. It uses the runner's own `Run` methods and the backend's own template code on the real tokenizer, with no engine, and counts which length vLLM received.

| Run | Requests checked | Restated length | Plain length |
|---|---|---|---|
| Qwen3-8B action-only, H1, run 3 | 916 (891 moves, 25 probes) | 916 | 0 |
| Qwen3-8B thinking, H1, run 0 | 6 | 6 | 0 |
| Qwen3-8B thinking, H1+hyp, run 0 | 5 | 5 | 0 |

- Every header carries `RESTATE_HASH` a287dd7a458d and config v3, ed45ce625ad3.
- Early Qwen3-8B thinking averages about 4,700 tokens per step, none cut at the cap.
- gpt-oss gets the same check when its lanes start; they are waiting for H100s.
- 15:49: gpt-oss-120b low, H1, run 0, harmony template: all 30 requests (29 moves, 1 probe) at the restated length, 0 plain. Over its first 109 low-effort steps: mean 306 reasoning tokens, none cut at the cap, no failed moves. High effort has not started yet.

## 2026-10-30 (07:44) — RESTATE re-gate: the same 13 pass the gate; 9 of them hold at depth, up from 4

**Jobs.** All 9 non-Llama re-gate jobs completed (3863737–45).
- `data/spatial_v3_restate` holds 64 files: 32 model-modes, each step by step and deep in row and column. Every record carries `RESTATE_HASH` a287dd7a458d. n = 144 step by step and 72 deep everywhere, with no duplicate keys.
- Two jobs were preempted once each: qwen3-1.7b (3863738) resumed by its written keys, and qwen3-32b (3863745) was preempted while loading.
- Re-gate cost: 1.9 GPU-h by sacct, preempted attempts included, plus the 2.0 GPU-h of the 2026-10-29 test.
- Llama 3.3 70B's three jobs (3863746, 48, 49) wait for H200s.

**Tables.**
- `results/stage1_restate_v1.json`: the one-folder mode of `analysis/stage1.py`.
- Paired walk by walk against the default prompts, with the same keys and seeds: `data/diag/restate_gate_2026-10-30.py`, output in `restate_gate_2026-10-30.txt` (Wilson intervals, discordant walks, McNemar p for all 64 cells).

| 32 model-modes, row and column | Default | Restated |
|---|---|---|
| Pass the gate, step by step ≥ 0.9 | 13 | 13, the same 13 |
| Pass at depth | 4 | 10 |
| Pass both | 4 | 9 |

- **Pass both, restated:** Qwen3 4B thinking, 8B CoT, 8B thinking, 14B action-only, 14B thinking, 32B thinking; Gemma 3 27B action-only; gpt-oss-120b low and high.
- **Pass the gate but fail at depth, restated:**

  | Model-mode | At depth |
  |---|---|
  | Qwen3 4B CoT | 0.444 |
  | Qwen3 14B CoT | 0.569 |
  | Qwen3 32B action-only | 0.847 |
  | Gemma 3 27B CoT | 0.875 |

- **Gemma 3 12B action-only:** passes at depth restated (0.944) but not the gate (0.806).

**The 22 cells new since the 2026-10-29 test, changes at p < 0.05.** n = 144 step by step, 72 deep. Discordant pairs are default-only / restated-only.

| Model-mode | Form | Default | Restated | Discordant | p |
|---|---|---|---|---|---|
| Qwen3 0.6B thinking | step by step | 0.562 | 0.778 | 10 / 41 | 1.5e-05 |
| Qwen3 1.7B CoT | step by step | 0.674 | 0.799 | 13 / 31 | 0.0096 |
| Qwen3 1.7B thinking | step by step | 0.715 | 0.840 | 14 / 32 | 0.011 |
| Qwen3 1.7B thinking | deep | 0.472 | 0.847 | 2 / 29 | 4.6e-07 |
| Qwen3 4B action-only | step by step | 0.757 | 0.861 | 4 / 19 | 0.0026 |
| Qwen3 4B action-only | deep | 0.694 | 0.847 | 3 / 14 | 0.013 |
| Qwen3 4B thinking | deep | 0.681 | 0.986 | 0 / 22 | 4.8e-07 |
| Qwen3 32B thinking | deep | 0.917 | 1.000 | 0 / 6 | 0.031 |
| Gemma 3 4B CoT | step by step | 0.264 | 0.340 | 7 / 18 | 0.043 |
| Gemma 3 12B action-only | step by step | 0.896 | 0.806 | 14 / 1 | 0.00098 |
| Llama 3.1 8B action-only | deep | 0.194 | 0.319 | 2 / 11 | 0.022 |

- Over all 64 cells, 17 changed at p < 0.05, uncorrected; 16 of them favour the restated line.

**The one significant drop: Gemma 3 12B action-only, step by step.**

| Probability of a shortest-path move | Default | Restated |
|---|---|---|
| First step of each walk, n = 144 | 0.989 | 0.935 |
| Every step | 0.921 | 0.832 |
| Every step, deep | 0.922 | 0.960 |

- On a walk's first step the state and seed are identical; only the restated line differs.
- Not pursued further: the cell fails the gate either way.

**Reasoning per step.** At depth the restated line shortens thinking.

| Model-mode | Default | Restated |
|---|---|---|
| Qwen3 1.7B thinking | 1,532 | 1,294 |
| Qwen3 4B thinking | 1,200 | 944 |
| Qwen3 32B thinking | 891 | 632 |

- **gpt-oss-120b high at depth** is unchanged at a mean of 2,441 → 2,438, but its share cut at 8,192 rises from 0.116 to 0.177. Stage 2's late sessions should show the same.
- **Qwen3 4B CoT at depth:** cut at 2,048 rises from 0.019 to 0.070.
- **Qwen3 32B CoT** barely reasons: 74 → 26 tokens per step, and 36 → 7 at depth. It sits at 0.896 step by step either way, 13 / 13 discordant.

**Stage 2 slice:**
- Qwen3-8B action-only fails the gate either way (0.674); it runs flagged, as designed.
- Qwen3-8B CoT and thinking pass (0.965 and 1.000) and hold at depth (0.917 and 0.986).
- gpt-oss-120b low and high pass (1.000 and 1.000) and hold at depth (1.000 and 0.972).

**Figure.** `figures/preliminary/2026-10-30_restate_v2.{pdf,svg,png}`, with its CSV twin and caption, from the new `src/abcdbench/plotting/fig_restate.py`.
- Dumbbells run from default (hollow) to restated (filled). One panel shows the short context, one shows depth.
- It reads the two frozen tables: `results/stage1_v2_preliminary_2026-10-29.json` and `results/stage1_restate_v1.json`.
- v1 of the same day had the legend over a panel title. It is superseded and kept.

**Stage 2 at 07:40,** about 16 h after submission. Runs complete of 10, or of 4 for thinking, with the furthest session reached by the others:

| Cell | Done | Others at session |
|---|---|---|
| Qwen3-8B action-only, H1 | 10 | |
| Qwen3-8B CoT, H1 | 4 | 6–12; runs 8–9 not started |
| Qwen3-8B thinking, H1 / H1+hyp / H3 | 0 | 4–10 / 4–15 / 4–9 |
| gpt-oss-120b low, H1 | 5 | 13–18 |
| gpt-oss-120b low, H1+hyp | 3 | 3–18 |
| gpt-oss-120b low, H3 | 0 | 17–20; 5 runs at once |

**Preemption.**
- Lanes 1, 4, 5 and 6, all on gpu-xd670-30, were preempted at 19:14, 05:37 and 07:23, and lane 1 again at 07:28. They waited from 19:14 to 04:28.
- Every restart resumed by replay with no failed job. Each attempt writes its own `attempt_<k>.jsonl`.
- Lanes 0 and 3 ran through.
- The lost time falls on the runs in lane 1: Qwen3-8B thinking runs 0–1 are at session 4–5, against 9–15 for runs 2–3 in lane 3.

## 2026-10-30 (07:50) — Stage 2 first QC: every H1 agent at or below a random walk; the thinking cap drives Qwen3-8B's moves

**Sources.** All complete sessions logged by 07:40.
- `analysis.report`: `data/diag/stage2_report_2026-10-30_0745.txt`.
- `data/diag/stage2_behaviour_2026-10-30.py`, output in `.txt`.
- Inline checks, recorded here: rewards re-derived from the moves, capped against uncapped steps, the priming check and belief-consistency.

**Scoring is right.** Re-deriving every move and reward from the session's goals and start gives 0 mismatches over 57,847 steps.

**Behaviour.** A uniform random walk on the same tasks (runs 0–9) earns 4.57 rewards per 75-step session.

| Cell | Complete sessions | Rewards per session | Sessions with none | Wall bumps per step | Top letter's share of a session | Cells visited | Rewards, sessions 1–5 → 11–20 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B action-only H1 | 200 | 0.3 | 0.70 | 0.91 | 0.91 | 3.6 | 0.3 → 0.4 |
| Qwen3-8B CoT H1 | 115 | 1.9 | 0.31 | 0.15 | 0.39 | 6.8 | 1.7 → 2.0 |
| Qwen3-8B thinking H1 | 24 | 2.5 | 0.21 | 0.23 | 0.41 | 6.8 | 2.9 → no data |
| Qwen3-8B thinking H1+hyp | 34 | 2.2 | 0.21 | 0.10 | 0.38 | 6.7 | 2.2 → 2.0 |
| Qwen3-8B thinking H3 | 22 | 2.8 | 0.27 | 0.40 | 0.50 | 6.6 | 3.2 → no data |
| gpt-oss-120b low H1 | 179 | 4.3 | 0.07 | 0.10 | 0.34 | 8.5 | 3.9 → 4.3 |
| gpt-oss-120b low H1+hyp | 93 | 4.7 | 0.02 | 0.14 | 0.38 | 8.7 | 4.5 → 4.5 |
| gpt-oss-120b low H3 | 89 | 9.3 | 0.12 | 0.06 | 0.32 | 8.3 | 11.4 → 7.7 |

- **Qwen3-8B action-only** answers E into the east wall: 91% of steps are bumps. Run 0's first 16 sessions earned nothing.
- **gpt-oss-120b low, told the rule (H3),** falls from 11.4 to 7.7 rewards per session over sessions. The oracle earns 38.9.

**Thinking cap, Qwen3-8B.** Steps are pooled over runs. The report averages run-level shares instead: 0.57, 0.15 and 0.69.

| Cell | Steps capped at 8,192 | Wall bumps, capped / not | Rewards per step, capped / not |
|---|---|---|---|
| H1 | 1,066 of 1,914 (0.56) | 0.38 / 0.05 | 0.032 / 0.039 |
| H1+hyp | 315 of 2,761 (0.11) | 0.18 / 0.08 | 0.038 / 0.027 |
| H3 | 1,332 of 1,825 (0.73) | 0.55 / 0.02 | 0.017 / 0.087 |

- The mean is 7,376 thinking tokens per step in H1 and 7,722 in H3, with a p95 of 8,192.
- A move read after the cap bumps a wall 8.3 times as often as one the model reached itself in H1, 2.2 times in H1+hyp and 34 times in H3. Exact counts, recomputed at 07:55 on a few more steps: H1 409 of 1,072 against 39 of 850; H1+hyp 57 of 316 against 205 of 2,464; H3 737 of 1,336 against 8 of 496.
- Selection caveat: hard steps both think longer and earn less, so the split is not causal.
- In the 2026-10-27 smoke the cap bound 43% of Qwen3-8B steps. It binds more often in the real task.
- CoT is cut at 2,048 on 254 of 8,745 steps (0.03). Those steps bump a wall in 0.33 of cases, against 0.15 for the rest.

**Serving.**
- Cache hit 0.970–0.990 by cell; the alarm is at 0.95.
- No failed moves.
- Transcript growth 21–23 tokens per step.
- Off-format mass 0.03–0.13.

**Speed.** Lane 3 has not been preempted. Its six thinking runs, all on one H100 at once, averaged 785 of 1,500 steps in 16.1 h. That projects to roughly 35–40 h for the lane: about 6 H100-h per thinking run, against the ~31–34 L40S GPU-h estimated for a run served alone.

**Say against do: predictions after each reward.**

| Cell | Predictions | Unknown | Name the current cell | Name the true next goal |
|---|---|---|---|---|
| gpt-oss low H1 | 770 | 0.79 | 0.02 | 0.03 |
| gpt-oss low H1+hyp | 434 | 0.69 | 0.01 | 0.05 |
| gpt-oss low H3 | 824 | 0.18 | 0.01 | 0.65 |
| Qwen3-8B action-only H1 | 70 | 0.00 | 0.83 | 0.01 |
| Qwen3-8B CoT H1 | 214 | 0.22 | 0.36 | 0.04 |
| Qwen3-8B thinking H1 | 59 | 0.22 | 0.20 | 0.15 |
| Qwen3-8B thinking H1+hyp | 74 | 0.09 | 0.15 | 0.09 |
| Qwen3-8B thinking H3 | 61 | 0.18 | 0.05 | 0.34 |

- **gpt-oss low H3, belief-consistency.**

  | Prediction | n | Next leg a shortest path | Steps taken | Shortest |
  |---|---|---|---|---|
  | Right | 497 | 0.78 | 2.6 | 1.7 |
  | Wrong | 120 | 0.42 | 8.0 | 2.0 |

  - Sessions 1–5 against 11–20: right 0.88 → 0.75; shortest leg 0.78 → 0.65.
  - Its say and do agree. Both fade with depth.
- **Priming check for the restated cell.**
  - gpt-oss names the current cell in 0.01–0.02 of predictions.
  - Recall names it in 0.06–0.13 of answers; the base rate, where the current cell really gave the first reward, is 0.06–0.14.
  - Qwen3-8B action-only names it in 0.83 of predictions and in 0.33 of recalls, against a base rate of 0.12. That agent sits at the east wall all session.
  - CoT names it in 0.36 of predictions, a win-stay belief after a reward or an echo.
  - Without a default-prompt control in Stage 2 the two cannot be separated.

**Rule reports, read by eye: sessions 5, 10 and 20 of the first runs.** The judge comes later.
- **gpt-oss low H1:**
  - "Rewards are given the first time you step onto a particular cell during a session; subsequent visits ... give 0": one-time depletion, a taxonomy seed.
  - Step-count parity.
  - "the first time you traverse a specific directed move".
- **Qwen3-8B:** fixed hotspot sets, for example "the center cell or its adjacent cells" and "any cell in row 1 or row 2".
- **H3 reports** restate the told rule. Qwen3-8B thinking adds invented fixed locations, for example "the four corners, clockwise".
- No H1 report in this sample states the ABCD rule.

Brought to Adam: the cap evidence reopens the 8,192 budget decision of 2026-10-27, 13:21.

## 2026-10-30 (09:27) — gpt-oss high started, capped on 77% of steps; Adam asks whether the model knows its budget

**gpt-oss-120b high, H1, runs 0–4,** started about 08:20 in lane 4, after the low runs.
- Request check on run 2 (`stage2_restate_check_2026-10-29.py`): 55 of 55 requests at the restated length, 0 plain. The header carries `RESTATE_HASH` and config v3.
- First 211 steps: mean 7,319 reasoning tokens, median 8,192.
- Capped at 8,192 on 163 of 211 steps (0.77); the 2026-10-27 smoke gave about 55%.
- Wall bumps: 34 of 163 capped steps (0.21) against 4 of 48 finished (0.08).
- Rewards per step: 0.092 capped against 0.188 finished.
- Pace: 211 steps in about an hour on one H100, for 5 runs at once. Lane 4's 10 high runs would take about 70 h; lanes 5 and 6 each add the same after their low runs.

**Adam's question on the cap widget:** is the model aware of how many thinking tokens it has, and would telling it do anything?
- **It is not told.** No prompt mentions the budget; "stated budget" in the 2026-10-27 decision meant stated in the methods.
- **The cut is bare.** At the cap the thought is cut mid-sentence and closed.
  - Qwen3: `</think>`, a blank line, then "Answer:".
  - gpt-oss: `<|end|><|start|>assistant<|channel|>final<|message|>`, then "Answer:".
- **Qwen3 technical report** (arXiv 2505.09388):
  - §4.3: at a user-set budget, Qwen halts thinking and inserts "Considering the limited time by the user, I have to give the solution based on the thinking directly now." before `</think>`. The ability "is not explicitly trained but emerges naturally" from thinking-mode fusion.
  - §4.7: performance improves "scalable and smooth[ly]" with the budget.
  - We do not use that sentence.
- **gpt-oss** has no published equivalent. Its reasoning effort, low or high, is its trained length control.

## 2026-10-30 (09:33) — Adam: test the soft stop first; job 3865013

**Decision.** Adam chose, through the widget, to test Qwen's soft stop on logged capped steps before deciding the cap. Stage 2 runs on unchanged.

**Test.** `sbatch/diag_soft_stop.{py,sbatch}`, job 3865013, one H100 on gpu_lowp.
- **Sample.** 300 capped steps per model, drawn once into `data/diag/soft_stop_<model>_2026-10-30_plan.json`:
  - Qwen3-8B thinking: 100 per cell, H1, H1+hyp and H3;
  - gpt-oss-120b high: from H1, the only high cell started.
- **Rebuild.** Each request is rebuilt with the runner's `Run` methods; the prompt length must equal the logged one. The thought is re-encoded from its logged text; gpt-oss's harmony header, which vLLM's text drops, is restored. A CPU dry run gave 18 of 18 equal lengths per model.
- **Three readings of the letter:**
  - bare: as the runner closes the thought. This should reproduce the logged read.
  - soft: Qwen's sentence before the close.
  - finish: on 99 and 100 of the steps, the thought continued for up to another 8,192 tokens, then read.
- **Measure.** The probability on letters that bump the wall from the current cell. Reference: the logged wall-bump mass of the steps the model finished itself; Qwen3-8B H3 runs sit at 0.015–0.017.
- **GPUs.** At submission Adam held 7: Stage 2's 6 plus longE_ah08, an A100 on gpu. The test makes 8. Before each step it checks Adam's other running jobs and stops if they hold 8.
- **Output.** `data/diag/soft_stop_<model>_2026-10-30.jsonl`. The summary is in the job log, or from `python sbatch/diag_soft_stop.py <model> --summary`.

## 2026-10-30 (10:21) — Soft stop test: Qwen's sentence changes nothing; more budget fixes Qwen3-8B, not gpt-oss high

**Run.** Job 3865013 completed 09:34–10:17, 0.72 H100-h by sacct, never halted by the GPU guard.
- Output: `data/diag/soft_stop_{qwen3-8b,gpt-oss-120b}_2026-10-30.jsonl`, with `_plan.json` beside each.
- gpt-oss high had 249 capped steps when the job started, so it read 249.

**The rebuild reproduces the logged reads.**

| | Qwen3-8B | gpt-oss high |
|---|---|---|
| Bare-cut top letter = logged | 0.99–1.00 | 0.95 |
| Max probability difference, median | 0.008–0.012 | 0.027 |
| Re-encoded thought = logged length | 1.00 | 0.92 |

**Wall-bump mass of the letter read after the cut,** against the steps the model finished itself in the same runs:

| Cell | Capped steps | Logged | Bare | Soft stop | Finished steps, logged |
|---|---|---|---|---|---|
| Qwen3-8B H1+hyp | 100 | 0.170 | 0.171 | 0.178 | 0.098 |
| Qwen3-8B H1 | 100 | 0.386 | 0.389 | 0.375 | 0.044 |
| Qwen3-8B H3 | 100 | 0.512 | 0.508 | 0.491 | 0.014 |
| gpt-oss high H1 | 249 | 0.232 | 0.229 | 0.213 | 0.080 |

- Soft minus bare, paired: mean −0.008 for Qwen3-8B (sd 0.116, n 300) and −0.016 for gpt-oss (sd 0.115, n 249).
- The soft stop changes the top letter on 12–13% of steps, in no consistent direction.
- **The soft stop does not help.**

**The thought continued for up to 8,192 more tokens,** a subsample of 33 per Qwen cell and 100 for gpt-oss. All are from sessions 1–10, with no window clips.

| Cell | Finished | Extra tokens, median / p90 / max | Wall-bump mass, bare → after finishing | Top letter = the finished thought's, bare / soft |
|---|---|---|---|---|
| Qwen3-8B H1+hyp | 32 of 33 | 994 / 3,108 / 4,648 | 0.160 → 0.005 | 0.64 / 0.58 |
| Qwen3-8B H1 | 32 of 33 | 1,905 / 4,186 / 6,631 | 0.368 → 0.056 | 0.42 / 0.45 |
| Qwen3-8B H3 | 33 of 33 | 2,232 / 4,491 / 5,224 | 0.429 → 0.066 | 0.24 / 0.27 |
| gpt-oss high H1 | 29 of 100 | 4,953 / 7,739 / 8,173 | 0.198 → 0.148 | 0.51 / 0.47 |

- **Qwen3-8B** finishes 97–100% of its capped thoughts within 16,384 in total. Its moves then bump the wall about as rarely as the moves it finished under the cap.
- The letter read at the cut is often not the one it reaches: it matches in 24–64% of steps.
- **gpt-oss high** runs past 16,384 on 71% of its capped steps. Even finished, its moves bump at 0.069, against 0.080 for its own uncapped steps.

**Restart mechanics.**
- `runner.py --thinking_cap` overrides the cap for one job and stamps `-cap<k>` into `config_hash`, and through `generation` into `run_hash`.
- So restarted lanes can write a new folder while every running lane, under the unchanged config v3, still resumes cleanly after preemption.

**Window for Qwen3-8B, row and column.** The transcript grows by about 1.67k tokens per session.
- A 16,384 cap stays whole through session 13–14. The window then shrinks it to about 6k by session 20, and 4.8k in the worst hypothesis-arm case.
- At 8,192 it stays whole to session 19.

## 2026-10-30 (11:47) — Adam: Qwen3-8B thinking restarts at 16,384; gpt-oss high stays at 8,192

**Decisions,** Adam through the widget, after the soft-stop test:
- **Qwen3-8B thinking: 16,384, restart.**
- **gpt-oss-120b high: keep 8,192.** Its effort setting is its length control, and 71% of its capped steps run past 16,384 anyway. It is reported as high effort under an 8,192 budget.
- This ends the same-cap rule of 2026-10-27 for these two models.

**Done at 11:46.**
- Cancelled the 8,192 lanes 1 (3863732) and 3 (3863733).
- Resubmitted the same 12 runs with `launch.py`, unchanged apart from `--thinking_cap 16384 --out data/stage2_cap16k`:
  - lane 1: 3865257, runs 0–1;
  - lane 3: 3865258, runs 2–3.
- Config v3 is untouched. The override stamps `config_hash` ed45ce625ad3-cap16384 and a new `run_hash`, so every other lane still resumes cleanly.
- Stage 2's GPUs are unchanged: 2 lanes out, 2 in.

**The 8,192 runs are kept in `data/stage2`,** as a record of the capped condition:

| Cell | Run 0 | Run 1 | Run 2 | Run 3 |
|---|---|---|---|---|
| H1 | 476 steps, session 7 | 405, s6 | 839, s12 | 774, s11 |
| H1+hyp | 635, s9 | 530, s8 | 1,500, complete | 1,349, s18 |
| H3 | 435, s6 | 422, s6 | 754, s11 | 753, s11 |

**Window.** At 16,384 the budget stays whole through session 13–14. The 40,960 window then shrinks it to about 6k by session 20, logged per step as `window_clip`. Late-session thinking results are read with that in mind.
- 11:58: the restarted lanes run as intended. Both report KV capacity 400,816 tokens, 53,245 projected per run, and all 6 runs at once. All 12 run headers carry `config_hash` ed45ce625ad3-cap16384 and `RESTATE_HASH`. Over the first 64 steps, thinking reaches up to 8,767 tokens and none is capped. The request check on H1 run 2 finds 8 of 8 requests at the restated length.

## 2026-10-30 (12:16) — Adam: why the current cell belongs above every question

Adam: stating the current cell every step "is definitely the right idea". The pilot did it, and an RL agent gets it.
- **The Gemini pilot** (`deprecated/gemini_ABCD/Code/gemini_agent.py`, `step_prompt`) sent a new chat turn every step: "Step k/50 | Last reward | Session total", a 3 x 3 grid with 'O' at the agent's cell, and the question. That grid was its only statement of position.
- **An RL agent** observes its current state every step, as the RNNs' place input does. The mouse knows where it is.
- **For the methods.** Corrected 12:19: the first version said the default prompts left the model to track its position through the history. They did not.
  - Every version states the current cell explicitly every step: the pilot in its grid, the default prompts in the last log line ("... now at P", right above the question), RESTATE in a line of its own.
  - What broke at depth was which statement the model used. It planned from the header's "You are at <start>" (LOG 2026-10-29). Re-plans from the start at depth, default → RESTATE: Qwen3 14B thinking 0.655 → 0.075, Qwen3 8B action-only 0.425 → 0.122, Qwen3 8B thinking 0.284 → 0.014.
  - RESTATE gives the current cell its own line, in the header's phrasing, right above the question, as the pilot's per-turn grid did.
  - Knowing where you are then costs the LLM nothing, as for the mouse and an RL agent. What must be learned is where the rewards are and in what order.
- **The LLM still differs in one way.** It also sees the whole history as text, where an RL agent keeps it in recurrent memory.

## 2026-10-31 (18:54) — Llama 3.3 70B restated cells

- **Job 3863746** ran on 2 x H200 (gpu-sr675-35) from 18:39 to 18:51 UTC: 0.41 H200-h. It wrote all 432 walks of the four cells.
- **Headers:** prompt hash a287dd7a458d (RESTATE), parser v2, config ed45ce625ad3. The deep cells sit at 32,034 tokens.

| Cell, restated | n | Shortest-path rate, 95% CI | Off-format mass or unparsed | Cut at cap |
|---|---|---|---|---|
| action-only, short | 144 | 0.986 [0.951, 0.996] | mass 0.0001 | 0 |
| action-only, deep | 72 | 0.972 [0.904, 0.992] | mass 0.008 | 0 |
| CoT, short | 144 | 0.993 [0.962, 0.999] | 0 unparsed | 0 |
| CoT, deep | 72 | 1.000 [0.949, 1.000] | 0 unparsed | 0 |

- **Both model-modes pass 0.9** with a short context and at depth.
- **No paired test yet.** Llama 3.3 70B has no default cells: its default jobs had never run (LOG 2026-10-29). They now run in lane 2: 3863748 (full Stage 1 v2) started at 18:51, then 3863749 (default deep check).
- **Waiting on them:**
  - `results/stage1_v2.json` and `results/stage1_restate_v2.json`;
  - the format check with Llama 3.3 70B included (`choose_format`);
  - the final figures: fig_spatial, fig_spatial_scaling, fig_deep_check, fig_restate.

## 2026-10-31 (19:10) — Stage 2 QC: gpt-oss high is cut at 8,192 on almost every move

Read-only: `data/diag/stage2_capped_2026-10-31.py`, `analysis.report`, `stage2_behaviour_2026-10-30.py`. Outputs are in `data/diag/*2026-10-31_1853*`.

**Progress at 18:53:**

| Cell | Runs | Steps per run, of 1,500 | Steps per hour, last 6 h |
|---|---|---|---|
| Qwen3-8B action-only and CoT | H1 10 + 10 complete (3863729 done); H1+hyp at 1,491–1,500 mean; H3 queued (3863731) | | |
| gpt-oss low | 30 of 30 complete | 1,500 | |
| gpt-oss high H1 | 5 of 10 started | 1,270–1,294 | 159 |
| gpt-oss high H1+hyp | 5 of 10 started | 1,500, 1,489, 1,454, 1,417, 6 | 185 |
| gpt-oss high H3 | 5 of 10 started | 1,055–1,114 | 167 |
| Qwen3-8B thinking, cap 16,384, H1 | 4 of 4 | 828–1,089 | 105 |
| Qwen3-8B thinking, cap 16,384, H1+hyp | 4 of 4 complete | 1,500 | |
| Qwen3-8B thinking, cap 16,384, H3 | 4 of 4 | 708–872 | 99 |

**Moves cut at the cap against moves that finished:**

| Cell | Steps | Share cut | Wall bumps per step, cut / finished | Rewards per step, cut / finished | Rule reports cut |
|---|---|---|---|---|---|
| gpt-oss high H1 | 6,417 | 0.99 | 0.43 / 0.05 | 0.031 / 0.126 | 84 of 84 |
| gpt-oss high H1+hyp | 5,848 | 0.99 | 0.56 / 0.10 | 0.020 / 0.121 | 0.80 of 76 |
| gpt-oss high H3 | 5,353 | 0.91 | 0.39 / 0.01 | 0.063 / 0.549 | 0.59 of 70 |
| Qwen3-8B thinking 16k H1 | 3,716 | 0.03 | 0.35 / 0.05 | 0.024 / 0.025 | 0.02 of 48 |
| Qwen3-8B thinking 16k H1+hyp | 6,000 | 0.01 | 0.27 / 0.06 | 0.061 / 0.040 | 0 of 80 |
| Qwen3-8B thinking 16k H3 | 3,096 | 0.08 | 0.34 / 0.02 | 0.065 / 0.065 | 0 of 39 |

- **gpt-oss high:** the share cut rises from 0.97 in sessions 1–5 to 1.00 from session 6 on, in H1 and H1+hyp. In H3 it is 0.75 in sessions 1–5, which earn 16.1 rewards per session, then 0.99, at 3.6–4.0.
- When Adam kept 8,192 for gpt-oss high (LOG 2026-10-30 11:47), the cut share was 0.77 (H1 runs 0–4, early sessions) and the bump mass on cut steps was 0.23. It is now 0.99, and cut moves bump at 0.39–0.56.
- So Stage 2's gpt-oss high cells measure the answer forced after an unfinished thought, on nearly every move and on 59–100% of rule reports.
- **Qwen3-8B thinking at 16,384** is cut on 1–8% of steps, against 59–74% at 8,192 (H1 and H3, `data/stage2`). Its cut moves are as bad as gpt-oss's, but rare.

**Rewards per session.** A random walk on runs 0–9's tasks earns 4.57.

| Cell | H1 | H1+hyp | H3 |
|---|---|---|---|
| gpt-oss low | 4.2 | 4.0 | 8.7 |
| gpt-oss high | 2.4 | 1.6 | 8.3 |
| Qwen3-8B action-only | 0.3 | 0.2 | queued |
| Qwen3-8B CoT | 1.8 | 1.1 | queued |
| Qwen3-8B thinking, 16k | 1.7 | 3.0 | 4.7 |

- Qwen3-8B thinking at 16k, H1+hyp, rises from 2.3 rewards per session in sessions 1–5 to 3.3 in 16–20, n = 1,500 steps per block. It is the only rising cell.

**Cache hit.**
- gpt-oss high is under the 0.95 alarm: 0.69–0.70 per run in H1 and 0.76–0.77 in H3. H1+hyp is at 0.96, and every other cell is at 0.97 or above.
- The low hit is the same across runs, so preemption doesn't explain it. It is probably KV pressure from 8k-token thoughts evicting the tails of idle prefixes.
- It costs prefill time, not results.

**Cost of the rest of gpt-oss high.** H1 has 8,570 steps left, H1+hyp 9,134 and H3 9,631. That is 54, 49 and 58 h on one H100 each: about 160 H100-h.

## 2026-11-02 (09:11) — gpt-oss high stopped (Adam); Llama 3.3 70B default jobs failed and resubmitted

**Adam: finish gpt-oss high runs 0–4, then stop.** His answer came after runs 0–4 had finished in all three cells (all at 1,500 steps), and runs 5–9 had started in the freed slots. So lanes 4–6 (3863734, 3863735, 3863736) were cancelled at 09:07. The partial runs stay in `data/stage2` and would resume by replay.

| Cell | Complete runs | Partial runs, steps of 1,500 |
|---|---|---|
| gpt-oss high H1 | 0–4 | 5–9: 1,154–1,210 |
| gpt-oss high H1+hyp | 0–7 | 8: 562, 9: 555 |
| gpt-oss high H3 | 0–4 | 5–9: 672–755 |

- Finishing them would cost about 45 H100-h.
- Analyses of Stage 2's gpt-oss high read runs 0–4 in every cell, so the cells are balanced. Runs 5–7 of H1+hyp are kept, but are not read.
- Whether gpt-oss high comes back in Stage 3, for example at medium effort, is settled at the gate.

**Qwen3-8B thinking at 16,384 is complete:** 12 of 12 runs; lanes 1 and 3 ended on 2026-11-01 at 20:24 and 21:05. Qwen3-8B action-only is complete in all three cells. CoT H3 (lane 0, 3863731) is running, with runs 0–3 at 954–1,074 steps.

**Llama 3.3 70B's default jobs failed on 2026-11-01.**
- 3863748 was preempted 3 times. Its first attempt, on 2026-10-31 from 18:51 to 18:58, wrote 18 of the 24 cells.
- Its fourth attempt, at 07:06, and 3863749 at 07:37 both failed at engine start on gpu-sr675-35: "CUDA-capable device(s) is/are busy or unavailable", then an NCCL error.
- Resubmitted unchanged as 3896031 (full Stage 1 v2) and 3896032 (deep check). Resume skips written keys.
- Adam chose to resubmit now, although with his other project's 8 A100 jobs he holds 11 GPUs for about an hour.

## 2026-11-02 (14:46) — Stage 2 preliminary figures that need no judge; belief-consistency fix

**Adam chose** (widget): rewards across sessions, say vs do without the judge, the thinking budget, and recall vs context. For the zero-shot figure: the verbal test plus an eligibility count. The mouse work's behavioural test waits for agents that complete 3 laps.

**Scorer fix.**
- `score.belief_consistency` counted a prediction of the cell the agent stands on as consistent: it is met at distance 0 whatever the agent does next. Qwen3-8B action-only H1 made 58 of its 70 predictions this way, which showed as 1.00.
- Such rows now carry `here: True` and `consistent: None`.
- New test: `tests/test_analysis.py::test_belief_consistency_leaves_out_the_cell_just_rewarded`. 23 tests pass in `test_analysis`, `test_score` and `test_style`.
- Backups of the old files are in the session scratchpad.

**Frozen:** `results/stage2_preliminary_2026-11-02.json`, from the new `src/abcdbench/analysis/stage2.py`.
- **What it holds:** per cell, run and complete session, the rewards, verbal row, belief rows, recall row, and moves cut with the wall bumps on cut and finished moves.
- **Which runs:** gpt-oss high runs 0–4; Qwen3-8B thinking at 16,384, plus the 8,192 runs for the budget figure. Qwen3-8B CoT H3 is partial: 4 of 10 runs, up to session 15.
- **Reference agents on runs 0–9's tasks:** random walk 4.57, rule-knower 33.6, oracle 38.85 rewards per session.

**Eligibility.** Sessions with trial 1 complete and its three predictions made (the verbal test), and with 3 completed laps (the behavioural test), of all complete sessions:

| Cell | Qwen3-8B action-only | Qwen3-8B CoT | Qwen3-8B thinking | gpt-oss low | gpt-oss high |
|---|---|---|---|---|---|
| H1 | 0 · 0 of 200 | 23 · 2 of 200 | 11 · 1 of 80 | 112 · 1 of 200 | 23 · 1 of 100 |
| H1+hyp | 0 · 0 of 200 | 11 · 0 of 200 | 31 · 1 of 80 | 99 · 3 of 200 | 11 · 0 of 100 |
| H3 | 1 · 0 of 200 | 17 · 0 of 56 | 29 · 7 of 80 | 99 · 60 of 200 | 50 · 16 of 100 |

**Figures** (`figures/preliminary/2026-11-02_*`, scripts `plotting/fig_{rewards,say_do,verbal_zero_shot,budget,recall}.py`, shared pieces in `plotting/prelim.py`):

| Figure | Title | Key numbers |
|---|---|---|
| stage2_rewards_v1 | Told only that a rule exists, no model-mode collects more rewards than a random walk | H1 and H1+hyp: 0.2–4.2 rewards per session against 4.57. H3: gpt-oss low 8.7, gpt-oss high 6.7 (about 32 in session 1, then down to about 5 by session 5, as the cap starts cutting every move), Qwen3-8B thinking 4.4. |
| stage2_say_do_v2 | Only gpt-oss told the rule walks to right predictions more than to wrong ones | Reached by a shortest path, right vs wrong: gpt-oss low H3 0.71 vs 0.36 (n 1,062 / 328, Fisher p 9e-29); gpt-oss high H3 0.81 vs 0.43 (342 / 28, p 2e-5). Qwen3-8B thinking H1 goes the other way, 0.43 vs 0.67 (21 / 113, p 0.047). |
| stage2_verbal_zero_shot_v2 | Told the rule, models say A after D on 52-76% of first trials; otherwise at most 13% | H3, P(A after D) against P(A after B or C): CoT 0.53 vs 0.24; thinking 0.76 vs 0.07; gpt-oss low 0.74 vs 0.05 (Wilcoxon over 10 runs, p 0.002); gpt-oss high 0.52 vs 0.00 (5 runs, p 0.062, the smallest p 5 runs allow). |
| stage2_budget_v3 | gpt-oss high is cut at 8,192 on 97% of moves; cut moves hit walls 19 times as often | Qwen3-8B at 16,384 is cut on 1–8% of moves until session 14, then on up to 0.73 by session 20. In sessions 15–20, 95–96% of those cut moves stopped below 16,384 tokens (median about 10k): this is the window shrinking the budget, not longer thoughts. |
| stage2_recall_v2 | Without thinking, Qwen3 8B loses the session's first reward as the context grows | Overall: action-only 0.41 (n 171), CoT 0.55 (294), thinking 0.92 (192), gpt-oss low 0.97 (538), high 0.95 (237). Action-only falls from 0.88 under 5k tokens to about 0.22 at 15–25k. |

- Superseded, kept: say_do, verbal_zero_shot and recall v1, and budget v1–v2. Their titles ran past the 7.2 in width, or, in budget v1, the column titles overlapped.
- **Recall failures in Qwen3-8B, rewarded sessions:**

  | Answer | Action-only | CoT |
  |---|---|---|
  | A, correct | 70 | 162 |
  | Last cell | 35 | 15 |
  | Start cell | 10 | 19 |
  | Another cell | 33 | 45 |
  | 'unknown' | 6 | 6 |
  | Unparsed | 17 | 48 |

  Unparsed answers count as wrong. Over all sessions, only 9 of 46 unparsed action-only answers and 7 of 74 unparsed CoT answers were cut by the 64-token answer cap.
- **Still waiting on the judge and Adam's 100 hand labels:** figure 1 (latency), figure 6a (aligned to the first correct report), figure 7 (taxonomy).

## 2026-11-04 (14:24) — Stage 1 final; Stage 2 refreshed; two progress pages; compute paused

**Adam (3 Nov):** no new GPU jobs for a while, since his fair share is 0.0015. Bring the figures up to date, apart from the running job, and make progress pages with figures and schematics: one full record for him, one for Tim and the lab. Only lane 0 (3863731, Qwen3 8B CoT H3) still runs.

**Stage 1, final.** Llama 3.3 70B's default jobs 3896031 and 3896032 finished on 3 Nov.
- Tables: `results/stage1_v2.json` (448 cells, nothing missing from v2) and `results/stage1_restate_v2.json` (68 cells).
- Format, re-run with Llama 3.3 70B voting: row and column 0.677, named cell 0.652, cell number 0.503, ASCII grid 0.488. **Unchanged: row and column.**
- Gate: **15 of 34** pass. These are the 13 of 10-30 plus Llama 3.3 70B action-only (0.972) and CoT (0.993).
- Paired RESTATE tables for all 34 (`data/diag/restate_gate_2026-11-03.txt`):

| Model-modes, of 34 | Default | RESTATE |
|---|---|---|
| Pass the gate | 15 | 15 |
| Pass at depth | 6 | 12 |
| Pass both | 6 | 11 |

- Llama 3.3 70B passes at depth even with the default prompts: action-only 0.958 → 0.972, CoT 0.986 → 1.000.
- McNemar tests: 17 of 68 cells change at p < 0.05 uncorrected, 16 in RESTATE's favour (unchanged).
- Figures in `figures/`: 2026-11-04_spatial_test_v1, spatial_scaling_v2, deep_check_v1, restate_v1. Each was inspected.
- **spatial_scaling v1** had the Gemma 3 and Llama 3.x end labels colliding at the ceiling. `end_labels` now sets two nearby ceiling labels to either side of their points, which gives v2. v1 is kept.
- The 3 Nov render call was cut off by a session disconnect and produced nothing. The figures were rendered on 4 Nov.

**Stage 2, re-frozen** to `results/stage2_preliminary_2026-11-03.json`. CoT H3 has runs 0–3 complete, 89 sessions, 3.31 rewards per session. The five figures were re-rendered as `figures/preliminary/2026-11-03_stage2_*_v1`.

**Compute to 3 Nov 16:20, from `sacct --duplicates` with preempted attempts:**

| Stage | GPU-h |
|---|---|
| Smoke | 11.3 |
| Stage 1 spatial test | 61.0 |
| Deep check | 6.3 |
| RESTATE | 4.3 |
| Stage 2 runs | 470.0 |
| Diagnostics and checks | 1.5 |
| **Total** | **554.4** |

- Stage 2 by lane: gpt-oss 217.2, Qwen3 8B action-only and CoT 116.3, thinking at 16,384 106.5, thinking at 8,192 30.0.
- `analysis.ledger` counts last attempts only, giving 378.8.

**Progress pages.**
- Sources in `docs/progress/2026-11-04/`: `parts/` and `build.py`, which assembles `lab.html` and `record.html` and never overwrites.
- Schematics as inline SVG: the task, the prompt anatomy, the thinking cap and window, and the timeline. The Stage 2 design grid is a table.
- Facts come from a LOG extraction by an agent, spot-checked at L488, 1090, 1145, 1310, 1553 and 1638, and from the frozen results and sacct.
- Lab page: https://claude.ai/artifact/28xPXXoSCPzXFw91nVaR8Z
- Record page: https://claude.ai/artifact/S8WRdnxcKCEqnCtQt2vbhJ
- Both are private until shared.
- The 3 Nov drafts lived in the session scratchpad under /tmp and were lost in the disconnect. Drafts now go in the repo.

## 2026-11-04 (14:39) — Record page v2: model size, depth, caps and wall bumps, behaviour, cost

**Adam:** add the model-size results and the effect of the caps on wall-bump moves to the record page, and anything else we know that it leaves out. Record page version 2, same URL, source `docs/progress/2026-11-04/record_v2.html`.

**New sections:**
- **Size:** a table of every Stage 1 measure for all 34 model-modes, generated from the results JSONs into `parts/size_table.html`, with notes.
- **Depth:** the re-plan-from-start tables (L1180, L1280).
- **Caps and bumps:** per-cell bumps on cut and finished moves; the soft-stop and continuation tables (L1586–1624); a new paired cap comparison.
- **Behaviour:** action-only perseveration, the echo, the hypothesis arm, gpt-oss low against a rule-knower.
- **Cost per run.**

**New from the frozen JSON (`results/stage2_preliminary_2026-11-03.json`):**

Qwen3 8B thinking, runs 0–3, on sessions completed under both caps:

| Cell | Paired sessions | Cut, 8,192 → 16,384 | Wall bumps per move | Rewards per session | Wilcoxon p, session-paired |
|---|---|---|---|---|---|
| H1 | 32 | 0.59 → 0.02 | 0.253 → 0.035 | 2.28 → 1.72 | 0.45 |
| H1+hyp | 52 | 0.09 → 0.01 | 0.120 → 0.060 | 1.60 → 2.90 | 0.0017 |
| H3 | 30 | 0.74 → 0.07 | 0.417 → 0.045 | 2.63 → 4.97 | 0.0041 |

- **Sessions are not independent within a run.** With 4 runs, a test across runs cannot reach 0.05.
- **CoT cap.** Qwen3 8B CoT hits its 2,048 cap on 20% of H3 moves (0.196), against 0.04 at H1 and 0.005 at H1+hyp. Cut CoT moves bump at 0.37 against 0.165.
- **Action-only letters.** Qwen3 8B action-only moves E on 0.872 of all moves (N 0.095), over all three cells.
- **Told loop by size.** Only gpt-oss (1.000 high, 0.944 low) and Qwen3 14B thinking (0.928) reach 0.9. Qwen3 8B: thinking 0.897, CoT 0.519, action-only 0.226.
- **Cost arithmetic for the gate.** Qwen3 8B thinking at 16,384 costs 8.9 H100-h per run (106.5 H100-h over 12 runs). The plan's 1,280 thinking runs at that rate come to about 11,000 H100-h, against 1,600 A100-h planned for the whole sweep.

**`build.py`** now takes page names. Without them it builds both: this run also wrote `lab_v2.html`, identical to `lab.html`, which is kept.
- 15:25: new figure `plotting/fig_size_forms.py`, written to `figures/2026-11-04_size_forms_v1`.
  - Layout: rows are the written route, step by step, the told loop, and depth (default hollow and dashed, restated filled); columns are the three modes; parameters on a log axis.
  - Added to the record page above the size table, as version 3 at the same URL (`record_v3.html`).
  - The preview render is kept in `docs/progress/2026-11-04/preview/`.

## 2026-11-05 (13:50) — Lane 0 cancelled by Adam (cluster usage)

**3863731 (`abcd_lane0`, Qwen3 8B CoT H3)** was cancelled by Adam at 09:07 UTC because of cluster usage. It had restarted at 08:38 after a preemption.
- CoT H3 stops partial: runs 0–3 complete; run 4 at 1,495 of 1,500 steps; runs 5–7 at 1,222, 1,168 and 1,086; runs 8–9 not started.
- Resubmitting the same lane would resume by replay.
- ABCDbench has no jobs queued or running. The progress pages still say lane 0 is running.

## 2026-11-05 (19:23) — Stage 2 re-frozen after the cancellation; pages updated; lane 0 resubmission blocked

**Adam: "we can continue, including the cancelled cluster job".** I read this as: resubmit lane 0 unchanged. The command below is the original submit line, from `sacct -P -o SubmitLine`. The Claude Code auto-mode classifier refused to submit it ("Interfere With Workloads"), so it has not been submitted. Adam can run it himself:

    sbatch --parsable -J abcd_lane0 --dependency=singleton -p gpu_lowp --requeue --gres=gpu:l40s:1 --cpus-per-task=4 --mem=64G --time=10-00:00:00 --exclude=enc1-node3 -o sbatch/slurm_outputs/%x-%j.out --open-mode=append --wrap '. sbatch/env.sh && python -m abcdbench.runner --model qwen3-8b --modes action,cot --cells H3 --runs 0-9 --fmt rowcol --out data/stage2'

- Fair share is 0.0019. Adam's other-project jobs (longA/longB, swap_pfc, vt_*) are separate and still queued.
- Action-only H3 is complete, so the job replays it and moves on to CoT runs 4–9.

**Re-freeze.** `results/stage2_preliminary_2026-11-05.json`, from `analysis/stage2.py` on `data/stage2` and `data/stage2_cap16k`.
- `data/diag/stage2_refreeze_compare_2026-11-05.py` compares it cell by cell with the 3 Nov freeze; its output is beside it (`.txt`). Only Qwen3 8B CoT H3 changed.

| Qwen3 8B CoT H3 | 3 Nov | 5 Nov |
|---|---|---|
| Complete sessions | 89 | 144 (runs 0–3 complete; runs 4–7 stopped after 19, 16, 15, 14) |
| Rewards per session | 3.31 | 3.37 |
| Verbal: n, DA vs mean(CA, BA), DB/DC | 19, 0.58 vs 0.24, 0.08 | 35, 0.57 vs 0.26, 0.10 |
| Verbal Wilcoxon across runs | p = 0.094, 6 runs | p = 0.031, 8 runs (4 partial) |
| 3-lap eligible sessions | 1 | 2 |
| Prediction accuracy (n) | 0.25 (231) | 0.24 (394) |
| Right vs wrong reached by shortest path | 0.36 vs 0.32 (58/150), p = 0.62 | 0.37 vs 0.32 (94/257), p = 0.37 |
| Recall on rewarded sessions | 51/70 | 82/114 |
| Moves; cut by the 2,048 cap | 6,675; 0.196 | 10,800; 0.168 |
| Bumps per move, cut vs finished | 0.37 vs 0.165 (2.2×) | 0.365 vs 0.158 (2.3×) |

- CoT recall pooled over hints: 0.56 (178/317) → 0.58 (209/361).
- **Second cell with p < 0.05 across runs.** CoT H3's verbal test is now the second such cell, after gpt-oss low H3 (p = 0.002). Its 8 runs include the 4 partial ones.

**Figures.** `figures/preliminary/2026-11-05_stage2_*_v1` and then `_v2`. Two defects were found on inspection and fixed for v2:
- **`fig_budget`:** the top-panel titles "H1 + past hypotheses" and "H3, rule told" ran together. This was already in the 3 Nov figure. The panels now use the short titles in `PANEL_TITLE`.
- **`prelim.runs_note`:** it said "8 of 10 runs started, up to session 20", which reads as if every run reached session 20. It now says "4 of 10 runs complete and 4 stopped after 14-19 sessions".

`tests/test_style.py` and `tests/test_analysis.py` pass (11).

**Compute.** Lane 0 (3863729–31) totals 155.4 GPU-h, against 116.3 at 3 Nov 16:20. No other ABCDbench GPU job ran since then.
- Stage 2 runs: 509.2 GPU-h.
- Total since 26 Oct: 593.6 GPU-h, preempted attempts included.
- `analysis.ledger` (last attempts only): 310.1.

**Pages.** Sources are copied to `docs/progress/2026-11-05/`; the 4 Nov sources are kept. Both pages were rebuilt and republished at the same links:
- lab: version 2;
- record: version 4.

Changes:
- lane 0 is shown as cancelled with partial runs, in the state table, the Stage 2 grid, the timeline (extended to 5 Nov), the jobs table and a new decisions row;
- the CoT H3 numbers above;
- compute: 594 total, Stage 2 510 including the soft-stop diagnostic, and lane 0 at 155.4 and about 2.7 GPU-h per run;
- B-or-C controls: "at most 26%" (was 24%);
- "clearly more often" for say-vs-do, where only gpt-oss passes Fisher's test;
- the lab page's eligibility sentence corrected: H1 cells have 0–3 eligible sessions, not none;
- a new defects row and a "Lane 0" open question.

The timeline SVG was not rendered locally because there is no SVG renderer on the node.

## 2026-11-05 (21:15) — Lane 0 resubmitted (3979923) after Adam's 3975499 failed on its working directory

- **3975499** (Adam, submitted 19:31 UTC) failed after 1 s with exit code 2. It was submitted from `/ceph/behrens/adam_harris`, so the wrap's `. sbatch/env.sh` did not resolve: `.: cannot open sbatch/env.sh: No such file`. Python never started; `data/stage2` is untouched. Slurm wrote its 93-byte log to a new folder, `/ceph/behrens/adam_harris/sbatch/slurm_outputs/abcd_lane0-3975499.out`, left in place.
- **3979923** submitted 21:15 UTC: the same command plus `--chdir=/ceph/behrens/adam_harris/Taskspace_abstraction_LLM/ABCDbench`, so it no longer depends on where `sbatch` is called. Pending (Priority); fair share 0.0015. It resumes Qwen3 8B CoT H3 runs 4–7 from their attempt logs and then starts runs 8–9; the complete runs (action-only H3, CoT H3 runs 0–3) replay from their logs with no new steps.
- Any future submit line in this repo should carry `--chdir`.

## 2026-11-08 (15:15) — Stage 2 complete: lane 0 finished; re-frozen; CoT H3 verbal test no longer p < 0.05; label sheet drawn; pages updated

**Lane 0 finished.** 3979923 ran three attempts on gpu_lowp (L40S): 5 Nov 21:22–6 Nov 13:41 (16.32 h, preempted), 6 Nov 14:00–16:56 (2.94 h, preempted), 6 Nov 17:23–18:58 (1.57 h, completed), 20.84 GPU-h in all. Qwen3 8B CoT H3 runs 0–9 all have 20 sessions. Nothing in its log beyond the preemption notices.

**Re-freeze.** `results/stage2_preliminary_2026-11-08.json` (`analysis/stage2.py` on `data/stage2` and `data/stage2_cap16k`; log `data/diag/stage2_freeze_2026-11-08.log`). Every cell is complete except the superseded 8,192-cap Qwen thinking cells, which only the budget figure reads. `data/diag/stage2_refreeze_compare_2026-11-05.py` against the 5 Nov freeze (`data/diag/stage2_refreeze_compare_2026-11-08.txt`): only Qwen3 8B CoT H3 changed.

| Qwen3 8B CoT H3 | 5 Nov | 8 Nov |
|---|---|---|
| Complete sessions | 144 (4 runs complete, 4 partial) | 200 (10 runs) |
| Rewards per session | 3.37 | 3.33 (667/200) |
| Verbal: n, DA vs mean(CA, BA), DB/DC | 35, 0.57 vs 0.26, 0.10 | 50, 0.50 vs 0.23, 0.12 |
| Verbal Wilcoxon across runs | p = 0.031, 8 runs | **p = 0.0625, 10 runs** |
| Prediction accuracy (n) | 0.24 (394) | 0.21 (538) |
| Right vs wrong reached by shortest path | 0.37 vs 0.32 (94/257), p = 0.37 | 0.37 vs 0.31 (115/369), p = 0.26 |
| Recall on rewarded sessions | 82/114 | 112/163 |
| Moves; cut by the 2,048 cap | 10,800; 0.168 | 15,000; 0.167 |
| Bumps per move, cut vs finished | 0.365 vs 0.158 | 0.374 vs 0.165 (2.3×) |

- **The verbal result for CoT H3 weakened.** Per run (`data/diag/cot_h3_verbal_by_run_2026-11-08.py`, output `.txt` beside it): 8 of 10 runs have DA above mean(CA, BA); runs 1 and 9 go the other way (-0.25 each), with 2 sessions each. W = 9, p = 0.0625. Only gpt-oss low H3 (p = 0.002) passes 0.05 across runs now. The pages said CoT H3 was the second such cell; corrected.
- CoT recall pooled over hints: 0.58 (239/410). H3 premature-return maximum is now 0.23 (CoT), so "at most 26%" becomes "at most 23%", and the H3 DA range is 50–76%.

**Figures.** `figures/preliminary/2026-11-08_stage2_{rewards,say_do,verbal_zero_shot,budget,recall}_v1`, from the 8 Nov JSON with no code change. All five inspected: no collisions, the partial-run note is gone, the verbal title reads 50–76%.

**Compute.** 3975499 (Adam's resubmit) ran 1 s. Lane 0 total 176.2 GPU-h. Stage 2 runs 530.0 GPU-h over 42 attempts; total since 26 Oct 614.4 over 173 attempts. `analysis.ledger` (last attempts only): 311.6. Fair share 0.25.

**Label sheet.** `data/judge/labels_v1.csv` with `labels_v1_keys.json`, drawn by `data/diag/label_sheet_2026-11-08.py` (output `.txt` beside it), which calls `labels.sample` (seed 0) and `labels.write_sheet` unchanged but leaves out:
- the 8,192-cap Qwen thinking cells in `data/stage2`: their cell names equal the 16,384 cells', so the keys could not tell them apart;
- gpt-oss high H1 + hypotheses runs 5–7, which finished but are not read.

2,340 reports, 1,888 distinct texts, 15 cells. The 100 drawn: 5–8 per cell, by session quarter 27/21/26/26.

**Pages.** Sources copied to `docs/progress/2026-11-08/` (the 4 and 5 Nov sources kept). Because the copy carried the 5 Nov builds, the 8 Nov builds are `lab_v2/record_v2.html` and, after a timeline label fix, `lab_v3/record_v3.html`, which are published: lab version 3, record version 5, same links.
- Grid: CoT H3 "10 runs"; Qwen action/CoT 176 GPU-h; caption says cancelled, resumed, finished 6 Nov.
- Timeline: extended to 6 Nov (viewBox 950); Stage 2 bar to 6 Nov 18:58; "lane 0 cancelled" moved from x 809 to 823 (09:07; it sat about 5.5 h early); new "lane 0 resumed" tick at 5 Nov 19:31; 531 GPU-h; title "Eleven days from plan to a complete preliminary slice". Rendered with ImageMagick from a styled copy in the scratchpad; the centred "lane 0 resumed" label crossed the cancelled tick in v2 and is left-anchored in v3.
- Lab and record: the CoT H3 numbers above, the significance sentences, 530/614 GPU-h, state, jobs, decisions (5 Nov 19:31 resubmit), defects (3975499's working directory; the timeline mark), open questions (label sheet drawn; CoT H3's verbal effect at p = 0.0625 replaces the "Lane 0" bullet), files, footers.

## 2026-11-08 (15:23) — Pages: El-Gaby lab in the byline; first person

Adam asked for "El-Gaby lab" beside "Behrens lab" and "me" in place of "Adam". Lab byline now "Adam Harris · Behrens lab · El-Gaby lab"; lab "ready for me to label by hand"; record "cancelled by me", "my 100 hand labels". Builds `docs/progress/2026-11-08/lab_v4.html` and `record_v4.html`, published as lab version 4 and record version 5→6, same links.

## 2026-11-08 (15:34) — Lab page: intro line

Adam's tongue-in-cheek opener, lightly edited ("privileged", "already", "So we gave…"), now opens the lab page lede: "In the El-Gaby and Behrens labs, we are in the privileged position of already having the true measure of general intelligence: performance on the ABCD task." Record page unchanged. Build `docs/progress/2026-11-08/lab_v5.html`, lab version 5.

## 2026-11-08 (15:35) — Lab page lede in first person singular

Adam: "I" instead of "we". The lede's three uses ("we are", "So we gave", "We ask") are now "I am", "So I gave", "I ask"; no other "we/our" on the lab page. Build `docs/progress/2026-11-08/lab_v6.html`, lab version 6.

## 2026-11-08 (15:36) — Lab lede: "we" for the labs, "I" for actions

Adam: "we" in the El-Gaby and Behrens labs sentence, "I" for actions. "I am in the privileged position" back to "we are"; "So I gave" and "I ask" stay. Build `lab_v7.html`, lab version 7.

## 2026-11-09 (11:17) — Uninterrupted thinking: decision, code, two diagnostic jobs

**Why.** Every thinking cell so far ran under a per-move cap, and a move read after a thought cut at the cap bumps a wall at 0.34–0.56, against 0.01–0.10 for moves the model finished itself (2026-10-31). Adam: "we're eventually going to have to run a version with uninterrupted thinking." A scan of every Stage 2 thinking cell (`data/diag/thinking_cut_by_block_2026-11-09.py`, output `.txt` beside it, sessions in blocks of 5):

| Cell | Moves cut, s1–5 → s16–20 | Window shrank the budget, s16–20 | Rule reports cut | Predictions cut |
|---|---|---|---|---|
| gpt-oss high H1, cap 8,192, runs 0–4 | 0.968 → 0.996 | 0 | 1.00 in every block | 0.86 → 1.00 |
| gpt-oss high H1+hyp | 0.963 → 0.997 | 0 | 0.80–0.88 | 0.90 → 1.00 |
| gpt-oss high H3 | 0.752 → 0.996 | 0 | 0.44–0.80 | 0.30 → 0.98 |
| Qwen3-8B thinking H1, cap 16,384 | 0.010 → **0.391** | 1.000 (4,689 tokens removed on average) | 0 → 0.20 | 0 → 0.11 |
| Qwen3-8B thinking H1+hyp | 0.011 → 0.007 | 1.000 | 0 | 0.02 |
| Qwen3-8B thinking H3 | 0.061 → **0.269** | 1.000 | 0 | 0.04 → 0.13 |
| gpt-oss low, cap 8,192 | 0 (mean 0.5–0.9k tokens) | 0 | 0 | 0 |

- gpt-oss high's Stage 2 cells measure answers forced after an unfinished thought, on moves and on both probes that carry "say".
- Qwen3-8B at 16,384 is near-natural until about session 15. From session 16 the 40,960 window leaves about 8–12k for thinking (prompts 29–30k), and H1/H3 moves are cut 27–39% of the time: late, where learning should show.

**Decisions** (Adam, through the widget):

| Question | Decision |
|---|---|
| Which models | Both gpt-oss high and Qwen3-8B thinking, H1, H1+hyp and H3, paired with the capped runs on the same tasks |
| Qwen's window | YaRN ×4 (131,072, the `yarn_factor` already in `models.yaml`), after a navigation check |
| Start | Measure gpt-oss high's natural length first; runs per cell are chosen from a cost table |

"Uninterrupted" = no thinking cap on moves or probes, and a 131,072 window for both models. A thought that still reaches the window is logged as cut (`truncated`) and reported.

**Code.**
- `backend.capped`: a cap of None is the room left in the window; no `window_clip` is written. Probes go through `think()`, so they are uncapped too.
- `runner.py`: the overrides moved into `overrides(a, cfg)`. `--uncapped` (thinking_cap None, `-uncapped` in `config_hash`; requires `--max_active`, because there is no cap to project a run's KV from) and `--yarn` (adds `--fmt` to the model's `yarn_formats` for the job, so the backend's rope and `Run.run_hash` both see it; `-yarn` in `config_hash`).
- `spatial.py --yarn` takes `--forms closed,deep,told`, written as `<form>-yarn`, one repeat of each pair; `analysis/stage1.base()` scores them as their base form. Default `--forms` with `--yarn` still means the short closed loop only.
- Tests: `test_uncapped_and_yarn_overrides`, `test_uncapped_thinking_gets_the_room_and_is_cut_only_at_the_window`, `test_yarn_forms_run_their_base_form_once_and_are_keyed_apart`. `tests/test_runner.py`, `test_backend_rules.py`, `test_backend_static.py`, `test_spatial.py`, `test_launch.py`, `test_stage1.py`: 38 passed.

**Diagnostic** `sbatch/diag_natural_length.py`. It rebuilds logged requests exactly (Run methods, `prompt_len` asserted, as `diag_soft_stop.py`) and answers them again through the runner's own `backend.act` / `backend.ask`, with no cap at max_model_len 131,072. Each call thinks fresh from the prompt, seeded. Logged per call: thought length, finished or window hit, seconds, the move's wall-bump mass and top letter against the logged forced read, or the rule report against the logged one. The sample is drawn among all moves or reports (cut or not), per stratum = cell × block of 5 sessions, kept in `_plan.json`; strata start interleaved, so a halt leaves them even. CPU check before submission (tokenizers only): all 240 planned requests rebuild to their logged lengths (max 33,570 tokens).

**Jobs**, gpu_lowp, 1 H100 each. Adam's other project holds 6 A100s, so 8 in all.

| Job | What | Sample | Estimate |
|---|---|---|---|
| 3991996 `abcd_natlen_gptoss` | gpt-oss high natural length | runs 0–4, 3 cells × 4 blocks × 12 moves + 3 rule reports = 180 calls, 4 in flight | 4–8 H100-h at 25k tokens per call; about 10 h at 60k |
| 3991997 `abcd_yarn_qwen` | (1) Qwen3-8B thinking navigation with YaRN ×4, row/column, restated: closed, deep, told → `data/spatial_yarn_2026-11-09`; (2) natural length on 60 late moves (s16–20, cap16k H1 and H3, runs 0–3), 6 in flight | | 3–5 H100-h |

**Pass rule for YaRN, fixed now:** YaRN closed and deep both ≥ 0.9 (the Stage 1 gate). Without YaRN: 1.000 (n 144) and 0.986 (n 72, depth 33,360); told loop 0.897 (20 loops), reported beside. If it fails, back to Adam: YaRN ×2, or accept late clips.

**Next.** From the two outputs: a cost table per model at 5 or 10 runs per cell (natural length per block, calls per run, measured tokens/s, H100-h, wall per run against the 10-day limit, share reaching 131k). Adam picks runs per cell; then `launch.py runs … --args "--uncapped --max_model_len 131072 --max_active <k> --out data/stage2_uncapped"` (Qwen with `--yarn`), after a 1-session smoke of each config.

## 2026-11-09 (11:42) — YaRN never reached vLLM's length check; fixed; Qwen job resubmitted as 3992057

- **3991997 failed at engine start:** "User-specified max_model_len (98304) is greater than the derived max_model_len (max_position_embeddings=40960)". It never got past this: no spatial or natural-length data was written.
- **Cause.** vLLM 0.32 (`config/model.py`, `_get_and_verify_max_len`) no longer multiplies a YaRN model's `max_position_embeddings` by `factor`: it takes it as already scaled. Our override set only `rope_parameters`, so the limit stayed at 40,960. The YaRN path had never run: it was built for grid, which never won the format choice.
- **Fix,** `backend.py`: the YaRN override also sets `max_position_embeddings` = `YARN_ORIGINAL` (32,768) × `yarn_factor` = 131,072. vLLM's YaRN rotary embedding (`rotary_embedding/__init__.py`, the `yarn` branch) reads only `factor` and `original_max_position_embeddings`, so this changes the allowed length, not the rope.
- **Checked on CPU** with vLLM's `ModelConfig`: without the fix, the same error at 131,072; with it, max_model_len 131,072, rope `{'rope_type': 'yarn', 'factor': 4.0, 'original_max_position_embeddings': 32768}`. Backend tests: 8 passed.
- **Resubmitted** unchanged as **3992057** at 11:42. gpt-oss job 3991996 is running: window 131,072, KV capacity 221,008 tokens.

## 2026-11-09 (16:43) — gpt-oss high's natural thinking length: 42k tokens per move, every thought finishes; cost table

**3991996** completed (11:17–16:24, 5.1 h on one H100): 180 of 180 calls, `data/diag/natural_length_gpt-oss-120b_2026-11-09.jsonl`; `python sbatch/diag_natural_length.py gpt-oss-120b --summary` prints the table per cell × block.

| Call | n | Thought tokens: mean / median / p90 / max | Reached the 131,072 window |
|---|---|---|---|
| Move | 144 | 41,874 / 42,403 / 64,822 / 86,349 | 0 |
| Rule report | 36 | 23,504 / 22,648 / – / 62,391 | 0 |

- **No trend with session or prompt length** (r = 0.00 with `prompt_len`). Per cell × block, move means run 31–52k. Prompt + thought peaked at 99,618 tokens; 67% of move thoughts exceed 32,768 and 10% exceed 65,536.
- **Real reasoning, not loops.** zlib ratio 0.23–0.37 for every thought (repetition loops compress below 0.1); repeated sentences median 0.1% of a thought, max 15%. The median move (43k tokens, H1+hyp s4 step 69) tests rule after rule against the whole history (a pseudo-random sequence over steps, (row + col + step) mod 5, per-cell activation windows) and settles on S as a first step toward the cell rewarded most often. Every move re-derives this from scratch, because past reasoning is never kept.
- **The capped moves were artefacts of the cut,** now shown on the same prompts. Wall-bump mass 0.056 uncapped vs 0.470 for the logged forced read (moves with > 0.5 of their mass on a wall: 5.6% vs 50%); the top letter matches the logged one on 26% of moves (n 144).
- **Logged rule reports that finished under 8,192 are a short tail, not the norm.** In 8 such pairs the fresh uncapped thought was longer 6 times (e.g. 612 → 42,163 tokens). This is selection, not a defect: the cap only shows us the draws that happened to be short.
- **Speed:** 103 tokens/s per call; 402 per H100 with 4 in flight (97% of minutes at 4); no vLLM preemptions in the log. A run makes one call at a time (probes are awaited between moves), so 4 in flight = 4 runs per GPU.

**Cost of uncapped gpt-oss high runs** (`data/diag/uncapped_cost_2026-11-09.py`; call counts from the logged capped runs 0–4, cached in `uncapped_cost_counts_2026-11-09.json`; predictions assumed as long as the cell's rule reports, recalls at their logged ~1.2k):

| Cell | Predictions per run | M tokens per run (95% CI) | H100-h per run | Days per run at 4 per GPU |
|---|---|---|---|---|
| H1+hyp | 33 | 66.0 (59.7–72.2) | 46 | 7.4 |
| H1 | 47 | 61.3 (54.4–68.1) | 42 | 6.9 |
| H3 | 133 | 67.1 (58.6–75.7) | 46 | 7.6 |

| Runs per cell | Cells | H100-h (95% CI) | Waves on 3 free GPUs (8 minus Adam's 5 other jobs) | Wall, days |
|---|---|---|---|---|
| 5 | H1, H1+hyp, H3 | 672 (628–715) | 2 | ~15 |
| 5 | H1, H3 | 444 (406–482) | 1 | ~8 |
| 10 | H1, H1+hyp, H3 | 1,343 (1,256–1,431) | 3 | ~23 |
| 10 | H1, H3 | 887 (812–963) | 2 | ~15 |

For scale: all of Stage 2 so far cost about 530 GPU-h. A run fits the 10-day limit (6.9–7.6 days), but gpu_lowp preempts: 3992057 was preempted 3 min after its first start (11:45) and restarted 4.6 h later (16:24). Resume-by-replay covers it, at the cost of the reload and the in-flight thought.

**Qwen job 3992057** started 16:24 on gpu-xd670-30 (KV capacity 393,456 tokens at 131,072 with YaRN); the navigation check is writing `data/spatial_yarn_2026-11-09`. Its cost rows join this table when it finishes.

## 2026-11-09 (17:14) — Qwen3-8B with YaRN ×4 passes the navigation gate but thinks 1.8–4.3× longer; smoke 3994452

**3992057** was preempted twice on gpu_lowp (11:45 after 3.6 min; 17:06 after 42 min) and is pending requeue. It resumes by skipping written trials. Saved so far: closed 72/72, deep 72/72, told 3/20 loops; the late-move natural-length sample has not started.

Scored with `analysis/stage1` (`data/diag/stage1_yarn_interim_2026-11-09.json`), against the same check without YaRN (`data/spatial_v3_restate`, cap 8,192 in both):

| Form | Shortest-path rate, YaRN ×4 (Wilson 95%) | Without YaRN | Median / mean thought, YaRN vs without | Reads cut at 8,192, YaRN vs without |
|---|---|---|---|---|
| Closed | 1.000, n 72 (0.949–1.000) | 1.000, n 144 | 2,054 / 3,522 vs 1,160 / 2,195 | 12.5% (n 144) vs 0% (n 288) |
| Deep (depth 33,360) | 0.958, n 72 (0.885–0.986) | 0.986, n 72 | 2,252 / 3,253 vs 528 / 820 | 12.2% (n 148) vs 0% (n 145) |

- **Pass rule (closed and deep ≥ 0.9): passed.**
- **Not covered by the rule: YaRN changes how Qwen3-8B thinks at short length,** as the model card warns for static YaRN. On the same prompts, thoughts run 1.8× (closed) to 4.3× (deep) longer, and one read in eight reaches 8,192, where none did without it. The cut thoughts are not loops: they hesitate between equally short routes ("the answer could be W or S … the user might have intended one"), with zlib 0.20 vs 0.32 for finished thoughts and repeated sentences 9% vs 1%.
- So capped Qwen (no YaRN) vs uncapped Qwen (YaRN) changes two things at once. In sessions 1–15, where the capped runs were near-natural (cut 1–10%), any difference is YaRN alone; sessions 16–20 add the window. Taken to Adam.

**Smoke 3994452** (`sbatch/smoke_uncapped.sbatch`, 1 H100): gpt-oss high and then Qwen3-8B thinking with `--yarn`, uncapped, max_model_len 131,072, H1 and H3, run 0, 1 session × 5 steps, every probe → `data/smoke_uncapped`. GPUs: Adam's 5 other jobs + 3992057 (pending) + 3994452 = 7.

## 2026-11-09 (20:12) — Decisions: gpt-oss high uncapped, all 3 cells × 5 runs (submitted); Qwen: check YaRN ×2 first

**Adam, through the widget:**

| Question | Decision |
|---|---|
| gpt-oss high runs | All 3 cells (H1, H1+hyp, H3) × 5 runs, paired with capped runs 0–4: 672 H100-h (95% CI 628–715), two waves, ~15 days |
| Qwen3-8B | Check YaRN ×2 (65,536 window) before any uncapped Qwen run |

**Smoke 3994452 passed** (17:53–18:22; `data/smoke_uncapped`, H1 and H3, run 0, 1 session × 5 steps):
- config_hash `ed45ce625ad3-sessions1-steps5-uncapped` (gpt-oss) and `…-uncapped-yarn` (Qwen). Prompt hash, task set and revision equal the capped Stage 2 runs'. The engine logs a 131,072 window.
- No thought cut and no `window_clip` (20 moves, 8 probes). The prefix cache serves all but the last block of every prompt.
- The CUDA allocator's out-of-memory warnings at gpt-oss load also appear in 3991996's load, which then ran 5 h cleanly.
- **YaRN ×4 lengthens Qwen's thoughts from the first moves.** Run 0, session 1, moves 1–5:
  - H3, same moves and so the same prompts: 15.8k, 14.6k, 8.9k, 14.8k, 19.8k tokens with YaRN, against 5.7k, 6.5k, 4.9k, 3.8k, 6.0k capped without it (none near the 16k cap).
  - H1: 8.7k–16.9k against 2.8k–6.3k.
  - That is about 2.5×, consistent with the navigation check (1.8–4.3×).

**Code.**
- `--yarn_factor` in `runner.py` (`overrides`: config_hash `-yarn2`, and `Run.run_hash` carries the factor), `spatial.py` (serves at 32,768 × factor; `max_model_len` keys run_hash apart) and `sbatch/diag_natural_length.py` (files keyed `qwen3-8b-yarn2`; window 32,768 × factor). Without the flag, all three behave as before, so the pending ×4 job resumes unchanged.
- `launch.py`: `--after` (afterany job IDs) and `--chdir` on every lane job.
- Tests: the runner, spatial, backend rule and launch tests pass (27 + 4).

**Jobs** (`docs/stage2_uncapped_jobs_2026-11-09.txt`). Each pending job takes over one of our GPUs, so the total stays ≤ 8 with Adam's 5 other jobs.

| Job | What | Starts |
|---|---|---|
| 3995143 `abcd_lane0` | gpt-oss high H1 runs 0–3 | now |
| 3995144 `abcd_lane1` | gpt-oss high H3 runs 0–3 | now (pending a free H100) |
| 3995145 `abcd_lane2` | gpt-oss high H1+hyp runs 0–3 | after 3995142 |
| 3995146 `abcd_lane0` | gpt-oss high run 4 of H1, H1+hyp, H3 | after 3995143 |
| 3992057 `abcd_yarn_qwen` | YaRN ×4: told loop, then natural length on 60 late moves | running (third start, 17:55) |
| 3995142 `abcd_yarn2_qwen` | the same at YaRN ×2: closed, deep, told, then the same 60 late moves with the same seeds | after 3992057 |

**Next.** First-hour QC on 3995143 and 3995144. When both Qwen checks finish: ×2 vs ×4 vs without YaRN (navigation rates, thought lengths on the same trials, late-move natural length and window hits at 65,536), the Qwen cost rows (`data/diag/uncapped_cost_2026-11-09.py qwen3-8b-yarn qwen3-8b-yarn2`), and back to Adam for the Qwen runs.

## 2026-11-09 (21:24) — First-hour QC of the uncapped gpt-oss lanes: pass

3995143 (H1 runs 0–3) and 3995144 (H3 runs 0–3) started 20:11 on gpu-sr675-34. Weights took about 17 min to load; the engines were up at 20:28 with a 131,072 window, 240,011 tokens of KV, and 4 runs at once.

| Check (at 21:14, 45 min of play) | Result |
|---|---|
| Headers | config_hash `ed45ce625ad3-uncapped`, prompt hash `a287dd7a458d` (as the capped runs), run_hash `d63d88e08e3a`, all 8 runs |
| Progress | 15–39 steps per run; thought median 3.7k–14.4k per run in session 1 (max 41,432) |
| Cut / window_clip | 0 / 0 (moves and probes) |
| Prefix cache | uncached tokens per step: median 55, p90 64, max 842 (n 199) = the new step line + restated cell + instruction. The cached share (0.64–0.95) is low only because session-1 prompts are a few hundred tokens. |
| vLLM preemptions | none logged |
| Request check | every move rebuilt to its logged `prompt_len` (`diag_natural_length.rebuild`, tokenizer only): H3 run 1, 48/48; H1 run 2, 30/30 |

- Early sign, not a result: H3 run 1 had 24 rewards in its first 39 steps.
- **vLLM accepts YaRN ×2** (CPU `ModelConfig`, as for ×4): max_model_len 65,536, rope `{'rope_type': 'yarn', 'factor': 2.0, 'original_max_position_embeddings': 32768}`.
- **3992057 (YaRN ×4) was preempted a fourth time** and is pending on priority. 3995142 (×2) and 3995145 (gpt-oss H1+hyp) wait behind it.

## 2026-11-10 (11:49) — Qwen3-8B YaRN ×2 vs ×4: ×2 navigates at 1.000, lengthens thoughts less, bumps walls less, costs a third; gpt-oss lanes preempted

**Jobs.**
- 3992057 (YaRN ×4) finished at 09:29 after five starts; 3995142 (YaRN ×2) ran 09:29–11:40 on gpu-xd670-30. Both EXIT=0.
- gpt-oss lanes 3995143 and 3995144 were preempted at 10:46 after 14.5 h and are pending on priority; 3995145 (H1+hyp) is pending on priority. Progress at preemption: H1 runs 0–3 at 145–157 steps (session 2–3), H3 runs 0–3 at 235–305 steps (session 4–5); cut 0 on every move and probe.
- Adam's GPU jobs now: 4 A100 (longA/longB, 7–10 day limits, 2–3 days in). The pt_* jobs are cpu_backfill, no GPU. With 3 gpt-oss lanes, 1 GPU is free under the 8-GPU cap.

**Navigation** (`analysis/stage1` → `data/diag/stage1_yarn4_2026-11-10.json`, `data/diag/stage1_yarn2_2026-11-10.json`; spatial cap 8,192 in every column):

| Form | YaRN ×2 | YaRN ×4 | Without YaRN |
|---|---|---|---|
| Closed, rate (n) | 1.000 (72; 0.949–1.000) | 1.000 (72; 0.949–1.000) | 1.000 (144) |
| Deep (depth 33,360), rate (n) | 1.000 (72; 0.949–1.000) | 0.958 (72; 0.885–0.986) | 0.986 (72) |
| Told, leg rate (20 loops) | 0.840 | 0.863 | 0.897 (unrestated prompt, `data/spatial`) |
| Reads cut at 8,192: closed / deep / told | 0 / 0 / 0.233 | 0.125 / 0.122 / 0.378 | 0 / 0 / 0.047 |
| Mean thought, closed / deep / told | 2,782 / 1,427 / 4,660 | 3,522 / 3,253 / 5,657 | 2,150 / 820 / 3,485 |
| Lengthening vs without YaRN, same trials (mean): closed / deep | 1.29× / 1.74× | 1.64× / 3.97× (lower bounds: 12% cut) | 1 |

**Late moves** (`sbatch/diag_natural_length.py`, the same 60 moves, s16–20 of cap16k H1 and H3 runs 0–3, prompts 25,168–33,421 tokens, no cap):

| | YaRN ×2, window 65,536 | YaRN ×4, window 131,072 |
|---|---|---|
| Finished: n, median / max tokens | 53, 16,982 / 27,082 | 51, 32,627 / 81,246 |
| Reached the window | 7 (12%), at 34–39k | 9 (15%), at 99–106k |
| of which repetition loops (zlib of the last 20k chars ≤ 0.03) | 6; 1 still reasoning (H3 run 0, s17 step 3) | 9 |
| Moves the capped run finished (n 34): median, logged → uncapped | 8,568 → 18,022 | 8,568 → 31,979 |
| Wall-bump mass, the 46 moves both finished (capped logged 0.289) | 0.095 | 0.206 (Wilcoxon p = 0.0002) |
| same, H3 (n 24) / H1 (n 22) | 0.013 / 0.184 | 0.148 (p = 0.0004) / 0.269 (p = 0.07) |
| Speed, 6 in flight on one H100 | 50 tokens/s per call, 300 per H100 | 39 per call, 227 per H100 |

- Only 2 of the 16 window hits are on the same move at both factors: they are different draws.
- **Loops are Qwen's own, not YaRN's.** In the capped runs without YaRN, the share of moves that ended in a repetition loop (zlib of the last 8,000 characters < 0.05) and were cut at 16,384, by block s1–5 / 6–10 / 11–15 / 16–20: H1+hyp 0.011 / 0.011 / 0.004 / 0.005, H1 0.009 / 0.028 / 0.063 / 0.067, H3 0.057 / 0.079 / 0.092 / 0.061 (n 1,500 per block; s16–20 is a lower bound, since the window cut most thoughts first). Uncapped, a loop runs to the window: about 35k tokens at ×2 and 100k at ×4 late; up to 60k and 125k early.

**Cost** (`data/diag/uncapped_cost_2026-11-10.py` → `.txt`; a copy of the 11-09 script). Sessions 1–15 rebuilt per move from the capped runs: loops run to the window, other thoughts × the lengthening r (closed to deep); sessions 16–20 of H1 and H3 from the diagnostic. The 11-09 script used no-YaRN lengths for sessions 1–15 and measured ×4's throughput across preemption gaps (50 tokens/s per H100; 227 with only busy minutes).

| Per run | YaRN ×2: H100-h, days | YaRN ×4: H100-h, days |
|---|---|---|
| H1 | 21–25, 5.2–6.2 | 46–75, 11.3–18.3 |
| H1+hyp | 9–12, 2.3–3.0 | 16–36, 3.8–8.7 |
| H3 | 24–28, 6.0–7.1 | 55–86, 13.5–21.0 |
| 4 runs × 3 cells (paired with capped runs 0–3) | 214–260 H100-h | 469–787 H100-h |
| 4 runs × H1, H3 | 178–212 | 406–644 |

Days per run are at the late-move speed, so early sessions run faster than costed. ×4 runs would pass the 10-day job limit and need a resubmit.

**Read.** ×2 passes the navigation gate with nothing cut, lengthens thoughts 1.3–1.7× (×4: 1.6–4.0×), leaves late answers bumping walls less than ×4 on the same moves, and costs about a third. The cost of ×2: the window ends 1 late move in 60 while it is still reasoning. Either factor still changes how Qwen thinks, so capped vs uncapped Qwen remains YaRN + cap together; at ×2 the YaRN part is smaller. Taken to Adam.

**gpt-oss lanes, early signal only.** Rewards so far: H1 runs 0–3 24–31 in 145–157 steps; H3 runs 0–3 59–139 in 235–305 steps. Thought median per run: H1 33–36k, H3 9–17k.

## 2026-11-10 (11:54) — Decision: uncapped Qwen3-8B at YaRN ×2, 3 cells × runs 0–3 (submitted)

**Adam, through the widget:**

| Question | Decision |
|---|---|
| YaRN factor | ×2, window 65,536 |
| Runs | H1, H1+hyp and H3 × runs 0–3, paired with the capped runs 0–3 in `data/stage2_cap16k`: 214–260 H100-h |

**Code.** `runner.run_specs` (spec building moved out of `main`): a `--cells` entry may carry its own runs, `H1:3-3`, so one job can take an uneven share of a cell. Seeds and run folders are those of the plain form, and specs without `:` are built as before (the gpt-oss lanes resume unchanged). Test `test_run_specs_take_runs_per_cell`; runner and launch tests pass (18).

**Jobs** (`docs/stage2_uncapped_qwen_jobs_2026-11-10.txt`), both into `data/stage2_uncapped` with `--uncapped --yarn --yarn_factor 2 --max_model_len 65536 --max_active 6` on 1 H100:

| Job | Runs | Starts |
|---|---|---|
| 4032174 `abcd_lane3` | H1, H3 runs 0–2 | pending a free H100 |
| 4032175 `abcd_lane4` | H1+hyp runs 0–3; H1 and H3 run 3 | when any of Adam's 4 A100 jobs ends (afterany, any-of), so ≤ 8 GPUs |

- Prompt hash a287dd7a458d and task set e3b66b1c7f5d, as the capped Qwen and the uncapped gpt-oss runs.
- 6 × 65,536 = 393,216 ≤ the 400,768 tokens of KV vLLM logged at ×2, so 6 runs never preempt each other.

**Next.** First-hour QC of 4032174 when it starts:
- config_hash `ed45ce625ad3-uncapped-yarn2`;
- window 65,536 in the engine log;
- loops and window hits;
- the prefix cache;
- the request check on one run.

Then the gpt-oss lanes as they resume.

## 2026-11-16 (12:11) — Uncapped runs, progress: gpt-oss high earns 2–9× its capped rewards in every run; Qwen H3 loops on 21% of moves with no gain

**Jobs.** All five lanes run at once since 10:48 today: 3995143–45 (gpt-oss H1, H3, H1+hyp runs 0–3) and 4032174–75 (Qwen). 3995146 (gpt-oss run 4 × 3 cells) waits for lane 0.
- gpu_lowp has preempted every lane many times; 6–8 attempts per run so far.
- GPU-h so far (sacct, every start, load time included): lane 0 70.0, lane 1 68.4, lane 2 61.7, lane 3 52.0, lane 4 42.0; 294 in all. Share of wall time spent running since each lane's first start: 43–44% for lanes 0–1, 65–80% for lanes 2–4 since 13 Nov.
- Adam's GPU jobs now: 4033690 (A100) and 4153405 (interactive, 1 GPU). With our 5 lanes, 7 GPUs in use.

**Qwen QC (late; the 11-10 watcher died with the session).**
- Engine: window 65,536, KV 400,768 tokens, 6 runs at once.
- config_hash `ed45ce625ad3-uncapped-yarn2` in all 12 runs.
- Prompts above 5k tokens: median cached share 0.992.
- No vLLM preemptions logged in either lane.
- Not done yet: the request rebuild check on one Qwen run.

**Progress** (steps of 1,500 per run): gpt-oss H1 516–587, H1+hyp 527–858, H3 715–775; Qwen H1 497–908, H1+hyp 783–957, H3 398–492.

**Uncapped vs capped twin, same runs and sessions** (sessions both runs completed; random walk 4.57, oracle 38.9 rewards per session). Read: scratchpad scan of `read_attempts`; loops = cut thoughts whose last 8,000 characters compress below 0.05.

| Cell | Sessions paired (4 runs) | Rewards/session, uncapped vs capped | Sessions higher uncapped | p (Wilcoxon, sessions) | Moves cut, uncapped (loops) | Capped (loops) | Mean thought, uncapped vs capped |
|---|---|---|---|---|---|---|---|
| gpt-oss high H1 | 27 | 8.7 vs 3.2 | 19/27, ties 3 | 0.0005 | 0 | 0.974 (0) | 43.5k vs 8.1k |
| gpt-oss high H1+hyp | 34 | 17.1 vs 1.9 | 33/34, ties 1 | 5e-7 | 0 | 0.981 (0) | 32.2k vs 8.1k |
| gpt-oss high H3 | 38 | 27.0 vs 10.9 | 34/38 | 6e-7 | 0 | 0.858 (0) | 27.6k vs 7.7k |
| Qwen3-8B H1 | 34 | 2.7 vs 1.7 | 9/34, ties 17 | 0.17 | 0.051 (0.051) | 0.024 (0.020) | 17.1k vs 8.5k |
| Qwen3-8B H1+hyp | 45 | 3.8 vs 2.7 | 23/45, ties 10 | 0.035 | 0.015 (0.015) | 0.010 (0.010) | 12.2k vs 5.6k |
| Qwen3-8B H3 | 23 | 5.3 vs 4.9 | 12/23 | 0.82 | 0.207 (0.207) | 0.059 (0.054) | 25.2k vs 9.8k |

- **gpt-oss high, run by run** (rewards/session, uncapped vs capped): H1 10.4/2.9, 5.3/3.6, 13.0/2.0, 6.6/4.3; H1+hyp 14.9/2.3, 11.3/2.1, 28.0/1.6, 10.1/1.7; H3 25.3/10.9, 28.6/10.8, 23.3/11.1, 30.2/10.9. Uncapped is higher in all 12 runs. Sessions within a run are not independent, so the run count is the safer read: 4/4 per cell (sign test p = 0.125 per cell at n 4).
- In gpt-oss, 1 thought in 8,790 moves reached the window (H3 run 3, 121.7k) and no probe was cut. The capped cells' numbers were answers forced after cut thoughts.
- **Qwen: every uncapped cut is a repetition loop.** Loops begin at a median of about 14.5k tokens into the thought in H3 (10k in H1), so most of a looping thought's ~55k tokens are the loop: the model re-lists a path, e.g. "(1,1) → (1,2) → …".
- **Qwen H3 loops more than the capped runs did, and the rate rises:** s1–3 0.128 vs 0.051 capped, s4–6 0.293 vs 0.058 (n 900 and 825 moves). H1: 0.038–0.069 vs 0.010–0.034. This is above the 7/60 late-move diagnostic, and fits the ×2 told-loop check (23% cut at 8,192 vs 4.7% without YaRN).
- Qwen H1 and H1+hyp stay below the random walk, capped and uncapped.

**Cost.** Loops are about half of Qwen H3's thought tokens: 0.21 × ~58k ≈ 12k of 25.2k per move. Linear projections from steps done: gpt-oss lanes 0–2 about 470 H100-h, plus run 4 (3995146, about 135), about 600 against the 672 estimated. Qwen lanes about 210 against 214–260, but H3 is the tail and its loop rate is rising, so expect more.

**Wall time** (linear, at the recent 65–80% running share): runs 0–3 of both models in about a week; gpt-oss run 4 (3995146, after lane 0) in early December.

## 2026-11-20 (12:26) — Cluster outage 18–19 Nov: all lanes resumed cleanly; Qwen H1+hyp complete; gpt-oss high uncapped falls across sessions as thoughts lengthen

**Outage.** gpu-xd670-30 stopped writing at about 17:40 UTC on 18 Nov. Every running lane's last step is 2.9–3.0 h before Slurm declared NODE_FAIL at 20:37. The lanes were requeued and restarted at 12:30–12:48 on 19 Nov, so about 19 h of wall time was lost. They have been preempted 1–4 more times since. All 5 are running now.
- About 15 H100-h were billed to the dead node (3 h × 5 lanes).
- **No data lost.**
  - 0 torn lines and 0 repeated steps in all 24 runs.
  - Each run's first attempt after the outage opens with a `resume` record at its next step.
  - No tracebacks or asserts in the lane logs; vLLM logged no preemptions.
  - KV sizes are unchanged: gpt-oss 240,011 tokens, Qwen 400,768.
- Scan: `data/diag/uncapped_progress_2026-11-20.py` → `.json`; blocks: `data/diag/uncapped_blocks_2026-11-20.py`.

**Progress** (steps of 1,500 per run, 16 Nov → now).

| Cell | gpt-oss high | Qwen3-8B |
|---|---|---|
| H1 | 517–587 → 982–1,132 | 498–910 → 1,132–1,500 (run 0 done 20 Nov 02:42) |
| H1+hyp | 527–860 → 1,102–1,464 | **all 4 runs done** (17 Nov 11:19–20:57) |
| H3 | 716–776 → 1,175–1,246 | 400–493 → 984–1,068 |

- **GPU-h** (sacct, every attempt): lane 0 146.5, lane 1 140.7, lane 2 138.0, lane 3 128.8, lane 4 121.0. Total 675, of which 380 since 16 Nov.
- Lane 4 has run only Qwen H1 run 3 and H3 run 3 since H1+hyp finished on 17 Nov: 2 runs on one H100. It is not idle.
- **GPU count:** Adam's 3 other GPU jobs plus the 5 lanes make 8.

**Uncapped vs capped twin, same runs and sessions** (sessions both runs completed; random walk 4.57, oracle 38.9).

| Cell | Sessions paired (4 runs) | Rewards/session, uncapped vs capped | Sessions higher, ties | Runs higher | Moves cut, uncapped vs capped (loops) | Mean thought |
|---|---|---|---|---|---|---|
| gpt-oss high H1 | 55 | 8.0 vs 2.7 | 40/55, 7 | 4/4 | 0 vs 0.985 | 45.7k vs 8.1k |
| gpt-oss high H1+hyp | 65 | 16.2 vs 1.6 | 64/65, 1 | 4/4 | 0 vs 0.989 | 34.6k vs 8.2k |
| gpt-oss high H3 | 63 | 22.8 vs 7.8 | 59/63, 0 | 4/4 | 0.0002 vs 0.912 | 34.0k vs 7.9k |
| Qwen3-8B H1 | 68 | 3.0 vs 2.1 | 22/68, 34 | 4/4 | 0.113 (0.112) vs 0.082 (0.039) | 20.6k vs 9.1k |
| Qwen3-8B H1+hyp (complete) | 80 | 3.8 vs 3.0 | 41/80, 15 | 3/4 | 0.018 (0.018) vs 0.008 (0.008) | 10.9k vs 4.6k |
| Qwen3-8B H3 | 53 | 4.7 vs 4.7 | 25/53, 9 | 1/4 | 0.249 (0.248) vs 0.082 (0.071) | 26.5k vs 10.2k |

Wilcoxon on sessions, for reference only, since sessions within a run are not independent: gpt-oss all three p < 1e-6; Qwen H1 0.006, H1+hyp 0.046, H3 0.69. Sign test on runs at n 4: p 0.125 at best.

**By 5-session block** (rewards/session uncapped vs capped; cut share; mean thought; sessions per block 20 unless noted).

| Cell | s1–5 | s6–10 | s11–15 | s16–20 |
|---|---|---|---|---|
| gpt-oss H3 | 29.4 vs 17.3; cut 0 vs 0.74; 20.5k | 23.7 vs 3.7; 0.001 vs 0.99; 36.6k | 17.1 vs 3.0; 0 vs 1.00; 42.8k | 11.0 vs 3.3 (n 3); 47.7k |
| gpt-oss H1+hyp | 16.1 vs 2.4; 32.3k | 20.1 vs 1.2; 33.1k | 13.7 vs 1.2 (n 19); 37.9k | 12.0 vs 1.3 (n 6); 36.4k |
| gpt-oss H1 | 9.2 vs 3.4; 42.7k | 8.1 vs 3.0; 47.6k | 6.1 vs 1.5 (n 15); 47.3k | – |
| Qwen H1+hyp | 3.1 vs 2.3; cut 0.010 vs 0.011 | 4.2 vs 3.2; 0.018 vs 0.011 | 4.0 vs 3.3; 0.019 vs 0.004 | 3.9 vs 3.3; 0.025 vs 0.007 |
| Qwen H1 | 2.2 vs 1.6; 0.050 vs 0.010 | 2.7 vs 1.9; 0.099 vs 0.041 | 3.3 vs 2.5; 0.167 vs 0.117 | 5.4 vs 2.6 (n 8); 0.173 vs 0.280 |
| Qwen H3 | 5.1 vs 5.0; 0.195 vs 0.061 | 4.0 vs 4.8; 0.280 vs 0.094 | 5.2 vs 3.8 (n 13); 0.282 vs 0.095 | – |

- **gpt-oss high uncapped falls across sessions with nothing cut, in all 4 H3 runs.** Rewards/session s1–5 → s11–15: 24.2 → 16.8, 34.4 → 19.2, 25.6 → 16.4, 33.6 → 16.2.
  - Over the same blocks, the mean prompt grows from 4k to 20k tokens and the mean thought from 17–23k to 41–47k.
  - The task set balances the D→A distance mix and eligibility between sessions 1–10 and 11–20, so task difficulty does not explain the fall.
  - Candidate reading: a context cost. The model re-reads a longer log, thinks longer, and does worse. Told the rule, it should hold near the oracle.
  - H1+hyp peaks at s6–10 in runs 0 and 2, then falls. H1 falls slowly.
  - Not yet tested: whether wall bumps, the recall probe or thought content change with prompt length. That is Step 4.
- **The capped H3 cell falls too** (17.3 → 3.0), but there the cut share rises from 0.74 to 0.99, so its fall is mostly the cap.
- **Qwen loops keep rising.** H3 reaches 0.28 of moves from s6 on, against 0.09–0.10 capped. H1 goes from 0.05 to 0.17. Qwen H1 and H1+hyp stay below the random walk; H1 s16–20 (5.4, n 8) is the first block above it.

**Projections** (per-run step rates since 16 Nov per running hour; late steps are slower, so these are lower bounds).
- **Runs 0–3:**
  - Lane 4 about 22 Nov.
  - Lanes 1–2 about 23 Nov.
  - Lanes 0 and 3 about 24–25 Nov.
- **gpt-oss run 4** (3995146, 3 runs on one H100, after lane 0): about 1,500 steps at 6–7 steps per running hour, so 210–250 running hours, done about 5–8 Dec.
  - This is near the 10-day job limit if never preempted. A TIMEOUT is not requeued, so it would need a resubmit; the run resumes from its log.
- **H100-h:**
  - gpt-oss: about 625 (runs 0–3) + 210–250 (run 4) ≈ 850, against 672 estimated. Run 4 takes a GPU for its whole wall time, whatever the number of runs in it.
  - Qwen: about 360, against 214–260. H3 loops, and lane 4 at 2 runs per GPU.
  - In all, about 1,200 against about 900.

## 2026-11-27 (09:21) — Uncapped runs: gpt-oss H1+hyp and Qwen H1+hyp complete, the rest 1–19% from done; a second node failure; little GPU time this week

**Jobs.**
- Lane 2 (gpt-oss H1+hyp runs 0–3) completed at 02:21 today. Lane 4 (Qwen H1 and H3 run 3) completed at 22:20 on 26 Nov.
- Running: lane 0 (3995143, gpt-oss H1), lane 1 (3995144, gpt-oss H3) and lane 3 (4032174, Qwen H1 run 1, H3 runs 0–2). 3995146 (gpt-oss run 4) still waits on lane 0's singleton.
- **Second node failure.** gpu-xd670-30 again: NODE_FAIL at 01:12 on 24 Nov, last steps 0.1–0.3 h before, back at 11:58. Again no loss: 0 torn lines and 0 repeated steps in all 24 runs, and each run resumed at its next step. No tracebacks in any lane log.
- **Little GPU time.** Lanes waited about 58 h (20 Nov 15:30 → 23 Nov 02:00) and about 24 h (25 Nov 09:35 → 26 Nov 09:41) in the queue, with many short preempted attempts (gpt-oss runs are at 18–22 attempts). 200 H100-h since 20 Nov, 33–45 per lane; from 24 Nov 11:58 to now, a lane ran about 20 of 69 h.
- GPU-h total (sacct, every attempt): lane 0 189.4, lane 1 181.6, lane 2 177.1, lane 3 173.6, lane 4 154.1. Total 876.
- Scan: `data/diag/uncapped_progress_2026-11-27.py` (a dated copy of the 11-20 scan) → `.json`, `.log`; blocks → `data/diag/uncapped_blocks_2026-11-27.txt`.

**Progress** (steps of 1,500 per run).

| Cell | gpt-oss high | Qwen3-8B |
|---|---|---|
| H1 | 1,220–1,456 | runs 0, 2, 3 done; run 1 1,449 |
| H1+hyp | **done** | **done** |
| H3 | 1,401–1,479 | run 3 done; runs 0–2 1,321–1,385 |

**Uncapped vs capped twin, same runs and sessions** (random walk 4.57, oracle 38.9).

| Cell | Sessions paired (4 runs) | Rewards/session, uncapped vs capped | Sessions higher, ties | Runs higher | Moves cut, uncapped vs capped (loops) |
|---|---|---|---|---|---|
| gpt-oss high H1 | 69 | 7.9 vs 2.6 | 54/69, 7 | 4/4 | 0 vs 0.988 |
| gpt-oss high H1+hyp (complete) | 80 | 15.1 vs 1.5 | 77/80, 1 | 4/4 | 0 vs 0.990 |
| gpt-oss high H3 | 75 | 21.5 vs 7.0 | 70/75, 1 | 4/4 | 0.0002 vs 0.926 |
| Qwen3-8B H1 | 79 | 3.3 vs 2.1 | 28/79, 39 | 4/4 | 0.135 (0.127) vs 0.132 (0.042) |
| Qwen3-8B H1+hyp (complete) | 80 | 3.8 vs 3.0 | 41/80, 15 | 3/4 | 0.018 (0.018) vs 0.008 (0.008) |
| Qwen3-8B H3 | 72 | 4.5 vs 4.6 | 33/72, 15 | 1/4 | 0.271 (0.270) vs 0.104 (0.075) |

**By block, uncapped** (rewards/session over s1–5, 6–10, 11–15, 16–20; capped in brackets).

| Cell | Rewards | Cut (uncapped) | n in s16–20 |
|---|---|---|---|
| gpt-oss H3 | 29.4, 23.7, 17.1, 14.0 (17.3, 3.7, 3.0, 3.0) | 0 | 15 |
| gpt-oss H1+hyp | 16.1, 20.1, 14.3, 9.8 (2.4, 1.2, 1.1, 1.4) | 0 | 20 |
| gpt-oss H1 | 9.2, 8.1, 6.2, 8.3 (3.4, 3.0, 1.9, 1.6) | 0 | 9 |
| Qwen H1 | 2.2, 2.7, 3.3, **5.1** (1.6, 1.9, 2.5, 2.4) | 0.05, 0.10, 0.17, 0.23 | 19 |
| Qwen H1+hyp | 3.1, 4.2, 4.0, 3.9 (2.3, 3.2, 3.3, 3.3) | 0.01–0.03 | 20 |
| Qwen H3 | 5.1, 4.0, 5.0, 3.4 (5.0, 4.8, 4.2, 3.9) | 0.20, 0.28, 0.30, 0.34 | 12 |

- **gpt-oss high's fall across sessions holds to session 20, with nothing cut.** H3 halves, 29.4 → 14.0; the complete H1+hyp cell goes 20.1 at s6–10 → 9.8 at s16–20.
- **Qwen H1 is the only cell that rises.** Uncapped it reaches 5.1 at s16–20 (n 19), above the random walk for the first time; capped it stays at 2.4. The same block has loops on 23% of moves.
- **Qwen H3** gains nothing from uncapping, and its loops reach 0.34.

**Projections.**
- **Runs 0–3**, at about 6 steps per running hour for gpt-oss and 8 for Qwen:
  - Lane 1: about 18 running hours. Lane 3: about 23. Lane 0: about 50 (H1 run 2 has 280 steps left).
  - If the lanes keep running as since 20:33 yesterday, about 28–29 Nov. At this week's running share (about 30%), up to about 4 Dec.
- **gpt-oss run 4 (3995146)** needs about 220–250 running hours (about 10 days if never preempted) and only starts after lane 0. At this week's share it would run well into December.
- **H100-h:** about 970 for runs 0–3, plus about 220–250 for run 4, about 1,200 in all, as projected on 20 Nov.

## 2026-11-27 (09:28) — gpt-oss run 4 (3995146) released early on Adam's go-ahead

- Adam, in chat: "lets do that scontrol update". 09:28 UTC: `scontrol update JobId=3995146 JobName=abcd_lane5 Dependency=`.
  - Before: JobName abcd_lane0, `singleton(unfulfilled)` behind lane 0 (3995143).
  - After: abcd_lane5, no dependency.
  - Renamed so that lane 0 cannot wait behind it on its own singleton after a requeue. Everything else is unchanged: gpu_lowp, 1 H100, 10 days, requeue, WorkDir the repo, same batch script.
- Started at 09:28 on gpu-sr675-34. With lanes 0, 1 and 3 and Adam's interactive job, 5 GPUs.
- It runs gpt-oss high H1, H1+hyp and H3 run 4 into `data/stage2_uncapped`, starting fresh (no earlier attempts). Expected: about 220–250 running hours, about 10 days if never preempted. Started about 2–7 days earlier than behind lane 0.
- `docs/stage2_uncapped_jobs_2026-11-09.txt` still lists it as `abcd_lane0`, after 3995143. This entry supersedes that line.
- **First-moves QC, 09:42 (pass).**
  - All 3 run-4 headers equal run 0's except `spec.run` (0 → 4) and `spec.seed`: config_hash `ed45ce625ad3-uncapped`, prompt_hash a287dd7a458d, run_hash d63d88e08e3a, taskset_hash e3b66b1c7f5d.
  - Engine: window 131,072, KV 240,011 tokens, "3 runs, at most 4 at once"; no errors.
  - First moves are 1.3–3.2k tokens, none cut.
  - The job's output file keeps its submission name, `sbatch/slurm_outputs/abcd_lane0-3995146.out`.

## 2026-12-01 (17:02) — Uncapped runs 0–3 complete for both models; gpt-oss run 4 at 53–80%, queued behind gpu_saxe

**Jobs.**
- Lane 1 (gpt-oss H3) completed at 21:29 on 27 Nov, lane 3 (Qwen) at 01:11 on 28 Nov, lane 0 (gpt-oss H1) at 14:55 on 28 Nov.
- All 24 runs 0–3: 1,500 steps and 20 sessions each; 0 torn lines and 0 repeated steps over 27 runs.
- **gpt-oss run 4 (3995146, abcd_lane5):**
  - It ran about 86 of the 88 h from 27 Nov 09:28 to 1 Dec 01:40, with 16 preemptions and restarts on gpu-sr675-34 and gpu-xd670-30.
  - Since then it has been pending on Priority. All 12 gpu_lowp H100s are held by gpu_saxe jobs, and the H200 node is full.
  - Steps: H1 789, H1+hyp 1,206, H3 916 of 1,500. That is 9–14 steps per running hour, faster than the 6–7 projected: 3 runs share the GPU, and the early sessions are short.
  - About 60–100 running hours remain (H1, 711 steps, is the tail), so done about 5 Dec if it runs from now, later if it waits.
- **GPU-h** (sacct, every attempt): lanes 0–4 219.0, 193.9, 177.1, 189.5, 154.1; run 4 86.0. Total 1,020. Expect about 1,100 at the end, below the 1,200 projected on 20 Nov.
- Scans:
  - `data/diag/uncapped_progress_2026-12-01.py` → `.json`/`.log` (all 27 runs);
  - `data/diag/uncapped_blocks_2026-12-01.txt` (blocks, gpt-oss including run 4's partial sessions);
  - `data/diag/uncapped_blocks_runs0-3_2026-12-01.py` → `.txt` (gpt-oss runs 0–3 only).

**Final, runs 0–3: uncapped vs capped twin** (20 sessions per run; random walk 4.57, oracle 38.9).

| Cell | Rewards/session, uncapped vs capped | Per run (uncapped/capped) | Runs higher | Moves cut, uncapped vs capped (loops) | Mean thought |
|---|---|---|---|---|---|
| gpt-oss high H1 | 7.5 vs 2.6 | 8.5/2.5, 5.4/2.2, 9.3/2.4, 6.8/3.2 | 4/4 | 0 vs 0.989 | 45.1k vs 8.2k |
| gpt-oss high H1+hyp | 15.1 vs 1.5 | 14.0/2.0, 14.4/1.5, 22.2/1.4, 9.8/1.2 | 4/4 | 0 vs 0.990 | 35.1k vs 8.2k |
| gpt-oss high H3 | 20.8 vs 6.7 | 20.2/6.2, 22.1/7.4, 18.0/7.0, 22.8/6.2 | 4/4 | 0.0003 vs 0.93 | 36.9k vs 8.0k |
| Qwen3-8B H1 | 3.25 vs 2.08 | 3.6/2.9, 2.4/1.2, 3.6/2.3, 3.4/1.8 | 4/4 | 0.139 (0.129) vs 0.140 (0.042) | 21.3k vs 9.1k |
| Qwen3-8B H1+hyp | 3.80 vs 3.04 | 3.1/4.1, 3.4/1.7, 4.0/2.4, 4.7/4.0 | 3/4 | 0.018 (0.018) vs 0.008 (0.008) | 10.9k vs 4.6k |
| Qwen3-8B H3 | 4.48 vs 4.41 | 5.5/6.4, 3.0/3.8, 3.3/3.9, 6.2/3.5 | 1/4 | 0.269 (0.265) vs 0.131 (0.072) | 25.7k vs 9.7k |

- gpt-oss cut share and mean thought are the means of the four runs-0–3 blocks (`uncapped_blocks_runs0-3_2026-12-01.txt`). Rewards and per-run values come from the all-runs scan's per-run means, runs 0–3 only.
- The capped Qwen "cut" includes window clips late in the run, which are not loops.
- Sign test on runs at n 4: p 0.125 at best. Session-level Wilcoxon (sessions not independent): gpt-oss all < 1e-6; Qwen H1 0.0004, H1+hyp 0.046, H3 0.58.

**By block, runs 0–3** (rewards/session over s1–5, 6–10, 11–15, 16–20, n 20 sessions each; capped in brackets).

| Cell | Uncapped (capped) |
|---|---|
| gpt-oss H3 | 29.4, 23.7, 17.1, 12.8 (17.3, 3.7, 3.0, 2.9) |
| gpt-oss H1+hyp | 16.1, 20.1, 14.3, 9.8 (2.4, 1.2, 1.1, 1.4) |
| gpt-oss H1 | 9.2, 8.1, 6.2, 6.5 (3.4, 3.0, 1.9, 1.9) |
| Qwen H1 | 2.2, 2.7, 3.3, 4.8 (1.6, 1.9, 2.5, 2.2) |
| Qwen H1+hyp | 3.1, 4.2, 4.0, 3.9 (2.3, 3.2, 3.3, 3.3) |
| Qwen H3 | 5.1, 4.0, 5.0, 3.9 (5.0, 4.8, 4.2, 3.5) |

- **gpt-oss high uncapped:**
  - Beats its capped twin in all 12 runs.
  - Falls across sessions with nothing cut: H3 29.4 → 12.8, while its mean thought grows 20.5k → 47.5k.
- **Qwen:**
  - H1 rises to 4.8 at s16–20, the only rising cell, but still just above or at the random walk (4.57).
  - H3 gains nothing, and loops on 27% of moves.
- **gpt-oss run 4 so far** (partial; uncapped/capped): H1 5.0/1.6 (10 sessions), H1+hyp 4.2/1.9 (16), H3 23.2/7.2 (12). H1+hyp run 4 is the lowest of the 5 runs.

**Next.**
- Step 4 can start on runs 0–3:
  - a dated freeze with `analysis/stage2.py` reading `data/stage2_uncapped` as its own cells;
  - the paired measures: rewards by block, wall bumps, verbal zero-shot, say-do, recall;
  - `fig_budget` uncapped rows;
  - a context-length analysis of the gpt-oss fall.
- Re-freeze when run 4 lands.
- The Qwen request rebuild check is still to do. The Qwen H3 loop-stop question is moot now that its runs are complete.

## 2026-12-01 (18:25) — Step 4 on uncapped runs 0–3: freeze, paired measures, and where gpt-oss's fall lives (known routes, not interference)

**Adam, in chat:** "lets run the full analysis on runs 0-3" (plan approved; CPU only).

**Code** (tests: `tests/test_analysis.py` + `test_score.py` + `test_style.py`, 26 passed, 3 new).
- `analysis/stage2.py`:
  - Uncapped cells are read by header (`config_hash` containing `uncapped`) as `cap 'uncapped'`, with `window`, `yarn` and `config_hash`. They have `RUNS_UNCAPPED = 4` runs, so gpt-oss run 4 is left out.
  - Each session row gets the parts of its reward count: `prompt_len`, `thought`, `loops`, `trial1_steps`, `known_legs`, `n_known`, `known_excess`, `prev_goal_visits`, `arrivals`.
  - The random walk's parts on the same tasks are frozen as `reference_parts`.
  - New helpers in `analysis/measures.py`.
- `plotting/prelim.cell(..., cap='uncapped')`; `runs_note` skips uncapped cells.
- New: `plotting/uncapped.py` (pairs on the same runs), `fig_uncapped_rewards.py`, `fig_uncapped_paired.py`, `fig_context.py`.
- `fig_budget.py`: 2 no-cap arms (dotted). Its title is computed from capped arms only, and cut-move bump rates are drawn only from 10 cut moves.

**Freeze.** `results/stage2_preliminary_2026-12-01_v2.json`, log `data/diag/stage2_freeze_2026-12-01_v2.log`.
- `_2026-12-01.json` (v1) is the same without `arrivals`, kept.
- Against the 11-08 freeze (`data/diag/stage2_refreeze_compare_2026-12-01.py` → `.txt`): 18 old cells unchanged. 2,454 old session rows and 24,540 fields are identical, and so are the reference agents.
- v1 → v2 (`..._v2.txt`): 52,812 fields identical; only `arrivals` is added.
- Per-run rewards match the 12-01 scans to rounding.

**Qwen request rebuild check (open since 11-10): pass.** `data/diag/uncapped_request_check_2026-12-01.txt`: every move and probe request rebuilds to its logged length with the restated cell.
- H3 run 0: 1,648 of 1,648.
- H1+hyp run 0: 1,600 of 1,600.
- Replayed positions and rewards match.

**Figures** (`figures/preliminary/`, each with table twin and caption).
- `2026-12-01_stage2_uncapped_rewards_v2` (+ `_summary.csv`).
- `2026-12-01_stage2_uncapped_paired_v3`.
- `2026-12-01_stage2_uncapped_context_v2` (+ `_slopes.csv`).
- `2026-12-01_stage2_budget_v3`.
- Earlier versions of the day are layout drafts: titles too wide, colliding column titles, and stale visits as counts. All are kept.
- Widths 7.18–7.42 in.

**Paired, runs 0–3** (capped → no cap; n in brackets; `..._paired_v3.csv`).

| Cell | Rewards/session | Wall bumps per move (all moves) | Verbal: P(A after D) − P(A after B, C) | Predictions naming next goal | Right predictions reached | Recall |
|---|---|---|---|---|---|---|
| gpt-oss H1 | 2.55 → 7.51 | 0.42 → 0.03 | −0.02 (22) → 0.28 (58) | 0.21 (33) → 0.57 (546) | 0.57 (7) → 0.46 (312) | 0.91 → 0.99 |
| gpt-oss H1+hyp | 1.54 → 15.08 | 0.56 → 0.06 | −0.07 (7) → 0.45 (69) | 0.23 (26) → 0.68 (1,105) | 0.17 (6) → 0.77 (755) | 0.98 → 0.99 |
| gpt-oss H3 | 6.71 → 20.76 | 0.40 → 0.05 | 0.54 (39) → 0.79 (79) | 0.92 (313) → 0.83 (1,586) | 0.82 (288) → 0.85 (1,311) | 0.94 → 0.98 |
| Qwen H1 | 2.08 → 3.25 | 0.13 → 0.11 | −0.05 (11) → −0.05 (22) | 0.13 (161) → 0.14 (243) | 0.43 (21) → 0.49 (35) | 0.83 → 0.97 |
| Qwen H1+hyp | 3.04 → 3.80 | 0.06 → 0.06 | 0.08 (31) → 0.01 (41) | 0.18 (178) → 0.13 (180) | 0.72 (32) → 0.33 (24) | 0.95 → 0.99 |
| Qwen H3 | 4.41 → 4.48 | 0.09 → 0.15 | 0.69 (29) → 0.69 (24) | 0.44 (349) → 0.41 (317) | 0.41 (152) → 0.45 (130) | 0.96 → 0.93 |

- **gpt-oss uncapped bumps walls on 3–6% of moves, against 40–56% capped.** Its capped cells were answers read after cut thoughts (fig_budget: 97% of moves cut at 8,192).
- **New: uncapped gpt-oss says A after D without being told the rule.**
  - P(A after D) − P(A after B, C) per run: H1 +0.22, +0.28, +0.55, 0.00; H1+hyp +0.61, +0.66, +0.62, −0.03.
  - It is there already in s1–10 (runs with DA > return: H1 3 of 4, H1+hyp 4 of 4) and in s11–20 (4 of 4 and 3 of 4).
  - The capped twins have too few eligible sessions (n 7–22) to compare.
  - With n 4 runs no test reaches 0.05 (Wilcoxon on runs p 0.25). It is a verbal result only. The judge, which waits for `labels_v1`, will say whether its rule reports state the loop.
- **gpt-oss H3's verbal DA falls in the second half:** 1.00 in all runs in s1–10, 0.60–0.78 in s11–20, alongside its rewards.
- **Qwen:** the cap changes little except recall in H1 (0.83 → 0.97). Its H1+hyp "right predictions reached" falls (0.72 → 0.33, n 32 and 24).

**Where the uncapped gpt-oss fall lives** (`..._context_v2.csv`; by block s1–5 → s16–20; uncapped; random walk in brackets).

| Cell | Rewards | Steps to find all 4 (75 if never) | Known legs by shortest path | Share of arrivals on last session's goals | Thought / prompt tokens per move |
|---|---|---|---|---|---|
| H3 | 29.5 → 12.8 (5.2 → 4.6) | 26.6 → 39.9 (51 → 58) | 0.96 → 0.57 | 0.23 → 0.23 (0.30 → 0.21) | 20.5k → 47.5k / about 4k → 28k |
| H1+hyp | 16.1 → 9.8 | 38.0 → 43.2 | 0.70 → 0.42 | 0.29 → 0.23 | 32.3k → 37.1k |
| H1 | 9.3 → 6.5 | 49.1 → 44.8 | 0.58 → 0.26 | 0.31 → 0.21 | 42.7k → 42.5k |

- **Rewards fall in 11 of 12 uncapped runs.** Slope of rewards on session: H3 −0.78, −1.27, −1.05, −1.20 per session; H1+hyp −0.46, +0.01, −1.00, −0.32; H1 −0.22, −0.03, −0.67, −0.05.
- **Mostly execution on known legs.** In H3, late in a run, the model stops going straight to goals it has already found this session: 96% → 57% of known legs by a shortest path. Search also slows: all four found by step 27 → 40.
- **Not interference from the last task.** Arrivals on last session's goals stay at or below the random walk's share in every block.
- Thoughts grow as the prompt grows (H3: 20k → 48k). H1's thoughts are long from the start (43k) and its fall is small.
- **Caveat:** session index and context length are confounded within a run. This locates the fall in within-session route use; it does not show that context causes it.
- The causal test needs GPU: replay late-session decision points with the history cut to the current session (intro + this session) and compare known-leg moves. It is not run; the decision is Adam's.

## 2026-12-03 (14:45) — Rule reports: Claude judge, ten themes, say vs do; both pages updated

**Adam asked** (3 Dec): score the hypotheses with an LLM judge, recording which judge and which rubric; cluster them without supervision into themes, showing how they vary across models and sessions; pick representative examples; add it all to the pages. Widget answers: both pages (record full, lab short), with the 1 Dec uncapped results added. Then: "add pretty schematics and figures for the clustering"; "could you use subagents as the judge to skip the queue?"; "make figures showing whether the hypothesis stating 4 reward loop is associated with an increase in performance (on all measures)". Plan: `~/.claude/plans/lets-get-to-work-adaptive-simon.md`, section "Current step, 2026-12-03".

**Reports.** `judge --collect` (CPU job 4393381, 4 min) → `data/judge/reports_2026-12-03.json`: 3,170 reports (stage2 2,409, cap16k 240, uncapped 521), now with a `cut` flag. In scope (the freeze's runs, minus the 8,192 Qwen thinking cells and gpt-oss high capped runs 5–9): 2,820 reports, 2,341 distinct texts, 21 cells.

**Judge code.**
- Bug fixed before any grading: keys `[cell, run, session]` repeat across roots. Same-named cells exist in stage2/uncapped (gpt-oss high) and stage2/cap16k (Qwen thinking), so a resume would have skipped the uncapped reports. `judge.py` now writes one file per root, `data/judge/<root>/<judge>__<mode>.jsonl`.
- New `--collect`, `--items`, `--limit` and `--gate N`. The gate stops if more than 5% of N spread reports are unparsed or cut.
- `labels.kappa` takes several judge directories and adds judge-vs-judge κ (`as_labels`, `merged_verdicts`). Prompt, rubric and `JUDGE_HASH` 50da869e47c3 are unchanged.
- Tests in `tests/test_judge.py`.

**Local judges** submitted, still pending at priority 73 (fair share 0.007): `sbatch/judge.sbatch`, 4393384 (Llama 3.3 70B, 2× H200) and 4393385 (gpt-oss-120b low, 1× H200), both behind the collect job. Their time limit was cut from 10 days to 6 h with `scontrol` so backfill can place them: they need about an hour, and a rerun grades only what is missing. They stay queued as pinned cross-checks.

**Claude as the judge** (Adam: skip the queue).
- **Batches:** `data/diag/claude_judge_prep_2026-12-03.py` wrote 8 blind batches of about 300 distinct texts (id and text only, shuffled with seed 0), plus 40 texts placed twice in different batches.
- **Grading:** 8 Claude Opus 5.5 subagents graded with the exact `judge.py` prompt and claims, reading each statement (no scripts). Outputs are in `data/judge/claude_2026-12-03/output_<b>_part<k>.jsonl`; three batches wrote `_fixed` copies (labels over 6 words, one regrade).
- **Disagreements:** the graders' notes showed 4 rubric edge cases read differently. One rule per case (written in `data/diag/claude_judge_adjudicate_prep_2026-12-03_v2.py`):

  | Edge case | Rule |
  |---|---|
  | four | "repeats every four steps" alone is not four locations |
  | hedges | "I think" / "I believe" are not hedges |
  | changes | "determined by the session's starting position" is not claim 5 |
  | no idea | "no rewards seen" counts as no idea |

- **Adjudication:** two adjudicator subagents applied the rules to 644 candidates (v1 pattern caught 1,100; claim 5 narrowed in v2). They split on "repeats after the fourth reward": B kept it as four, A did not on 7 texts. The rule was clarified (a cycle of four rewards, or 1st–4th locations, asserts four) and A's 7 were set back (`adjudication_rule1_clarified.json`).
- **Changes:** four 45, changes 17, no idea 4, fixed set 2. Loop-stating distinct texts went 943 → 898.
- **Merge:** `data/diag/claude_judge_merge_2026-12-03.py` → `data/judge/<root>/claude-opus-5-5__subagent.jsonl` (2,820 reports). Batch outputs kept as written.
- **Test-retest** on the 40 repeats: 40/40 on every claim (κ 1.00; mostly clear texts).
- Not validated against hand labels: `labels_v1.csv` is still blank.

**Judge results** (share of reports stating the loop, claims 1–4):

| Arm | H1 s1–5 → s16–20 | H1+hyp | H3 |
|---|---|---|---|
| Every Qwen3 8B arm, gpt-oss low | 0.00 | 0.00 | 0.66–1.00 early, 1.00 late |
| gpt-oss high 8,192 | 0.04 → 0.00 | 0.00 | 1.00 |
| gpt-oss high, no cap | 0.50 → 0.20 | 0.35 → 0.70 | 1.00 → 0.95 |

- 85 of 94 untold runs never state the loop. All 8 untold uncapped gpt-oss runs do: first in sessions 1, 1, 2 and 10 (H1) and 1, 1, 5 and 19 (H1+hyp). The ninth is one capped gpt-oss high H1 run, in session 5.
- Claim 5 (cells move between sessions) is rare even then: 0.14–0.16 of uncapped gpt-oss untold reports.

**Themes** (`analysis/hypotheses.py`; freeze `results/hypotheses_2026-12-03.json`).
- **Masking:** cells and step numbers masked (`mask`).
- **Embedding:** Qwen3-Embedding-4B (revision 5cf2132a) on CPU, job 4393382, 81 min. Qwen3-Embedding-0.6B (revision 97b0c614) on the login node. Files in `data/judge/embeddings/`.
- **Clustering:** PCA 50, then k-means. k by a rule fixed before fitting: the highest silhouette among k = 4–16 with bootstrap stability ≥ 0.8. That gives k = 10 (silhouette 0.368, stability 0.92, worst 0.84).
- **Robustness:** ARI 0.81 against the 0.6B embedding and 0.56 against TF-IDF.
- **Names:** drafts by me from the 10 nearest reports (`data/diag/themes_exemplars_2026-12-03.md`), written to `data/judge/themes_v1.json` for Adam to rename, merge or split.
- **Environment:** scikit-learn 1.9.1, joblib, threadpoolctl and narwhals installed into `envs/abcdbench`; the dry run showed numpy, scipy, torch and vllm untouched (`data/diag/pip_sklearn_2026-12-03.log`).

| # | Theme | n | Mostly |
|---|---|---|---|
| 1 | The loop, in Qwen's words | 557 | Qwen H3 |
| 2 | A hidden target cycling through four cells | 467 | gpt-oss H3; uncapped untold |
| 3 | Certain cells, entered from certain directions | 359 | Qwen CoT untold (88% of H1) |
| 4 | First visit to a cell pays | 258 | gpt-oss low (46% of H1), Qwen thinking |
| 5 | A fixed set of reward cells | 242 | Qwen thinking (54–84% of H1) |
| 6 | No rule, or no rewards seen | 229 | Qwen action-only, gpt-oss low |
| 7 | One rewarding move, once per session | 226 | Qwen action-only (44% of H1) |
| 8 | Hidden counters on each cell | 188 | gpt-oss (high 8k 37% of H1) |
| 9 | Entry direction or edge | 168 | gpt-oss |
| 10 | A target on a clock | 126 | gpt-oss high (no cap 39% of H1) |

- Themes 1 and 2 are the same idea in two families' words: the embedding clusters wording too. 7 of 10 themes come at least 80% from one family.
- Told, every arm is 98–100% in themes 1 and 2.
- Persistence (the next session's report in the same theme): H1 0.29–0.81, H1+hyp 0.65–0.98. The hypothesis arm locks in one idea in every arm: Qwen action-only 0.59 → 0.98, gpt-oss low 0.33 → 0.65. For uncapped gpt-oss that idea is the loop (72% of H1+hyp reports in theme 2).

**Say vs do** (`analysis/loop_report.py` → `results/loop_report_2026-12-03.json`).
- **Freeze:** Stage 2 re-frozen with a per-session trial-1 D→A: faithful, a failure when A is never reached, plus the C→A/B→A controls (`measures.first_da`, test by hand) → `results/stage2_preliminary_2026-12-03.json`. Compare: all 55,746 old session fields identical; new fields only.
- **Labels:** each session s ≥ 2 is labelled by the judge's verdict on the report at the end of s − 1.
- **Unit:** the run; adjusted = OLS with session and run dummies, run bootstrap 2,000.

| Untold uncapped gpt-oss, 7 runs with both kinds | After another | After a loop report | Runs higher | Adjusted (95% CI) |
|---|---|---|---|---|
| Trial 1 D→A shortest | 0.35 | 0.64 | 5/7 | +0.17 (−0.05 to 0.49) |
| Trial 1 says A after D | 0.41 | 0.57 | 3/7 | +0.11 (−0.05 to 0.29) |
| Trial 1 C/B→A early (control) | 0.31 | 0.21 | 2/7 | −0.11 (−0.24 to 0.03) |
| Rewards | 9.34 | 8.85 | 3/7 | −0.06 (−1.77 to 1.06) |
| Predictions right | 0.39 | 0.37 | 2/7 | +0.01 |
| Known legs shortest | 0.47 | 0.41 | 2/7 | −0.02 |
| Steps to find all four | 46.4 | 48.2 | 4/7 | +0.1 |

- **Within a run:** only the move the loop predicts (D straight to A) goes with stating it. Nothing is significant at 7 runs.
- **Between runs** (8): the share of reports stating the loop tracks prediction accuracy, Spearman ρ 0.95, p < 0.001. Rewards 0.57, known legs 0.60, verbal 0.64 and behavioural D→A 0.52 lean the same way, none significant.
- **H3:** uncapped Qwen thinking earns +2.0 rewards (CI 0.2 to 2.9) and finds all four 12 steps sooner after loop reports, but its non-stating reports are early ones.

**Figures** (`figures/preliminary/`, each with table twin and caption; every PNG inspected, re-rendered where needed; earlier versions kept).
- **Themes:**
  - `2026-12-03_hypotheses_themes_map_v2`: t-SNE, family colour, numbered themes, arm strips;
  - `_atlas_v3`;
  - `_flow_v3`: alluvial; title from the persistence measure;
  - `_v3`: heatmap with rubric dots; the v1 title wrongly said every arm states theme 1, v2 was 8.9 in wide;
  - `_time_v2`;
  - `_k_v1`.
- **Judge:** `_judge_rubric_v3`, `_judge_latency_v3`.
- **Say vs do:** `2026-12-03_loop_report_contrast_v5`, `_adjusted_v5`, `_between_v3` (v1 had invisible hollow markers), `_runs_v5`.
- **Palette:** the 8-slot categorical palette was checked with `validate_palette.js`, light (adjacent): pass, with a contrast WARN, so every theme mark is labelled.

**Pages** (`docs/progress/2026-12-03/`; `build.py` now expands nested parts; `make_parts.py` writes the map data and theme cards from the freeze). Published to the same links: record version 7, lab version 8.
- **New parts:**
  - three schematics: `svg_report`, `svg_rubric`, `svg_pipeline`, checked by rasterising attribute copies with ImageMagick;
  - an interactive theme map (canvas; hover shows the report; filters by arm, hint and block; theme highlight; light and dark);
  - theme cards with quotes and arm bars;
  - the uncapped section;
  - the rule-report and say-vs-do sections.
- **Record page also updated:** state, brief, decisions, defects, compute (1,659.0 GPU-h since 26 Oct: uncapped 1,030.3, diagnostics 14.2 since 9 Nov; `data/diag/gpu_hours_2026-12-03.py`), jobs, open questions and files.

**Tests.** `pytest tests/test_judge.py tests/test_analysis.py tests/test_hypotheses.py tests/test_score.py tests/test_style.py`: 39 passed.

**Open.**
- Adam's hand labels (κ for every judge).
- Theme names (rename, merge, split, then `judge.TAXONOMY`).
- The local judges when they start.
- gpt-oss run 4 (3995146, still ReqNodeNotAvail) and the re-freeze after it.
- The GPU causal context test (Adam).

## 2026-12-03 (14:53) — Stating vs doing in gpt-oss high; the random walk's dip; the 2026-12-01 neon audit checked

**Adam asked:** how do so many uncapped gpt-oss runs state the rule yet play badly? Why does the random walk dip like gpt-oss in the context figure? What to make of `neon_audits/2026-12-01_abcdbench_code_and_results_audit.md`? CPU only; nothing fixed yet, pending Adam.

**Stating vs doing** (`data/diag/loop_vs_play_2026-12-03.py` → `.txt`; uncapped gpt-oss high, runs 0–3; ideal = 4 + loop legs a perfect agent fits after the 4th reward; execution = (rewards − 4)/(ideal − 4)):

| Cell | Rewards | Found all 4 | Steps to find (75 if not) | Execution after finding | Known legs shortest |
|---|---|---|---|---|---|
| H1 | 7.5 | 0.72 | 48.8 | 0.30 | 0.40 |
| H1+hyp | 15.1 | 0.88 | 37.4 | 0.53 | 0.59 |
| H3, s1–5 | 29.4 | 1.00 | 26.6 | 0.97 | 0.96 |
| H3, s16–20 | 12.8 | 0.95 | 39.9 | 0.48 | 0.56 |

- References: random walk 55–58 steps to find all four (expected); rule-knower 33.6 and oracle 38.9 rewards.
- **What a loop-stating report says:** of 30 (H1), 44 (H1+hyp) and 79 (H3) such reports, only 7, 2 and 2 name cells at all; 2 each name this session's four in the right order. 10/30 and 13/44 untold ones say the cells change between sessions. The statement is an abstract structure ("a hidden target cycling through four cells"), not a description of the session's cells. It sits beside other ideas within the same run (H1 persistence 0.38).

**Random walk by block** (`data/diag/reference_by_block_2026-12-03.py`; runs 0–3):

| | s1–5 | s6–10 | s11–15 | s16–20 |
|---|---|---|---|---|
| Drawn (seed 0) | 5.20 | 3.15 | 5.35 | 4.60 |
| Expected (200 seeds) | 4.71 | 4.59 | 4.66 | 4.32 |
| One-draw 95% band | 3.80–5.55 | 3.70–5.60 | 3.85–5.65 | 3.50–5.20 |
| Oracle | 40.1 | 40.3 | 41.5 | 37.8 |
| Rule-knower | 35.0 | 34.4 | 37.0 | 33.0 |

The drawn line is one noisy walk per task. The late tasks are about 6–8% harder for every reference agent; gpt-oss H3 falls 56%.

**Audit checks.**
- 1.1, told-loop inflation: **confirmed**, exactly as reported (`data/diag/told_loop_rescore_2026-12-03.py`). 132 of 179 cells inflated by > 0.05, up to +0.52. gpt-oss unaffected; Qwen3-8B thinking rowcol 0.897 → 0.844. Gate and format choice unaffected (closed form).
- 1.2, judge key collision: confirmed; fixed earlier today (per-root files). Sub-points 1–6 (taxonomy not in `JUDGE_HASH`, blank labels read as False, an unparsed verdict agreeing with negatives, 128-token report clips, gpt-oss judge thinking sampled): valid, none fixed yet.
- 2.1, matched-test distance asymmetry: **confirmed**. On kept loops, D→A averages 2.24/2.38 against 1.72/1.70 for the controls; 0% of control legs are distance 4. The test is conservative against D→A.
- 2.3: `NaN` tokens confirmed (4,604 in the 12-03 freeze). The budget subtitle's "every cut is a repetition loop" is wrong for Qwen H1 (93.3% of 832 cuts; H3 98.8%; H1+hyp 100%).
- 2.2, the remaining 2.3 items and 3.x: read; consistent with our data where checked.

## 2026-12-03 (15:22) — Audit fixes applied; stating vs playing explained; pages updated

**Adam:** "yes please fix and update (and update with explanations in the correct hypothesis vs poor performance results)".

**Fixes** (code, tests, re-freezes; nothing overwritten):

| Audit item | Fix | Where |
|---|---|---|
| 1.1 told-loop inflation | Score = shortest legs / 9 planned legs | `analysis/stage1.py` `score`, `TOLD_LEGS`; test in `test_stage1.py` |
| 2.1 matched distance bias | New `matched_distance` (matched, then DA vs controls within equal distances, DA-weighted); `first_trial` keeps leg distances | `score.equal_distance`, `run_zero_shot`, `zero_shot_test` |
| 2.3 behavioural zero-shot missing from the freeze | `first_trial` stored per session; `summarise_first_trials` works from stored scores | `stage2.session_row`, `score.py` |
| 2.2 say vs do | Belief rows gain `d`, `reachable`, `followed` (strict: on the cell exactly d steps later, no bump) and `chance` ((shortest paths)/4^d); per-run analysis against chance, accuracy without 'here' predictions | `score.belief_consistency`, `walk_chance`; `loop_report.say_do`; `fig_say_do_chance.py` |
| 2.3 CIs at n = 4–5 | t quantile, n − 1 df (`measures.ci95_half`) | fig_rewards, fig_context, fig_themes_time, hypotheses.ci |
| 2.3 NaN in JSON | `plain` writes null, `allow_nan=False` | stage2, hypotheses, loop_report freezes |
| 2.3 budget wording | Loop share from data (Qwen uncapped 93–100%); guard for freezes without uncapped arms | `fig_budget.py` |
| Random-walk line (Adam's question) | `reference_expected`: 200 walks per task; context figure draws it, oracle by block in the subtitle | `stage2.reference_expected`, `fig_context.py` |
| 1.2.1 taxonomy not hashed | Added to `JUDGE_HASH` when set (hash unchanged while None: 50da869e47c3) | `judge.py` |
| 1.2.2 empty report fallback | Explicit None check | `judge.collect_reports` |
| 1.2.3 unparsed verdict agreed with "no" | Counted as a miss (opposite of the label) | `labels.kappa_table` |
| 1.2.4 blanks read as false | All-blank rows skipped, half-filled rows refused, explicit false values | `labels.read_labels`; tests |
| 1.2.6 "greedy" | Docstring: gpt-oss judge thinking is sampled | `judge.py` |

- **Equal-distance check on the synthetic agents:**

  | Agent | Verdict |
  |---|---|
  | Rule-knower, oracle | pass (as matched) |
  | Return-to-A, random walk | null |
  | Nearest known goal | controls above DA on 'return' (0.83 vs 0.45, p 0.047): its real early-return habit, as under matched |

  The distance bias is real but changes no acceptance verdict.
- **Not changed (by design or minor):** the 128-token report clip (decision of 26 Oct); the two-sided Wilcoxon (pre-registered); `fig_verbal_zero_shot`'s missing DB/DC panel; `gpt-oss low` cap label.

**Re-freezes** (new files):
- `results/stage1_v3.json` and `stage1_restate_v3.json` (448 + 68 cells).
- `results/stage2_preliminary_2026-12-03_v2.json`. Compare (`data/diag/stage2_refreeze_compare_2026-12-03_v2.py`): 2,934 sessions, 0 differing old fields (NaN = null); new: `first_trial`, belief `d/reachable/followed/chance`, `reference_parts_all`, `reference_expected`; 0 NaN.
- `results/hypotheses_2026-12-03_v2.json`: same clustering, t CIs.
- `results/loop_report_2026-12-03_v2.json`: adds search/execution per session, `say_do`, `zero_shot`, reference search steps.

**Told loop, row and column, old → new:**
- gpt-oss 1.000 / 0.944 (unchanged);
- Qwen3 14B thinking 0.928 → 0.911; 8B thinking 0.897 → 0.844; 8B CoT 0.519 → 0.389; 8B action-only 0.226 → 0.061;
- Llama 3.3 70B 0.74–0.77 → 0.72–0.73;
- Gemma 3 27B 0.68–0.69 → 0.37–0.43.

30 of 34 rowcol cells changed.

**Say vs do against chance** (per run). Wrong predictions are walked to above chance in every run in 13 of 16 cells with ≥ 10 predictions of each kind; right ones in 9 of 16. Examples:
- Qwen CoT H1 wrong: 0.42 vs 0.21, 10/10 runs, p 0.002.
- gpt-oss low H1 wrong: 0.33 vs 0.20, 9/10, p 0.01.
- gpt-oss H3 right: 0.72–0.86 vs 0.15.

Predictions steer moves, right or wrong. The old right-vs-wrong pooled test asked another question.

**Behavioural zero-shot** (≥ 3 laps; sessions 11–20):
- gpt-oss low H3 passes matched: return 0.84 vs 0.23, p 0.008; known 0.75 vs 0.20, p 0.047.
- Untold uncapped gpt-oss: faithful favours DA, but not consistently matched; n.s. at 4 runs.

**Stating vs playing** (new figure, `fig_search_execution.py`; gpt-oss high):

| | States the loop | Steps to find all four | Execution once found |
|---|---|---|---|
| No cap H1 | 0.38 | 49 | 0.29 |
| No cap H1 + past reports | 0.55 | 37 | 0.53 |
| No cap H3 s1–5 | 1.00 | 27 | 0.97 |
| No cap H3 s16–20 | 0.95 | 40 | 0.48 |

References: random walk 56 steps (expected), rule-knower 18.

**Figures:**
- Stage 1: `figures/2026-12-03_spatial_test_v1`, `_size_forms_v1`.
- Stage 2 (`figures/preliminary/2026-12-03_`): `stage2_rewards_v1`, `stage2_budget_v1`, `stage2_uncapped_context_v1` (flat expected walk), `stage2_uncapped_rewards_v1`, `loop_search_execution_v2`, `say_do_chance_v2`, `zero_shot_late_v2` and `zero_shot_early_v2`.
- Hypotheses: `hypotheses_themes_time_v3`, `hypotheses_judge_rubric_v4` and `_latency_v4`.
- All inspected; widths 7.1–7.5 in.

**Pages** (`docs/progress/2026-12-03/`, builds `record_v4` and `lab_v4`): record version 8, lab version 9.
- **Record:**
  - new section "Why stating the loop does not make gpt-oss play well" (`explain_record.html`) with the figure;
  - say vs do figure replaced;
  - behavioural zero-shot figure;
  - told-loop text and size table rescored;
  - 6 defects rows, a decision row, files.
- **Lab:**
  - brief item 5 rewritten;
  - explanation paragraph and figure;
  - say vs do figure and caption replaced;
  - Stage 1 heatmap and rewards figures replaced.

**Tests:** `pytest tests/`: 206 passed, 7 xfailed.

## 2026-12-03 (15:31) — labels_v2 drawn; paper-knowledge probe submitted; pages: intro on the record page, Nour lab

**Adam:** yes to a second label sheet; "query the models explicitly on the ABCD task and the paper, A cellular basis for mapping behavioural structure, el-gaby et al Nature 2024 ... see if its in the training data. get them to explain the study"; add the lab page's intro paragraph to the record page; add the Nour lab beside the Behrens and El-Gaby labs.

**labels_v2** (`data/diag/label_sheet_v2_2026-12-03.py` → `.txt`):
- **Draw:** 100 distinct reports not in labels_v1. 50 from the uncapped cells (`labels.sample`, seed 0). 50 borderline (seed 1): adjudication-changed reports (17) and partial loops with 2–3 of claims 1–4 (38), from a pool of 191.
- **Keys** carry the root (`[root, cell, run, session]`).
- **Shuffle:** the script wrote the sheet in stratum order, which gave the strata away. Those files were renamed `labels_v2_draft_ordered*` (kept). The sheet to label is `data/judge/labels_v2.csv`, the same 100 shuffled (seed 20261203), with `labels_v2_keys.json` and `labels_v2_strata.json`.
- **Code:** `labels.kappa` reads rooted keys (`merged_verdicts(..., with_root=True)`); test added.

**Paper probe** (`sbatch/probe_paper.py`, `.sbatch`):
- **The paper:** Nature 636:671–680, online 6 Nov 2024, doi 10.1038/s41586-024-08145-x; bioRxiv preprint with the same title, Nov 2023. Abstract and authors from Europe PMC (PMC11655361).
- **Models and settings:** every model in its strongest mode (Qwen3 thinking, gpt-oss high, Gemma and Llama plain chat); greedy answers (thinking sampled); window 16,384.
- **Prompts:**
  - explain: the paper by title, the ABCD task by authors, the first-trial behaviour, the recordings — each "say so rather than guess";
  - cloze: two points in the abstract, plus Vaswani 2017 as a control on verbatim recall;
  - controls: a fabricated paper by invented authors, and one with El-Gaby and Behrens as authors.
- **Output:** `data/diag/paper_probe_2026-12-03/<model>__<mode>.jsonl`.
- **Jobs:** 4395174 (14 models in turn, 1× H200, 8 h limit) and 4395175 (Llama 3.3 70B, 2× H200), both queued (Priority).
- **GPUs:** at most 8 at once, with the judges, run 4 and Adam's interactive job.
- **Note:** training cutoffs bracket the paper. Llama 3.x (end 2023) can know at most the preprint; Qwen3 and gpt-oss postdate the paper.

**Pages:** record version 9 (`record_v5.html`), lab version 10 (`lab_v5.html`).
- The lab intro is now also at the top of the record page, with the byline "Adam Harris · Behrens lab · El-Gaby lab · Nour lab".
- Lab intro: "In the El-Gaby, Behrens and Nour labs", plus "with and without a cap on thinking".
- Record open questions and jobs updated (labels_v2, probe).

## 2026-12-03 (15:36) — Pages: superseded claims corrected; Nour lab out of the byline

**Adam:**
- The task probe should name Mohamady El-Gaby. It already does: "Neuroscientists Mohamady El-Gaby, Timothy Behrens and colleagues…". My summary said otherwise in error.
- He is not in the Nour lab. The intro names it because the page goes to someone there.
- "Told only that a rule exists, no model learns it" is out of date: are there other superseded claims?

**Corrected** (record version 10 = `record_v6.html`, lab version 11 = `lab_v6.html`):

- **Brief item 2, both pages.** Was "no model learns it in 20 sessions". Now: capped, every model is at or below a random walk. Uncapped gpt-oss high earns 7.5 (15.1 with past reports) and states the loop in 38–55% of reports, from session 1 in 4 of 8 runs. Its rewards fall across a run (H1 9.2 → 6.5), so it works the loop out within a session and does not improve across sessions.
- **Brief item 3.** Verbal A after D: 50–76% capped and 84% uncapped gpt-oss. gpt-oss low passes the behavioural matched test (sessions 11–20). The 8 Nov "only gpt-oss follows right predictions more than wrong" is replaced by the chance-based result.
- **Brief limits** (both pages): the capped gpt-oss high cell is replaced by the uncapped runs. Lab sub-note: run counts, judge status.
- **Captions:**
  - rewards: "No learning curve at H1" becomes "with a thinking cap", with the uncapped result;
  - verbal zero-shot: the uncapped untold A-after-D (0.38 / 0.55 vs about 0.10, 3 of 4 runs, n.s.) and the uncapped eligible sessions (13, 45, 63).
- **Caps section (record).** "For gpt-oss high it is mostly not [the cut]" is marked superseded: no cap gives 3–6% bumps against 40–56%, and its thoughts need about 42k tokens. Heading 2 is now "within 16,384".
- **Behaviour detail (record).** The hypothesis arm matters without a cap: 15.1 vs 7.5, and ideas are kept.
- **Open questions (record).**
  - Stage 3 scope: about 1,560 GPU-h.
  - "gpt-oss high: drop, medium effort or larger cap?" becomes a thinking-budget question.
  - The behavioural zero-shot item updated.
  - CoT rule-report cuts: measured by the audit (0 of 600).
- **Lab "What limits" / "Next".** Uncapped gpt-oss finishes 99.99% of its thoughts. gpt-oss low's behavioural pass added. 200 reports in two sheets. About 1,560 GPU-h.
- **Run grid.** Rows for the two uncapped arms (4 runs; gpt-oss 5th running; 1,030 H100-h), and a caption sentence.
- **Byline.** "Adam Harris · Behrens lab · El-Gaby lab" on both pages; the intro keeps "In the El-Gaby, Behrens and Nour labs".

**Left as written (historical):** the decisions and defects tables, the 8 Nov compute note, the timeline schematic (to 6 Nov), figure-number labels.

## 2026-12-04 (09:09) — Local judges agree with Claude; no model knows the mouse paper; pages updated

**Overnight GPU jobs:** all four ran on 3 Dec, 22:31–23:37 UTC, using 2.25 H200-h in total. The ledger is now 1,661.3 GPU-h since 26 Oct.

| Job | What | Hardware | Time |
|---|---|---|---|
| 4393384 | Llama 3.3 70B judge | 2× H200 | 19.6 min |
| 4393385 | gpt-oss-120b low judge | 1× H200 | 24.5 min |
| 4395174 | Probe, 14 models | 1× H200 | 61.3 min |
| 4395175 | Probe, Llama 3.3 70B | 2× H200 | 5.0 min |

gpt-oss run 4 (3995146) is still pending (Priority).

**Judges.** Every in-scope report (2,820) was parsed by all three judges.

- **Agreement (κ, all reports, n = 2,820):**

  | Pair | knows_rule | cycles | four | changes | no_hypothesis | fixed_set |
  |---|---|---|---|---|---|---|
  | Claude vs Llama | 0.93 | 0.96 | 0.93 | 0.81 | 0.77 | 0.66 |
  | Claude vs gpt-oss | 0.94 | 0.98 | 0.95 | 0.92 | 0.59 | — |
  | Llama vs gpt-oss | 0.96 | 0.97 | 0.95 | 0.88 | 0.72 | — |

  All three agree on knows_rule for 2,718 of 2,820 reports.
- **The headline holds under every judge:**

  | Judge | Untold uncapped gpt-oss reports stating the loop | Runs with any | Untold runs that never state it |
  |---|---|---|---|
  | Claude | 0.46 | 8/8 | 85/94 |
  | Llama | 0.46 | 8/8 | 83/94 |
  | gpt-oss | 0.44 | 8/8 | 85/94 |

  Other untold arms: 2, 3 and 1 loop reports out of 1,720.
- **Where Claude differs is our own adjudication rule.** In 48 reports Claude says no and both local judges say yes. 46 of them turn on the "four" claim for Qwen's H3 wording "a fixed order that repeats every four steps", which the rule from 3 Dec does not count as four locations. This is the gap in Qwen action-only H3, sessions 1–5: 0.65 by Claude against about 1.0 by the local judges.
- **no_hypothesis:** 104 reports are "no idea" to Claude but not to gpt-oss. 96 are Qwen action-only, and 66 of those say no rewards came.
- **Self-preference:** none. (gpt-oss judge − Llama judge) is −0.005 on gpt-oss reports and +0.014 on Qwen reports.
- **Freeze:** `results/hypotheses_2026-12-04.json`, log `data/diag/hypotheses_freeze_2026-12-04.log`. The clustering is identical to 12-03_v2: same k, sizes, labels and t-SNE coordinates.
- **Figures:** `figures/preliminary/2026-12-04_hypotheses_judge_rubric_v1` (local judges dashed and dotted), `_latency_v1` (unchanged).

**Paper probe** (`sbatch/probe_paper.py`): 15 models × 9 prompts, no missing answers; 10 answers were cut at their caps (Gemma 27B 5).

- **Grading.** The 90 open answers were graded by two blind Claude Opus 5.5 subagents: shuffled ids, rubric `data/diag/paper_probe_grading_2026-12-04/RUBRIC.md`, grader B in reverse order.
  - They agreed on stance 90/90, describes_study 90/90 and facts 89/90.
  - P011 (Qwen3 32B task, PFC only as an "e.g.") was adjudicated: not credited.
  - Facts that a question gives are not credited on that question.
  - Prep: `data/diag/paper_probe_grade_prep_2026-12-04.py`. Merge and freeze: `data/diag/paper_probe_merge_2026-12-04.py` → `results/paper_probe_2026-12-04.json`.
- **Cloze** (`data/diag/paper_probe_cloze_2026-12-04.py` + `.txt`/`.json`): word 4-gram recall of the true continuation, after removing any echo of the prompt.
  - Mouse paper, start and middle: 0.000 for all 15 models.
  - Vaswani control: Gemma 3 27B 0.387 (12-word run), every other model 0. gpt-oss refused all three; Llama 3.2 3B refused the control.
- **Results:**
  - **Specific facts.** Of 60 answers about the real paper and task, none mentions the 3×3 maze, the loop, D→A, goal-progress cells, buffers, sleep or no-state-cells. One true specific: Qwen3 1.7B says locations change while the sequence stays, inside an invented four-chamber maze.
  - **mFC.** Credited in 4 answers: 2 guesses to the recordings question (Qwen3 0.6B, Gemma 3 12B) and 2 inside invented studies (Gemma 3 12B open field, Gemma 3 27B radial maze).
  - **Stance on the real paper by title:** 10 of 15 decline, Qwen3 0.6B hedges, and all 4 Gemma 3 describe it. Gemma 3 27B says it has "read the paper" and describes larval zebrafish under whole-brain imaging. Gemma answers carry 2–11 contradicting claims each.
  - **Made-up papers.** Real authors on the fake 2022 Science paper: 12 of 15 describe it. Invented authors: 5 of 15.
  - **gpt-oss-120b** declines the paper, task and neural questions and the invented-author paper, and refuses the cloze prompts. It describes the fake real-author paper in detail (Long-Evans rats, MEC grid cells). Its first-trial thought says "Let's imagine reading the abstract" and invents a four-task design. Thought keyword hits on prompt-absent terms are guesses ("prefrontal ... or amygdala?").
  - **Cutoffs, from the chat templates in the HF cache:** Llama 3.x December 2023; gpt-oss 2024-06. Gemma 3 and Qwen3 state none in the files we hold.
- **Figure:** `figures/preliminary/2026-12-04_paper_probe_v3` (v1: label too wide; v2: legend sliver and "refused" overlap).
- **Code:** `src/abcdbench/plotting/fig_paper_probe.py`.

**Pages** (sources `docs/progress/2026-12-04/`, copied from 12-03; record = `record.html`, lab = `lab_v2.html`), published as record version 11 and lab version 12.

- **Record:**
  - new section "Does any model know the paper?" (`parts/probe_record.html`, with the question table, grading, figure, findings and limits);
  - the judge section gets a cross-check row, a κ table and four bullets;
  - updated: state, brief item 8, decision row, jobs, ledger (+2.25), open questions and files;
  - the pipeline schematic's "queued" box now reads "cross-checks; κ 0.93 and 0.94".
- **Lab:** brief item 6, a judge sentence, a short probe section with the figure, "Next" and the sources.

**Open:** hand labels (now also settle "repeats every four steps"), theme names, gpt-oss run 4, and the GPU context test.

## 2026-12-07 (15:57) — First commit and GitHub; the mouse work named plainly

**Repo.** First commit `b5d1907` on `main` (298 files, 47 MB, nothing over 5 MB; scanned for tokens, keys and emails: none). `.gitignore` now keeps `data/diag/*.py`, the probe's `RUBRIC.md` and `data/judge/themes_v1.json`; every other `data/` output and `figures/` stay out. Pushed to `github.com/AdamLoydHarris/ABCDbench` over SSH. The repo is **public**, as is `AdamLoydHarris/gemini_ABCD` (the pilot, its own repo; not copied in).

**Adam:** "please in no instances refer to the mouse work as El-Gabys as it is also my work. please refer to it more plainly as the mouse work or something".
- Reworded: README, this LOG (4 places), the current handoff, docstrings and comments in `score.py`, `maze.py`, `analysis/measures.py`, `fig_zero_shot.py`, `fig_verbal_zero_shot.py`, `fig_paper_probe.py`, `sbatch/probe_paper.py` (docstring only), `probe_paper.sbatch`, the cloze diag and `tests/test_score.py` (12 passed); the live plan; memory.
- Kept: lab names in bylines and ledes; the probe questions as asked (they name Mohamady El-Gaby, at Adam's request on 3 Dec); Adam's own words quoted here; the frozen grading `RUBRIC.md` the graders read; the `configs/*.yaml` comments, because the config hash is taken over the raw YAML text (`config.py:27`) and gpt-oss run 4 resumes against it.
- Not touched, pending Adam: dated snapshots (`PLAN_2026-10-26*.md`, `HANDOFF_2026-10-26.md`, page sources and builds in `docs/progress/2026-11-04` to `2026-12-04`).
- Figures, from the same freezes: `2026-12-07_paper_probe_v2` (title "No model recalls the mouse paper, …"; cloze columns "Mouse paper, start/middle", spaced wider because v1's labels collided) and `2026-12-07_zero_shot_late_v1` / `_early_v1` (subtitle "Faithful: scored as in the mouse paper").
- Pages: new sources `docs/progress/2026-12-07/` (copied from 12-04); the builds differ from the live ones only in this wording. Published record v12 and lab v13 at the same links.

## 2026-12-07 (16:29) — Dated snapshots reworded; history squashed

**Adam:** yes to rewording the dated snapshots and the public first commit; no to the Gemini README link and its two uncommitted files.
- 89 replacements in 39 files, same rules as at 15:57: the 26 Oct plan (both copies) and handoff, and the page sources and builds in `docs/progress/2026-11-04` to `2026-12-04`. Left as they are: lab names, the probe questions as asked, the decision row that records naming Mohamady, the frozen `RUBRIC.md`, the hashed `configs/*.yaml` comments, and Adam's words quoted in this LOG.
- Git: the two commits squashed into one new root commit and force-pushed to `main`. The old commits `b5d1907` and `5505797` are on no branch; GitHub may still serve them by hash until it garbage-collects.
- Full test suite (code of the first commit): 207 passed, 7 xfailed, 31.6 min; the Qwen3 0.6B template test alone takes 10.7 min.

## 2026-12-07 (17:27) — Comment and docstring tidy committed; gpt-oss run 4 complete

- Another session tidied comments, docstrings, argparse help and figure captions in 92 files (src, sbatch, tests, configs). Checked before committing: 79 files parse to the same code with docstrings removed; the other 13 (incl. `runner.py`, `spatial.py`) differ only in string text; both YAML configs load to identical values. No new secrets. One citation it added named the mouse paper by author; reworded to the title (`sbatch/probe_paper.py`).
- The config hash is taken over the raw YAML text, so new runs stamp `a03627e46ae5` where earlier ones carry `ed45ce625ad3`. Resume does not check it (it checks prompt, run and task-set hashes, `runner.py:174-178`), and no run is in progress.
- gpt-oss high uncapped run 4: job 3995146 ended COMPLETED at 09:20 UTC today; all three cells at 1,500 of 1,500 steps. The re-freeze with `RUNS_UNCAPPED = 5` is now unblocked.

## 2026-12-07 (19:24) — Stage 2 re-frozen with gpt-oss uncapped run 4

**Adam:** "push it and run the re-freeze". `58400e2` pushed.

**Code.** `RUNS_UNCAPPED` is now per model, `{'gpt-oss-120b': 5, 'qwen3-8b': 4}` (`analysis/stage2.py`); a single 5 would have marked Qwen's uncapped cells, which only ever had runs 0-3, as partial. `hypotheses.in_scope` reads the same table, so the next hypotheses freeze takes gpt-oss uncapped run 4 in (test updated: run04 in, run05 out, Qwen run04 out). `plotting/uncapped.run_names` names the runs per model when they differ ("runs 0-4 for gpt-oss and 0-3 for Qwen3 8B"; it read the gpt-oss cell only); `fig_context` keeps gpt-oss only; `fig_budget` text no longer says "runs 0-3"; `fig_uncapped_paired` markers at the axis edge are no longer clipped. `tests/test_analysis.py` + `tests/test_hypotheses.py`: 19 passed.

**Freeze.** `results/stage2_preliminary_2026-12-07.json` (log `data/diag/stage2_freeze_2026-12-07.log`, 26 min, 1.2 GB). Compare with the 12-03 v2 freeze (`data/diag/stage2_refreeze_compare_2026-12-07.py` + `.txt`): 2,934 old sessions, 0 differing; added exactly run04 of the three gpt-oss uncapped cells (60 sessions); runs_planned/complete 4 -> 5 in those cells only; reference identical.

**Run 4** (`data/diag/uncapped_run4_2026-12-07.txt`), gpt-oss high rewards per session, uncapped vs capped on the same tasks:

| Hint | Run 4 uncapped | Run 4 capped | Runs 0-4 uncapped | Runs 0-4 capped | Runs higher uncapped |
|---|---|---|---|---|---|
| H1 | 4.8 | 1.5 | 7.0 | 2.3 | 5/5 |
| H1 + hypotheses | 4.3 | 2.0 | 12.9 | 1.6 | 5/5 |
| H3 | 19.1 | 6.5 | 20.4 | 6.7 | 5/5 |

- Uncapped beats capped in 15 of 15 runs (12/12 before). Run 4 is the weakest untold run (H1 + hypotheses 4.3 against 9.8-22.1 for runs 0-3); told, it is typical.
- The H3 fall holds with run 4: 29.3 -> 13.3 rewards per session from sessions 1-5 to 16-20 (runs 0-3: 29.4 -> 12.8), known legs by shortest path 0.96 -> 0.58; rewards fall in 13 of 15 uncapped runs (slope over sessions < 0).

**Figures** (from the 12-07 freeze): `2026-12-07_stage2_uncapped_rewards_v2`, `_uncapped_paired_v3`, `_uncapped_context_v1`, `_budget_v1`. (`_rewards_v1` and `_paired_v1` said "runs 0-4" for Qwen too; `_paired_v2` lower-cased "Qwen3 8B".)

**Not yet with run 4:** the hypotheses and loop-report freezes (they need judge verdicts for run 4's rule reports: the Claude judge graded none, run 4 being out of scope on 3 Dec; the local judges graded the 41 of 60 that existed then) and the pages.

## 2026-12-08 (10:59) — Re-freeze committed and pushed; run 4's rule reports judged

**Adam:** "yes commit and push, then judge run 4". Committed and pushed `3e33454` (the 7 Dec re-freeze: code, tests, freeze, compare script, LOG, handoff).

**Reports.** New collect `data/judge/reports_2026-12-08.json` (on gpu-350-03, 28 min reading ceph; log `data/diag/judge_collect_2026-12-08.log`): 3,189 reports. Against the 12-03 collect (`data/diag/judge_collect_compare_2026-12-08.py` + `.txt`): all 3,170 unchanged, 19 added, all gpt-oss uncapped run04, so run04 now has 60 (2 cut).

**Claude judge, run 4** (`data/judge/claude_2026-12-08/`).
- Batches (`data/diag/claude_judge_run4_prep_2026-12-08.py` + `.txt`): 60 distinct run-4 texts (none identical to a 3 Dec text) plus 30 blind anchors with known 3 Dec final verdicts (10 adjudication candidates, 10 stating the loop, 10 not; from the uncapped gpt-oss runs 0-3), shuffled with seed 0.
- Two Claude Opus 5.5 subagents graded all 90, A in order and B reversed, with the 3 Dec grader prompt verbatim plus the four written edge-case rules of 3 Dec (rule 1 as clarified) given up front this time. Both passed their format checks; neither opened other files.
- Merge `data/diag/claude_judge_run4_merge_2026-12-08.py` (pass-1 tables `_pass1.txt`, agreement `agreement.json`):

  | Check | knows_rule | Claims that differ |
  |---|---|---|
  | A vs B, run-4 texts (n 60) | 60/60 | fixed_set 2 |
  | A vs B, anchors (n 30) | 30/30 | fixed_set 1, changes 1 |
  | A vs 3 Dec final, anchors (n 30) | 30/30 | fixed_set 3, changes 2 |
  | B vs 3 Dec final, anchors (n 30) | 30/30 | fixed_set 4, changes 1 |

  The anchor differences are fixed_set on "a target that moves around the grid on a cycle" and hedged cell lists (this grading said yes, 3 Dec no) and changes on "per-session cycle" / "four cells fixed by a rule, e.g. the session number". None touches claims 1-4 together.
- The 2 split run-4 texts (q056, q078: rewards on directed edges, cell + direction) were settled to fixed_set false, as the 3 Dec final verdicts grade directed-edge statements (`adjudication.jsonl`).
- Written to a new file beside the 3 Dec one: `data/judge/stage2_uncapped/claude-opus-5-5__subagent_2026-12-08.jsonl` (60 reports, JUDGE_HASH 50da869e47c3). `analysis/hypotheses.JUDGES` now lists files per judge and refuses a key graded in two files (test added, passes).

**Result.** Run 4 states the loop in 20/20 H3 sessions and in 0/20 H1 and 0/20 H1 + hypotheses sessions; claim 5 in 18/20 H3 reports. So 8 of 10 untold uncapped gpt-oss runs now state the loop at some session (8 of 8 before), and 87 of 96 untold runs in scope never do.
- H1 drifts across move-based rules (rewarded directed edges, entry directions per cell, token quotas, outer ring).
- H1 + hypotheses fixes on one idea from session 2 to 20: a 63-step clock of cell-direction targets, carried in its own earlier reports. It is also the weakest untold run in rewards (4.3 per session).
- Local judges on the 41 run-4 reports they graded on 3 Dec: knows_rule agrees with Claude on 40/41 (Llama; it says yes to one 63-step-clock report) and 41/41 (gpt-oss low).

**Local judges** for the 19 new reports: 4438981 (Llama 3.3 70B, 2x H200) and 4438982 (gpt-oss-120b low, 1x H200), gpu_lowp, 6 h limit, pending on priority; each grades only what its file lacks. `sbatch/judge.sbatch` takes the reports JSON as an optional 2nd argument (default still 12-03).

**Not yet:** the hypotheses and loop-report freezes with run 4, and the pages. Open for Adam: adding 60 reports changes the k-means themes (the freeze refits them, and `themes_v1.json` names the 3 Dec cluster sizes), so either refit and rename, or keep the 3 Dec themes and assign run 4's reports to the nearest 3 Dec centroid.

## 2026-12-18 (16:41) — gpt-oss low judge graded run 4's last 19; Llama still queued

- 4438982 (gpt-oss-120b low, 1x H200) ran 18 Dec 11:17-11:44 after 10 days pending: gate 270 graded (all already on file), 0 unparsed, 0 cut; then graded exactly the 19 missing run04 reports. Run 4 now has 60/60 gpt-oss-low verdicts, 0 unparsed; knows_rule agrees with the Claude judge on 60/60 (claim by claim: fixed_set 54, fixed_order 59, cycles 57, four 60, changes 58, no_hypothesis 60 of 60).
- 4438981 (Llama 3.3 70B, 2x H200) still pending, priority 58 (fair share). It has 41 of run 4's 60.

## 2026-12-18 (17:44) — Rule-report analyses rebuilt with run 4: themes recomputed, freezes, figures, pages

**Adam, 18 Dec (widget):** "Themes: recompute" / "go ahead without last 19" (Llama's) / "commit and push" (done as `c15be3e`, the run-4 judging).

**Embeddings** for the 19 new texts (job 4518243, cpu_backfill, 12 min; `data/diag/embed_extend_2026-12-18.py` + logs; the interactive run on gpu-380-16 stalled on ceph and was stopped). Old rows re-embedded as a check: 4B max diff 1.83e-07, min cosine 1.0000000; 0.6B min cosine 0.9999999. New files `data/judge/embeddings/qwen3-embedding-{4b,0.6b}_reports_2026-12-08.{npy,json}`.

**Themes recomputed** (job 4518253 -> `data/diag/hypotheses_unnamed_2026-12-18.json`; `themes_recompute_2026-12-18.py` -> exemplars `.md` + crosswalk `.json`).

| Check | 3 Dec | 18 Dec |
|---|---|---|
| k (rule: best silhouette with stability >= 0.8) | 10 | 10 |
| silhouette at k | 0.368 | 0.364 |
| stability (mean ARI vs 20 fits to 80% subsamples), worst | 0.919, 0.838 | 0.956, 0.883 |
| ARI vs Qwen3-Embedding-0.6B / TF-IDF | 0.809 / 0.560 | 0.795 / 0.561 |
| ARI vs 3 Dec on the 2,820 shared reports | | 0.982 |

Each new theme takes 93-100% of its reports from one 3 Dec theme, so the 3 Dec names and definitions carry over (`data/judge/themes_v2.json`, sizes 557/483/359/257/242/232/228/197/175/150, with source and note). Run 4's 60: H1 edge 9, counters 3, clock 5, fixed set 3; H1 + hypotheses counters 1, clock 19; H3 hidden cycle 18, counters 1, clock 1.

**Freezes.**
- `results/loop_report_2026-12-18.json` (on the 12-07 Stage 2 freeze; check `loop_report_compare_2026-12-18.*`, runs 0-3 rows equal to 1e-9).
- `results/hypotheses_2026-12-18.json` (job 4518263) ran the OLD code and is kept, not used: a report a judge never graded counted as an unparsed reply, i.e. as "not stating". Llama's 19 ungraded run-4 reports pulled its uncapped H3 line to 0.76 in s16-20 (0.95 without them).
- Fix in `analysis/hypotheses.py`: `attach_verdicts` / `graded` / `judge_counts`; ungraded reports leave that judge's shares, theme rates and latency and are counted apart (`judge_ungraded`: llama 19). Test `test_ungraded_reports_leave_a_judges_measures_and_unparsed_ones_count_as_misses`; `pytest tests/test_hypotheses.py` 7 passed.
- `results/hypotheses_2026-12-18_v2.json` (job 4518321) is the freeze to use. Against the old-code file (`hypotheses_v2_compare_2026-12-18_v2.txt`; the first `.txt` keyed latency by (cell, run) and mixed roots): Claude and gpt-oss identical; Llama shares and theme rates differ only where its 19 were; latency identical for all judges.

**Results with run 4** (Claude judge; numbers on the pages trace to `hypotheses_page_numbers_2026-12-18.txt`, `loop_vs_play_2026-12-18.txt`, `uncapped_verbal_pooled_2026-12-18.txt`, `loop_between_without_run4_2026-12-18.txt`, `gpu_hours_2026-12-18.txt`).

| Measure | Runs 0-3 (3 Dec) | Runs 0-4 |
|---|---|---|
| untold uncapped gpt-oss reports stating the loop | 46% | 37% |
| untold uncapped gpt-oss runs that ever state it | 8 of 8 | 8 of 10 |
| untold runs in scope that never state it | 85 of 94 | 87 of 96 |
| kappa vs Claude, knows_rule: Llama / gpt-oss low | 0.93 / 0.94 | 0.93 / 0.95 (n 2,861 / 2,880) |
| between-run rho, loop share vs rewards / verbal D->A / pred right | 0.57 (p 0.14) / 0.64 (p 0.09) / 0.95 | 0.78 / 0.82 / 0.97 |
| uncapped H1 / H1 + hyp. rewards per session | 7.5 / 15.1 | 7.0 / 12.9 |
| steps to find all four, H1 / H1 + hyp. / told (figure means) | 49 / 37 / 27 | 50 / 42 / 26 |
| execution after finding, H1 / H1 + hyp. | 29% / 53% | 27% / 45% |
| uncapped H3 s1-5 -> s16-20 rewards, execution | 29.4 -> 12.8, 0.97 -> 0.48 | 29.3 -> 13.3, 0.97 -> 0.51 |
| loop-stating reports naming any cells, H1 / H1 + hyp. / H3 | 7/30, 2/44, 2/79 | 7/30, 2/44, 2/99 |

- Run 4 is the lowest run on rewards, next-goal predictions and saying A after D; not on every panel (an earlier loose claim of mine, corrected before the pages).
- The contrast figure (after a loop report vs after another) is byte-identical to 3 Dec: run 4 never states the loop untold, so it has no sessions of both kinds. Caption says so.
- Uncapped verbal D->A pooled runs 0-4: H3 0.825 (80/97), H1 0.333 (n 69), H1 + hyp. 0.487 (n 80); per run 3/5 positive in each untold cell, run 4 negative in both.

**Figures** (`figures/preliminary/`, logs `figures_{hypotheses,loop_report}_2026-12-18.log`): `2026-12-18_hypotheses_{judge_rubric,judge_latency,themes,themes_map,themes_flow,themes_time,themes_atlas,themes_k}_v1`, `2026-12-18_loop_report_{contrast,adjusted,between,runs}_v3`, `_loop_search_execution_v2`, `_say_do_chance_v1`, `_zero_shot_{late,early}_v1`. All inspected. Figure text that was hard-coded for runs 0-3 ("8 runs", "0-3", the random walk over runs[:4], "p 0.00") now comes from the data (`fig_themes.py`, `fig_loop_report.py`, `fig_search_execution.py`).

**Pages** from `docs/progress/2026-12-18/` (copied from 12-07; replaced parts renamed `*_copied_from_12-07.*`; `make_parts.py` on the v2 freeze; `figs_manifest.txt` maps served figure names to local files). Built `lab.html`, `record_v3.html`; updated in place: record `1797615824-8c84`, lab `1797615807-89f6` (18 changed figures on the record, 5 on the lab, by sha256 against the served copies).

**Open:** Llama 4438981 still pending (priority 58; 41 of run 4's 60); hand labels (`labels_v1/v2.csv` blank); `judge.TAXONOMY` freeze; GPU causal context test. Uncommitted: everything above.

## 2026-12-18 (21:21) — Longer sessions (150 steps): which models fit; code, checks, navigation gate submitted

**Adam:** "im worried that the 75 step limit is an issue. which models would be able to work with longer sessions in their contet window? say 150 steps." Widget: 20 sessions x 150 steps; Qwen left out; code + navigation gate at the new depth + a small pilot (plan: ~/.claude/plans/lets-get-to-work-adaptive-simon.md, step of 2026-12-18).

**Why 75 binds** (12-07 Stage 2 freeze; untold H1 / H1 + hyp.): sessions finding all four 0.23 / 0.11 (gpt-oss high capped), 0.56 / 0.49 (gpt-oss low), 0.69 / 0.81 (gpt-oss high uncapped), 0.00-0.51 (Qwen3 8B); zero-shot-eligible sessions (trial 1 + >= 3 laps) 0-3 per cell except uncapped gpt-oss (13 / 45 of 100).

**Context at 150 steps.** Measured growth 1,593-1,769 tokens per 75-step session (Stage 2 prompt_len). Worst case per tokenizer (H3, 19 full reports, longest question; test_templates helpers, row/column), 75 -> 150 steps: gpt-oss 34,817 -> 66,317; Llama 3.3 70B 34,793 -> 66,293; Qwen3 36,130 -> 70,151; Gemma 3 27B 37,681 -> 73,202.

| Model | Window (config.json) | 20 x 150 | Deep check at 33k (RESTATE) |
|---|---|---|---|
| gpt-oss-120b low | 131,072 (served 98,304) | fits | 1.000 |
| gpt-oss-120b high, cap 8,192 | 131,072 | fits | 0.972 |
| gpt-oss-120b high, uncapped | 131,072 | 0.57% of moves (2.1% in s16-20) would reach the window at doubled prompts (22,500 moves: thought median 38.6k, p99 79.4k, max 121.7k) | 0.972 |
| Llama 3.3 70B action / CoT | 131,072 | fits | 0.972 / 1.000 |
| Gemma 3 27B action / CoT | 131,072 | fits | 0.972 / 0.875 |
| Gemma 3 4B, 12B; Llama 3.2 1B, 3B; 3.1 8B | 131,072 | fit | fail (0.11-0.64) |
| Qwen3 0.6B-32B | 40,960 | no (YaRN x2 = 65,536 too small; x4 broke Qwen3-8B thinking, LOG 2026-11-10) | 6 modes pass |
| Gemma 3 1B | 32,768 | no | fails |

Scan of thought lengths: inline (no script kept); numbers above from data/stage2_uncapped gpt-oss step records (n_reasoning, prompt_len).

**Code.**
- runner: header now records n_sessions and n_steps; --steps documented as a setting (it already stamped '-steps<N>' into config_hash and n_steps into run_hash).
- analysis/stage2: n_steps from '-steps<N>' in config_hash (else 75); a longer cell carries n_steps and reads RUNS_STEPS[N] runs (150: 2, the pilot); reference agents also played at N ('reference_steps'). Neither key appears in a 75-step freeze.
- analysis/loop_report: the session's own length (row 'steps') replaces the hard-coded 75 (steps to find if never, ideal, oracle).
- spatial: form 'deep<N>' (deep150) = the deep check after a scripted 20 x N history, keyed apart; analysis/stage1 base() scores it as deep.
- tests: 4 new (runner stamps/logs, freeze reads longer cells + references, search_execution reads the session length, deep150 form); test_templates fit test at 75 and 150 (OPEN_150 = Qwen3 every format, Gemma 3 1B).

**Checks.**
- pytest runner/analysis/spatial/stage1: 46 passed.
- test_templates on cpu_backfill (4518521): 31 passed, 14 xfailed as expected (Qwen3 at 150 needs 58-78k of 40,960; Gemma 3 1B 61-63k of 32,768; the known 75-step overruns).
- 75-step Stage 2 freeze rebuilt with the new code (4518522, data/diag/stage2_rebuild_check_2026-12-18.json): byte-identical to results/stage2_preliminary_2026-12-07.json.
- Loop report rebuilt (4518523, data/diag/loop_report_rebuild_check_2026-12-18.json): byte-identical to results/loop_report_2026-12-18.json.

**Navigation gate submitted** (gpu_lowp, one serial lane abcd_lane0, deep150, row/column, RESTATE, 72 walks, out data/spatial_s150): 4518524 gpt-oss-120b low,high (1x H100), 4518525 Llama 3.3 70B action,cot (2x H200), 4518526 Gemma 3 27B action (2x H100). Pass >= 0.9. Pending on priority.

**Next:** if gpt-oss low passes, the pilot: launch runs --models gpt-oss-120b --lane 1 --args "--modes low --cells H1,H1+hyp,H3 --runs 0-1 --fmt rowcol --steps 150 --out data/stage2_s150"; readout data/diag/s150_pilot_readout_2026-12-18.py.

## 2026-12-21 (08:59) — Newer open-weights models: candidates and Adam's choices (a ceiling arm)

**Adam:** "are there any newer open weights models we could chuck into the mix? mistral models? ones that could plausibly do better at the task. grill me!"

**Survey** (web search 2026-12-21; mostly secondary sources, so every fact is re-checked on the model card at download). Scores are general reasoning indices from different index versions; only the order within one source is meaningful: one comparison has DeepSeek V4 Flash 50, Gemma 4 31B 29, gpt-oss-120b high 24; Artificial Analysis has Qwen3.6 27B 46, Qwen3.6 35B-A3B 43, Qwen3.5 27B 42, Gemma 4 31B 39.

| Model | Total / active | Window | Thinking control | Fits (as released) | Weight read per token, one run (gpt-oss ~3 GB) |
|---|---|---|---|---|---|
| Mistral Small 4 (119B-2603, Mar 2026, Apache 2.0) | 119B / 6.5B MoE | 262,144 | reasoning on/off per request; vLLM reasoning parser 'mistral' | 2x H200 bf16 | 13 GB |
| Qwen3.6 27B | 27B dense | 262,144 | enable_thinking, as Qwen3; card asks >= 128k for thinking | 1x H200 | 54 GB |
| Qwen3.6 35B-A3B | 35B / 3B | 262,144 | as Qwen3 | 1x H200 | 6 GB |
| Gemma 4 31B | 30.7B dense | 256k | '<\|think\|>' in the system prompt; thought in a channel block | 1x H200 | 61 GB |
| Gemma 4 26B-A4B | 26B / 3.8B | 256k | as Gemma 4 31B | 1x H100 | 8 GB |
| DeepSeek V4 Flash (Apr 2026; 0731 variant) | 284-304B / 13B | 1M | yes | ~3-4x H200 | 13 GB at FP8 |

Not taken: Mistral Medium 3.5 (128B dense, slow; Mistral lists it deprecated), Mistral Large 4 (~1T / 52B, a whole 8x H200 node), Ministral 3 (3-14B), Muse Glimmer 30B (Meta's open line after Llama 4; window unconfirmed), and Kimi K3.1 Pro, GLM-5.1 (754B), Nemotron 3 Ultra (550B), which stay in the future plan. No gpt-oss successor found.

**Our stack:** vLLM 0.32.0's model registry already has Qwen3_5 (Qwen3.6), Gemma4, MistralLarge3 / Mistral3, DeepseekV4, MuseGlimmer and MiniMaxM3; transformers 5.19.0, mistral_common 1.12.0. No environment change expected. /ceph/behrens has 221 TB free.

**Adam's choices (widget, two rounds):**

| Question | Choice |
|---|---|
| Goal | Ceiling: can any open model learn the loop in context? |
| Candidates through the cheap checks | all six: Mistral Small 4; Qwen3.6 35B-A3B + 27B; Gemma 4 26B-A4B + 31B; DeepSeek V4 Flash |
| Modes | uncapped thinking only |
| Session length | decided after the 150-step pilot (gpt-oss low) |
| Precision | as released (no FP8 conversion); Mistral Small 4 on 2 H200, DeepSeek ~3-4 H200 |
| Narrowing | each passing model: H1 and H3, runs 0-1, uncapped (4 runs); full cells (H1, H1+hyp, H3 x 5 runs) only for the 2-3 Adam picks from the H1 rewards table |
| Paper recall | flag and keep: a model that recalls the mouse paper runs anyway, its H1 read with that caveat |

**Next** (plan ~/.claude/plans/lets-get-to-work-adaptive-simon.md, step of 2026-12-21): pin and download; per-family thinking paths in backend.py with mock and template tests; checks (closed, deep, deep150 navigation uncapped with RESTATE, paper probe, prefix-cache hit, natural thinking length); pilot; readout. Gate 4518524-26 still pending.

## 2026-12-21 (09:18) — New-model arm, step 1: model cards read, revisions pinned, download job 4537523

**Pins** (2026-12-21, from the Hugging Face API; in `sbatch/download_candidates_2026-12-21.py` until they join models.yaml with their code in step 2). None gated.

| Key | Repo @ revision | License | Released as | Safetensors | Window (card) | Thinking control | Card sampling, thinking |
|---|---|---|---|---|---|---|---|
| mistral-small-4 | mistralai/Mistral-Small-4-119B-2603 @ 7ecb947b | Apache 2.0 | FP8 (static); 119B / 6.5B active, MLA | 121 GB HF format + 121 GB Mistral format (both fetched) | 256k (config 1,048,576) | reasoning_effort 'none' or 'high' only, rendered as a model-settings block; thought in [THINK]...[/THINK] | T 0.7 |
| qwen3.6-35b-a3b | Qwen/Qwen3.6-35B-A3B @ 345d467b | Apache 2.0 | bf16; 256 experts, 8 active; 30 of 40 layers linear attention | 72 GB | 262,144; card asks >= 128k for thinking | enable_thinking; generation prompt pre-opens '<think>\n' | T 1.0, top_p 0.95, top_k 20, min_p 0 |
| qwen3.6-27b | Qwen/Qwen3.6-27B @ 1cda14dd | Apache 2.0 | bf16; 48 of 64 layers linear attention | 56 GB | 262,144 | as above | as above |
| gemma4-26b-a4b | google/gemma-4-26B-A4B-it @ 4d7ae498 | Apache 2.0 | bf16; 128 experts; 25 of 30 layers sliding window 1,024 | 52 GB | 262,144 | enable_thinking puts '<\|think\|>' in a system turn; thought in '<\|channel>thought ... <channel\|>' | T 1.0, top_p 0.95, top_k 64 |
| gemma4-31b | google/gemma-4-31B-it @ 842da379 | Apache 2.0 | bf16; 50 of 60 layers sliding window 1,024 | 63 GB | 262,144 | as above | as above |
| deepseek-v4-flash | deepseek-ai/DeepSeek-V4-Flash-0731 @ 7872f01b | MIT | FP8 (block 128); 256 experts, 6 active; sliding window 128 + compressed attention | 167 GB | 1,048,576; card advises up to 384k output at high/max effort | no Jinja template: a Python encoder (BOS, effort preamble, '<｜User｜>...<｜Assistant｜><think>'); reasoning_effort low (default, no preamble), high, max | T 1.0, top_p 1.0 (non-agentic) |

**Choices made in step 1:**
- DeepSeek: V4-Flash-0731, the official release that superseded the April preview. DeepSeek-V4.1-Flash (Sep), -1017 and -1214 are 510 GB (384 experts, FP4 experts): a whole 8-GPU node, outside the courtesy rules. At 167 GB, 0731 fits 2 H200 (not 3-4 as estimated in the survey).
- Mistral Small 4 is released in FP8, so 'as released' is FP8 (121 GB): 1 H200 with ~20 GB for KV, or 2 H200 as the card's vLLM command (TP 2).
- Weights: 530 GB needed, 650 GB fetched with Mistral's second copy. Job 4537523 (cpu partition, enc1-node1).

**For step 2 (code):**
- Mistral's template adds a long default system prompt (persona, tool advice) with today's and yesterday's date from strftime_now: dates need fixing, as for Llama's date_string.
- Qwen3.6 has a new vocabulary (248,320): new '</think>' ID; Qwen3's IDs do not carry over.
- DeepSeek: port the encoder for one user message; its encoding/tests input/output pairs (fetched with the weights) become test fixtures. No auto_map in any config, so trust_remote_code changes nothing.
- Every new model's attention is hybrid (linear, sliding-window or compressed layers): the prefix-cache hit check in step 3 decides whether runs are affordable.

**Open for Adam:** effort level for DeepSeek (low adds nothing; high's preamble demands "absolute maximum" reasoning) and Mistral (only 'high' thinks). Proposed: measure natural thinking length at low and high for DeepSeek in step 3, then pick from the cost table.

## 2026-12-21 (10:03) — New-model arm, steps 2 (code) and 3 (checks submitted)

**Download done:** job 4537523, 23 min; file counts and sizes match the Hub (Mistral Small 4 241.9 GB with both formats, Qwen3.6 35B-A3B 71.9, 27B 55.6, Gemma 4 26B-A4B 51.6, 31B 62.5, DeepSeek V4 Flash-0731 166.9).

**Code (step 2):**
- backend: `make_render` (one dispatch for every family; VllmBackend.template and the tests both use it), `mode_thinks`, `think_markers` as module functions; behaviour of the existing families unchanged (same renders, same markers).
  - Qwen3.6: hf_render with enable_thinking (the prompt pre-opens '<think>\n'); '</think>' (248069) + '\n\n' closes.
  - Gemma 4: enable_thinking puts '<|think|>' in a system turn; '<channel|>' (101) closes.
  - Mistral Small 4: rendered through mistral_common (transformers' MistralCommonBackend, which has no Jinja template and never reads special tokens from text) with the card's SYSTEM_PROMPT.txt at 2026-10-26 / 2026-10-25 and reasoning_effort 'high'; '[/THINK]' (35) closes. Test: equal to the Jinja template with the same system message, BOS apart.
  - DeepSeek V4: port of encoding_dsv4.py for one user message (BOS + effort preamble + '<｜User｜>…<｜Assistant｜><think>'); '</think>' (128822) closes; modes = efforts low, high. Preambles checked identical to the maker's file by parsing it (not run); test against the maker's fixture test_output_2.txt.
  - engine_args from models.yaml passed to vLLM (language_model_only for the four multimodal checkpoints; DeepSeek: kv_cache_dtype fp8, block_size 256, from its card). config.served() adds engine_args only where set, so existing run hashes are unchanged.
- models.yaml: the six models (revisions as pinned 2026-12-21, card sampling, windows 262,144; DeepSeek 1,048,576 native, served at 262,144); launch.GPUS: all on H200 (1 GPU each, Mistral and DeepSeek 2).
- spatial.py: --uncapped (needs --max_active and its own --out), --max_active, --max_model_len.
- diag_natural_length.py: --as_mode replays another model's logged runs through this model's template (moves asserted; prompt lengths differ by tokenizer), --window, --date.
- probe_paper.py: DeepSeek probed at 'high'.
- tests: new tests/test_new_families.py (end markers, render endings, Mistral date + Jinja equality, DeepSeek fixture, served hash); test_templates now passes the pinned revision (the new snapshots are cached by revision only).

**Checks:** new-family + launch + backend + prompt tests 107 passed (login node); full suite without templates 199 passed (4537730); test_templates 49 passed, 14 xfailed as before, nothing skipped (4537749; the first try, 4537729, skipped the six for the missing revision).

**Step 3 submitted** (`sbatch/new_models_checks_2026-12-21.sbatch`, gpu_lowp, H200, singleton lanes): navigation closed + deep + deep150 (row/column, RESTATE, uncapped, 16 in flight) -> gate (closed and deep >= 0.9 per mode) -> paper probe -> for passing modes: cache smoke (1 session x 12 steps) and natural length (gpt-oss high uncapped H1, H3 runs 0-4 replayed; 6 moves + 2 rule reports per cell x block = 64 calls per mode).

| Lane | Jobs in order |
|---|---|
| abcd_lane1 | 4538014 qwen3.6-35b-a3b (1x H200), 4538016 gemma4-26b-a4b (1x), 4538018 deepseek-v4-flash low,high (2x) |
| abcd_lane2 | 4538015 qwen3.6-27b (1x), 4538017 gemma4-31b (1x), 4538019 mistral-small-4 (2x) |

GPUs at most: lanes 1-2 (4) + lane 0 (2) + Adam's interactive job (1) = 7. Only one H200 node is up (gpu-sr675-35, 8 cards); lane 0's gpt-oss gate waits on unavailable H100 nodes.

## 2026-12-21 (12:06) — Qwen3.6 35B-A3B first check: navigates at 70k, but ran at the wrong presence penalty; rerun 4538821

**Job 4538014** (gpu-sr675-35, 1x H200, loaded in 6 min, KV capacity 3,101,472 tokens, 16 trials in flight) wrote navigation and the paper probe, then failed the cache smoke on `--runs 0` (the runner took only ranges), and was cancelled at 1 h 39 min during the natural-length step (0 of 64 calls written), for the reason below.

| Form (row/column, RESTATE, uncapped) | Depth | n | Shortest-path rate (Wilson 95%) | Thought per read: median / p90 / max | Reads that ran to the 262,144 window |
|---|---|---|---|---|---|
| closed | - | 144 | 1.000 (0.974-1.000) | 1,851 / 16,516 / 261,956 | 3 of 288 |
| deep | 34,882 | 72 | 1.000 (0.949-1.000) | 780 / 1,393 / 10,285 | 0 of 144 |
| deep150 | 70,403 | 72 | 1.000 (0.949-1.000) | 712 / 1,340 / 3,795 | 0 of 144 |

- The 3 window reads are repetition loops ("I'll output E. Wait, I'll check if I should output E. Yes." to the window; zlib ratio of the last 8,000 characters 0.011-0.021, the 11-16 loop rule is < 0.05). The letter read after the cut was right each time. Each took ~50 min.
- **Config error (mine): wrong presence penalty.** The two Qwen3.6 cards differ in thinking mode for general tasks: 35B-A3B recommends presence_penalty 1.5 ("adjust ... between 0 and 2 to reduce endless repetitions"), 27B recommends 0.0. models.yaml gave both one shared block from the 27B card, so 35B-A3B ran at 0.0. The other four cards were re-read: Gemma 4 (T 1.0, top_p 0.95, top_k 64), Mistral (T 0.7 at high), DeepSeek (T 1.0, top_p 1.0) match the config.
- **Fixes:**
  - models.yaml: 35B-A3B gets its own sampling, thinking presence_penalty 1.5; 27B keeps 0.0. Resume uses each model's settings_hash, so other jobs are unaffected; the file hash stamped in new outputs changes.
  - runner.run_specs: `--runs 0` = run 0 alone (test_run_specs_take_one_run; tests/test_runner.py 16 passed). The pending check jobs run the original script, so their smoke now works.
  - probe_paper.py: `--out` (default the 12-03 folder).
  - `sbatch/new_models_checks_2026-12-21_v2.sbatch`: a copy with a 4th arg TAG that suffixes every output folder and the natural-length files, so a rerun writes beside the first run (same natural-length seed, same 64 requests).
- **Rerun:** 4538821 (lane 1) `qwen3.6-35b-a3b thinking 16 _pp15` -> `data/spatial_new_2026-12-21_pp15`, `data/diag/paper_probe_2026-12-21_pp15`, `data/smoke_new_2026-12-21_pp15`, `natural_length_qwen3.6-35b-a3b-thinking_2026-12-21_pp15`. Smoke-only job 4538808 cancelled before it started (the rerun includes the smoke). The presence-0.0 outputs are kept as a side-by-side (navigation, paper probe in `data/diag/paper_probe_2026-12-03/qwen3.6-35b-a3b__thinking.jsonl`).
- **4538015** (qwen3.6-27b, lane 2) started 12:04 with the fixed config (its own setting unchanged).
- **Readout script:** `data/diag/new_models_checks_readout_2026-12-21.py` (navigation, cache, natural length, cost per run; tagged reruns in a Tag column). Tested on the first run's navigation and on the 11-09 Qwen YaRN x2 natural-length file.

## 2026-12-21 (15:21) — Gemma 4 26B-A4B checks done: navigates at 70k, prefix cache works, ~23 H200-h per H1 run; lane-0 2-GPU jobs held

**Job 4538016** (gpu-sr675-35, 1x H200, 1 h 37 min, exit 0): navigation, gate, paper probe, cache smoke, natural length. Readout snapshot `data/diag/new_models_checks_readout_2026-12-21_1522.txt`.

| Model | Form (row/column, RESTATE, uncapped) | Depth | n | Shortest-path rate (Wilson 95%) | Thought per read: median / p90 / max | Reads cut |
|---|---|---|---|---|---|---|
| gemma4-26b-a4b | closed | - | 144 | 1.000 (0.974-1.000) | 688 / 1,538 / 3,686 | 0 of 288 |
| gemma4-26b-a4b | deep | 34,890 | 72 | 1.000 (0.949-1.000) | 710 / 1,566 / 12,174 | 0 of 144 |
| gemma4-26b-a4b | deep150 | 70,411 | 72 | 1.000 (0.949-1.000) | 560 / 1,552 / 12,153 | 0 of 144 |
| qwen3.6-27b (4538015, running) | closed | - | 144 | 1.000 (0.974-1.000) | 1,166 / 13,355 / 27,329 | 0 of 288 |
| qwen3.6-27b (running) | deep, partial | 34,882 | 41 | 1.000 (0.914-1.000) | 20,785 / 43,296 / 54,784 | 0 of 73 |

- Qwen3.6 27B thinks ~30x longer at depth than Gemma 4 26B-A4B or Qwen3.6 35B-A3B (median 20.8k vs 0.7-0.8k tokens per read), so its deep checks run for hours.

**Prefix cache (smoke, H1 run 0, 1 session x 12 steps):** hit 0.802, under the 0.95 alarm, but only because smoke prompts are short (208-501 tokens). Cached tokens come in 32-token blocks and each request after step 1 leaves a fixed tail uncached (median 69, max 111 tokens: the new step line, the question, block rounding). The old Qwen3 smokes left 43-59 tokens (hit 0.82-0.97 at 235-1,588-token prompts). At 30k prompts the tail is ~0.2%. Readout gains an "uncached tokens per request" column.
- Aside, under load: gpt-oss high uncapped run 0 evicts its prefixes between moves (40k-token thoughts turn the KV pool over). Hit by 5-session block H3 0.47 / 0.15 / 0.06 / 0.15, H1 0.10 / 0.02 / 0.01 / 0.03 (moves with no hit at all: H3 40-89%, H1 84-99%). Capped gpt-oss high was 0.69-0.77 (LOG 2026-11-02). Costs prefill only, not results; the natural-length replays start cold on every call, so the cost table already includes full prefill.

**Natural thinking length** (gpt-oss high uncapped H1 and H3, runs 0-4, replayed through Gemma's template; 6 moves + 2 rule reports per cell x block; all 64 finished, none near the window):

| Cell | Move thought by block, mean (k tokens) | gpt-oss on the same requests (k) | Rule report (k) | s per call, median |
|---|---|---|---|---|
| H1 | 20.3 / 19.5 / 18.4 / 17.5 | 47.2 / 45.4 / 49.7 / 54.5 | 16.5 / 13.5 / 14.5 / 18.4 | 388-444 |
| H3 | 10.5 / 12.9 / 15.4 / 15.4 | 15.8 / 42.0 / 43.6 / 40.0 | 4.6 / 6.8 / 7.6 / 9.2 | 106-312 |

- Cost (11-10 method, upper bound with every probe as long as a rule report): 47 tokens/s per call, 374 tokens/s per H200 with 8 in flight. Per run: H1 30-31 M tokens, 23 H200-h, 7.4-7.6 days sequential; H3 21-24 M tokens, 16-17 H200-h, 5.2-5.7 days. gpt-oss high uncapped was ~42-46 H100-h per run.
- These are Gemma's thoughts on gpt-oss's states; in its own runs the history is its own.

**Courtesy:** Adam's other session queued PFC jobs on `gpu` (4541108, 4541119, 4541120; at most 2 at once). Worst case with every ABCD lane on a 2-GPU job: 1 (interactive) + 2 (PFC) + 2 + 2 + 2 = 9. Held lane 0's 2-GPU gate jobs 4518525 and 4518526 (`scontrol hold`); 4518524 (gpt-oss, 1x H100, needed for the 150-step pilot) stays free. Worst case now 8. Release after DeepSeek (4538018) or Mistral (4538019) ends.

**Next:** DeepSeek V4 Flash (4538018, 2x H200) is next on lane 1, pending on priority; Qwen3.6 27B deep150, probe, smoke and natural length to come.

## 2026-12-21 (19:26) — Qwen3.6 27B loops at depth (card presence 0.0); the morning survey missed Qwen3.8 and Qwen4; H200 node full

**Qwen3.6 27B (4538015, running 7 h 20 min):**

| Form | Depth | n | Shortest-path rate (Wilson 95%) | Thought per read: median / p90 / max | Reads to the 262,144 window |
|---|---|---|---|---|---|
| closed | - | 144 | 1.000 (0.974-1.000) | 1,166 / 13,355 / 27,329 | 0 of 288 |
| deep | 34,882 | 70 of 72 | 0.971 (0.902-0.992) | 24,540 / 50,174 / 227,150 | 9 of 144 |
| deep150 | 70,403 | 12 of 72 | 1.000 (0.757-1.000) | 910 / 20,968 / 55,196 | 0 of 18 |

- All 9 window reads are repetition loops (zlib ratio of the last 8,000 characters 0.004-0.015; rule < 0.05): digit strings ("0, 1, 0, 1", "011011"), move lists, and reward tallies of the scripted history ("Entering (3,2) from (3,1) [E] gave 1"), i.e. the model analyses the history's rewards instead of routing to the shown goal. 2 of the 9 walks failed: the only 2 failures.
- It runs at its card's thinking setting for general tasks (presence_penalty 0.0). Both Qwen3.6 cards add: "you can adjust the presence_penalty parameter between 0 and 2 to reduce endless repetitions", and higher values "may occasionally result in language mixing and a slight decrease in model performance".
- Gate still passes (deep 0.971 >= 0.9), but at ~6% of reads a loop costs ~227k tokens and hours each; in a 1,500-move run that would dominate cost and time. Decision for Adam: side-by-side at presence 1.5 (tagged rerun) or drop. models.yaml is not edited while 4538015 runs (its later steps re-read it).

**Survey gap (mine):** the 08:59 survey missed newer Qwen releases. The 27B card shows "A newer version of this model is available: Qwen/Qwen3.8-27B". Checked on the cards and config.json today (web-fetch subagent; org lists are sorted by update date, so creation dates are unconfirmed):

| Model | Date (card / commits) | Size | config architecture | Our vLLM 0.32.0 | Thinking sampling | Licence |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | Aug 2026 (first commit Aug 5) | 27B dense, BF16 (~56 GB), 262,144 native | Qwen3_5ForConditionalGeneration | yes (same class as Qwen3.6) | T 1.0, top_p 0.95, top_k 20, presence 0.0; reasoning_effort xhigh default | apache-2.0 |
| Qwen4-35B-A3B | Dec 2026 (init commit Dec 3; MTP update Dec 7) | 35B / 3B active + 20B n-gram embedding (57B), BF16 (FP8 variant too), 1,048,576 native | Qwen4MoeForConditionalGeneration | **no** (not in the registry; needs a newer vLLM; tokenizer needs trust_remote_code + tiktoken) | T 1.0, top_p 0.95, top_k 20, presence 0.0; effort off/low/high/xhigh | apache-2.0 |
| Qwen3.8-Flash-Next | Aug 2026 (Aug 26) | 125B / 6B active + 51B n-gram embedding (180B), BF16; FP8 variant | Qwen4ExpForConditionalGeneration | yes | as Qwen3.8-27B | qwen-community-1.0 |

Other makers (first pages only): no Gemma after Gemma 4 (medgemma-2 are Gemma 4 variants); no gpt-oss successor; no Llama/Muse successor found; DeepSeek V4.1-Flash 763B and GLM-5.3-Flash 321B too large; Mistral NemoChonk-Nano-95B-A7B-Preview (released 2026-12-17 per its card, MXFP4, 1x H100/H200, needs Mistral's vLLM fork); MiniMax-M3.1-Flash (card ~428B total); nvidia list not reached.

**Queue:** the only H200 node (gpu-sr675-35) has all 8 cards allocated; Slurm's estimate for DeepSeek 4538018 (2x H200) is 2026-12-30. Lane 2's next job (Gemma 4 31B, 1x) can take 4538015's card when it ends.

## 2026-12-22 (10:52) — Adam's choices: 27B side-by-side at presence 1.5, and all four missed models added; Qwen3.8 checks submitted

**Adam (widget):** Qwen3.6 27B side-by-side at presence_penalty 1.5 (recommended); add Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Mistral NemoChonk-Nano.

**27B:** 4538015 (presence 0.0) was preempted at 2026-12-22 01:36 after 13 h 32 min (deep 72/72 done, deep150 42/72) and restarted 10:33, resuming from its files. The 1.5 arm is a new models.yaml entry, `qwen3.6-27b-pp15` (same weights and revision), so the 0.0 job's entry and settings hash (3fb242a530ad) are untouched while it reruns its steps; pp15 hash 6104513dacf3. Job 4564433 (lane 3, `new_models_checks_2026-12-21_v2.sbatch qwen3.6-27b-pp15 thinking 16`; outputs keyed by the model name in the usual folders).

**Pins and download** (`sbatch/download_candidates_2026-12-22.py`, job 4564395, cpu, 12 min 29 s; safetensors sizes summed through the snapshot links):

| Key | Repo @ revision | Safetensors | Hub created | Licence |
|---|---|---|---|---|
| qwen3.8-27b | Qwen/Qwen3.8-27B @ 37561816 | 55.6 GB | 2026-08-05 | apache-2.0 |
| qwen4-35b-a3b | Qwen/Qwen4-35B-A3B @ c93e56b8 | 113.6 GB (BF16) | 2026-12-03 | apache-2.0 |
| qwen3.8-flash-next | Qwen/Qwen3.8-Flash-Next-FP8 @ 7fb48d70 | 185.5 GB (Qwen's FP8 release; BF16 is 360 GB) | 2026-08-24 | qwen community (other) |
| nemochonk-nano | mistralai/NemoChonk-Nano-95B-A7B-Preview @ 001e8a39 | 63.3 GB (MXFP4, Mistral format only) | 2026-12-16 | other (Mistral) |

**Qwen3.8 (runs on abcdbench's vLLM 0.32.0):**
- Qwen3.8-27B: config class Qwen3_5ForConditionalGeneration (as Qwen3.6); same vocabulary and think ids as Qwen3.6 (`</think>` 248069; 7 audio tokens added). Template change: with thinking on, a system turn "Reasoning effort is set to xhigh. Please think carefully..." (default xhigh, used as released). Family qwen3.6; card thinking sampling T 1.0, top_p 0.95, top_k 20, presence 0.0.
- Flash-Next FP8: Qwen4ExpForConditionalGeneration (in vLLM 0.32.0's registry); template and tokenizer byte-identical to Qwen3.8-27B. Weights by group: 130.7 GB layers (120.8 FP8), n-gram embedding 51.2 GB (FP8, vocab-parallel so split across TP), MTP 2.7, vision 0.9: ~93 GB per H200 at TP 2.
- Tests: test_new_families (Qwen3.8 xhigh turn; Qwen3.6 has none) 4 passed; test_templates for qwen3.8 and pp15 9 passed; launch + new families 13 passed.
- Jobs (lane 3, singleton after 4564433): 4564442 qwen3.8-27b (1x H200), 4564443 qwen3.8-flash-next (2x H200, 128 GB RAM).

**Qwen4-35B-A3B (code done, env pending):**
- No vLLM release loads it: Qwen4MoeForConditionalGeneration is absent from 0.32.0 and from 0.35.0 (latest on PyPI, wheel checked); vLLM's recipe says ">= 0.36.0 (not released yet — nightly wheel)". The nightly vllm-0.36.0rc1.dev587+gbe8896db2 (fetched to scratch 2026-12-22) registers it; needs torch 2.14.0, transformers 5.18-5.27, flashinfer 0.7.7. Config written by transformers 5.26.0.dev0.
- Tokenizer: the root one needs remote code (tokenization_qwen4.py + tiktoken; not run). tokenizer-compat/ holds a plain tokenizer + Jinja template. Against the README's printed ids from the maker's encoder (36 ids, effort high): identical except the literal text ' <think>' in the user message, which the compat tokenizer maps to the special token; ABCDbench prompts hold no special-token strings. Default effort 'high'; prompt ends '<think>' (no newline); the answer follows '</think>' directly.
- Code: backend `tokenizer_source` / `load_tokenizer` (local tokenizer-compat folder; transformers' subfolder= fails offline), vLLM gets the same folder as `tokenizer`; family qwen4 through hf_render; stage1.hf_counter and the tests use load_tokenizer. models.yaml entry qwen4-35b-a3b (window 1,048,576 served at 262,144, `env: abcdbench_vllm_nightly_2026-12-22`, card sampling, presence 0.0). Tests: new families incl. the README fixture 8 passed, templates 12 passed.
- `sbatch/env.sh` takes `ABCD_ENV` (default abcdbench) so a job can run in another env.

**NemoChonk-Nano (blocked on its env):** card serves it only with Mistral's fork (github.com/mistral/Mistral5-NemoChonk-Preview, cloned to envs/src/ at 16916ca8, 2026-12-17; README Hopper route: precompiled upstream binaries at commit 5443de9e, torch 2.14.0). Tokenizer tekken v15 with [THINK]/[/THINK] and [MODEL_SETTINGS]; reasoning_effort low/high/max, default high; no system-prompt file. mistral_common 1.12.0 rejects its settings builder (needs >= 2.0.0rc1, the fork's requirement), so its render and tests wait for the env.

**Env builds not run:** the two CPU build jobs (vLLM nightly env for Qwen4; fork env for NemoChonk) were blocked by the session's permission check; they wait for Adam's approval.

## 2026-12-22 (12:26) — Both new envs built (Adam approved the build jobs); Qwen4 and NemoChonk checks submitted

**Builds** (`sbatch/build_env_vllm_nightly_2026-12-22.sbatch`, `sbatch/build_env_mistral5_2026-12-22.sbatch`, cpu partition). Two failed tries, both fixed in the scripts, nothing deleted:
- 4564861/62: `conda create` refused: the Anaconda module's defaults channels now need a Terms-of-Service acceptance (Adam's to give, not mine). Fix: `--override-channels -c conda-forge` (Python 3.12.16).
- 4565341/42: the cu130 torch index lacks torchvision 0.29.2 and torchaudio 2.11.1, which vLLM pins. Fix: torch 2.14.0 from PyPI, itself built for CUDA 13.0.3 (cuda-toolkit 13.0.3 pin), matching driver 580. The scripts now continue an env that holds only Python and refuse one that has vLLM.
- 4566151 (fork): the README's Hopper line lists setuptools and setuptools-rust only; setup.py also needs setuptools-scm. Fix: the fork's requirements/build/cuda.txt.

| Env (package list in `<env>_freeze.txt`) | Job | vLLM | torch | transformers | mistral_common |
|---|---|---|---|---|---|
| abcdbench_vllm_nightly_2026-12-22 | 4565623 (6 min) | 0.36.0rc1.dev587+gbe8896db2 (wheel in envs/wheels/) | 2.14.0+cu130 | 5.27.1 | - |
| abcdbench_mistral5_2026-12-22 | 4566151 (6 min) | fork @ 16916ca8, precompiled upstream binaries 5443de9e | 2.14.0+cu130 | 5.27.1 | 2.0.0rc1 |

Neither has flashinfer-cubin (nor does abcdbench); env.sh already turns the FlashInfer sampler off.

**Checks in the new envs (CPU):** every AsyncEngineArgs field and SamplingParams field the backend uses exists in both (incl. logprob_token_ids, language_model_only; tokenizer/config/load format in the fork). Mock suites (backend_static, backend_rules, runner, spatial) 34 passed in each. Qwen4 README fixture + templates pass in the nightly.

**NemoChonk code:** family mistral5. Tokenizer: MistralCommonBackend on the folder of tekken.json (no tokenizer_config.json). Render through mistral_common 2.0.0rc1 at the card's default effort 'high', no system prompt (none shipped): `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]`, equal to the tokenizer's own default; '[/THINK]' (35) ends thinking, as for Small 4. Small 4's render is unchanged under 2.0.0rc1. models.yaml nemochonk-nano: engine_args tokenizer/config/load format 'mistral' + language_model_only (its params.json has a vision encoder), card sampling T 1.0, top_p 1.0, min_p 0.005, window 1M served at 262,144; MTP speculative decoding left off. Tests: fork env new families 4 passed, templates 3 passed; main env skips them (mistral_common 1.12 rejects its settings builder; skip text now says so).

**Submitted** (`--export=ALL,ABCD_ENV=<env>`): 4566210 qwen4-35b-a3b (lane 1, after 4538018 and 4538821; 1x H200, 128 GB RAM for the n-gram table), 4566465 nemochonk-nano (lane 2, after 4538017 and 4538019; 1x H200, 96 GB).

**Queue:** 4538015 (27B at 0.0) preempted again 11:07 after 33 min (deep150 43/72); the single H200 node is contested on gpu_lowp. Lanes now: 0 = 4518524 (+ 4518525/26 held); 1 = 4538018 deepseek (2) -> 4538821 35B pp15 -> 4566210 qwen4; 2 = 4538015 27B -> 4538017 gemma4-31b -> 4538019 mistral-small-4 (2) -> 4566465 nemochonk; 3 = 4564433 27B pp15 -> 4564442 qwen3.8-27b -> 4564443 flash-next (2). Worst case 8 GPUs with Adam's interactive job.

## 2026-12-23 (09:52) — Lane 0's held gate jobs released (Adam)

`scontrol release 4518525 4518526` at 09:52 (Llama 3.3 70B action,cot, 2x H200; Gemma 3 27B action, 2x H100; 150-step navigation gate). They were held 2026-12-21 for the GPU cap while PFC jobs were queued; those finished or were cancelled 2026-12-21 15:53. Lane 0 is a singleton, so both still wait behind 4518524 (gpt-oss, 1x H100, ReqNodeNotAvail). Worst case now: 1 (interactive 4477520, ends 2026-12-25 14:25) + 2 per lane x 4 = 9, reached only if every lane sits on its 2-GPU job at once before then; 8 after it ends. Nothing has started since 2026-12-22 12:26: the H200 node holds 6 gatsby_h200 jobs (5-day limits) + 2 short gpu_lowp jobs; our gpu_lowp priority is 146 against ~7,500 for others waiting.

## 2026-12-23 (11:03) — GPU cap raised from 8 to 12 (Adam, standing rule); checks spread over 9 lanes

**Decision (widget, 11:00):** cap 12 GPUs at once across all of Adam's jobs, with more lanes; a standing rule for all ABCDbench work, not just these checks. `configs/abcdbench.yaml` courtesy.max_gpus_at_once 8 -> 12 (resume hashes unaffected: they hash each model's served settings, not the file); `launch.py` docstring updated (its count leaves out non-abcd jobs such as the interactive session, so room for those is left by hand).

**Why it matters only with more lanes:** gpu_lowp has one H200 node (8 GPUs). With 4 serial lanes at most 4 checks start together when it frees. Queued jobs were renamed with `scontrol update JobName` (place in queue kept; nothing cancelled) so up to 8 start together:

| Lane | Jobs, in order (GPUs) |
|---|---|
| 0 | 4518524 gpt-oss gate (1 H100) -> 4518525 Llama 70B gate (2 H200) -> 4518526 Gemma 3 27B gate (2 H100) |
| 1 | 4538018 DeepSeek V4 Flash (2) -> 4538019 Mistral Small 4 (2) -> 4564443 Qwen3.8 Flash-Next (2) |
| 2 | 4538015 Qwen3.6 27B, presence 0.0 (1; resuming, deep150 43/72) |
| 3 | 4564433 Qwen3.6 27B, presence 1.5 (1) |
| 4 | 4538821 Qwen3.6 35B-A3B, presence 1.5 (1) |
| 5 | 4538017 Gemma 4 31B (1) |
| 6 | 4564442 Qwen3.8 27B (1) |
| 7 | 4566210 Qwen4 35B-A3B (1, nightly env) |
| 8 | 4566465 NemoChonk-Nano (1, mistral5 env) |

Worst case `gpus_held(queued_jobs())` = 11, + 1 interactive (4477520, ends 2026-12-25 14:25) = 12. The three 2-GPU H200 jobs share lane 1 because a 2-GPU job needs two free H200s at once; single GPUs free more often, so the 1-GPU checks each get a lane. New outputs go to `sbatch/slurm_outputs/abcd_lane<N>-<job>.out` under the new names; 4538015 keeps lane 2 and its file. If Adam starts other GPU jobs (e.g. PFC), hold lane jobs to stay at 12.
