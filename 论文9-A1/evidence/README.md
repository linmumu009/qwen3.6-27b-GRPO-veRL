# Three Scores or a Thousand? How Reward Spacing Shapes GRPO Advantage Recovery

Extract the ZIP, open the extracted directory and run the following commands with Python 3.10 or newer.

```console
python -I -B -X utf8 views.py
python -I -B -X utf8 views.py --groups
```

The first command writes aggregate results to the screen and ends with `Archive checks complete.` The second prints one CSV row for each of 1,084 groups, including 736 retained structured groups, 88 superseded continuations and 260 earlier free-text groups. Empty fields mark unavailable measures. The early responses have no JSON comparison. The ZIP contains twelve data files, this guide, [the script](views.py) and a SHA-256 manifest for the other fourteen files. You need no database, model, network connection or third-party package.

## How to read the bounds

The first table reports the relative squared error to the historical response-level advantage, with equal weight per active group. All values are conditional on the archived responses. The original trainer used binary decisions. The two sets of additional score levels are mathematical constraints. We supply bounds from cell frequencies and the original normalization formula. There is no run of a new verifier.

* `Structured` and `Free` give the two archives. `-paired` restricts both to the same 35 tasks active on both sides. `-complete` retains 26 pairs with comparable final text in every slot. `-matched` instead starts from 237 task matches and filters each run separately. Its two denominators differ.
* The `-weak` and `-strong` rows refer to 0 < M ≤ 1/2 and 1/2 < M < 1, respectively. F111 has M = 1/2 and belongs to the weak group. M = 0 and M = 1 are shown through the numbers of complete losses and perfect recoveries.
* The `three` columns bound the best reconstruction using scores from {0, 0.000001, 1}. The `grid` columns cover each equally spaced grid from 15 to 1,000 intervals on [0, 1]. The last column names the set whose upper bound is below the other lower bound. Overlap is inconclusive. These are deterministic bounds, with more digits printed than in the paper. They are unrelated to sampling uncertainty.
* `empirical_corners` combines equal pass rates, ordered from high to low. `geometry` calculates the hard-binary optimum and maximum squared correlation M² from these counts. `bounds` uses R and M² to calculate the two envelopes. W counts groups with every nonzero binary choice worse than zero and 0 < M < 1/2. The next entry sums M over W. A single chord bound applies to the whole sum. The four individual examples use the pointwise upper bound from Theorem 2 instead (`Hpoint`). The grid bound uses the finest spacing for its lower endpoint and an integer divisibility argument for its upper endpoint.
* `R`, `two-level` and `hard-binary` correspond to free real scores, at most two real scores chosen separately for each prompt, and the fixed pair {0, 1}. The adjustable pair has unrestricted precision. In every case the best decision may depend on the empirical distribution for that prompt.

## Two examples to check by hand

**F50 and B209.** These are two records of one task. F50 has verdicts `PFPFFFPP` and exact classes `12234516`. In B209 they are `FFFPFFPP` and `12112223`. Count passes and failures in each class. The two values of R are 1/4 and 34/45. The two values of M² are 3/5 and 5/21. The equally spaced set has the smaller minimum on F50. The three specified values have the smaller minimum on B209. Pair F232 and C14 goes the other way.

**C122.** Seven responses share one exact ending, with one pass and six failures. The other ending, a failure, appears only in slot 6. Both give the same date. Counting only the two possible classes gives a maximum correlation of 1/7. The closest nonzero hard-binary vector has error 12/7. The smallest error with two freely spaced scores is 48/49. No class distinction remains if spacing outside JSON strings is ignored.

## Tables, units and joins

| File | Reading the record |
|---|---|
| [views.csv](views.csv) | 1,100 groups of eight from 275 archived batches. The pair (run, group) is unique. A group number is one-based within a run, with four groups per batch in order of first occurrence. Within a group, slots follow ascending source row. In general these rows are interleaved. Treat all digit strings as strings, including leading zeros. |
| [paired.csv](paired.csv) | All 260 earlier groups. The retained key is empty for 23. Join on run letter followed by local group number, e.g. F50 or B209. The database code ranges from 1 to 5. Matching required a common task ID, reference goal, expected result, environment ID, database digest and business document digest. The task words were verified against each separate archive. Instructions and schema dictionaries differ across archives. The IDs and digests of private resources are withheld. |
| [free_signals.jsonl](free_signals.jsonl) | One line per earlier group. Each JSON array contains the key, eight lists of logged values, then eight masked endings. The five logged values per slot are mean advantage, mean return, total response positions, original success bit and original per-response mask. Group activity is checked separately. Missing endings are nulls. The mask retains punctuation and whitespace, replacing other strings with local identifiers. |
| [layout.csv](layout.csv) | 824 structured groups, including the tails. Join by (run, group). The lexical codes describe the original terminal text with only JSON inter-token whitespace omitted. The task column comes from the existing task table, matched to the original user message. |
| [overlap.csv](overlap.csv) | 88 matched pairs of original inputs. Each row jointly numbers the earlier eight and retained eight strings. The 16 codes are separated by spaces and can exceed nine. Identity is meaningful across the two sides of this row only. |
| [control.json](control.json) | Excerpts of the original gate, optimizer skip branch, refusal criterion and historical ranking review. Group-specific ordering fragments are indexed by group, then slot, then tool call. Empty entries indicate no extracted fragment. |
| [terminal.jsonl](terminal.jsonl) | One JSON array per retained group. The entries are run, local group and eight masked terminal strings or nulls. Parse each line as JSON, then compare the decoded strings literally. Do not parse or reserialize the inner strings. Masks can make them invalid as JSON. |
| [steps.csv](steps.csv) | 184 retained plus 65 earlier free-text batches. Join by (run, batch). The step is the cumulative optimizer step. Skips have `advanced=0`, zero positions and no recorded policy loss. The last two columns are the two logged clipping fractions. |
| [segments.csv](segments.csv) | A separate, older export with 6,592 rows for A–C including the tails. Its batch counter starts at 1 in each segment. Join via (segment, 4 × (batch − 1) + position, slot). It includes every stored mean advantage, total and active position counts and original verdict. This is a second view of the same observations. |
| [responses.csv](responses.csv) | 2,048 rows for run C. Join on local group and slot. H is the training verdict. S is a later SQL review. The remaining columns C and A refer to later reviews outside the main comparison. The `active_H` field is the binary original gate. Reason labels here are coarser than in views.csv. |
| [views.json](views.json) | Gate and ranking code excerpts, historical training notes, redacted ordering fragments and terminal examples, short-run diagnostics and exact comparison flags. Keys A5, A6 and B76 identify **batches**. Lists of fragments are in group slot order. A question mark hides an expression or value. Its identity is not preserved. |
| [short_run.csv](short_run.csv) | Two older short runs with 64 records each. S denotes the strict arm, R the relative arm. Join by arm, batch and original source row. Their first two batches cover the same prompt sets as the start of A. Within-batch order can differ. The latter run also uses a nonbinary reward in its second batch. No optimizer results from these runs are pooled with A–C. |

A, B and C contribute batches 1–55, 56–120 and 121–184 to the retained path. A's batches 56–65 and B's batches 121–132 are earlier continuations. The 88 groups in these tails have matches in the retained path by nominal batch and prompt code. F labels an earlier free-text run. The codes in the prompt column are surrogate identifiers based on the input strings, distinct from answer classes. There is no global identifier for an answer. The runs, restarts and repeated reviews must not be counted as independent samples.

## Extraction and redaction

For each original batch, group the rows by exact training input. Preserve slot order. For each of the following views, number distinct strings or tuples locally in order of first occurrence. Zero means a value is unavailable. Each zero gets a separate singleton, even alongside another zero. The answer comparisons and all exchange identities were established on the private records before masking.

* **Answer.** After the last literal `</think>`, require non-whitespace text without `<tool_`, `</tool_` or `<think>`. Keep the entire suffix including whitespace. Without a closing marker the answer is unavailable. The closing-tag diagnostic gives zero for unavailable answers and otherwise counts closing markers after the last tool return, or in the full output with no return.
* **Lexemes.** On the original suffix use Python's `json.loads` to identify readable JSON, without using its returned value for equality. An unreadable suffix is unavailable. Compare sequences of literal tokens under the regular expression `LEXEME` in views.py. A quoted string, including its escapes, remains one literal token. Preserve number spelling, punctuation, duplicate fields and field order. Ignore only spaces, carriage returns, newlines and tabs outside strings. There are 21 unavailable exact answers and 44 unavailable lexical records in the active structured groups. The earlier active groups have 18 unavailable exact answers. In this sample each additional unavailable value was already an exact singleton. Outside such a sample, grouping every unreadable duplicate separately could break nesting.
* **Calls.** Use the ordered tuple of whole, non-overlapping `<tool_call>…</tool_call>` blocks. An empty tuple is unavailable.
* **Exchange.** Match `<(tool_call|tool_response)>(.*?)</\1>` with dot matching newlines. Use ordered (type, contents) pairs, with both types present and with matched counts equal to opening and closing tag counts of each type. Otherwise the exchange is unavailable.
* **Output.** Use the entire nonempty output string, including reasoning and tool turns.
* **Release.** In the retained suffixes, preserve punctuation used as structural delimiters, spaces, tabs, newlines and a small list of generic terms and example field names. Other substrings receive local aliases such as `v1` within the group. The export checks that the masked and raw equality classes coincide. A second display of a date in views.json uses generic numeric placeholders.

## Reading the results

The detail CSV uses the prefixes `exact` and `layout`. The later lines of the default report give the original checks on eligibility, pair counts, actions, losses and the archived SQL review.

| Field | Meaning |
|---|---|
| J, same, e | Number of classes, number of identical pass–fail pairs and minimum number of wrong verdicts |
| R | Minimum relative squared residual with real-valued class scores. The archive check compares the cell identity with a direct calculation of within-cell squared deviations. |
| M2 | Squared maximum correlation of a binary split with the recorded verdicts. Zero if there is no informative split. The adjustable two-level error is 1 − M². |
| dimension | (8 − J)/7, the geometric reference for fixed margins. It follows from the dimension of the subspace. No labels are shuffled. |
| L | Minimum relative squared error of a normalized binary signal, including zero as an option. The `geometry` function uses the cumulative observed counts returned by `empirical_corners`, with equal pass frequencies pooled. It does not generate substitute labels or evaluate any replacement verifier. |
| single, farther, tie_at_zero, better | Mutually exclusive indicators. A single class forces zero. With multiple classes the closest nonzero binary signal can be farther than zero, tied with it or closer than it. Cells with no distinct pass rates have no interior corner. |
| active, resolved, complete, all | Scopes for the batch calculation. They allow only originally active groups, only groups without a U, all groups without an incomplete record, or every group. A nonconstant group outside the scope cannot help that batch. The summaries distinguish all blocked batches from the subset that originally advanced. |

The stabilizer is 0.000001. Computation of the polygon uses rational frequencies, then 50-digit decimal arithmetic for radicals and the final comparison. R and the dimension reference are rational. The main bounds retain 50-digit arithmetic when taking the mean of the hard-binary losses. Other summaries use unrounded floating-point terms. Early lines also include diagnostics of the historical gate, position costs and pair weights.

Task labels come from the historical question specification. `top_day` selects a date, `winner` ranks stages, `delta` compares days, `audit` checks completeness and `write` requests a change in a read-only setting. For statistics requests the presence of a percentile metric takes precedence, followed by multiple metrics and a single metric. The family labels are checked against all 256 original segment C entries in the review table. The separate tie stratum means at least one historical `missing_tie_rule` failure. It is derived from the labels. It is not a task type.

The training decision has three states. P and F mean pass and fail. U denotes an unresolved judgment. Only a group with both P and F and no U is active in the historical analysis. Active positions are stored generated positions after masking. They exclude tool returns and padding. Zero positions can occur with a nonempty response. H and S in the SQL comparison use original training and already archived review decisions respectively. No later reading is a second observed training run.

`attach_free` verifies all 2,080 earlier responses, their logged advantages and the 237 task links. `load_data` checks slot coverage, input matches, terminal classes, updates and denominators. `check_advantages` uses the earlier slot-level export. `attach_layout` verifies the lexical classes for retained groups using redacted strings and the original availability flags. `joint_evidence` checks both halves of the restart data. `sql_review` and `recorded_readings` check original and revised counts, including membership changes. `batch_limits` uses only observed exclusions and equality classes.

## Limits and use

These data support arithmetic and consistency checks. They do not recover the original prompts, private values, raw queries, complete exchanges, underlying database, position-specific likelihood ratios, gradients or model weights. An outside reader can re-establish answer partitions from the masked strings, but must rely on the extraction record for how private outputs became those strings and for equality of tool exchanges. A historical code or a revised decision does not establish semantic correctness. Use these materials for review of this analysis. Distribution rights for the underlying application data are not conveyed.
