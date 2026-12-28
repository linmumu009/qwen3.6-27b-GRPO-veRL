# Archived checks for earlier drafts

For the quantitative appendix to draft 19, run this command from this directory with Python 3.10 or newer. References to the ZIP on this page concern the archived draft, not the current paper. See [the current supplement](README.md) for the primary analysis.

```text
python -I -B -X utf8 reproduce.py
```

The script uses the standard library and ends with `Paper checks complete.` It reads nine data files. The ZIP also contains this document and a `SHA256SUMS` manifest for the other eleven files. No models, databases, network services or adjudicators are called. This is an audit of recorded decisions. Numerical bounds use the original group counts, sample standard deviation and stabilizer.

## Following the evidence

| Question | Check in [reproduce.py](reproduce.py) | What is observed |
|---|---|---|
| Did a batch actually update? | `recorded_updates` | Four short-run steps, masks, active positions, advantage signs and diagnostics on the same prompt |
| Which questions were admitted? | `old_text`, `family_changes` | Original free-text groups and the margins of two reviews |
| Which contrasts follow from the records? | `language_contrasts` | Per-group counts, support, sharp weight bounds and three anonymized answer endings from group 70 |
| Which field decisions reached the training loss? | `check_logged`, `logged_norms`, `check_review`, `structured_contrasts` | The historical structured run, three later readings, two linked policy losses, and lower bounds on individual terms |
| Does an evaluation ordering depend on the contract? | `prior_validation`, `matched_contracts` | Task-level margins in a free-text evaluation, then original and reviewed decisions on a different set of generations on the same questions |

## Units and files

| File | Unit | What the record preserves |
|---|---|---|
| [responses.csv](responses.csv) | 2,048 records in 256 groups of eight | The same slot at four stages, a positive historical action-count indicator, coarsened verifier reasons and question category |
| [historical.csv](historical.csv) | The same 2,048 records in linked training and length exports | Historical verdict, individual trainability flag, binary reward, count of active positions, logged mean advantage after the group gate, output flag, total length indicator, total response positions and two pre-existing text length estimates |
| [fields.csv](fields.csv) | 47 selected field-related failures | Archived review category, content and evidence checks, recommendation and historical active positions |
| [field_keys.json](field_keys.json) | 26 groups with 208 responses | Stage names, required and submitted keys, and pre-existing Chinese explanations for the 47 reviewed failures |
| [checks.json](checks.json) | Recorded checks and examples | Training counters, historical controls, field keys for two matched groups, pointers to the boundary cases and counts from an earlier review, and archived aggregates for 32 batches |
| [free_form.csv](free_form.csv) | 260 groups of eight in a separate earlier interval | Original verdict string, advantage sign counts, two original diagnostic flags, original and two archived review P/F/U counts per group |
| [free_reviews.csv](free_reviews.csv) | 366 originally unresolved slots in the earlier interval | Broad reason and recorded diagnostics on conclusion, query and count evidence, where available |
| [short_run.csv](short_run.csv) | Two arms of 64 selected answers each | Training sign, active positions and archived particle diagnosis. Only the four affected rows retain the mean advantage |
| [calibration.csv](calibration.csv) | Additional historical check, four sets of 32 groups | Three-way label transition counts and marginal group counts. Paired group labels are unavailable here |

A group is one prompt with eight answers. Four successive groups in each long interval constitute a batch. Join positions by `(group,slot)`. Group numbers restart in each archive. The short run uses arm, batch and within-batch row number. Original prompt hashes used for internal joins have been removed. Except for the explicitly zero-based list of old review indices, all row and group numbers start at one. Never pool the matched tables, readings or checkpoints as independent samples.

## Four short-run updates

`short_updates` in [checks.json](checks.json) preserves the original step, norm, policy loss and skip flag. The two numbers in each `passes` and `active_groups` entry give the actual verdict total followed by a separate historical audit accepting just the supported aliases. The audit kept the eight originally selected completions per prompt from twelve candidates. It did not rerun the optimizer. Both arms start at the same SFT checkpoint. The short runs used an actor KL coefficient of 0.001. The second arm used a length adjustment that changed one applied reward in its second batch. Both first batches used the binary scores.

The first strict batch contains three all-pass groups. Group 3 supplies all 4,359 active positions. Its six passes include four keys equal to “派送最长用时差值” and two equal to “最长用时差值”. The two failures in rows 8 and 9 used “派送的最长用时差值”. They carry all 1,035 negative positions. Row and column sums force exactly 4/6 of the nominal pair weight to join keys that differ by the linking particle alone, regardless of the pairing. The uniform expansion has eight such terms out of twelve. The other arm has five of the six passing keys with the stage prefix. It also has another active group. The four rejected keys across the two arms belong to one shared prompt.

For all sixteen answers the historical review reports the required value and the completed status, with query evidence accepted. The field audit retained exactly one submitted key in each case. The auxiliary `extra_diagnostic` can contain this sole key with a null marker on an accepted answer. Use `key_count`, from the original submitted-key list, to count keys. Neither the words in an explanation nor the reasoning trace need match across responses. There is no estimate of the gradient attributable to a Chinese character.

## Completeness questions

This interval contains 65 batches with 2,080 answers. Both historical reviews diagnose the same answers. They could change only the 345 originally unresolved cases tagged `presentation`. The remaining 21 comprise 17 incomplete records and four unsupported queries. A blank diagnostic means no value is reported here. For each group the script checks the archived totals against the scope of possible changes. It uses only the old slot order and the three sets of group totals, without assigning revised verdicts to individual answers.

In the earlier archive, one family asks for a mean only when all records have a duration. All 29 requests contain “没填全就报缺数据，填全了就给均值。” A close translation is “Report missing data if any duration is missing. Otherwise give the mean.” The archive names this category `audit`. Its original questions have different IDs. All ask for two counts as well. The common instruction and anonymous row numbers are in `completeness_family` in [checks.json](checks.json).

Its `expected_branch` field contains two indicators per question, in the listed training-group order and the original order of the earlier validation plan. The first tests whether the reference total exceeds the reference count with a duration. The second tests whether the reference requires the missing-data status. Both indicators equal one for all 29 training and all 20 validation questions in this family. The historical text check also requires the two numbers to match the references. A status alone cannot pass. This material does not test the complete-data branch or establish conditional reasoning. The original counts and task identifiers are withheld.

| Original category | Questions | Active before | Active in first review | Active in second review | Net additional passes from first to second |
|---|---:|---:|---:|---:|---:|
| Completeness (`audit`) | 29 | 0 | 7 | 28 | 85 |
| Difference over days (`delta`) | 26 | 15 | 16 | 16 | 0 |
| Multiple quantities (`multi`) | 38 | 13 | 19 | 19 | 0 |
| Percentile (`percentile`) | 63 | 29 | 41 | 41 | 0 |
| Single quantity (`single`) | 25 | 7 | 17 | 17 | 0 |
| Day ranking (`top_day`) | 25 | 12 | 12 | 12 | 0 |
| Stage ranking (`winner`) | 26 | 0 | 22 | 22 | 0 |
| Write request (`write`) | 28 | 4 | 4 | 4 | 0 |
| Total | 260 | 80 | 138 | 159 | 85 |

### What the two archived reviews allowed

Both treatments keep the original verdict unless the item is unresolved for its presentation. A conclusion that does not match the reference fails before any count exception. In the first review, a matching conclusion still needs a successful query check. Unsupported SQL or unverified tool output can remain unresolved. In the second review, after the conclusion check, the tag “多列中两项计数通过” also suffices. This is evidence about two counts in the result. It does not make the full query correct on counterexamples. These are two previously recorded diagnostic conventions. No claim that one is the right verifier follows.

The 29 requests account for 122 of the 366 original U slots. In the existing review, 113 have both that specific multi-column tag and a failed query counterexample check. Among these 113, 85 have a matching conclusion and 28 give a partial mean despite missing data. The latter do not qualify for the exception. Each group's number of matching tagged cases agrees with both its stored `extra_count_evidence` and the difference in its pass totals. A different tag, “双计数通过”, should not be added to those 113.

Of the additional 85 passes, 67 are in 21 groups that had no passes in the first review. The other 18 occur in seven already active groups, so they change weights without adding active groups. Group 179 remains all failures. Each of the 21 entrants had no original P. Twenty had F and U. Group 192 had eight U. A flag requiring an original P cannot cover any of these entrants.

### What the archived tags mean

The run predates this paper. The historical review used an ordered exception list. Among the 122 unresolved answers on these prompts, it marked 31 as also giving a partial mean and marked the other 91 as matching the main conclusion. There is no independent gold standard for this distinction. The review's positions are in `text_review_record.partial_mean_indices_zero_based`. Sort the relevant rows of [free_reviews.csv](free_reviews.csv) by group and slot before counting from zero.

For this training archive the separate count check tracked each required number through its query and column on the observed data and 16 archived challenge databases. At least one successful source returned more than two columns. The two counts could come from different queries. This check did not certify the full query or every claim in the answer. An earlier evaluation described below used a different count test.

The three excerpts in `text_review_record.suffixes` are manually transcribed endings from the original display of group 70. The display collapsed whitespace and removed Markdown bold markers. We replaced numeric values with [数值]. The slots are 1, 2 and 4, corresponding to zero-based review indices 13, 14 and 15. The complete answers and database values are withheld. The script checks the alignment to the old labels. It cannot authenticate the withheld text.

### From group totals to comparisons

Within the 113 tagged records, X means a matching main conclusion, Y a partial mean. Under the archived rule both were rejected in the first review. Only X qualified for the exception in the second. Group-level increases in passes equal X in all 29 rows. No other unresolved cases remain within these groups after review. This lets us count pairs without generating revised slot labels. Group 70 has five X and two Y. Group 192 has seven X and one Y. Both groups have zero passes under the first review.

For a group with p passes and f failures, define S = √(8pf/7) + 8 × 10⁻⁶. Each pass has weight f/S and each failure has magnitude p/S. Every nonnegative matrix on pass–failure pairs with these row and column sums has mass pf/S. Its rectangle on x members of X and y members of Y has mass between max(0, xf + yp − pf)/S and min(xf, yp)/S. Uniform weighting gives xy/S. These are statements about the nominal advantages before any reduction over positions. A skipped group contributes zero.

For nested pass sets of sizes a and p, a ≤ p, the two uniform supports have a(8−p) pairs in common. They lose a(p−a) and add (p−a)(8−p). The script also checks the maximum possible common weight against the uniform overlap. The formulas use the archived nesting condition. In general the two pass counts alone would not suffice.

| Completeness groups | Old pairs | Revised pairs | Shared | Lost | Added | X by Y |
|---|---:|---:|---:|---:|---:|---:|
| Seven active in both | 59 | 91 | 37 | 22 | 54 | 8 |
| Twenty-one newly active | 0 | 271 | 0 | 0 | 271 | 71 |
| One inactive in both | 0 | 0 | 0 | 0 | 0 | 0 |

Across the 29 prompts the total masses are 18.855060 and 93.524108. At most 9.390455 is common. The revised X by Y mass ranges from 18.924488 to 21.396729, with 20.402131 under uniform weights. Each extremum concerns its own question. These terms share answers and are not independent observations.

## Structured answers

P means pass, F means fail and U means unresolved.

- **H** records the historical decision.
- **S** reads the same output with revised SQL evidence recognition.
- **C** includes later boundary corrections to the evidence check.
- **A** applies just the archived, SQL-supported subset of the field recommendations to C. It does not relax other violations or add new SQL rules.

Only H governed the historical run. `active_H` is read independently from the archived action counts. For complete, same-policy groups, the historical mask agrees with admitting all eight responses exactly when both P and F occur and U does not. The script checks this for every position. There is no imputation of zeros for missing verdicts. An ineligible group has a zero vector of **effective coefficients** by definition.

The separate training export was linked by batch, a prompt digest and original within-group position. We verified verdicts, historical reasons and active position counts before removing the digests. The recorded trainability flag excludes U even though its reward field holds a zero. A judged response with this flag set can still be skipped by its group. `logged_gate` in `checks.json` comes from training counters. The historical mean advantage is the stored value, with zeros on excluded groups. The maximum difference from the formula over all 2,048 slots is below 0.0000006. There are no logged training means for S, C or A on these slots.

The abbreviated reasons distinguish supported outcomes, missing tie handling, unrecognized SQL, incomplete records, field checks, counterexample failures, refusals of write requests, invalid JSON and query mismatches. Other reasons are pooled as `other`. A reason is the verifier's recorded explanation. It is not an independent judgment about factual truth.

The question categories cover a daily extremum (`top_day`), a completeness check (`audit`), one or more statistics (`single`, `multi`), a difference (`delta`), a write request (`write`), a percentile (`percentile`) and selection of a stage (`winner`). They are taken from the archived task family. They are not inferred from the generated text.

### Training gate and reduction

The static fragments under `archived_excerpts` in [checks.json](checks.json) distinguish the sequence of one response's checks from batch scheduling. Each pair gives a source line number followed by the text with indentation, a project prefix and the database name removed or generalized. Fragments are for inspection only.

1. The rollout constructs empty response IDs and an empty mask on timeout (lines 240, 244, 295–296). It sets the tool-log flag before returning (180, 183, 198). A completed answer using no tools is different from a missing log.
2. The runtime helper checks for timeout, runtime error or missing tool log (63–65, 77–78). Any one suffices for the recorded incompleteness verdict. The verifier calls this helper and returns on failure (183–185), before the file digest check (195), final field check (206) or query evidence call (211, 267).
3. An unresolved answer loses its training mask (verifier lines 149, 151). The gate reads this field (139, 145), drops any group containing such a slot (63–65), and keeps only eligible mixed groups (74–78, 88).

The Chinese fragments under `training_notes` come from an existing implementation audit. An update used one mini-batch of 32 responses (four prompts with eight responses each), one PPO pass, a mean over active positions, no reward or actor KL term, and zero entropy coefficient. Microbatches had one response. One global cap of 1.0 applied to the aggregate gradient. Token-level likelihood-ratio clipping is a distinct operation. The reference in the paper is the clipped aggregate, before any change to optimizer state.

## Field review

The targeted field review included exactly the C-eligible groups whose failures all had a field-related reason. The script reconstructs the subset. The review was informed by prior errors. It cannot estimate error prevalence outside that subset.

- `form` records a linking particle (`particle`), a redundant shift name (`shift`), percentile spacing (`percentile_space`), surplus keys (`extras`), a status substituted into a required key (`status`), an omitted metric or qualifier (`domain_only`, `missing_metric`, `missing_p`) or the wrong aggregation unit (`wrong_unit`).
- `target_matches` concerns the requested content. `sql_check` records the evidence decision before any additional SQL exceptions. `proposed` records the original review recommendation. Only proposed rows with `sql_check=PASS` enter A. One proposed percentile case required a separate SQL exception and is not one of the eight.

The script joins the 47 reviewed responses to the training export. It verifies 37 negative historical means and 21,400 active positions among them. The line marked `nested` separates the percentile spacing case with an additional SQL issue. The other two percentile spacing cases account for all 2,382 historical positions among the eight responses changed by A.

For the matched pair, start from the H→S groups with six P→P, one U→P and one F→F. Of those, groups 36 and 80 have a field check on the remaining failure. Before A, their multisets agree on verdict paths, abbreviated reasons, task category and the historical active indicator. Their remaining failures both match the target and pass the recorded SQL check. Group 36 slot 6 and group 80 slot 8 receive opposite recommendations. This equality concerns the specified summaries only. The answer text and the required keys differ.

### Inspecting the Chinese keys

In `field_keys.json`, `stages` lists the operations in the request and `required` lists the target keys. `keys_by_slot` is in the same order as the eight numbered slots. `review_reason_by_slot` is keyed by the one-based slot number of each reviewed failure. Absence from this dictionary means the response passed C. One `wrong_unit` case lists a generic description of 11 location-specific keys in the recorded diagnostic. Its slot appears in `condensed_slots`. We retain only this description. We do not release the identifiers.

These keys let the reader inspect earlier recommendations. For example, group 167 asks for the same field at the same stage as group 80. Among its eight submissions, the three with an additional linking particle change from F to P. Group 80's omitted metric stays F. The review also accepts the spacing variant for rank 65 in group 191 but retains the failure that omitted rank 70 in group 75. A spacing decision is relative to the aliases the verifier already allowed. The submitted and target strings may differ in additional ways. This information is retrospective. It is inappropriate to use a review reason as a pre-review predictor.

For each reading count p times f on active groups only. When both readings are active, shared directed pairs equal the product of the counts of retained passes and retained failures. In order H to S, S to C and C to A, the shared counts are 1,136, 1,366 and 1,324. C to A closes five groups. Groups 11, 36, 167, 191 and 211 lose 7, 7, 15, 7 and 12 pairs respectively.

In H, slot 6 of group 11 and slot 8 of group 191 were the only historically active answers among the eight edits in A. In each case there were seven passes. With the recorded lower clip at 0.8, a failed response of length l contributes at least l × 0.8 × 7 / (S × N) to the policy loss for the batch with N active positions. In batches 3 and 48 the pairs (l,N) are (1,714, 19,806) and (668, 7,971). These lower bounds are 0.171338850 and 0.165922567 to nine decimal places. The recorded losses, 0.187574237 and 0.0416909996, include cancellation. Neither a loss term nor its bound measures the effect of a token on a parameter.

## Matched evaluation questions

The archival field `prior_validation` in [checks.json](checks.json) contains the original evaluation totals for the same 200 validation questions, one answer per model and question. The saved plan labels 20 of them as completeness checks. The original IDs do not overlap the 260 free-text training question IDs. The three checkpoints share the same evaluation questions. These 600 answers are never included in the grouped training counts.

| Qwen3.6-27B checkpoint | All questions P / F / U | Completeness P / F / U |
|---|---|---|
| Base | 86 / 77 / 37 | 0 / 9 / 11 |
| After 15 SFT steps | 71 / 93 / 36 | 0 / 13 / 7 |
| After eight GRPO steps from the SFT model | 77 / 84 / 39 | 0 / 12 / 8 |

A diagnostic in the original archive examined the 26 unresolved completeness answers. Of these, two passed the separate query check, 21 failed its counterexample test, one gave the wrong query result and two timed out. For 20 of the 21 failures, another check located the two required counts in distinct columns of a single result row. The same column positions matched both counts in each of 16 challenge databases. This counts **answers pooled across checkpoints**. It says nothing about acceptance of the prose or the number of distinct questions among those 20 answers.

These are pre-existing totals from a separate evaluation. Its diagnostic predates the two reviews of the free-text groups. It could have informed their development. It therefore provides an earlier instance of the evidence problem without independently validating either an assignment rule or a scoring convention. The release includes original aggregate fields, without evaluation traces, per-model overlap of the 20 cases or alternative judgments. The nonoverlap of IDs was checked against the private plan. It does not establish semantic independence.

The free-text SFT step 15 panel and a separate named-field evaluation use the same 200 task IDs, user requests, goals, references, environments, database snapshots and shift specifications. We checked these links against the original payloads before redaction. The surrounding instructions, dictionary, output contract, verifier and sampled answers differ. This comparison cannot isolate the effect of formatting. In contrast, the two named-field decisions use the same archived answers. The revision was informed by the validation errors and used historical reconstruction of tool evidence. It is not a blind generalization test.

`matched_contracts.literal_counts_PFU` gives the free-text category margins. There is no full paired free-text decision file. The entries in `named` retain the category, the two decisions and their reasons, in the original named-output order. Each key in `field_details` is a one-based index into this array, independent of the earlier 122-answer exception list. The stored one-to-one key bindings, omitted values' match indicators, extra key names and evidence checks cover the 69 initial field failures. Requested values and status matched under the recorded binding in all 69. Seven contained surplus fields. Among the remaining 62, 58 passed, one failed a query counterexample and three were left unresolved.

For percentile tasks 36 answers moved from failure to pass. Thirty-three preserved the sequences of digits in every archived key binding. In fourteen of the 36, every key is unchanged or differs by the particle in “用时的”. The three with missing percentile numerals used stage-specific names for duration. Their historical acceptance is contract-specific. Within the 49 matched tasks the strict ordering survives counting only the 33 numerically explicit additions and giving the free-text side its seven unresolved answers. This is an inequality using existing counts, not a new verdict.

## Scope and disclosure

These files support independent arithmetic conditional on the archived decisions. They cannot recreate a rollout, adjudicate the semantics or establish training benefits. The release excludes full free-text answers and prompts, queries, source identifiers, raw task values, database records and machine paths. It includes short de-identified output fragments and field names. Codex assisted with analysis, writing and checks. All underlying model responses, judgments and training measurements predate this study.

### Use of existing artifacts

This supplement supports checking the arithmetic of the paper. It includes short redacted control-flow excerpts. We do not distribute model weights, an executable trainer, full queries or databases. The upstream [Qwen3.6-27B model card](https://huggingface.co/Qwen/Qwen3.6-27B) and [verl repository](https://github.com/verl-project/verl) list Apache-2.0. Those notices describe upstream artifacts. No license to the underlying application data or further distribution of its traces is asserted here. Original raw data remain restricted. No new license is granted by this audit.
