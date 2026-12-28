# Additional archival calculations

For the main paper see [README.md](README.md). These calculations document earlier questions about the same archives. The archived supplementary analysis covers earlier questions on verification costs, risk and language. The current paper's main counts can be checked separately. In the local evidence folder run the following with Python 3.10 or newer.

```console
python -I -B -X utf8 extended.py
```

## Units and files

| File | Unit | What the record preserves |
|---|---|---|
| [segments.csv](segments.csv) | 6,592 responses in three earlier training branches | Local batch, group and slot numbers, archived flags, lengths and logged advantage means. The third branch overlaps the 2,048 detailed structured records |
| [responses.csv](responses.csv) | 2,048 records in 256 groups of eight | The same slot at four stages, a positive historical action-count indicator, coarsened verifier reasons and question category |
| [historical.csv](historical.csv) | The same 2,048 records in linked training and length exports | Historical verdict, individual trainability flag, binary reward, count of active positions, logged mean advantage after the group gate, output flag, total length indicator, total response positions and two pre-existing text length estimates |
| [fields.csv](fields.csv) | 47 selected field-related failures | Archived review category, content and evidence checks, recommendation and historical active positions |
| [field_keys.json](field_keys.json) | 26 groups with 208 responses | Stage names, required and submitted keys, and pre-existing Chinese explanations for the 47 reviewed failures |
| [free_form.csv](free_form.csv) | 260 groups of eight in an earlier free-form training run | Original verdict strings, counts of positive and negative advantages, and two pre-existing hypothetical review summaries at group level |
| [free_reviews.csv](free_reviews.csv) | The 366 historical U slots in the earlier run | Reason for U, and original conclusion, query and count diagnostics where the earlier review provided them |
| [calibration.csv](calibration.csv) | Four earlier model × temperature panels | Group counts before and after revision, verdict-transition totals for 256 slots per panel and the histogram of unresolved counts by prompt before revision |
| [short_run.csv](short_run.csv) | 128 selected responses in two separate two-batch training arms | Verifier outcome, number of active positions, sign of the logged mean advantage and the particle-only flag from a prior field review. The four flagged records include their mean advantage rounded to six decimals |
| [checks.json](checks.json) | Recorded checks and examples | Training counters, historical controls, field keys for two matched groups, pointers to the boundary cases and counts from an earlier review, and archived aggregates for 32 batches |

All group, slot and row numbers start at one. The main join across files uses `(group, slot)` in `responses.csv`, `historical.csv`, `fields.csv` and `field_keys.json`. Pointers in `checks.json` use that numbering except for `free_form_example`, which belongs to the earlier free-form archive. Join `free_reviews.csv` only to `free_form.csv`, by group and the one-based position in `original_order`. The short training arms share eight prompts with each other. The four calibration panels reuse a set of 32 prompts. All sources concern one application. Do not pool them as independent trials.

### How typical is the largest length contrast?

Within the 14 batches with no U, batches 54 and 59 have one active group each. The other 12 supply one comparison each. Let s and t be the smallest and largest positive group totals of `active_positions` and W their batch sum over all positive groups. Under the independent equal-coverage model for whole groups, divide the relative excess of the shorter group's expected coefficient over the longer one's by 1 − a, where a is the probability that a group is observed. The script reports the following functions of the lengths, without selecting a value of a.

| Length function | Interpretation | Median over 12 batches |
|---|---|---:|
| (t − s)/(W − t) | Lower envelope valid at all rates | 0.18266593 |
| W(t − s)/[(W − t)(W − s)] | Limit at full coverage | 0.33700092 |
| (t² − s²)/(st) | Upper envelope valid at all rates | 0.59995414 |
| t/s | Limit of the uncentered coefficient ratio at vanishing coverage | 1.34448244 |

These are exact fractions before rounding. The median averages order statistics six and seven. The largest t/s occurs in batch 3, the largest slope at full coverage in batch 10. Batch 23 has equal positive lengths. A contrast defined by this model does not identify any historical coverage probability.

### Which groups count under archived resolutions?

This check compares **sets of groups**, without estimating lengths or modifying any verdict. Select batches with at least one original U, at least one originally active group, and an already archived reading with no U that leaves earlier P and F fixed. For each originally unresolved group record whether its completed counts contain both signs. The column headings below refer only to these groups.

| Reading | All become mixed | All become unanimous | Both occur | Batches | Originally active groups |
|---|---:|---:|---:|---:|---:|
| Structured S | 3 | 1 | 1 | 5 | 9 |
| Free-form first | 15 | 14 | 2 | 31 | 52 |
| Free-form second | 25 | 3 | 3 | 31 | 52 |

Let N be the sum for originally active groups. Write X and Y for pre-filter generated positions of originally unresolved groups that end mixed and unanimous respectively. The completed support calls for N + X. Holding space for all unresolved groups counts N + X + Y. Counting only original survivors gives N. With positive group lengths the first column identifies exact agreement of the reserved denominator with the completed one, the second identifies exact agreement of the survivor denominator, and in the third they bracket the completed denominator strictly. These identities do not recover a missing numerator. They do not test a probability law or training performance.

**Structured.** In [responses.csv](responses.csv) compare H and S slot by slot. Six of the 50 batches with U have no U in S. Batch 25 also changes a known F to P and fails the filter. The five others had 36,952 active positions and only nonempty U records. Entries in the last two columns are counts of groups, independent of the unobserved pre-filter lengths.

| Batch | Original active groups | N | Become mixed | Become unanimous |
|---|---:|---:|---:|---:|
| 8 | 3 | 14,160 | 0 | 1 |
| 9 | 1 | 4,226 | 1 | 1 |
| 12 | 3 | 14,419 | 1 | 0 |
| 20 | 1 | 903 | 2 | 0 |
| 24 | 1 | 3,244 | 1 | 0 |

Separately, in 27 of the 50 batches **every** unresolved group already shows a P and an F in H. In 13 only some do, in 10 none do. In the first 27 any binary completion preserving observed labels keeps those groups mixed. Of these 27, 26 have survivors, with 44 originally active groups and 178,926 active positions. Four of the 27 have no empty output (12, 20, 24, 25). The statement about binary completions is conditional whenever empty records lack meaningful latent verdicts. It does not require using S.

**Free form.** Use [free_form.csv](free_form.csv) and [free_reviews.csv](free_reviews.csv). The two earlier scenarios concern the same responses. Both are read under the archived convention that only U is revisited. Group margins alone cannot prove that every previously decided slot was held fixed. Of 41 batches with only presentation-related U, batch 4 retains U. In the other 40, the original number of active groups was zero in nine batches. Retaining these nine would give (20, 15, 5) and (32, 4, 4). They do not have surviving coefficients to compare.

Among the 31 selected batches, 15 stay in the first column, three stay in the second, eight move from the second to the first, three from the second to the third and two from the third to the first. The eight switches between opposite extremes occur in batches 7, 11, 22, 28, 48, 56, 58 and 64. For example, in **free-form** batch 48, groups 189–191 all show both verdicts. Group 192 has eight U and asks for a data completeness check. All eight have a failed counterexample check and two verified counts. Seven have a matching main conclusion, while one also gives a partial mean. The two previous scenarios record (0 P, 8 F) and (7 P, 1 F) for this group. The two denominator memberships differ by exactly that group. The archive provides neither the group's action count nor a definitive label. Structured batch 48 belongs to a different run.

### What is a slot in this archive?

The order follows the historical export. Within each of the 256 groups the total response lengths first weakly increase and then weakly decrease. The maximum is unique, with counts (0, 0, 20, 95, 114, 21, 5, 1) at slots 1 through 8. The 76 empty records are at the first (51) and last (25) positions. Both endpoints are empty in 15 groups. In all 40 batches containing an empty record, the first slot of the first group is empty. The 48 nonempty U records occupy all eight slots, with counts (6, 8, 4, 8, 5, 4, 7, 6). The numbers of groups containing U by first through fourth position within their batch are 43, 17, 13 and 14. The corresponding numbers containing empty records are 40, 12, 5 and 4.

These are archived positions. The log does not establish draw order, dispatch time, or the step at which the ordering arose. It would be unsound to estimate inclusion probabilities by these ranks. In the mathematical analysis the identity of a response must be fixed before applying a visibility mechanism.

### What can a logged gradient norm exclude?

The `training_loss` section of [checks.json](checks.json) contains the historical batch norms and a global cap of 1. These are separate from the token-level clipping fractions. The two archival selections contributed 5 and 30 rows with three overlaps. In the overlap the absolute differences in the reported norms are below 10⁻⁹. The more precise series is retained. The resulting 32 rows represent batches 3, 8, 32–41, 44–62 and 64. This is a selected subset. Batches 3, 54 and 59 have no U. Of the other 29, only 8, 34 and 56 have no empty output.

For one fixed batch let N be the active count, G the norm before global clipping, c the cap and L the extra positions in a denominator that leaves the numerator unchanged. The calculation assumes one common scaling of the merged policy gradient and ideal Euclidean clipping. It does not cover added gradients, multiple optimization steps or an implementation-specific stabilizer. All recorded G exceed c. Scaling by N/(N+L) then clipping gives the same vector as clipping the original gradient precisely when L ≤ N(G/c − 1). With nonzero G the distance between the two ideal clipped vectors is max(0, c − GN/(N+L)). This concerns a fixed response tensor. Nothing is inserted in an empty row.

The recount subtracts 10⁻⁶ from each printed norm for a conservative comparison. Call the resulting threshold B. In the rows printed with `U`, sum over **every response** in groups with an unresolved verdict. In rows marked `all`, sum over every group excluded by the gate, including fully judged unanimous ones. Let R be the sum of `total_positions` in these groups. The eligible generated positions are a subset of the response positions counted by the attention mask. Thus L ≤ R, even though the exact pre-filter generation masks were not saved.

- R ≤ B certifies equality for batches 8, 33, 40, 50, 56, 58, 62 and 64 when only unresolved groups add positions. For the all-group denominator this certifies batches 8, 50, 56 and 58. R > B is inconclusive.
- For instance, batch 8 has N = 14,160, G = 3.735740252 and R = 27,377. B exceeds 38,738. Batch 48 has N = 7,971, G = 4.5560907783 and R = 65,658. Its B is below 28,346.
- A separate, pre-existing count `recoded_positions` was calculated by re-encoding the saved assistant turns without tool returns and adding one end position per turn. Across the 912 active responses this count minus the recorded active length equals −1, 0 and +1 in 9, 899 and 4 cases. Another 1,060 responses had outputs but were excluded. Their true generated lengths are unobserved. The 76 empty rows have zero total and recoded positions. No tokenization is performed by the recount.

Let J be the sum of the prior text counts and k the number of nonempty outputs in the extra groups. A change after ideal clipping **requires** (L − J)/k > (B − J)/k. When only unresolved groups add positions, the smallest right-hand side across the 29 rows is 11.50546… in batch 57 (N = 6,562, G = 3.9302988961, J = 18,987, k = 21, B = 19,228.61479…). Even there at least 242 additional positions beyond J would be necessary. The next smallest right-hand side is over 181 in batch 60. No error bound learned from active responses has been imposed on excluded ones.

The threshold relative to J is specific to that counting convention. A still earlier estimate of generated length (`earlier_estimate`) was preserved for the same responses. On active rows its difference from logged lengths has minimum −1, median +11 and maximum +71. In batch 57 its sum over unresolved groups is 19,296. The two archived estimates fall on opposite sides of the threshold. Neither is the missing generation mask. The eight certificates from R use neither estimate.

For batch 41, N = 3,613 and G = 6.1973678047, so both the guarded and the printed-norm thresholds lie between 18,778 and 18,779. Including only unresolved groups gives J = 14,394 and k = 15. Also including the unanimous group gives J = 18,834 and k = 23. If the absolute count error were at most one per nonempty response, the first count could not reach the threshold while the second would exceed it. This last statement is conditional. No gradient or optimizer state has been replayed.

## Using the passive denominator when no more checks are available

For the batch 8 example, read groups 29 through 32 in [historical.csv](historical.csv) and group 29 in [responses.csv](responses.csv). The original group totals are 0, 4,569, 5,056 and 4,535. In group 29, the two unrecognized responses in slots 6 and 8 were later marked P in S. The recorded sum of all eight response lengths including tool returns is 27,377.

The lengths in the all-rates inequality for batch 3 can be checked in groups 9 through 12 of [historical.csv](historical.csv). They are 1,634, 2,849, 8,031 and 7,292, for a sum of 19,806. With all four groups mixed, the contrast between the extremes is 8,031 − 1,634 = 6,397. The sum excluding the longest group is 11,775. These integers suffice to substitute into the all-rates algebra in the paper. They say nothing about the rate of missingness.

The field revision in [responses.csv](responses.csv) changes slot 6 of group 11. A unanimous group contributes no contrast. Holding every other mask and ratio fixed gives a denominator of 19,806 − 8,031 = 11,775. The coefficient on each retained token would increase by 8,031 / 11,775, about 68.2%. This separate example concerns two complete readings. Both normalizations agree on each complete reading, so the example does not evaluate a missing-verdict correction.

The following describes the exchangeable-visibility normalization for a training batch with fixed answers. The historical data do not provide its inputs for every suppressed group. The recount does not run the proposal.

1. Count the eligible generated token positions in each group **before** using verifier labels. Omit padding and observations supplied by tools.
2. For the numerator, keep fully judged groups with at least one pass and one failure. Their token counts sum to the ordinary surviving denominator.
3. For the proposed denominator, add the pre-filter counts of every incompletely judged group. Do not add the tokens of fully judged unanimous groups.
4. With at least one survivor, multiply the policy loss averaged over survivors by the surviving count divided by this larger count. Otherwise the contribution is zero. Use the same batch boundary for both counts. This calculation is for the policy term before any nonlinear optimizer step.

This choice uses exchangeability of the set of fully visible groups conditional on fixed responses and labels. If only equal marginal group visibility is available, on an incomplete batch the conservative alternative counts **all** pre-filter generated positions in the denominator, even those of known unanimous groups. Both rules keep the historical denominator on a complete batch. With unequal marginals, the appropriate relative probabilities for reweighting survivors are conditional on the batch being incomplete. The archival proportions are insufficient to identify these probabilities. An absent output cannot stand in for a randomly erased binary label.

## Seven observed counts and the scale calculation

[historical.csv](historical.csv) has 114 fully judged mixed H groups. Read the verdicts by group, count passes and check that all eight responses had active positions. The support covers every possible mixed count.

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Groups | 5 | 9 | 6 | 7 | 13 | 23 | 51 |
| First group index | 47 | 4 | 13 | 5 | 3 | 10 | 8 |

The remaining calculations in this section are identities about the specified normalization. They generate no masks and use no estimated probabilities of missing verdicts. In particular, there is no evidence that actual failures were uniform.

Let L(j) = √(8j(8−j)/7) + 8 × 10⁻⁶. For the polynomial with Bernstein coefficients 1/L(i+1) of degree six, the coefficient of the sixth power is the alternating sum of these seven numbers weighted by the binomial coefficients (1, 6, 15, 20, 15, 6, 1). Put A = 2/L(1) + 30/L(3) and B = 12/L(2) + 20/L(4) within this section. Then A − B ≈ 0.03535282. The endpoint-to-midpoint ratio is (64/L(1))/(A+B) ≈ 1.425776. These are properties of a scale, not effect sizes observed in training.

For a uniformly omitted single verdict the retained coefficient multiplier for an original mixed group with j passes has the form

```text
r(j) = L(j) [(j−1) h(j−1, 8−j) + (7−j) h(j, 7−j)] / 8.
```

A term with zero multiplier is zero, without querying h at a boundary. The alternating sum with weights binom(6, j−1)/L(j) cancels since adjacent entries contain the same unknown with opposite coefficients. For positive multipliers the largest divided by the smallest is at least Γ = A/B ≈ 1.004465. A construction attaining the bound has one multiplier τ = 6L(1)/(8L(2)) on odd counts and τΓ on even counts. On seven judged responses, using the smaller class size to index the three values, the equations require

```text
V₁ = 1/L(2)
V₂ = [8τΓ/L(2) − V₁]/5
V₃ = [8τ/L(3) − 2V₂]/4.
```

The script checks 6L(4)V₃/8 = τΓ, the monotonicity requirements and the last-step bounds with c₀ = 6(1−L(1)/L(2)). This calculation concerns the transfer of coefficients under a specified observation model. It uses no observed rates, no re-masking and no per-answer alternate advantages.

For the independent-retention expansion at full coverage the leading coefficient of the smallest possible spread minus one is 8τ(Γ−1) ≈ 0.02046. The corresponding lower bound for the largest allowed magnitudes is 8(3/4−τ) ≈ 1.4174. Both statements concern fixed complete pass counts and ratios of expected weights. Neither number estimates a change in the model.

## Which observations separate the rules?

The script prints counts from H and S. It does not construct advantage vectors for other training rules. All 61 historical groups containing P, F and U have eight zero means. The training export supplies both the individual trainability flags and the effective values after group filtering. The distinction matters for checking how unresolved responses enter a group.

For the sign argument, group 169 contains five P→P slots, one U→U, one U→P and one U→F. It is the sole group in which an upward and a downward edit coincide. The printed columns by pass count use **each version's own group composition**. The first two columns after k count U slots at H and S. The next counts U→F slots by **S** pass count. The final column subtracts the second U count and twice the U→F count from the first. Its only negative value occurs at zero passes. These are marginal counts of the same observed verdicts.

## Field review and short runs

The targeted field review included exactly the C-eligible groups whose failures all had a field-related reason. The script reconstructs the subset. The review was informed by prior errors. It cannot estimate error prevalence outside that subset.

- `form` records a linking particle (`particle`), a redundant shift name (`shift`), percentile spacing (`percentile_space`), surplus keys (`extras`), a status substituted into a required key (`status`), an omitted metric or qualifier (`domain_only`, `missing_metric`, `missing_p`) or the wrong aggregation unit (`wrong_unit`).
- `target_matches` concerns the requested content. `sql_check` records the evidence decision before any additional SQL exceptions. `proposed` records the original review recommendation. Only proposed rows with `sql_check=PASS` enter A. One proposed percentile case required a separate SQL exception and is not one of the eight.
- `active_tokens_H` and `active_tokens` count historical action positions. In the separate short runs, `row` indexes the original batch, and `advantage_sign` is the sign of the recorded mean advantage. The strict arm used the binary objective. The relative arm also allowed an efficiency adjustment. The short-run calculation uses recorded signs and masks for both arms and never substitutes the main study's binary formula.
- The short-run alias indicator is a prior diagnostic on the same prompt in both arms. Changing eligibility under that review is a retrospective calculation. Only the original signs and masks describe the recorded run.

The script joins the 47 reviewed responses to the training export. It verifies 37 negative historical means and 21,400 active positions among them. The line marked `nested` separates the percentile spacing case with an additional SQL issue. The other two percentile spacing cases account for all 2,382 historical positions among the eight responses changed by A.

For the matched pair, start from the H→S groups with six P→P, one U→P and one F→F. Of those, groups 36 and 80 have a field check on the remaining failure. Before A, their multisets agree on verdict paths, abbreviated reasons, task category and the historical active indicator. Their remaining failures both match the target and pass the recorded SQL check. Group 36 slot 6 and group 80 slot 8 receive opposite recommendations. This equality concerns the specified summaries only. The answer text and the required keys differ.

### Inspecting the Chinese keys

In `field_keys.json`, `stages` lists the operations in the request and `required` lists the target keys. `keys_by_slot` is in the same order as the eight numbered slots. `review_reason_by_slot` is keyed by the one-based slot number of each reviewed failure. Absence from this dictionary means the response passed C. One `wrong_unit` case lists a generic description of 11 location-specific keys in the recorded diagnostic. Its slot appears in `condensed_slots`. We retain only this description. We do not release the identifiers.

These keys let the reader inspect earlier recommendations. For example, group 167 asks for the same field at the same stage as group 80. Among its eight submissions, the three with an additional linking particle change from F to P. Group 80's omitted metric stays F. The review also accepts the spacing variant for rank 65 in group 191 but retains the failure that omitted rank 70 in group 75. A spacing decision is relative to the aliases the verifier already allowed. The submitted and target strings may differ in additional ways. This information is retrospective. It is inappropriate to use a review reason as a pre-review predictor.


### Which edits constrain a shared rule?

The two endpoints of an edit belong to the same prompt. Comparing a rule at the same counts on **different** prompts requires that the rule share parameters across prompts. Three original edits already give a chain of states for such a rule. The following table shows the strings in the archived slot order. Groups 86, 147 and 93 are three separate questions.

| H group | H verdicts | S verdicts | Changed slot |
|---|---|---|---|
| 86 | UPPPPUFU | UPPPPPFU | 6 |
| 147 | UPPPPPFU | PPPPPPFU | 1 |
| 93 | PPPPPPFU | PPPPPPFP | 8 |

With four, five and six initial passes, respectively, the archive has two, two and seven such single U-to-P edits in the presence of one failure. Complete H groups with four through seven passes number 7, 13, 23 and 51. The script checks which transitions exist and lists their group and slot numbers. It never applies a new rule to the saved responses.

In the five groups containing changes from C to A, the changed slots are precisely all the failures at H. Each S keeps every judged slot at H and converts any remaining U to P. The structured groups have (P,F,U) counts (7,1,0) in groups 11 and 191, (6,1,1) in group 36, (3,3,2) in group 167 and (5,2,1) in group 211. S and C agree. The arithmetic lower bound on total negative magnitude in each of these groups uses the prior H and S verdicts, not a semantic judgment or new training run. A field review is a recommendation. No assumption about the correctness of that recommendation enters this bound.

### Reading the lower bound on the reviewed failures

Let L(j) be the complete-group denominator for j passes, and let p(r) = max(0, 1 − c/r). For a mixed group with k passes and f failures, put s = max(k,f) and t = min(k,f). A rule depending only on these counts that meets the revision cap on every pair has scale at least the product of p(r) for r from s to 7−t, divided by L(t). Use one for an empty product. Here c bounds the excess change to unedited slots by requiring their absolute movement to be at most (1 + 2c) times that of edited slots. Filling one unresolved slot in the larger class forces the old scale to be at least p(s) times the new one. Repeating until that class has size 8 − t gives the product. These revision calculations use the extended recount.

Multiply the scale by kf for the total magnitude of the failures. In groups 11 and 191 the product is empty, in group 36 it is p(6), in group 211 it is p(5), and in group 167 it is p(3)p(4). Since the changed slots are all original failures in those groups, the smallest possible sum of their original magnitudes is

```text
14/L(1) + 6 p(6)/L(1) + 10 p(5)/L(2) + 9 p(3)p(4)/L(3).
```

This substitution uses only the recorded counts above. The formula is an attainable lower bound over count rules, not an outcome of training on the revised verdicts. The per-state count-rule argument does not in general apply to rules that use the answer text.

### Two field changes with logged batch losses

Groups are ordered in batches of four, starting with 1–4. The `training_loss` entry in [checks.json](checks.json) gives the first group index, number of active groups, active position count, signed policy loss, and two clipping indicators. One diagnostic covers five batches in this interval and a later diagnostic covers 30. Three overlap. We checked the duplicate entries, kept the higher precision, and aligned all 32 denominators and group counts with [historical.csv](historical.csv). These are selected records. They cover both field edits previously carrying negative historical advantage. No individual response loss is known.

Compare slots 3 and 6 of group 11 in [field_keys.json](field_keys.json). Each of the two keys in slot 6 differs from its counterpart only by spaces around 60. The same comparison applies to the second key in group 191, slots 2 and 8, with 65. The answer texts and underlying queries need not coincide. Neither the probability ratios nor a second optimizer update were observed for a revised batch.

For groups 9–12, H, S and C coincide on every slot. A changes only slot 6 of group 11, its sole failure. The historical loss averages over all 19,806 active positions. Positive advantages enter with a negative sign and a probability-ratio multiplier bounded above by 1.2. Negative advantages enter with a positive sign and a multiplier clipped to [0.8, 3]. For positive and negative advantages in group 11 write P and E for the respective absolute sums including the original denominator. Use X and Y in the same order for the other three groups. The signed log value is T = E − P + Y − X = 0.187574237. The active pass and failure counts in positions are (1186, 448), (2159, 690), (6317, 1714) and (6187, 1105).

The conditional calculation holds each surviving position, ratio and advantage fixed. Removing group 11 leaves 11,775 positions. Their absolute change in loss terms is d(X+Y) with d = 8031/11775. Subtracting the edited absolute change from the unedited one gives P + d(X+Y) − E = (1+d)Y − (1−d)X − T. Clipping bounds imply P < 0.136, E > 0.171, X < 0.229 and Y > 0.200, so the difference exceeds 0.075 and E < 0.353. This is a bound on the sum of absolute changes in scalar loss terms. It does not measure the signed difference of two losses, policy gradients or model quality. Missing ratios stay unknown.

For groups 189–192, only groups 190 and 191 contribute. Groups 189 and 192 have verdict changes from H to S but remain ineligible through A. The active groups retain H at C. Only slot 8 of group 191 changes at A. The batch has 7,971 positions with (2545, 798) on group 190 and (3960, 668) on group 191. Its recorded T is 0.0416909996. With P and E in group 191 and X and Y in group 190, P < 0.211, X < 0.207 and Y > 0.129. Now d = 4628/3343 > 1. The same gap is (1+d)Y + (d−1)X − T > 0.265. Also E < 0.332. Thus the unedited share exceeds 64%. Even the other question alone has d(X+Y) − E > 0.265 − 0.211 > 0.

**Local slope of a change in a loss term.** Consider the log ratio after bounding it to [−20, 20], as an independent coordinate per position. Use the larger absolute one-sided slope of the term difference at a clipping threshold. Within the exponential branch the magnitude of each slope equals the absolute change of that term. On a clipping plateau the slope is zero. This concerns individual coordinates before applying a shared model Jacobian.

The logged ordinary clipping indicator is 1 on passes with a ratio above 1.2 or failures below 0.8. The dual indicator is 1 on failures above 3. Each is averaged first within a response over active positions and then over 32 responses, with empty responses counted as zero. In the second batch the sums of the response fractions are 32 × 0.0610928925 < 1.956 and 32 × 0.0000649688 < 0.0021. The longest unedited responses on the three relevant branches have 747, 682 and 481 positions. With L(j) = √(8j(8−j)/7) + 8 × 10⁻⁶, the maximum loss-change mass per unit of unedited clipping fraction is at most

- max{747 × 1.2/L(1), d × 682 × 1.2 × 2/L(2), d × 481 × 0.8 × 6/L(2)} / 7971 < 0.109 for ordinary clipping,
- d × 481 × 3 × 6/L(2) / 7971 < 0.407 for dual clipping.

Hence the total unedited mass on plateaus is below 0.215. Dropping edited plateau terms can only increase the gap. The gap in sums of absolute coordinate slopes is therefore above 0.050 and the unedited share exceeds 53%. We make no such majority claim for slopes in the first batch.

**What can be inferred about the dual indicator?** Multiply the recorded mean by 32. This sum must have the form ∑ᵢ cᵢ/nᵢ over active failures of lengths nᵢ with integer hit counts cᵢ. In the first batch it is about 0.00116685. The five lengths are 1714, 1105, 448, 350 and 340. A single hit on any of the shortest three exceeds the total. A hit on the second longest falls short alone and overshoots with any further hit. Exactly two on the longest fit. In the second batch the total is about 0.00207900 and the lengths are 668, 481 and 317. Two hits anywhere exceed it, and only a single hit on 481 fits. These deductions allow an absolute tolerance of 10⁻⁶ on each sum, wider than the displayed rounding. Neither the token indices nor their ratios are identified.

## Two recorded free-form review scenarios

The old run contains 65 batches of four prompt groups, with eight slots in each. `original_order` lists the historical verdicts by original row number within a group. `positive` and `negative` count slots with the respective logged advantage signs. The two review scenarios are retrospective and were saved before the present paper. The first combined an interpretation of presentation ambiguities with the then-current query checks. The second also allowed verified pairs of counts from multi-column results. The additional cases appear in `extra_count_evidence`. Both are compared to the original decisions.

The historical procedure restricted edits to U slots marked as presentation ambiguities. Of the 366 unresolved slots, 345 had this reason. The numerical check in the script verifies compatibility with that restriction. The margins alone cannot establish that the restriction was followed. The two scenarios have no new per-slot verdicts in this release.

The three review columns reproduce the original short Chinese entries. Empty cells mean the corresponding check was not recorded. The 17 incomplete and four unsupported U slots have no wording review. These columns do not contain database values, model completions or new adjudications.

The group index also retains the original batch boundaries, four consecutive groups per batch. Count a historical group when `positive` and `negative` are both nonzero. The counts at one through seven passes are 9, 3, 6, 7, 12, 19 and 24. Use `reason` in [free_reviews.csv](free_reviews.csv) to distinguish sources of U at the batch level.

| Batches | With 0 active groups | With 1 | With 2 | With 3 | With 4 | Total batches | Total active groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| No U | 0 | 2 | 2 | 2 | 0 | 6 | 12 |
| At least one U | 14 | 26 | 15 | 4 | 0 | 59 | 68 |
| Total | 14 | 28 | 17 | 6 | 0 | 65 | 80 |

In 41 of the 59 batches with U, all unresolved verdicts concern presentation. They account for 54 of the 68 active groups in the second row. The table uses the original advantage signs and excludes both retrospective readings. It supplies no action lengths for this earlier archive.

### A group with both resolutions on record

The two excerpts in `checks.json` ask how many records were marked exceptional and how many of those had a duration filled in. If any duration is missing, the agent must report missing data. Otherwise it must give the average. This is why the evidence for two separate counts matters.

Free-form group 214 asks for a data completeness judgment. Its original verdicts, in order, were `PFFFFUFF`. All eight historical advantage signs were zero. Slot 6 is the only U. The archived review records that the main conclusion matched the reference, the query failed a counterexample check and two counts in a multi-column result were verified. The original Chinese diagnostics are in `free_reviews.csv`.

| Reading | P | F | U | What can be determined |
|---|---:|---:|---:|---|
| Original | 1 | 6 | 1 | One unresolved slot |
| First saved scenario | 1 | 7 | 0 | Slot 6 became F under the recorded scope |
| Second saved scenario | 2 | 6 | 0 | Slot 6 became P under the recorded scope |

The published counts uniquely identify these two resolutions because neither scenario changes a previously judged response. They are two prior diagnostic interpretations of one set of answers. Neither is evidence of a new training update or of the true label.

The constants printed by `closed_form_constants` in the extended recount use the original standardization formula for eight slots. They use no response file. The original positive slot would need a magnitude at most 1.6202 to avoid exceeding the second scenario and at least 2.1213 to keep the unchanged share at or below half in the first scenario. The 79.32% bound concerns the best possible **worst case** with the former safeguard. The 76.15% in the structured archive is a **pooled descriptive share**. The two percentages have different domains and denominators.

For an entering group, let p and f be its original P and F counts. With those responses unchanged, the fractions of final P and F that have kept their verdicts are p/k and f/(8−k) for k final passes. The unchanged share in that group is their average. To pool, weight by the absolute change of the whole group. Groups already admitted cannot change under the restriction. The two estimates describe the recorded review scenarios, with no claim about execution of revised software or changes in model behavior.

The report also gives, for each final pass count, the total original P and F counts and the signed excess of unchanged mass over half of all change. Sum the excesses across strata using unrounded values. For the second recorded scenario the net excess is about 3.34 even though the seven-pass stratum contributes about 18.38. This cancellation is visible directly in the published counts.

The counts four P, one F and three U occur at H in structured groups 86 and 253 and in the original free-form group 211. In the formula for standardizing only judged answers the sample size for this count pattern would be five. The resulting lower bound on worst-case amplification is an algebraic consequence of the two scales. It is not an observed alternative training run.

## Additional analysis of revisions across the archive

All group numbers below refer to unmodified rows of the supplied files. The script counts edits, checks their sources, and evaluates analytical bounds. It does not train a model, run the verifier or apply a new training rule to a dataset.

This extension of the revision analysis considers a rule that never amplifies a judged slot relative to any completion and that gives b ≤ 4e for each revision. Here b and e sum absolute coefficient changes over unedited and edited responses. At least a fifth of the movement must be on edited slots when movement is nonzero. Uppercase B and E denote archive totals, and D = B + E. The bounds hold for all such rules. The claims about the number of affected responses additionally require weights shared by ordered verdict counts.

### The later archive

Of the 61 H groups containing all three verdicts, 45 have at least one slot with `reason_H` set to `incomplete`. The other 16 resolve every U to P at S. These groups have the following counts.

| H passes, failures, unresolved | Group numbers in responses.csv |
|---|---|
| 2, 5, 1 | 179 |
| 3, 4, 1 | 227 |
| 4, 3, 1 | 164, 239 |
| 5, 2, 1 | 50, 79, 211 |
| 6, 1, 1 | 36, 45, 60, 64, 80, 93, 99 |
| 3, 3, 2 | 100, 167 |

Completing a mixed group leaves the edited total the same as under the veto, and lowers the unedited total by twice the initial class mass. Summing the lower bound 2f max(k − 1.5z, 0)/L(f) over the table gives a reduction greater than 44.87. Groups with edits that can contribute new movement while U remains in both stages are listed below.

| Group numbers | H passes, failures | Added passes, failures | Incomplete record |
|---|---|---|---|
| 197 | 2, 3 | 1, 0 | yes |
| 41 | 2, 4 | 1, 0 | yes |
| 86, 253 | 4, 1 | 1, 0 | yes |
| 147, 189 | 5, 1 | 1, 0 | yes |
| 223 | 4, 0 | 0, 1 | no |
| 169 | 5, 0 | 1, 1 | yes |

In this second table, the new pass and failure magnitudes are bounded by f′/L(f′) and k′/L(k′), where primes denote the revised counts. Their sum over edited positions is at most 3/L(3) + 8/L(4) + 5/L(1) + 6/L(6), below six. The increase on the remaining positions is at most four times as much. The function `archive_bounds` checks both tables and the resulting inequalities. All other edited groups either have fixed complete coefficients or are never mixed under either reading.

Among the 16 completed groups, only old passes with k ≤ f can cease to count as changed under a shared count rule. There are at most eleven such slots. Working upwards from the last row in the second table, the six rows force changes on at least 5, 4, 12, 2, 2 and 2 unedited responses respectively, including all occurrences in each row. An initial lower bound is 184 − 11 + 27 = 200. The number of original judged slots in the second table is 42. Of these 38 are in groups with incomplete records. The distinction between an incomplete log and a judgment that could never be resolved matters here. The archive establishes only the former.

### Sharp bounds for a shared count rule

Here the error is the sum of magnitudes of coefficient changes on unedited responses. It is the worst possible norm of the omitted sum when each response vector can have norm at most one, independently. Equality follows by aligning each changed vector with a common axis and its coefficient's sign. With no cached vectors, exact recovery for all vector assignments requires reading every term with nonzero change. Otherwise the unobserved vector could take either of two opposite values. These are support counts, not measured training costs.

The following steps use the two integer tables above, the original absolute totals and the analytic bounds on h. They do not evaluate a new training procedure on the responses. Write hᵢⱼ for h(i,j), u = 1/L(4), v = 1/L(3) = 1/L(5) and w = 1/L(2) = 1/L(6), with u < v < w. Each h(k,f) ≤ 1/L(max(k,f)) by no amplification. Let p, q, r denote h₄₁, h₅₁, h₆₁ locally. Use subscript 0 for the veto baseline. For a single new pass with other verdicts fixed the unchanged movement is

```text
b = f [k |h' − h| + |(k+1)h' − kh|].
```

The triangle inequality gives b ≥ f h′. Dropping the absolute value signs gives b ≥ f[(2k+1)h′ − 2kh]. The 16 completions contribute savings of 2kf h each. In the six remaining patterns use the first inequality on the first two rows, the second on the next two and the exact change on the last two. We obtain

```text
B ≥ B₀ − 20h₂₅ − 20h₃₄ − 48h₄₃ − 60h₅₂ − 57r − 33h₃₃ − 2q − 12p
E = E₀ + 3h₃₃ + 4h₃₄ + 2q + 9r + 4p.
```

The script collects these integer coefficients by the group multiplicities. Applying the caps to B, to B+E after addition, and to E gives

```text
B ≥ B_min + 2(v−q)    with B_min = B₀ − 115v − 80u − 57w
D ≥ D_min             with D_min = D₀ − 110v − 72u − 48w
E ≤ D_min − B_min        so B/D ≥ B_min/D_min.
```

The sharp lower bounds are approximately 49.70576, 90.16425 and 55.1280%, respectively. Assigning the cap 1/L(max(k,f)) everywhere attains all three. It requires 211 additional response vectors for exact recovery in the no-cache model.

The preliminary count of 200 was obtained by bounding each type separately. Two pairs of rows share a coefficient. In row 197 with f = 3 and row 41 with f = 4, if h(3,f) = 1/L(f), all f continuing failures change because 2h(2,f) < 3h(3,f). Otherwise the completions from (3,f) cannot spare their three old passes per occurrence. There are two such completions for f = 3 and one for f = 4. Forgoing six or three savings to avoid at most one or two additional changes cannot decrease the minimum. Consequently the count is at least 184 − 11 + 9 + 12 + 3 + 4 + 2 = 203. If q > u then p < q, so in groups 86 and 253 all five continuing judgments move. That raises the lower bound by eight to 211.

Requiring exact recovery in fewer than 211 additional reads thus forces q ≤ u, with an extra zero-read error of at least 2(v−u) ≈ 0.015339. Replacing only the cap at (5,1) with u attains this bound and requires just 203 reads. D stays at its minimum because q cancels. To verify feasibility, 4u ≤ 5u ≤ 6w, 5u ≤ 10v, u ≥ (1−c₀/5)w and c₀ > 1 ensure monotonicity of class mass and the single-step bounds at the modified state. The overlap proof handles simultaneous changes.

These numbers compare the endpoints of the reading problem, zero extra reads and the minimum number allowing exact recovery. The result makes no claim about optimal rules for nonzero errors at intermediate read budgets. The increase above the veto's 184 depends on retaining the groups with incomplete records. Without them only group 223 remains in the second table and the corresponding count lies between 177 and 188.

### The earlier archive

Use the numbering of [free_form.csv](free_form.csv) for this calculation. Conditional on holding P and F fixed, both old readings share the following single U-to-P resolutions. Nine groups with six original passes and one failure are numbered 8, 62, 71, 97, 138, 207, 236, 242 and 258. Five groups with four passes and three failures are 10, 73, 93, 174 and 184. Two with five passes and two failures are 1 and 202. These are different questions from the preceding 16 groups.

The same reduction bound on these 16 groups alone exceeds 54.31 under either reading. Other completions cannot offset it. Among the seven edited groups that remain partially judged and mixed, groups 53, 161 and 206 had no original passes, so b − e cannot be positive. Groups 16, 99 and 173 add one failure and group 225 adds one pass. Their combined contribution to B − E is at most 3[3/L(3) + 8/L(4) + 1/L(1)], below 8.85. Both archived values of B − E using the veto are below 44, as can be seen by computing 2B − D from the two historical rows. The sign follows without assigning individual labels to any unresolved slots. The two diagnostic readings involve the same responses.

## Reading the output

`switch` counts responses crossing the eligibility boundary in either direction, including both gains and losses. `other_switch` counts switches among responses with unchanged verdicts. `other_reweighted` counts unchanged verdicts that keep eligibility but change coefficient. The two sets are disjoint. `other_min` is the lower bound available from verdict transitions and eligible group counts. `with_unanimity` adds group counts for unanimous outcomes. For H to S, the resulting guarantees of 85 and 90 can be compared with the exact count of 129. The absolute-change ratio pools response-level absolute differences before division. A zero denominator is reported as undefined.

For each response, the distance along H, S, C and A exceeds the distance between H and A by twice the smaller of its accumulated upward and downward movements. The script groups these differences using the same group numbers as the released rows. A transient group has eligibility pattern 0110.

For the observed groups admitted by a single U-to-P edit, the script reports the sum and maximum of the absolute changes on the other seven slots. Both are calculated from the same eight original records per group. Their rankings correspond to distinct objectives for a one-group inspection. The data do not establish a rate of finding verifier errors.

In particular, group 11 slot 6 and group 191 slot 8 were the two reviewed A edits with nonzero historical action counts. Every slot in their groups had the same verdict throughout H, S and C. Consequently a review limited to H-to-S movements would omit both of these earlier negative signals.

For the calibration panels, `mixed` counts eligible groups and `masked` counts groups containing an unresolved response. Columns PP through UU give the original and revised verdict in that order. The report containing transitions lacks the link from individual edits to groups. An older report records the number of U slots in each group before revision. In the merged table, `old_U0` through `old_U8` count groups with zero through eight such slots. They do not reveal the pairing after revision.

The successive lower bounds of 61, 64 and 72 refer to the same 1,024 slots and must not be added. The last uses the largest nine original U counts in the SFT panel at temperature 0.6. They sum to 37, leaving at least 72 − 37 − 3 = 32 unchanged responses among any nine entering groups. The inputs do not determine the coefficient ratio in general. A zero lower bound conveys no positive guarantee.
