# Whose Advantage Changes When a Verifier Changes?

*An audit of group-relative training for tool-using language models*

## Abstract

A verifier may change the training signal for a response whose verdict it leaves untouched. We quantify this effect using 2,048 archived responses from a 27B language model performing Chinese database tasks. Each prompt has eight responses. The training pipeline skips a group if any response cannot be judged or if all verdicts agree. A revision to SQL evidence checking changed 51 verdicts. It switched training eligibility for 152 responses, 129 of which kept their verdict. To separate counts from magnitude, we derive a reference bound. With fully observed binary rewards and within-group standardization, unchanged verdicts account for at most half of the total absolute change in response-level advantages. When one unresolved verdict blocks a whole group, that share can reach 13/14 for a group of eight. In the archive the share was 76.1% overall and 89.2% in groups with an initially unresolved verdict. A subsequent review of equivalent Chinese field names removed five apparent contrasts, including three just recovered by the SQL revision. A separate archive of 1,024 free-form responses establishes at least 61 more eligibility switches on unchanged verdicts using aggregate counts alone. We recommend reporting whose supervision changes when a verifier is revised.

## 1 Introduction

Consider eight answers to the same question about the change in a daily count. Six pass. One fails for writing “签收的填了用时的记录数差值” in place of “签收填了用时的记录数差值”. The first 的 links the stage name to the metric. Both keys ask for the difference in counts of signed-for records with a recorded duration. The remaining answer computes the right difference with two queries, but the verifier cannot check their combined output. The trainer skips the entire group. Once the verifier can read the evidence, seven responses pass and the one with the extra particle becomes the sole negative. When the field review also accepts the equivalent wording, the group becomes unanimous and drops out again. The model generated exactly one set of answers.

What did either edit change for the six answers that passed throughout? A per-response agreement score would count no change for them. A comparison of the first and last sets of eligible groups would also miss the intermediate contrast. This example motivates two measurements. We count the responses that cross the boundary of the training objective. We also measure how much each response’s group-relative coefficient moves, even in groups that remain eligible.

We study this question retrospectively. Our main archive comes from one training run. We also examine earlier calibration summaries and a separate two-step comparison. The revisions were developed during debugging. Our estimand is the change in the scalar supervision assigned to **fixed responses** under documented verifier versions. We make no claim about the trajectories that an alternative training run would have sampled.

## 2 What we measure

[GRPO](https://arxiv.org/abs/2402.03300) compares responses to the same prompt. [DAPO](https://arxiv.org/abs/2503.14476) illustrates the importance of retaining groups with informative reward variation. We study a specific additional condition. After checking group size and policy consistency, this pipeline requires every response to be judgeable. A timeout or unsupported piece of evidence can make a response unjudgeable.

For a group of size $n$, write $P$ for a pass, $F$ for a failure and $U$ for an unresolved response. Let $k$ count passes. A group is eligible if it contains no $U$ and $0<k<n$. Define each response's **effective advantage** to be zero when its group is ineligible. Otherwise, with $y_i=1$ for a pass and $0$ for a failure, the training rule standardizes by the sample standard deviation with a small stabilizer.

$$
A_i=\frac{y_i-k/n}{\sqrt{k(n-k)/(n(n-1))}+10^{-6}}.
$$

We count one coefficient per response. We compare the strict binary outcome component alone, before token weighting, importance ratios, clipping, regularization or an optimizer step. This definition tracks how a masked group contributes to outcome supervision, including cases where the raw advantage buffer may still contain numbers.

For a revision from $v$ to $w$, let $B$ be the responses whose three-way verdict stays the same. We pool the absolute changes across the corpus before taking the ratio.

$$
\rho=\frac{\sum_{i\in B}|A_i^w-A_i^v|}{\sum_i|A_i^w-A_i^v|}.
$$

The share is undefined if no advantage changes. We report the denominator as well as the share. Each response contributes once, irrespective of its length. A response can retain its verdict and change coefficient either because the group switches eligibility or because the pass count changes inside an eligible group.

### A reference bound for binary verdicts

**Proposition.** For fixed groups with fully observed binary verdicts on both sides, the rule above gives $\rho\leq 1/2$ whenever the denominator is positive. If all edits within each group go in one direction, equality holds.

**Proof.** Within a group, each unchanged pass has coefficient $(n-k)/D(k)$ and each unchanged failure has coefficient $-k/D(k)$, where $D(k)=\sqrt{n k(n-k)/(n-1)}+n\,10^{-6}$. Both coefficients decrease with $k$ on their respective domains. For example, dividing the first denominator by $n-k$ leaves two increasing terms. The same argument after swapping passes and failures gives the second result. The boundary values for surviving labels in unanimous groups are zero. Hence all unchanged responses in a group move in the same direction or stay fixed. Each advantage vector sums to zero. The sum of the absolute changes on the unchanged responses therefore equals the absolute value of the sum of the changes on the edited responses, which is at most the sum of their absolute changes. Summing this inequality over groups proves the bound. Edits in one direction make the last inequality an equality. $\square$

**What an unresolved verdict changes.** Suppose one $U$ is resolved, all other verdicts are fixed, and the group becomes eligible. If the newly resolved response belongs to a class of size $m$, its class carries half the absolute mass of the new vector. This response carries $1/(2m)$ of the total, since the previous vector was zero. The other responses carry $1-1/(2m)$. Resolving a single observation into the majority class of seven in a group of eight therefore puts **92.9%** of the absolute change on responses that kept their verdicts. This is also the maximum for a gate switch at size eight, since at least one label must change and no active class can exceed seven. The example in Section 1 attains it.

## 3 A fixed archive and four readings of it

The archive contains 64 consecutive batches from one Qwen3.6-27B run. The model started from a supervised checkpoint trained on short tool trajectories and resumed reinforcement learning from step 110. The model reads documentation, runs queries against a logistics database and submits a structured answer in Chinese. Verification checks the answer and its supporting evidence. We align the same 256 distinct training prompts and their eight responses by batch, prompt group and original response position. The batch interval, 121 through 184, includes batches that produced no optimizer update.

We distinguish the historical verdicts from three subsequent readings of the same responses. All use the same eight-response eligibility rule. No policy was run for this analysis.

- **H, historical.** We checked the group decision against the recorded positive versus zero active-token counts for all 2,048 responses.
- **S, SQL evidence replay.** A verifier revision recognized bounded compositions of read-only queries, selected percentile computations and complete date-by-date evidence. The archived replay retained 262 upstream decisions and rechecked the other 1,786 records. Of 48 previously unsupported SQL results, 34 passed, three failed and 11 remained unresolved. Fourteen other responses previously rejected by a tie-breaking check passed on complete daily evidence. As a negative control the SQL replay rejected all 48 altered final answers. They test specific errors and cannot establish universal SQL equivalence.
- **C, additional checks.** A subsequent revision tested tie-breaking and valid zeros and supported an additional percentile expression. A previously accepted response incorrectly excluded zero durations. A different response became verifiable. The pass count stayed fixed.
- **A, conservative alias review.** An archived review examined the 26 eligible groups whose only negatives were field-name or field-set failures. Of the 47 failures reviewed, we use the eight recommended changes already supported by the SQL checker. They involve a linking particle, a redundant shift name or spacing around a percentile. A ninth requires a separate decision about nested SQL and is excluded. This targeted review cannot estimate a corpus-wide error rate. A consumer that demands byte-exact keys may reasonably retain the original format failures.

| Version | Pass | Fail | Unresolved | Eligible groups / 256 | Responses admitted | Admitted passes |
|---|---:|---:|---:|---:|---:|---:|
| H | 1,420 | 504 | 124 | 114 | 912 | 629 |
| S | 1,468 | 493 | 87 | 131 | 1,048 | 729 |
| C | 1,468 | 494 | 86 | 131 | 1,048 | 728 |
| A | 1,476 | 486 | 86 | 126 | 1,008 | 696 |

*Table 1. The same responses under every reading. Only H governed the historical training run.*

## 4 Results

### The largest changes came from previously skipped groups

The first revision raised the pass rate by 2.34 percentage points, from 69.34% to 71.68%. There were 51 verdict edits, including three unresolved-to-failure decisions. Eighteen groups entered the objective and one left. The net increase of 136 eligible responses conceals 152 switches in either direction. Only 23 of those 152 responses had their own verdict changed.

We can account for all **129 unchanged verdicts that switched eligibility**. Sixteen newly admitted groups had contained unresolved responses. Resolving 18 such responses admitted 110 unchanged neighbors. Two groups in which every answer had failed became mixed, admitting 13 unchanged neighbors. A mixed group became unanimously successful, removing six unchanged neighbors.

A further 55 unchanged responses belonged to eight groups that stayed eligible but changed their pass counts. Thus 184 of the 216 responses whose scalar advantages moved retained their verdict. Conversely, 19 of the 51 edited verdicts remained in skipped groups and received zero effective advantage under both versions.

| H to S, partitioned by H | Groups | Changed coefficients | Of these, unchanged verdict | Total absolute change | Share on unchanged verdicts |
|---|---:|---:|---:|---:|---:|
| Fully judged | 169 | 88 | 74 | 48.73 | 50.0% |
| At least one unresolved | 87 | 128 | 110 | 97.80 | 89.2% |
| All | 256 | 216 | 184 | 146.53 | 76.1% |

*Table 2. The last column weights by absolute coefficient displacement. Only 16 of the 87 initially unresolved groups contribute nonzero displacement.*

In the fully judged stratum, every edit went from failure to pass. The 50% share follows from the proposition. In the other stratum, all 18 newly resolved responses in the 16 admitted groups passed. Fourteen groups had a passing majority after adjudication. In seven of these groups a single unresolved response became the seventh pass, attaining the 13/14 bound. Initially unresolved groups contributed 97.80 of the total 146.53 units of absolute change. The share for the full archive is 111.58/146.53. Neither ratio measures how much the model parameters changed.

### Equal counts can hide changes, and more passes can remove contrasts

The S to C revision changed two verdicts while leaving both the number and identity of eligible groups fixed. The newly verifiable pass belonged to a group with two remaining unresolved responses. The newly detected error changed a seven-to-one split to six-to-two. The seven unchanged responses in that group all received different coefficients. Counting active groups alone would miss this change.

From C to A, accepting eight additional answers removed five groups, or 40 responses, including 32 with unchanged verdicts. **Three of those five groups were among the 18 that S had admitted.** Their apparent contrasts disappeared once the field review accepted the only remaining negatives. The other two groups had been active historically. Only two of these eight reviewed responses had nonzero active-token counts during training. Treating every later correction as a historical penalty would overstate the exposure.

Comparing H directly with A, 15 groups entered and three left. Of 144 responses switching eligibility, 122 kept their verdicts. The unchanged share of total absolute coefficient change is 71.7%. This endpoint comparison avoids counting intermediate switches twice.

### A lower bound when response-to-group links are missing

An earlier calibration archive covers a different answer format. The base model and the supervised checkpoint each answered the same 32 prompts at two temperatures, with eight responses per prompt per condition. A separate revision changed how the verifier reads free-form Chinese answers and checks query evidence. The available summaries give individual verdict transition counts and eligible group totals. They do not link each transition to its group.

Even these summaries give a lower bound. Let $d$ be the change in the number of eligible groups. When $d>0$, at least $8d$ responses entered. At most $e$ entrants could have changed verdict, where $e$ counts all edits **ending** in a judged state. For $d<0$, count exits and edits **starting** in a judged state instead. At least $\max(0,8\lvert d\rvert-e)$ unchanged responses switched eligibility. This bound requires fixed group membership and the exclusion of unresolved responses. In H to S it certifies 85 of the 129 switches we can observe directly.

| Model | Temperature | Passes / 256 | Eligible groups / 32 | Edits | Minimum unchanged switches |
|---|---:|---:|---:|---:|---:|
| Base | 0.6 | 178 → 174 | 11 → 7 | 16 | 18 |
| SFT | 0.6 | 111 → 150 | 7 → 16 | 51 | 21 |
| Base | 1.0 | 168 → 169 | 12 → 8 | 14 | 22 |
| SFT | 1.0 | 44 → 54 | 1 → 2 | 29 | 0 |

*Table 3. A separate verifier revision on 1,024 archived responses. A zero lower bound leaves the actual count unknown.*

For the base model at temperature 1.0, four of the 14 edits resolved previously unjudged responses. None of those four could have left an eligible group. At least 32 responses exited, of which at most ten had edited verdicts. Across the four conditions, at least 61 responses switched eligibility while keeping their verdict. The prompts repeat across conditions. These aggregates establish additional cases but cannot recover $\rho$.

### Evidence from recorded training masks

A separate two-step comparison offers a check on whether the field issue can reach the training objective. It used two reward variants on the same small set of training questions. The archived review identified four failures due to an extra Chinese linking particle, two per arm on one shared question. The four responses occupied 492 + 543 positions in one arm and 520 + 617 in the other. Together they accounted for 2,172 of 5,981 action positions assigned negative advantages across both arms. Removing these failures would have reduced eligible groups from three to two in each arm. This illustrates actual exposure in a short run, with substantial dependence between arms. We keep these token counts separate from the three tables. They cannot estimate an effect on accuracy.

## 5 Related work and implications

[Noise-corrected GRPO](https://arxiv.org/abs/2510.18924) studies probabilistic label flips. [An Imperfect Verifier is Good Enough](https://arxiv.org/abs/2604.07666) studies how noise structure affects advantages and learning. Work on [within-group verifier errors](https://arxiv.org/abs/2609.06386) measures error correlation and disagreements in advantage signs under multiple verifiers. [Budgeted strong-verifier audits](https://arxiv.org/abs/2610.35716) study which potentially spurious successes to check. Our question concerns the distribution of absolute changes over **edited and unedited responses** when a verifier can abstain and the trainer excludes a whole group. In the S to C example the seven unedited responses all preserve their advantage signs.

For text-to-SQL, [test-suite accuracy](https://aclanthology.org/2020.emnlp-main.29/) addresses the ambiguity of testing a query on one database. [Rai et al.](https://arxiv.org/abs/2611.34363) evaluate counterfactual database rewards and already count groups with nonzero advantages under replay. Our pipeline also checks whether the trace supports the final structured answer. A correct value, admissible evidence and compliance with the requested schema are three distinct decisions. The wording of a Chinese field can determine whether the last negative survives. A reviewer should see which requirement supports that contrast.

**A reporting recommendation.** For a verifier change, keep group membership fixed. Report the verdict transition counts, the number of groups entering and leaving separately, and the absolute change carried by responses whose verdicts did not change. Separate previously unresolved groups from fully judged groups. Finally, inspect the remaining minority responses in newly eligible groups. A larger set of eligible groups is useful only to the extent that the distinctions it encodes are intended by the task.

## Limitations

This is a retrospective case study of one model family, one application and one exclusion policy. The archive is a census of one interval. Prompts can share templates, batches and policy history. We make no sampling-based claim about a wider population. The SQL revision and field review were informed by observed failures. Only 47 of 134 field-related negatives were reviewed in depth. Neither the correctness of every verdict nor the effect of a prospective intervention is identified.

The binary bound assumes fixed group composition, within-group centering and the stated scale. It does not cover continuous rewards, changing group sizes, dynamically resampled groups or arbitrary token weights. Treating an unresolved response as a failure, dropping only that response or retaining a partial group would change the analysis. Incomplete records may have no actions to train on. The verifier changes compared here do not turn those records into actions. We have no basis to attribute later model behavior to these revisions.

## Data and ethics

The [frequency table](group-paths.csv) contains counts of four-stage verdict paths within groups. The [calibration summary](calibration.csv) gives individual verdict transitions and eligible group totals. The [recount script](check.py) reconstructs Tables 1–3 without access to the model, prompts, conversations or database. Those private materials are omitted. The tables support independent verification of the arithmetic conditional on the archived labels. They cannot support independent semantic review, estimates of parameter gradients or a rerun of training. The [evidence guide](README.md) identifies the original checks, the targeted review and the separate short-run example.
