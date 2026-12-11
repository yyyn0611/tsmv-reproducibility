# Manuscript–repository consistency audit

Date: 2026-12-11. Target: the 13-page submission PDF and its matching LaTeX sources. PDF SHA-256: f570cdb5d22026d715ed89b47bb8d7306f04de19f0e7d8d852f98091287d94de.

**Status: recorded main results reproduced and both previously identified manuscript-to-evidence mismatches resolved.** The work used the original HDF5 sources already on the machine and compared newly generated rows with archived records. This tests repeatability and data lineage. It does not establish that another lab has reproduced the study or that each observation was independently collected.

## Verified

| Manuscript location | Evidence checked | Result |
|---|---|---|
| §5.1, Fig. 3 and Table A.9 | Per-demonstration FAST+, BSP-RVQ, matched-amplitude and ManiSkill trimming records in `data/edit_order/` | FAST+ any-step disagrees on 7/80 and final-step on 10/80, with 70/80 passing under each order. BSP-RVQ differs on 19/80; ManiSkill differs on 6/24. Matched-amplitude paired comparisons yield 7/74 vs. 8/74 (any-step) and 10/74 vs. 10/74 (final-step). Counts recomputed from archived rows. |
| §5.2 and §5.4, Table 6 | `data/maniskill/cases.json`, decoded input hashes and fresh reference rollouts | All 24 context pairs kept identical decoded actions. The six archived-pass-to-fail changes and the aggregate context result reproduce. |
| §5.4, Tables 6 and A.11 | Fresh `FULL` traces, sealed plans, comparison rows and clean consumer receipts | All 264 fresh reference traces matched the saved per-step success bits, command digests and step counts. Strict TSMV reproduced every verdict. Steps: 14,111 → 11,582 and 2,030 → 1,271. The 59 forced resumes produced the same two verdict errors. The clean consumer verified all 264 payloads. |
| §5.3, Fig. 4 and Table A.10 | Fresh V2 holdout and separate fresh pose replay using six held-out tasks and 24 checkpoints | L3 kept 24/24 verdicts with maxima of 2.6533 cm and 29.2010°. L4 matched all 24 audited continuations. L1 verdict match is 10/24. |
| §5.4, Table A.11 | Fresh MuJoCo-72 replay | 12,090 → 6,692 steps; 0 verdict errors; L1 forced resume gave 13 false rejects, and the 24 L4 local edits match terminal generalized positions. The L3 ablation repeats 0 verdict errors and up to 1.34 cm translation drift. |
| §5.4, Table A.12 | Fresh Workflow-60 per-operation results | 8,554 → 3,324 steps; 0 recorded mismatches, with S3 based on the final flag of the same base trace. In S5, all ten formerly passing demonstrations fail after the timestep change. The other two already failed at baseline. |
| §6.2 and Table A.8 | Holdout suffix records and maintenance step ledgers | The 6,005-step reference-plus-resume audit comprises 2,675 reference steps and 3,330 resumed steps. Resume itself saved 2,240 + 1,240 = 3,480 steps across the two panels. |
| Appendix A.2 and six referenced figures | V3 runner, original figure recipes, published ledgers and fresh plots | Seven prototype test records match the archived outcomes. All six manuscript figures regenerated locally and were visually inspected. |

## Resolved manuscript-to-evidence mismatches

- **Plan 1 and ICH.** Eq. (4) and §§3.2–3.3 and 4.2 now describe reuse of either known archived verdict with an unchanged contract. Only passing verdicts authorize release. Workflow-60 S1 reuses 10 passes and 2 failures. The 22 archived failures in ManiSkill-240 all undergo further verification.
- **Offline diagnostics.** §5.1 and Appendix A.3 now distinguish the 18 individual features' within-demonstration AUROC range of 0.42–0.61 from the separately fitted logistic model's 0.34. See [individual features](../../data/edit_order/within_demo_auc.csv) and [model results](../../data/edit_order/phase_level_auc.csv).

## Scope and remaining limitations

| Priority | Manuscript vs. evidence | Resolution |
| --- | --- | --- |
| **Clarify the implementation description** | The latest manuscript states that the HMAC gate is a separate prototype. This matches the code. The maintenance figures measure the L4 path under the offline audit policy; they do not measure deployment through the signature gate. Table 3 and any wording about a “certificate covering” an unseen edited suffix should retain that distinction. | Keep the scope limitation next to the Plan 3 definition and report the measured benchmark and standalone gate independently. **Repair:** revise §3.3 wording if both are described as one path. |
| **Document repeatability scope** | Section 5.1 edit-order and matched-amplitude numbers are supported by archived paired verdicts and the original figure trace. Those codec experiments were not regenerated from raw trajectories in this release check. The first-step PhysX discrepancy is a historical audit observation. Fresh runs in this check independently reproduce exact exposed state at the 59 restorations, later divergence and two changed verdicts; they do not instrument PhysX solver internals. | Qualify the repeatability claim accordingly. Preserve “consistent with omitted solver warm-start state” in §5.3. **Repair:** instrument first-step comparison or assemble and rerun the codec generation if claiming those measurements were independently re-executed. |
| **Record external versions** | ManiSkill data revision and file hashes were pinned and verified. The six development and six holdout HDF5 hashes are recorded, but the local LIBERO code used for the replay audit had no Git revision metadata and upstream compatibility is unverified. | Provide the tested upstream LIBERO commit or an author-controlled source snapshot when it can be identified. **Repair:** record source revision in the public artifact. |

The current PDF already addresses earlier discrepancies involving the 81 ManiSkill base demonstrations, the 21-demo overlap, the meaning of Workflow-60 and the unsupported independent-sample error bound. Those corrections are in the verified target. No source results were overwritten.


The local official ManiSkill archive passed both HDF5 and metadata hash checks. A fresh metadata request to the official endpoint timed out in this environment, so the downloader was tested in verification-only mode against the frozen local copies.