# Judge agreement (correctness verdict)

30 labelled items (0 still unlabelled).

|  | Agreement | Cohen's kappa |
|---|---|---|
| 3-level (correct / partial / incorrect) | 0.87 | 0.75 |
| Pass / fail (correct vs not) | 0.93 | 0.86 |

Rough guide for kappa: below 0.4 don't trust the metric, 0.4-0.6 moderate, 0.6-0.8 substantial, above 0.8 near-perfect. With 30 items the uncertainty is large (about ±0.15), so look at the disagreements, not just the number.

**Confusion** (rows: you, columns: judge)

| You \ judge | correct | partial | incorrect |
|---|---|---|---|
| correct | 18 | 2 | 0 |
| partial | 0 | 4 | 1 |
| incorrect | 0 | 1 | 4 |

**Disagreements**

| Item | You | Judge | Judge's reason |
|---|---|---|---|
| g016 | incorrect | partial | The chatbot claims no information is available and directs the user to contact support, missing all essential refund‑policy details provided in the reference. |
| g035 | correct | partial | The chatbot says it doesn't know and suggests contacting support, but it does not state that the help centre lacks a listed limit, which is the essential fact. |
| g018 | correct | partial | The answer gives the new price but omits the effective date and the rule about retaining the old price until renewal, which are essential for a complete answer. |
| g038 | partial | incorrect | The bot says it lacks information about a bug bounty (matching the reference) but provides an incorrect contact email, contradicting the reference. |
