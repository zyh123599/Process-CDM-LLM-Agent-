# P1-1 misspecification — preset `pilot`

V1 held-out step AUC when the generator matches the model's structural
assumptions (`correct`) vs when it does not. `no_structure`: no cascade,
no testlet, iid abilities (assumed structure absent). `flat_logistic`:
outcomes from ContextualLogistic's own model class (baseline correctly
specified, CDM misspecified; theta recovery is undefined there).

| world | CDM AUC | best baseline | gap | gap retained | θ mean r |
|---|---|---|---|---|---|
| correct | 0.7151 | gru_sequence 0.6965 | +0.0186 | 100% | 0.667 |
| no_structure | 0.7126 | embedding_match 0.6939 | +0.0187 | 101% | 0.396 |
| flat_logistic | 0.7931 | contextual_logistic 0.8058 | -0.0127 | -68% | n/a |

Reading: the fraction of the advantage retained under `no_structure` is
the part NOT attributable to fitting our own generating process; a
graceful (rather than inverted) result under `flat_logistic` bounds the
cost of the CDM's structural assumptions when they are wrong.
