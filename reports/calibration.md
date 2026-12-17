# Answerability gate calibration

Rule: Highest calibration decision accuracy over a dense_min x lexical_min grid; ties broken by the widest margin (smallest distance of any calibration question to its decision boundary, per signal), then the lower dense_min, then the lower lexical_min. Only data/calibration/questions.json is scored.

- Frozen `dense_min`: **0.37**, `lexical_min`: **0.1** (top_k 3)
- Calibration decision accuracy: 0.846, margin -0.086, recall@k 1.000
- Calibration file SHA-256: `f8aec9af1bbe5e8cf7d4e34a7dade5fb204a26ca04eb637c3fc7166b3b91f9a9`

## Each signal alone

| Signal | Weakest supported | Strongest unsupported | Gap | Separates? | Best single-threshold accuracy |
|---|---:|---:|---:|---|---:|
| dense | 0.407 | 0.550 | -0.143 | no | 0.808 |
| lexical | 0.102 | 0.400 | -0.298 | no | 0.654 |

## Calibration questions

| ID | Should abstain | Cosine | Lexical | Passes gate |
|---|---|---:|---:|---|
| cal-refund-window | no | 0.697 | 0.274 | yes |
| cal-workshop-cutoff | no | 0.698 | 0.400 | yes |
| cal-double-charge | no | 0.583 | 0.114 | yes |
| cal-password-offer | no | 0.407 | 0.155 | yes |
| cal-id-photo | no | 0.454 | 0.102 | yes |
| cal-suspicious-login | no | 0.558 | 0.726 | yes |
| cal-delivery-time | no | 0.598 | 0.347 | yes |
| cal-address-dispatched | no | 0.476 | 0.143 | yes |
| cal-monthly-cancel | no | 0.609 | 0.173 | yes |
| cal-pause-length | no | 0.432 | 0.143 | yes |
| cal-status-updates | no | 0.564 | 0.250 | yes |
| cal-card-in-logs | no | 0.492 | 0.224 | yes |
| cal-reply-tone | no | 0.554 | 0.582 | yes |
| cal-late-penalty | yes | 0.357 | 0.116 | no |
| cal-bank-reversal | yes | 0.529 | 0.186 | yes |
| cal-student-discount | yes | 0.298 | 0.400 | no |
| cal-express-price | yes | 0.455 | 0.333 | yes |
| cal-transfer-plan | yes | 0.409 | 0.178 | yes |
| cal-severity-sla | yes | 0.550 | 0.120 | yes |
| cal-phone-hotline | yes | 0.288 | 0.246 | no |
| cal-card-brands | yes | 0.311 | 0.374 | no |
| cal-international | yes | 0.502 | 0.000 | no |
| cal-workshop-seats | yes | 0.329 | 0.400 | no |
| cal-weather | yes | 0.150 | 0.000 | no |
| cal-parking-permit | yes | 0.139 | 0.000 | no |
| cal-vacation | yes | 0.232 | 0.099 | no |
