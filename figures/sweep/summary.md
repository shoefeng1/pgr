| Env | Method | Seeds | Env steps | Final success (IQM [95% CI]) | AUC (IQM [95% CI]) | Seeds reaching 50% | Median steps to 50% | Hours/run |
|---|---|---|---|---|---|---|---|---|
| pointmaze-umaze-dense-rs | SAC (UTD 10, real only) | 3 | 30,000 | 1.00 [1.00, 1.00] | 0.55 [0.40, 0.65] | 100% | 14,000 | 0.60 |
| pointmaze-umaze-dense-rs | PGR (curiosity) | 3 | 30,000 | 1.00 [1.00, 1.00] | 0.61 [0.50, 0.69] | 100% | 13,000 | 0.64 |
| pointmaze-umaze-dense-rs | SynthER (unguided) | 3 | 30,000 | 1.00 [1.00, 1.00] | 0.60 [0.55, 0.66] | 100% | 14,000 | 0.56 |
| pointmaze-umaze-rs | SAC (UTD 10, real only) | 3 | 30,000 | 0.87 [0.60, 1.00] | 0.62 [0.53, 0.70] | 100% | 12,000 | 0.64 |
| pointmaze-umaze-rs | PGR (curiosity) | 3 | 30,000 | 1.00 [1.00, 1.00] | 0.70 [0.67, 0.73] | 100% | 11,000 | 0.63 |
| pointmaze-umaze-rs | SynthER (unguided) | 3 | 30,000 | 1.00 [1.00, 1.00] | 0.60 [0.53, 0.73] | 100% | 11,000 | 0.55 |
| pointmaze-medium-dense-rs | SAC (UTD 10, real only) | 3 | 50,000 | 0.67 [0.00, 1.00] | 0.34 [0.00, 0.58] | 67% | 25,000 | 1.15 |
| pointmaze-medium-dense-rs | PGR (curiosity) | 3 | 50,000 | 0.67 [0.00, 1.00] | 0.48 [0.00, 0.73] | 67% | 14,500 | 1.19 |
| pointmaze-medium-dense-rs | SynthER (unguided) | 3 | 50,000 | 0.73 [0.20, 1.00] | 0.34 [0.08, 0.70] | 100% | 39,000 | 0.99 |
| pointmaze-medium-rs | SAC (UTD 10, real only) | 10 | 50,000 | 0.90 [0.67, 1.00] | 0.40 [0.27, 0.50] | 100% | 26,500 | 0.95 |
| pointmaze-medium-rs | PGR (curiosity) | 10 | 50,000 | 1.00 [0.83, 1.00] | 0.55 [0.39, 0.66] | 90% | 23,000 | 1.08 |
| pointmaze-medium-rs | SynthER (unguided) | 10 | 50,000 | 0.96 [0.74, 1.00] | 0.46 [0.27, 0.62] | 90% | 20,000 | 1.18 |
| pointmaze-medium-rs | PGR (reward) | 10 | 50,000 | 0.96 [0.77, 1.00] | 0.41 [0.31, 0.55] | 100% | 28,500 | 1.12 |
| pointmaze-medium-rs | PGR (TD error) | 10 | 50,000 | 0.99 [0.83, 1.00] | 0.45 [0.32, 0.57] | 90% | 24,000 | 1.03 |
| pointmaze-medium-rs | PER (UTD 10, real only) | 5 | 50,000 | 0.57 [0.03, 0.97] | 0.24 [0.05, 0.45] | 80% | 29,500 | 0.98 |
| pointmaze-medium-rs | PGR + ensemble filter | 5 | 50,000 | 1.00 [0.71, 1.00] | 0.55 [0.33, 0.63] | 100% | 24,000 | 1.25 |
| pointmaze-medium-rs | PGR (curiosity − λ·disagreement) | 5 | 50,000 | 0.81 [0.61, 1.00] | 0.34 [0.17, 0.53] | 100% | 29,000 | 1.21 |
| pointmaze-medium-rs | SAC (UTD 1) | 5 | 50,000 | 0.03 [0.00, 0.39] | 0.01 [0.00, 0.05] | 20% | 49,000 | 0.32 |
| pointmaze-large-dense-rs | SAC (UTD 10, real only) | 3 | 80,000 | 0.40 [0.00, 1.00] | 0.15 [0.03, 0.33] | 67% | 57,000 | 1.83 |
| pointmaze-large-dense-rs | PGR (curiosity) | 3 | 80,000 | 0.51 [0.20, 0.68] | 0.18 [0.05, 0.26] | 67% | 37,500 | 1.64 |
| pointmaze-large-dense-rs | SynthER (unguided) | 3 | 80,000 | 0.05 [0.00, 0.16] | 0.07 [0.03, 0.13] | 33% | 28,000 | 1.95 |
| pointmaze-large-rs | SAC (UTD 10, real only) | 3 | 80,000 | 0.13 [0.00, 0.40] | 0.04 [0.00, 0.11] | 33% | 65,000 | 1.73 |
| pointmaze-large-rs | PGR (curiosity) | 3 | 80,000 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0% | – | 1.99 |
| pointmaze-large-rs | SynthER (unguided) | 3 | 80,000 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0% | – | 1.66 |
