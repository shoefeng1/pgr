| Env | Method | Seeds | Env steps | Final return (± SE) | Seeds reaching goal | Median first-success step | Hours/run |
|---|---|---|---|---|---|---|---|
| pointmaze-medium-rs | SAC (UTD 10, real only) | 8 | 50,000 | 307.5 ± 50.1 | 100% | 7500 | 0.93 |
| pointmaze-medium-rs | SynthER (unguided) | 8 | 50,000 | 266.0 ± 34.9 | 100% | 8000 | 1.19 |
| pointmaze-medium-rs | SynthER + oracle filter | 8 | 50,000 | 351.3 ± 34.1 | 100% | 8000 | 1.12 |
| pointmaze-medium-rs | PGR (curiosity) | 8 | 50,000 | 379.1 ± 26.5 | 100% | 10000 | 1.16 |
| pointmaze-medium-rs | PGR (curiosity) + oracle filter | 8 | 50,000 | 361.9 ± 53.3 | 100% | 8500 | 1.24 |
| pointmaze-medium-rs | PGR (Q disagreement) | 3 | 50,000 | 265.2 ± 52.5 | 100% | 9000 | 1.06 |
| pointmaze-medium-rs | PGR (kNN novelty, x-y) | 8 | 50,000 | 250.8 ± 56.5 | 100% | 9000 | 1.01 |
| pointmaze-medium-rs | PGR (RND, x-y) | 8 | 50,000 | 347.0 ± 28.5 | 100% | 8000 | 1.11 |
| pointmaze-umaze-rs | SAC (UTD 10, real only) | 3 | 30,000 | 226.8 ± 2.6 | 100% | 6000 | 0.52 |
| pointmaze-umaze-rs | SynthER (unguided) | 3 | 30,000 | 211.8 ± 8.9 | 100% | 6000 | 0.68 |
| pointmaze-umaze-rs | PGR (curiosity) | 3 | 30,000 | 225.6 ± 3.5 | 100% | 6000 | 0.70 |
| pointmaze-umaze-rs | PGR (Q disagreement) | 3 | 30,000 | 202.3 ± 24.0 | 100% | 6000 | 0.60 |
| pointmaze-umaze-rs | PGR (kNN novelty, x-y) | 3 | 30,000 | 228.0 ± 3.7 | 100% | 6000 | 0.59 |
| pointmaze-umaze-rs | PGR (RND, x-y) | 3 | 30,000 | 224.7 ± 5.8 | 100% | 6000 | 0.63 |
