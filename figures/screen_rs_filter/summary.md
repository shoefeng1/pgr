| Env | Method | Seeds | Env steps | Final return (± SE) | Seeds reaching goal | Median first-success step | Hours/run |
|---|---|---|---|---|---|---|---|
| pointmaze-medium-rs | SAC (UTD 10, real only) | 8 | 50,000 | 307.5 ± 50.1 | 100% | 7500 | 0.93 |
| pointmaze-medium-rs | SynthER (unguided) | 8 | 50,000 | 266.0 ± 34.9 | 100% | 8000 | 1.19 |
| pointmaze-medium-rs | SynthER + oracle filter | 8 | 50,000 | 351.3 ± 34.1 | 100% | 8000 | 1.12 |
| pointmaze-medium-rs | PGR (curiosity) | 8 | 50,000 | 379.1 ± 26.5 | 100% | 10000 | 1.16 |
| pointmaze-medium-rs | PGR (curiosity) + oracle filter | 8 | 50,000 | 361.9 ± 53.3 | 100% | 8500 | 1.24 |
