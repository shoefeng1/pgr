| Env | Method | Seeds | Env steps | Final return (± SE) | Seeds reaching goal | Median first-success step | Hours/run |
|---|---|---|---|---|---|---|---|
| pointmaze-large-rs | SAC (UTD 10, real only) | 5 | 100,000 | 327.7 ± 97.8 | 100% | 22000 | 1.77 |
| pointmaze-large-rs | SynthER (unguided) | 5 | 100,000 | 92.1 ± 51.1 | 80% | 27000 | 2.25 |
| pointmaze-large-rs | SynthER + oracle filter | 5 | 100,000 | 206.7 ± 84.6 | 80% | 49500 | 2.39 |
| pointmaze-large-rs | PGR (curiosity) | 5 | 100,000 | 90.7 ± 64.7 | 60% | 16000 | 2.24 |
| pointmaze-large-rs | PGR (curiosity) + oracle filter | 5 | 100,000 | 349.1 ± 64.7 | 100% | 16000 | 2.37 |
| pointmaze-large-rs | PGR (RND, x-y) | 5 | 100,000 | 203.3 ± 99.7 | 100% | 22000 | 2.20 |
