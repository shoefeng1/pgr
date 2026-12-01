| Env | Method | Step | Seeds | In walls % | Teleport % | Syn reward % | Real reward % | False reward % | Syn cell cov | Real cell cov | Dyn err (xy) | Dyn err / step | Dyn err > 0.1 % | ρ(disagreement, err) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pointmaze-large-dense-rs | PGR (curiosity) | 80,000 | 3 | 13.37 | 18.18 | – | – | – | 1.00 | 1.00 | 0.04 | 11.14 | 3.80 | – |
| pointmaze-large-dense-rs | SynthER (unguided) | 80,000 | 3 | 6.05 | 8.95 | – | – | – | 1.00 | 1.00 | 0.03 | 10.36 | 0.95 | – |
| pointmaze-large-rs | PGR (curiosity) | 80,000 | 3 | 11.93 | 10.34 | 0.15 | 3.93 | 0.01 | 1.00 | 0.99 | 0.04 | 6.23 | 2.22 | – |
| pointmaze-large-rs | SynthER (unguided) | 80,000 | 3 | 11.24 | 4.65 | 2.01 | 2.15 | 0.03 | 1.00 | 0.99 | 0.03 | 4.99 | 0.27 | – |
| pointmaze-medium-dense-rs | PGR (curiosity) | 50,000 | 3 | 6.37 | 7.70 | – | – | – | 1.00 | 1.00 | 0.03 | 8.41 | 1.32 | – |
| pointmaze-medium-dense-rs | SynthER (unguided) | 50,000 | 3 | 3.30 | 1.58 | – | – | – | 1.00 | 1.00 | 0.02 | 6.66 | 0.03 | – |
| pointmaze-medium-rs | PGR (curiosity) | 50,000 | 10 | 10.50 | 7.07 | 2.37 | 37.04 | 0.18 | 1.00 | 1.00 | 0.03 | 5.10 | 1.38 | – |
| pointmaze-medium-rs | PGR + ensemble filter | 50,000 | 5 | 10.63 | 8.06 | 1.68 | 38.81 | 0.18 | 1.00 | 1.00 | 0.03 | 6.71 | 1.35 | 0.16 |
| pointmaze-medium-rs | PGR (curiosity − λ·disagreement) | 50,000 | 5 | 6.52 | 2.28 | 33.03 | 29.29 | 1.18 | 1.00 | 1.00 | 0.03 | 4.83 | 1.51 | 0.21 |
| pointmaze-medium-rs | PGR (reward) | 50,000 | 10 | 0.74 | 0.38 | 92.18 | 31.40 | 3.54 | 0.28 | 1.00 | 0.02 | 3.31 | 0.02 | – |
| pointmaze-medium-rs | PGR (TD error) | 50,000 | 10 | 5.48 | 4.98 | 14.33 | 31.21 | 1.47 | 1.00 | 1.00 | 0.02 | 4.95 | 0.72 | – |
| pointmaze-medium-rs | SynthER (unguided) | 50,000 | 10 | 6.04 | 1.83 | 18.24 | 25.74 | 0.79 | 1.00 | 1.00 | 0.02 | 4.31 | 0.04 | – |
| pointmaze-umaze-dense-rs | PGR (curiosity) | 30,000 | 3 | 0.51 | 3.22 | – | – | – | 1.00 | 1.00 | 0.01 | 2.21 | 0.25 | – |
| pointmaze-umaze-dense-rs | SynthER (unguided) | 30,000 | 3 | 0.19 | 0.34 | – | – | – | 1.00 | 1.00 | 0.01 | 1.84 | 0.00 | – |
| pointmaze-umaze-rs | PGR (curiosity) | 30,000 | 3 | 0.74 | 5.62 | 4.13 | 51.97 | 1.01 | 1.00 | 1.00 | 0.01 | 2.14 | 0.22 | – |
| pointmaze-umaze-rs | SynthER (unguided) | 30,000 | 3 | 0.24 | 1.01 | 44.52 | 51.02 | 0.78 | 1.00 | 1.00 | 0.01 | 1.73 | 0.00 | – |
