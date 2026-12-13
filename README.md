# Residual learning: interactive blog

A dependency-free, static English-language essay. Open index.html in a modern browser; no server, build, CDN, or installation is required.

## Local and GitHub Pages deployment

- Extract the ZIP, preserving the folder structure.
- Open index.html locally. Alternatively, run `npx serve .` from the project folder if you already have Node and want a local HTTP server (optional).
- Create an empty GitHub repository. Put the **contents** of this folder at the repository root (index.html, style.css, model.js, script.js, assets/, README.md, test-model.js).
- Push to the main branch. In repository Settings → Pages, choose Deploy from a branch → main → / (root), then Save. Open the URL GitHub supplies.
- No GitHub repository or deployment was created by this project.

## Experiment

64 evenly spaced training inputs on [-2, 2]; 129 prediction-grid inputs; four deterministic targets. The shallow model has two blocks. Deep models have 2–16 blocks. A scalar block is f(x)=b_out + sum_j w_out,j tanh(w_in,j*x+b_hidden,j), with 8 hidden units and 25 trainable parameters. Plain output is f(x), residual output is x+f(x). The scalar input/output bottleneck and tanh activation are deliberate simplifications. All models use full-batch MSE and Adam (beta1=.9, beta2=.999, epsilon=1e-8), the same user-selected learning rate, and a maximum of 600 updates. The shared seeded Glorot-uniform branch weights and zero biases are copied into each model, not shared mutable arrays. No normalization, gradient clipping, adaptive depth scaling, or model-specific tuning.

The displayed loss and parameter gradient L2 norm are evaluated at the same current weights. Gradient norm is not activation-gradient magnitude. Log charts floor zero or very tiny values at 1e-12, without changing the underlying loss/gradient. The toy scalar-gradient chart illustrates a hypothetical constant derivative, not the measured model Jacobians. Each animation frame runs a bounded batch of updates and yields to the browser. Pause cancels the frame; Reset or a settings change reinitializes all weights and optimizer states. Non-finite losses, gradients, or Adam updates stop only the affected model, with explicit status. No chart fabricates or extrapolates training data.

## Validation

Run `node test-model.js` (Node is only needed for tests). This checks all parameters of both 3-block variants against central finite differences, reproducibility and equal-depth control, finite training on every target, 16-block operation, and failure handling.

Example measured Node.js run (browser floating-point implementations can differ slightly): depth 8, seed 42, learning rate .01, 600 updates, MSE:

| Target | Shallow plain | Deep plain | Deep residual |
| --- | ---: | ---: | ---: |
| Identity | 1.3273e-4 | 6.6492e-4 | 9.7172e-6 |
| Near-identity | 4.1354e-5 | 3.5780e-4 | 4.5373e-5 |
| Sine | 1.4123e-3 | 7.2031e-4 | 2.7138e-3 |
| Zero | 4.0691e-10 | 1.2475e-13 | 3.9695e-11 |

These are observed results for one configuration, not proof of general superiority. The scalar bottleneck, finite dataset, activation, initialization and optimizer all affect results. The toy is not an ImageNet reproduction and does not assess validation accuracy. The theoretical inclusion argument assumes appended identity-capable layers; a scalar tanh branch may only approximate identity on a finite interval. Deep residual and deep plain have matching trainable parameter counts; the shallow model has fewer parameters. Repeated runs with many seeds would be needed for statistical conclusions.

## Source

- index.html: article, controls and references
- style.css: responsive design
- model.js: seeded initialization, forward/backward pass, MSE and Adam
- script.js: Canvas charts, controls and frame-scheduled training
- test-model.js: numerical tests
- assets/: reserved for local assets; charts and diagrams are drawn from code

AI helped draft and implement the essay; numerical verification is explicit and all curves are computed from the engine. Review the text and run the experiments yourself before submission.
