# TML 2026 - Task 2: Detecting Stolen Models

## Approach

The target model and each suspect model are compared using:

- Parameter similarity (cosine similarity of model weights)
- Behavioral similarity (cosine similarity of model logits on CIFAR-100)
- Rank fusion of both similarity measures

## How to reproduce

1. Download all assignment files (`target_model`, `suspect_models`, CIFAR-100 dataset).
2. Open the project folder in VS Code.
3. Install dependencies:

```bash
pip install torch torchvision pandas safetensors
```

4. Run:

```bash
TML_Assignment_solution.py
```

5. The script generates:

```text
submission.csv
```

## Result

Best public leaderboard score: **0.555556**
