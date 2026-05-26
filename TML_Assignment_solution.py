from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from safetensors.torch import load_file
from torchvision import datasets, transforms
from torchvision.models import resnet18



def make_model():
    model = resnet18(weights=None)

    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    model.maxpool = nn.Identity()

    model.fc = nn.Linear(
        model.fc.in_features,
        100
    )

    return model



print("Loading target model...")

target_state = load_file(
    "target_model/weights.safetensors"
)

target_keys = list(target_state.keys())

target_model = make_model()
target_model.load_state_dict(target_state)
target_model.eval()



# CIFAR100


NUM_IMAGES = 2000

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5071, 0.4867, 0.4408),
        (0.2675, 0.2565, 0.2761)
    )
])

dataset = datasets.CIFAR100(
    root="./cifar100",
    train=False,
    download=False,
    transform=transform
)

images = torch.stack([
    dataset[i][0]
    for i in range(NUM_IMAGES)
])

print(f"Loaded {NUM_IMAGES} images")



with torch.no_grad():
    target_logits = target_model(images)

target_logits = target_logits.flatten()




rows = []

for model_id in range(360):

    path = (
        Path("suspect_models")
        / f"suspect_{model_id:03d}.safetensors"
    )

    suspect_state = load_file(str(path))

    
    # WEIGHT SCORE
    

    sims = []

    for key in target_keys:

        t = target_state[key].float().reshape(-1)
        s = suspect_state[key].float().reshape(-1)

        sim = F.cosine_similarity(
            t.unsqueeze(0),
            s.unsqueeze(0)
        ).item()

        sims.append(sim)

    weight_score = sum(sims) / len(sims)

   
    # BEHAVIOR SCORE


    suspect_model = make_model()

    suspect_model.load_state_dict(
        suspect_state
    )

    suspect_model.eval()

    with torch.no_grad():
        suspect_logits = suspect_model(images)

    suspect_logits = suspect_logits.flatten()

    behavior_score = F.cosine_similarity(
        target_logits.unsqueeze(0),
        suspect_logits.unsqueeze(0)
    ).item()

    rows.append([
        model_id,
        weight_score,
        behavior_score
    ])



# DATAFRAME

df = pd.DataFrame(
    rows,
    columns=[
        "id",
        "weight",
        "behavior"
    ]
)



# RANK FUSION


df["weight_rank"] = df["weight"].rank(
    ascending=False,
    method="average"
)

df["behavior_rank"] = df["behavior"].rank(
    ascending=False,
    method="average"
)

df["rank_sum"] = (
    df["weight_rank"]
    + df["behavior_rank"]
)

max_rank = df["rank_sum"].max()

df["score"] = (
    max_rank
    - df["rank_sum"]
)

df["score"] = (
    (df["score"] - df["score"].min())
    /
    (
        df["score"].max()
        - df["score"].min()
    )
)

submission = df[
    ["id", "score"]
]

submission.to_csv(
    "submission.csv",
    index=False
)

print("submission.csv saved")