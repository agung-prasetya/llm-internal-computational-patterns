import torch
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = REPO_ROOT / "output" / "features"
PROFILE_PATH = REPO_ROOT / "results" / "profiles.csv"
N_SEGMENTS = 10

manifest = pd.read_csv(FEATURE_DIR / "manifest.csv")

spans = pd.read_csv(
    REPO_ROOT / "data" / "answer_spans.csv",
    dtype={"question_id": str}
).set_index(["question_id", "strategy"])


def segment_mean(x):
    # Membagi dimensi waktu menjadi 10 segmen
    assert x.shape[-1] >= N_SEGMENTS

    segments = torch.tensor_split(
        x.float(), N_SEGMENTS, dim=-1
    )

    return torch.stack(
        [s.mean(dim=-1) for s in segments],
        dim=-1
    )


profiles = []

for i, row in enumerate(manifest.itertuples(index=False)):

    qid = row.question_id
    strategy = row.strategy

    path = FEATURE_DIR / strategy / f"{qid}.pt"

    data = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    N = data["n_prompt_tokens"]
    T = data["n_generated_tokens"]

    # Posisi residual yang memprediksi token generasi,
    # tidak termasuk prediksi EOS.
    start = N - 1
    end = start + T - 1

    assert data["is_eos"][-1].item()
    assert not data["is_eos"][:-1].any().item()

    # Profil residual stream
    features = {
        "R1": segment_mean(data["R1"][:, start:end]),
        "R2": segment_mean(data["R2"][:, start:end]),
        "R3": segment_mean(data["R3"][:, :T-2]),
        "R4a": segment_mean(data["R4a"][:, start:end]),
        "R4b": segment_mean(data["R4b"][:, start:end])
    }

    # Posisi token jawaban akhir
    span = spans.loc[(qid, strategy)]

    a = int(span["start_step"]) - 1
    b = int(span["end_step"])

    assert 0 <= a < b <= T - 1

    # Profil logits jawaban akhir
    features["L1"] = data["L1"][a:b].float().mean()
    features["L3"] = data["L3"][a:b].float().mean()

    # Metadata profil
    profile = {
        "question_id": qid,
        "strategy": strategy,
        "task": row.task
    }

    # Membentuk representasi vektor
    for name, tensor in features.items():

        values = tensor.reshape(-1)

        assert torch.isfinite(values).all()

        for j, value in enumerate(values):
            profile[f"{name}_{j+1:03d}"] = value.item()

    assert len(profile) == 875

    profiles.append(profile)

    print(f"[{i+1}/{len(manifest)}] {qid} - {strategy}")


df = pd.DataFrame(profiles)

assert df.shape == (600, 875)
assert not df.duplicated(["question_id", "strategy"]).any()

PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(PROFILE_PATH, index=False)

print("\nCompleted")
print("Dataset shape:", df.shape)
print("Number of profiles:", len(df))
print("Features per profile:", df.shape[1] - 3)
print("Saved:", PROFILE_PATH)
