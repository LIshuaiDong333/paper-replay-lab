"""A controlled signed-retrieval experiment with a held-out common offset."""
import torch


def batch(generator, samples, length):
    # Independent slot ordering and scalar values in every episode.
    order = torch.rand(samples, length, generator=generator).argsort(dim=1)
    roles = torch.where(order < 2, order, 2)
    values = torch.randn(samples, length, generator=generator)
    target = ((roles == 0) * values).sum(-1) - ((roles == 1) * values).sum(-1)
    return roles, values, target


def run_retrieval():
    runs = []
    for seed in (7, 19, 31, 43):
        generator = torch.Generator().manual_seed(seed)
        # Two query rows attend over role keys. Learn a scalar gate directly for this diagnostic.
        logits = torch.nn.Parameter(0.02 * torch.randn(2, 3, generator=generator))
        gate = torch.nn.Parameter(torch.tensor(0.2))
        optimizer = torch.optim.Adam([logits, gate], lr=0.045)
        for _ in range(400):
            roles, values, target = batch(generator, 96, 16)
            values += 0.5 * torch.randn(96, 1, generator=generator)
            a, b = logits[:, roles].softmax(dim=-1).unbind()
            prediction = ((a - gate * b) * values).sum(-1)
            loss = (prediction - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            roles, values, target = batch(generator, 1024, 32)
            a, b = logits[:, roles].softmax(dim=-1).unbind()
            rows = []
            for operator, weights in [("first_branch", a), ("differential", a - gate*b)]:
                clean = (weights * values).sum(-1)
                for offset in (0, 4):
                    shifted = (weights * (values + offset)).sum(-1)
                    rows.append({"operator": operator, "offset": offset,
                                 "mse": (shifted - target).square().mean().item(),
                                 "mean_output_shift": (shifted - clean).mean().item()})
            runs.append({"seed":seed, "lambda":gate.item(), "rows":rows})
    means = []
    for index, row in enumerate(runs[0]["rows"]):
        means.append({"operator":row["operator"], "offset":row["offset"],
                      "mse":sum(r["rows"][index]["mse"] for r in runs)/len(runs),
                      "mean_output_shift":sum(r["rows"][index]["mean_output_shift"] for r in runs)/len(runs)})
    return {"training_episodes_per_seed": 400*96, "training_length":16, "evaluation_episodes_per_seed":1024,
            "evaluation_length":32, "mean_by_condition":means, "runs":runs}
