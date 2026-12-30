"""Run with python -m torch.distributed.run --master-addr 127.0.0.1 --master-port 38879 --nproc-per-node=2 parallel_checks.py"""
import json

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def check_data_parallel(rank):
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
    replica = DistributedDataParallel(model)
    targets = torch.tensor([0.] if rank == 0 else [2., 2., 2.], dtype=torch.float64)
    global_count = torch.tensor(targets.numel())
    dist.all_reduce(global_count)
    gradients = []
    for weight in (1., targets.numel() * dist.get_world_size() / global_count.item()):
        replica.zero_grad()
        predictions = replica(torch.ones_like(targets).unsqueeze(1)).flatten()
        loss = (predictions - targets).square().mean() * 0.5
        (loss * weight).backward()
        gradients.append(model.weight.grad.item())
    reference = -torch.tensor([0., 2., 2., 2.]).mean().item()
    assert gradients == [-1., reference]
    return {"local_mean_ddp": gradients[0], "token_weighted_ddp": gradients[1],
            "global_reference": reference}


def check_dispatch(rank):
    # Each row is a local token. Expert IDs are global; two experts live on each rank.
    inputs = torch.tensor([1., 2.] if rank == 0 else [3., 4.])
    experts = torch.tensor([[0, 2], [2, 3]] if rank == 0 else [[1, 2], [0, 1]])
    weights = torch.tensor([[.75, .25], [.5, .5]] if rank == 0 else [[.25, .75], [.5, .5]])
    token_ids = torch.arange(inputs.numel()).repeat_interleave(2)
    expert_ids = experts.flatten()
    destinations = expert_ids // 2
    order = torch.argsort(destinations, stable=True)
    send_counts = destinations.bincount(minlength=2)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    sends, receives = send_counts.tolist(), recv_counts.tolist()
    # Pack the teaching scalar and its expert ID in a single payload.
    requests = torch.stack((inputs[token_ids], expert_ids.float()), dim=1)[order]
    incoming = torch.empty(sum(receives), 2)
    dist.all_to_all_single(incoming, requests, receives, sends)
    assert (incoming[:, 1].long() // 2 == rank).all()
    calculated = incoming[:, 0] * (incoming[:, 1] + 1)
    returned = torch.empty(sum(sends))
    dist.all_to_all_single(returned, calculated, sends, receives)
    result = torch.zeros_like(inputs).index_add_(0, token_ids[order], weights.flatten()[order] * returned)
    reference = (inputs[:, None] * (experts + 1) * weights).sum(dim=1)
    torch.testing.assert_close(result, reference, atol=0., rtol=0.)
    return {"sent_by_destination": sends, "output": result.tolist()}


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 2
        rank = dist.get_rank()
        row = {"rank": rank, "dp": check_data_parallel(rank), "ep": check_dispatch(rank)}
        rows = [None, None]
        dist.all_gather_object(rows, row)
        if rank == 0:
            print(json.dumps({"torch": str(torch.__version__), "backend": "gloo", "ranks": rows}, indent=2))
    finally:
        dist.destroy_process_group()
