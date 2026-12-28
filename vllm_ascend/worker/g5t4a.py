"""Lifetime management for asynchronous G5T4A outputs."""

import torch


def record_output_stream(stream, token_ids, logprobs, num_nans):
    for tensor in (token_ids, *(logprobs or ()), num_nans):
        if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
            tensor.record_stream(stream)
