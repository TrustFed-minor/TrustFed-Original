"""Prepare only public evaluation tensors for the demo aggregator."""
import os

import torch

from trustfed.data.partitioner import FederatedDataPartitioner


if __name__ == "__main__":
    data = FederatedDataPartitioner()
    torch.save({
        "validation": data.validation[:],
        "test": data.get_global_test_dataset()[:],
        "features": list(data._df.drop(columns="Class").columns),
    }, os.environ["TRUSTFED_EVALUATION"])
