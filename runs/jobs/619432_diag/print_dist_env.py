import os
import torch
import torch.distributed as dist
rank=int(os.environ["OMPI_COMM_WORLD_RANK"])
local=int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0"))
os.environ["RANK"]=str(rank)
os.environ["LOCAL_RANK"]=str(local)
os.environ["WORLD_SIZE"]="32"
os.environ["MASTER_ADDR"]="n14r3n08"
os.environ["MASTER_PORT"]="30680"
torch.cuda.set_device(local)
dist.init_process_group(backend="nccl", init_method="env://", world_size=32, rank=rank)
print(f"DIAG rank={rank} local={local} env_world={os.environ.get(WORLD_SIZE)} torch_world={dist.get_world_size()} torch_rank={dist.get_rank()} device_count={torch.cuda.device_count()}", flush=True)
dist.destroy_process_group()
