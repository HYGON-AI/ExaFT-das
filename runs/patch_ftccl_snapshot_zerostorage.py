from pathlib import Path
p = Path('/public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/python/ftccl_megatron_patch/state.py')
s = p.read_text()
old = '''def _clone_model_tensor_for_snapshot(value):
    detached = value.detach()
    if _snapshot_model_on_device():
        source = detached.contiguous()
        clone = source.new_empty(source.shape)
        if source.numel() == 0:
            return clone
        source_flat = source.view(-1)
        clone_flat = clone.view(-1)
        chunk = _snapshot_copy_chunk_numel(source)
        for start in range(0, source_flat.numel(), chunk):
            end = min(start + chunk, source_flat.numel())
            clone_flat[start:end].copy_(source_flat[start:end])
        return clone
    return detached.cpu().clone()
'''
new = '''def _tensor_storage_nbytes(tensor):
    try:
        return int(tensor.untyped_storage().nbytes())
    except Exception:
        try:
            return int(tensor.storage().nbytes())
        except Exception:
            return None


def _clone_model_tensor_for_snapshot(value):
    detached = value.detach()
    if _snapshot_model_on_device():
        source = detached.contiguous()
        storage_nbytes = _tensor_storage_nbytes(source)
        if source.numel() == 0 or storage_nbytes == 0:
            return source
        clone = source.new_empty(source.shape)
        source_flat = source.view(-1)
        clone_flat = clone.view(-1)
        chunk = _snapshot_copy_chunk_numel(source)
        for start in range(0, source_flat.numel(), chunk):
            end = min(start + chunk, source_flat.numel())
            clone_flat[start:end].copy_(source_flat[start:end])
        return clone
    return detached.cpu().clone()
'''
if old not in s:
    raise SystemExit('chunked snapshot block not found')
p.write_text(s.replace(old, new))
