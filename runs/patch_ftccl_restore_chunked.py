from pathlib import Path
p = Path('/public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/python/ftccl_megatron_patch/state.py')
s = p.read_text()
needle = '''def _dtensor_local_tensor(value):
    if isinstance(value, SavedDTensorShard):
        return value.local_tensor
    local = getattr(value, "_local_tensor", None)
    if local is not None:
        return local
    to_local = getattr(value, "to_local", None)
    return to_local() if callable(to_local) else None


'''
insert = needle + '''def _copy_tensor_chunked_(target, source) -> None:
    converted = source.to(device=target.device, dtype=target.dtype)
    if target.numel() == 0:
        return
    target_flat = target.contiguous().view(-1) if not target.is_contiguous() else target.view(-1)
    source_flat = converted.contiguous().view(-1)
    if target_flat.numel() != source_flat.numel():
        raise RuntimeError(
            "cannot chunk-copy tensor with different numel: "
            f"{source_flat.numel()} -> {target_flat.numel()}"
        )
    chunk = _snapshot_copy_chunk_numel(target)
    for start in range(0, target_flat.numel(), chunk):
        end = min(start + chunk, target_flat.numel())
        target_flat[start:end].copy_(source_flat[start:end])


'''
if '_copy_tensor_chunked_' not in s:
    if needle not in s:
        raise SystemExit('dtensor local needle not found')
    s = s.replace(needle, insert)
old1 = '''        with torch.no_grad():
            target_local.copy_(
                saved_local.to(device=target_local.device, dtype=target_local.dtype)
            )
        return
'''
new1 = '''        with torch.no_grad():
            _copy_tensor_chunked_(target_local, saved_local)
        return
'''
old2 = '''    with torch.no_grad():
        target_value.copy_(
            saved_local.to(device=target_value.device, dtype=target_value.dtype)
        )
'''
new2 = '''    with torch.no_grad():
        _copy_tensor_chunked_(target_value, saved_local)
'''
if old1 not in s:
    raise SystemExit('target_local copy block not found')
if old2 not in s:
    raise SystemExit('target_value copy block not found')
s = s.replace(old1, new1).replace(old2, new2)
p.write_text(s)
