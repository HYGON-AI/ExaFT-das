from pathlib import Path
p = Path('/public/home/scnethpc26107/sdr/ftccl-lxc/ftccl_midware_dcu/python/ftccl_megatron_patch/state.py')
s = p.read_text()
old = '''def _copy_tensor_chunked_(target, source) -> None:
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
new = '''def _copy_tensor_chunked_(target, source) -> None:
    if target.numel() == 0:
        return
    if target.numel() != source.numel():
        raise RuntimeError(
            "cannot chunk-copy tensor with different numel: "
            f"{source.numel()} -> {target.numel()}"
        )
    if not target.is_contiguous():
        target.copy_(source.to(device=target.device, dtype=target.dtype))
        return
    target_flat = target.view(-1)
    source_flat = source.reshape(-1)
    chunk = _snapshot_copy_chunk_numel(target)
    for start in range(0, target_flat.numel(), chunk):
        end = min(start + chunk, target_flat.numel())
        target_flat[start:end].copy_(
            source_flat[start:end].to(device=target.device, dtype=target.dtype)
        )


'''
if old not in s:
    raise SystemExit('copy_tensor_chunked block not found')
p.write_text(s.replace(old, new))
