"""Run-local shared16 DDP host buffers without Ascend's large pinned allocations."""
from pathlib import Path
import sys


def pageable(text):
    changes = [
        ('device="cpu",\n                                pin_memory=True,',
         'device="cpu",\n                                pin_memory=False,  # PI04_PAGEABLE_PARAMETERS'),
        ('buffer.param_data.copy_(buffer.param_data.cpu_data, non_blocking=True)',
         'buffer.param_data.copy_(buffer.param_data.cpu_data, non_blocking=False)'),
    ]
    if text.count("buffer.param_data.cpu_data.copy_(buffer.param_data.data, non_blocking=False)") != 1:
        raise ValueError("expected a synchronous D2H copy")
    installed = "PI04_PAGEABLE_PARAMETERS" in text
    for old, new in changes:
        if text.count(new if installed else old) != 1:
            raise ValueError("unexpected shared16 parameter transfer code")
        if not installed:
            text = text.replace(old, new)
    compile(text, "<PI04 shared parameter offload>", "exec")
    return text


def chunked(text):
    """Retain sleep level 1 and its exact weight backup. Bound pinned memory per worker."""
    marker = "from scripts.patch_pi04_shared import transfer_backup"
    if marker in text:
        if text.count("transfer_backup(") != 2:
            raise ValueError("incomplete PI04 sleep patch")
        return text
    for begin, end, replacement in [
        ('                cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)',
         '                data.cpu_backup_tensor = cpu_backup_tensor',
         '                ' + marker + '\n'
         '                cpu_backup_tensor = torch.empty(size_in_bytes, dtype=torch.uint8, device="cpu")\n'
         '                transfer_backup(torch, memcpy, ptr, cpu_backup_tensor, restore=False)\n'),
        ('                        cpu_ptr = cpu_backup_tensor.data_ptr()',
         '                        data.cpu_backup_tensor = None',
         '                        ' + marker + '\n'
         '                        transfer_backup(torch, memcpy, ptr, cpu_backup_tensor, restore=True)\n'),
    ]:
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ValueError("unexpected Ascend sleep source")
        i, j = text.index(begin), text.index(end)
        if not i < j or text[i:j].count("memcpy(") != 1:
            raise ValueError("unexpected Ascend memcpy")
        text = text[:i] + replacement + text[j:]
    compile(text, "<PI04 Ascend sleep>", "exec")
    return text


def transfer_backup(torch, memcpy, device_ptr, cpu, *, restore, block=16 * 1024**2, pinned=True):
    """Blocking ACL transfers. No driver call receives a pageable host pointer."""
    if cpu.dtype != torch.uint8 or cpu.device.type != "cpu" or not cpu.is_contiguous() or cpu.ndim != 1:
        raise ValueError("expected a compact host byte buffer")
    size = cpu.numel()
    stage = torch.empty(min(block, size), dtype=torch.uint8, device="cpu", pin_memory=pinned)
    for offset in range(0, size, block):
        n = min(block, size - offset)
        view = cpu[offset:offset + n]
        if restore:
            stage[:n].copy_(view)
            rc = memcpy(device_ptr + offset, n, stage.data_ptr(), n, 1)
        else:
            rc = memcpy(stage.data_ptr(), n, device_ptr + offset, n, 2)
        if rc != 0:
            raise RuntimeError(f"PI04 ACL transfer failure at {offset}: {rc}")
        if not restore:
            view.copy_(stage[:n])


def check_roundtrip():
    import torch
    import torch_npu  # noqa: F401
    from acl.rt import memcpy
    torch.npu.set_device(0)
    original = torch.arange(33 * 1024**2 + 137, dtype=torch.uint8)
    device = original.to("npu:0")
    cpu = torch.empty_like(original)
    torch.npu.synchronize()
    transfer_backup(torch, memcpy, device.data_ptr(), cpu, restore=False)
    device.zero_()
    torch.npu.synchronize()
    transfer_backup(torch, memcpy, device.data_ptr(), cpu, restore=True)
    if not torch.equal(cpu, original) or not torch.equal(device.cpu(), original):
        raise ValueError("PI04 backup mismatch")
    print("PI04 Ascend weight backup roundtrip passed", cpu.numel())


if __name__ == "__main__" and sys.argv[1] == "--roundtrip":
    check_roundtrip()
elif __name__ == "__main__":
    target = Path(sys.argv[1]) / "verl/utils/megatron_utils.py"
    source = target.read_text(encoding="utf-8")
    patched = pageable(source)
    if patched != source:
        target.write_text(patched, encoding="utf-8")
    print("PI04 shared16 pageable DDP parameters, synchronous offload and restore")
    if len(sys.argv) == 3:
        allocator = Path(sys.argv[2])
        allocator.write_text(chunked(allocator.read_text(encoding="utf-8")), encoding="utf-8")
