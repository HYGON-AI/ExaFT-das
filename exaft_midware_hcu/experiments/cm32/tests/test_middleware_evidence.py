"""Verify that CM32 records the loaded middleware under either library name."""

from experiment.libraries import is_middleware, mapped_libraries


def run():
    rccl = "/usr/lib/librccl.so.1"
    native = "\n".join(
        (
            "1000-2000 r-xp 00000000 08:01 1 " + rccl,
            "2000-3000 rw-p 00000000 00:00 0",
            "3000-4000 r-xp 00000000 08:01 2 /opt/exaft/libexaft_midware.so.backup",
        )
    )
    assert mapped_libraries(native, "librccl.so") == [rccl]
    assert not is_middleware("/opt/exaft/libexaft_midware.so.backup")
    for filename in ("libexaft_midware.so", "libftccl_midware.so"):
        path = "/opt/exaft with space/" + filename
        maps = native + f"\n4000-5000 r-xp 00000000 08:01 3 {path} (deleted)\n"
        libraries = mapped_libraries(maps, "librccl.so")
        assert libraries == [path, rccl]
        assert [library for library in libraries if is_middleware(library)] == [path]
    print("PASS middleware evidence for current, historical, and native runs")


if __name__ == "__main__":
    run()
