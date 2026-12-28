<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# ExaFT component notices

This branch is derived from [hpdss-group/ExaFT at 79162aa](https://github.com/hpdss-group/ExaFT/tree/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5).
The [root BSD 3-Clause license](LICENSE) credits the Institute of Computing
Technology, Chinese Academy of Sciences. It covers the ExaFT middleware,
launchers and tests. Component-specific terms and original notices remain
with the bundled code.

| Component | License and attribution files |
| --- | --- |
| Modified RCCL backend | [Redistribution terms and attributions](custom-rccl-dtk-26.04/LICENSE.txt), [notices](custom-rccl-dtk-26.04/NOTICES.txt) |
| GoogleTest | [License](custom-rccl-dtk-26.04/googletest/LICENSE) |
| RCCL RDMA SHARP plugins | [License](custom-rccl-dtk-26.04/tools/rccl-rdma-sharp-plugins-508-rccl-rdma-sharp-plugins-v8/LICENSE) |
| Modified NCCL backend | [Apache 2.0 and retained BSD terms](exaft_lib/LICENSE.txt), [notices](exaft_lib/ThirdPartyNotices.txt) |
| NCCL Python bindings | [Apache 2.0](exaft_lib/bindings/nccl4py/LICENSE.txt) |
| NCCL EP Python package | [Apache 2.0](exaft_lib/contrib/nccl_ep/python/LICENSE.txt), [notices](exaft_lib/contrib/nccl_ep/python/ThirdPartyNotices.txt) |

## Hygon changes

Copyright (c) 2026 Hygon Information Technology Co., Ltd.

All bundled components in the table come from the [fixed ExaFT source tree](https://github.com/hpdss-group/ExaFT/tree/79162aa4a3ff45fefdb04353d914ba6e1e5b77c5).
Hygon renamed local variables in the NCCL bootstrap, socket and GDRCopy sources.
The original license texts and attribution notices are unchanged.
The RCCL documentation
[license page](custom-rccl-dtk-26.04/docs/license.rst) includes the parent
[LICENSE.txt](custom-rccl-dtk-26.04/LICENSE.txt) by reference.

Hygon changes in `custom-rccl-dtk-26.04/` cover optional HCU diagnostic labels,
build messages, test identifiers, tool output and the RDMA plugin's HIP library
check. Selected RCCL documentation and a topology fixture use LF line endings.
The loader still uses the original ABI symbols and topology input names.
The middleware directory and Megatron adapter use HCU names. The CM32
[experiment](exaft_midware_hcu/experiments/cm32/README.md) pins the updated
warm standby sources. External Cluster Manager pins and patches remain unchanged.

## External software

Megatron-LM, Megatron Bridge and Cluster Manager are separate checkouts.
The CM32 patches apply to local copies. Consult the corresponding upstream
licenses before distributing any patched checkout, runtime or training image.
