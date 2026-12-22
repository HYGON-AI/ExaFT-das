<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# FTCCL component notices

This branch is derived from [hpdss-group/FTCCL at 8ab0d16](https://github.com/hpdss-group/FTCCL/tree/8ab0d165358acd25efb57668b1302e0af48a4d13).
The [root BSD 3-Clause license](LICENSE) credits the Institute of Computing
Technology, Chinese Academy of Sciences. It covers the FTCCL middleware,
launchers and tests. Component-specific terms and original notices remain
with the bundled code.

| Component | License and attribution files |
| --- | --- |
| Modified RCCL backend | [Redistribution terms and attributions](custom-rccl-dtk-26.04/LICENSE.txt), [notices](custom-rccl-dtk-26.04/NOTICES.txt) |
| GoogleTest | [License](custom-rccl-dtk-26.04/googletest/LICENSE) |
| RCCL RDMA SHARP plugins | [License](custom-rccl-dtk-26.04/tools/rccl-rdma-sharp-plugins-508-rccl-rdma-sharp-plugins-v8/LICENSE) |
| Modified NCCL backend | [Apache 2.0 and retained BSD terms](ftccl_lib/LICENSE.txt), [notices](ftccl_lib/ThirdPartyNotices.txt) |
| NCCL Python bindings | [Apache 2.0](ftccl_lib/bindings/nccl4py/LICENSE.txt) |
| NCCL EP Python package | [Apache 2.0](ftccl_lib/contrib/nccl_ep/python/LICENSE.txt), [notices](ftccl_lib/contrib/nccl_ep/python/ThirdPartyNotices.txt) |

## Hygon changes

The HCU build option changes RCCL diagnostic labels in the backend's
CMakeLists.txt and src/graph/topo.cc. The topology XML format is unchanged.
FTCCL changes include documentation, source headers and HCU diagnostics.
The [CM32 experiment](ftccl_midware_dcu/experiments/cm32/README.md)
pins the updated warm standby sources in base.json and adjusts the patch
line numbers for their headers. It retains the original Cluster Manager pins.

## External software

Megatron-LM, Megatron Bridge and Cluster Manager are separate checkouts.
The CM32 patches apply to local copies. Consult the corresponding upstream
licenses before distributing any patched checkout, runtime or training image.
