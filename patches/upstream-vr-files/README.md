# Upstream files changed for Captain Toad VR (snapshot)

`upstream\` (ZeldaWWHDRecomp at `59aa6dd`, set up by `setup_reference.ps1`) is its own git repository and is
not tracked by this fork. These are copies of the upstream files that hold the VR work (renderer stereo and
headset hooks, plan B's `ct_gx2_planb`, session 8b's console thread in `core.cpp`, and the CT set-up's own
changes in the same files), taken 2026-12-06 (session 8). Paths are relative to `upstream\`.

To restore after a fresh `setup_reference.ps1`: copy this folder's `runtime\` over `upstream\runtime\`.
Refresh the snapshot whenever one of these files changes (until P0.3, a proper ZeldaWWHDRecomp fork).
