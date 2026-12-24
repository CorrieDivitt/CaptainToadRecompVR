# Treasure Tracker VR

Play *Captain Toad: Treasure Tracker* (Wii U) in a PC VR headset: look around the levels as small worlds in front of you, or go down to first person. It is a fork of [CaptainToadRecomp](https://github.com/rhemfur/CaptainToadRecomp) by rhemfur, which runs the game as a native program, with a VR mode, a launcher and controls for VR controllers added.

**Version 0.9 is a test version.** Things will go wrong; reports help.

**There are no game files here.** You need your own copy of the game. The launcher translates it and builds the program on your own PC.

## What you need

- Your own Wii U copy of the game, European or American version, with update 16: an extracted folder (`code`, `content`, `meta`) or a `.wua` file. Disc images (`.wux`, `.wud`) and download packages cannot be read.
- Windows 10 or 11, 64-bit, and a graphics card with Vulkan.
- A PC VR headset with an OpenXR runtime (SteamVR or Virtual Desktop, for example).
- About 3 GB of free space.

## Install and play

1. Download `TreasureTrackerVR-0.9.zip` from the [Releases page](../../releases) and unzip the whole file into a folder with a short path, for example `C:\Games`. Not a OneDrive folder.
2. Double-click `Start Treasure Tracker VR.cmd`.
3. On the Install tab, choose your copy of the game. The build takes a few minutes and needs no internet connection.
4. Start your headset software, then press Play.

Windows may warn that the files are not signed. The launcher's Controls tab lists all controls, and the options are also in the headset.

## What has been tested

| | |
|---|---|
| Steam Frame through SteamVR, Frame controllers | Played throughout development |
| Quest 3 through Virtual Desktop, Touch controllers | Tested |
| Touch controllers through SteamVR, Index controllers | Not tested |
| Other headsets | Not tested |

So far it has been played on one PC, with an NVIDIA RTX 4090. The American version has been started and reaches the first level; the headset tests used the European version.

## Main VR controls

| | |
|---|---|
| Turn the camera / resize the level | Right stick |
| Hold, move and resize the level | Hold both grips |
| First person | Left trigger |
| Pointer (touch screen) | Hold right grip, right trigger taps |
| Options in the headset | View / Minus button; Quest and Index: left grip + Y |
| Pause | Plus button; Quest and Index: left grip + B |
| Microphone platforms | Hold D-pad down; Quest and Index: hold left grip + X |

In the options menu, point with the controller, click with the trigger and scroll with the right stick.

## Reporting a problem

Make a report on the launcher's Help tab, then open a [new issue](https://github.com/CorrieDivitt/CaptainToadRecompVR/issues) and attach it. The report hides your Windows user name and contains no game files or saves. Say what you did, what happened, and which headset and graphics card you have. Please never post game files.

## Building it yourself

- `launcher/`: the launcher (Windows PowerShell and WPF).
- `runtime/`: the runtime; the VR parts are `ct_xr_host.cpp`, `ct_stereo.cpp` and `ct_frame.cpp`.
- `patches/upstream-vr-files/`: the files changed in ZeldaWWHDRecomp for VR.
- `tools/release_vr/`: the scripts that make the package; see `tools/release_vr/SOURCE.txt`.
- [docs/PORT.md](docs/PORT.md): the README of the original port, with its setup and technical notes.

Game files, tickets, keys, generated game code, builds and local reports are excluded from Git. Keep them on your machine. Programs that contain recompiled game code must not be published.

All public documentation, code comments, commit messages and GitHub discussions for this project should use English.

## Licence and credits

Project tools and modifications are under MPL-2.0; see [LICENSE](LICENSE). The port is by rhemfur and builds on [ZeldaWWHDRecomp](https://github.com/ZeldaWWHDRecomp/ZeldaWWHDRecomp), which uses code from [Cemu](https://github.com/cemu-project/Cemu). All other parts are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This is a fan project. It is not affiliated with or endorsed by Nintendo. Captain Toad is a trademark of Nintendo.
