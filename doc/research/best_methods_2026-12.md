# Best public methods for RoomCall (checked 2026-12-02)

Scope: live realistic person in a Gaussian-splat room, browser client (three.js + Spark), GPU work on Modal.
Every repo below was checked on GitHub (`gh api`) on 2026-12-02: licence field, stars, last push.
"No code" means the paper or project page exists but there is no runnable code plus weights.
Speed and quality numbers are the authors' own unless marked otherwise.

Licence warning that applies to almost everything: FLAME and SMPL-X body/face models are
non-commercial research licences (MPI). Inria `gaussian-splatting`-derived code is non-commercial research.
Fine for a research demo; blocks any product.

---

## 1. Live face / head from one webcam

Two families:
- **Per-frame lifting** (each frame becomes 3D, so it is "authentic": real mouth, eyes, hair as seen now).
  Best realism and trust, but none with public code is real-time Gaussian today.
- **One-photo avatar + per-frame expression driving** (avatar built once, then driven by tracked FLAME or
  ARKit blendshapes). Very fast, browser-renderable, but shows a "puppet" of the photo, not the live face.

| Method | Code + weights | Licence | Identity | Speed | Browser path | Notes |
|---|---|---|---|---|---|---|
| **LAM** (Alibaba, SIGGRAPH 2025) `github.com/aigc3d/LAM` + `aigc3d/LAM_WebRender` | Yes (LAM-20K on HF) | Apache-2.0 code; FLAME non-commercial | 1 photo, 1.4 s feed-forward | 563 fps animate+render A100, 110+ fps on Xiaomi 14 phone (WebGL) | **Yes**: npm `gaussian-splat-renderer-for-lam`, ARKit-52-blendshape driven | 1.1k stars, pushed 2026-06. Best fit. |
| **GAGAvatar** (NeurIPS 2024) `github.com/xg-chu/GAGAvatar` | Yes | MIT code; FLAME + tracker separate licences | 1 photo, one forward pass | paper ~67 fps reenactment (not verified on README; README only says "real-time") | No web renderer; needs FLAME params per frame (GAGAvatar_track is slow offline) | Active (pushed 2026-11). Good quality, server-side render or port. |
| **GUAVA** (ICCV 2025) `github.com/Pixel-Talk/GUAVA` | Yes | Apache-2.0; SMPL-X + FLAME non-commercial | 1 photo, sub-second | real-time animation (per README) | Python/CUDA render; would need export | Upper body + face + hands in one avatar. Driving needs EHM-Tracker (offline-quality tracker). |
| **Portrait4D / v2** (CVPR 2024, ECCV 2024) `github.com/YuDeng/Portrait-4D` | Yes | MIT | 1 photo + driving frames | NeRF triplane, not real-time at full res | Stream video only | Per-frame 4D, but NeRF; superseded. |
| **GaussianAvatars** (CVPR 2024) `github.com/ShenhanQian/GaussianAvatars` | Yes | Toyota non-commercial | Per-person multi-view (or VHAP monocular) training, hours | very fast render | has viewer, FLAME driven | Quality reference, not one-photo. |
| **SplattingAvatar** (CVPR 2024) `github.com/initialneil/SplattingAvatar` | Yes | none stated | per-person monocular video training | 300+ fps GPU, mobile reported | mesh-embedded Gaussians, portable | Not one-photo. |
| **VoluMe** (Microsoft, ICCV 2025) `github.com/microsoft/VoluMe` | **No code** (repo is project page only) | n/a | per-frame from webcam, no enrolment | 28 fps on 4090 laptop | streamed splats | Exactly our use case (authentic per-frame Gaussians); watch for release. |
| **Mon3tr** (arXiv 2601.07518) | **No code** (demo page only) | n/a | pre-built multi-view avatar + monocular driving | ~60 fps, ~80 ms end-to-end | yes, designed for streaming params | Same architecture as RoomCall; useful as a paper baseline only. |
| **OMG-Avatar** (Alibaba, CVPR 2026) | **No code found** | n/a | 1 photo, 0.2 s | 85 fps A100, 126 fps 4090 | multi-LOD Gaussians | Likely LAM successor; watch aigc3d. |
| **MeshLAM** (CVPR 2026) | **No code found** (announced in LAM README) | n/a | 1 photo, textured FLAME mesh ~8K verts | trivially real-time | three.js mesh | Would be ideal for the browser if released. |
| **FastGHA** (Disney, ICLR 2026), **FiCA** (Meta 2026), **Avat3r** | No code found / Avat3r repo empty-ish, no licence | | | | | |

**Ranking for RoomCall**
1. Realism (live, authentic): VoluMe > per-frame face video billboard (current) > LAM/GAGAvatar puppets.
   Nothing public delivers VoluMe-style per-frame Gaussians yet.
2. Latency: LAM (browser, 100+ fps, only 52 floats per frame on the wire) > GAGAvatar/GUAVA (server GPU).
3. Identity from one photo: LAM, GAGAvatar, GUAVA, OMG-Avatar (no code) all yes.

**Integration with our stack (LAM)**: MediaPipe FaceLandmarker already runs in the browser and outputs the
same 52 ARKit blendshapes + head matrix that LAM_WebRender consumes. Pipeline: LAM on Modal makes
`avatar.zip` from the call-join photo (1.4 s) -> peers receive zip once -> each frame send 52 floats + head
pose over the existing data channel. Hard part: LAM_WebRender is a GaussianSplats3D fork, not Spark, so either
(a) port its blendshape deformation into a Spark `SplatMesh` dyno modifier (medium effort, single sort with
the room), or (b) render LAM in its own layer and composite by depth (easy, but sorting artefacts where head
and room overlap). Attach the LAM head to the LHM body neck joint. Keep the live webcam face as an
optional "authentic" mode.

---

## 2. Full-body animatable avatar from one image or a short clip

| Method | Code + weights | Licence | Input | Speed / HW | Quality evidence | Integration |
|---|---|---|---|---|---|---|
| **LHM++** (Alibaba, arXiv 2506.13766 v2, Mar 2026) `github.com/aigc3d/LHM-plusplus` | Yes (LHMPP-700M variants) | Apache-2.0; SMPL-X non-commercial (SMPLX-FREE variant exists) | 1 to 16 pose-free images | 0.79 s (1 view), 1.31 s (8 views), 8 GB GPU; 160K Gaussians; PLY export | Beats LHM in paper; multi-view input removes back/side guessing | **Direct upgrade** from what we run: same family, `--gs` mode gives pure Gaussian output, PLY export works with Spark. Feed 4 to 8 frames from the join clip. |
| **LHM** (ICCV 2025) `github.com/aigc3d/LHM` | Yes (MINI/500M/1B) | Apache-2.0; SMPL-X NC | 1 image, half or full body | 1.4 to 6.6 s, 16 to 24 GB | trained on 300K videos incl. half-body | What "LHM++" we have may actually be; check model name in deploy. |
| **PERSONA** (ICCV 2025) `github.com/mks0601/PERSONA_RELEASE` | Yes | no licence file; uses SVD (Stability NC) + Sapiens | 1 image -> generates training video with SVD -> per-person optimisation | slow (diffusion video + optimisation, order of hours, not stated in README) | Pose-dependent cloth deformation, best garment motion | Offline enrolment only; heavy. Good for a "premium avatar" mode. Pushed 2026-10. |
| **IDOL** (CVPR 2025) `github.com/yiyuzhuang/IDOL` | Yes | README badge MIT, repo licence field empty | 1 image, full body | about 1 s feed-forward, 1K res | Large synthetic dataset (HuGe100K) | SMPL-X skinned Gaussians, easy export. Weaker on half-body. |
| **AniGS** (CVPR 2025) `github.com/aigc3d/AniGS` | Yes | Apache-2.0 badge; licence field empty | 1 image | multi-view diffusion + 4DGS fit, minutes | Handles inconsistent generated views | Superseded by LHM++. |
| **HumanSplat** (NeurIPS 2024) `github.com/humansplat/humansplat` | Yes | MIT | 1 image | seconds | static Gaussians | **Not animatable**, skip. |
| **GUAVA** (see above) | Yes | Apache-2.0 | 1 image | sub-second | upper body only | Good if we only show torso. |
| **ExAvatar** (ECCV 2024) `github.com/mks0601/ExAvatar_RELEASE` | Yes | MIT; SMPL-X NC | short phone video | per-person training | expressive face + hands | Short-clip option. |
| **RAGA** (arXiv 2611.29026) | **No code yet** ("will be released") | n/a | 1 photo, refreshable with more | 1.08 s build, 20.8 fps laptop GPU | Reports beating LHM, LHM++ and IDOL | Watch; built on GUAVA. |
| **HRM2Avatar, TaoAvatar, SqueezeMe, Mon3tr, GenLCA, Forwardrobe** | No public code found | | | | | |

**Legs from a half-body webcam view**: LHM and LHM++ were trained with half-body inputs and output a full
SMPL-X body, so legs are hallucinated (plausible but generic trousers/shoes). For better legs: ask for one
full-body selfie at join, or generate a full-body frontal image with an image model and feed it as an
extra LHM++ view (LHM++ accepts any number of views). PERSONA's SVD step is the same idea, done offline.

---

## 3. Improving the indoor room splat (phone video + LiDAR)

### Training-side (sharper, fewer floaters) - do these first, cheap
| Method | Repo | Licence | Notes |
|---|---|---|---|
| **gsplat** (base trainer) | `github.com/nerfstudio-project/gsplat` | Apache-2.0 | Has MCMC densification, absgrad, antialiased (Mip-style) rasterisation, bilateral-grid exposure fix, 3DGUT, depth loss examples. One trainer, permissive licence. 6k stars, pushed 2026-09. |
| **3DGS-MCMC** | `github.com/ubc-vision/3dgs-mcmc` | Inria NC | Use gsplat's built-in MCMC strategy instead (same algorithm, Apache). Fixed Gaussian budget = predictable web size. |
| **Mip-Splatting** | `github.com/autonomousvision/mip-splatting` | Inria NC | Use gsplat `antialiased` mode. Fixes zoom aliasing; Spark renders fine. |
| **DN-Splatter** | `github.com/maturk/dn-splatter` | Apache-2.0 | Uses iPhone LiDAR depth + normal priors; better walls/floors, fewer floaters in indoor scans. Most relevant to our LiDAR data. |
| **MILo / Gaussian Opacity Fields** | `Anttwo/MILo`, `autonomousvision/gaussian-opacity-fields` | Inria NC | Mesh extraction (useful for physics/occlusion of avatars). |

### Generative repair of under-observed areas
| Method | Repo | Licence | HW / speed | Evidence | Integration |
|---|---|---|---|---|---|
| **NVIDIA Fixer** (Difix3D+ v2, Cosmos-Predict 0.6B) | `github.com/nv-tlabs/Fixer`, weights `huggingface.co/nvidia/Fixer` | Apache-2.0 code; NVIDIA Open Model License weights | single step per image; Docker `cosmos-predict2` container | Successor to CVPR 2025 best-paper finalist Difix3D+; trained on 3DGUT renders | Offline loop: render novel views from gaps -> Fix -> add as pseudo views -> keep training in gsplat. Fits Modal (one A100/H100). |
| **Difix3D+** | `github.com/nv-tlabs/Difix3D` | NVIDIA License (non-commercial) | single step SD-Turbo | ~2x FID gain in paper | Has a ready gsplat example. Easiest to try first. |
| **GSFixer** (ICML 2026) | `github.com/GVCLab/GSFixer` | no licence file; CogVideoX-5B weights | heavy (video diffusion, VGGT, ~24 GB+) | beats Difix3D+/GenFusion on DL3DV-Res in their paper | Better for big holes; slower. |
| **GenFusion** (CVPR 2025) | `github.com/Inception3D/GenFusion` | MIT (DynamiCrafter weights have own terms) | video diffusion, multi-GPU scripts | masked/sparse reconstruction | Extrapolation beyond captured area. |
| **DualDiff3D** (ECCV 2026) | `github.com/Akaneqwq/dualdiff3d` | Apache-2.0 own code, Inria NC parts | | beats Difix on DL3DV sparse views | Sparse-view focus; young repo (23 stars). |

Caution: diffusion repair invents detail. For a room scan used in a study, keep repair to un-captured
regions (mask by view coverage) so observed areas stay faithful.

### Web formats / streaming
| Option | Repo | Licence | Notes |
|---|---|---|---|
| **Spark 2.x .RAD LoD** | `github.com/sparkjsdev/spark` (v2.4.0, 2026-10) | MIT | Already our renderer. `build-lod` CLI builds a LoD tree; .RAD streams chunks over HTTP Range; paged GPU memory. Needs three.js r179+. Best choice. |
| **SPZ** | `github.com/nianticlabs/spz` | MIT | ~10x smaller than PLY, Spark-native, simple. Good fallback/archive format. |
| **SOG** (PlayCanvas) | `github.com/playcanvas/splat-transform` | MIT | ~15 to 20x smaller (WebP-packed); Spark reads it; splat-transform also filters/crops/decimates. |

---

## Sources
- VoluMe: https://arxiv.org/abs/2507.21311 , https://github.com/microsoft/VoluMe
- Mon3tr: https://arxiv.org/abs/2601.07518
- OMG-Avatar: https://arxiv.org/abs/2603.01506 , https://human3daigc.github.io/OMGAvatar_project_page
- MeshLAM: https://arxiv.org/abs/2604.22865
- FastGHA: https://arxiv.org/abs/2601.13837
- LHM++: https://arxiv.org/abs/2506.13766 , https://github.com/aigc3d/LHM-plusplus
- RAGA: https://arxiv.org/abs/2611.29026
- Fixer: https://huggingface.co/nvidia/Fixer
- DualDiff3D: https://github.com/Akaneqwq/dualdiff3d ; GSFixer: https://github.com/GVCLab/GSFixer
- Spark 2.0: https://sparkjs.dev/docs/new-features-2.0/ , https://www.worldlabs.ai/blog/spark-2.0
