# Wall and floor segmentation of interior photos

**Input:** one interior photo. **Output:** a pixel mask for *wall* and a pixel mask for *floor*, at the photo's own resolution.

**Approach in one paragraph.** We label every pixel as wall, floor or other. A frozen, general-purpose vision backbone (DINOv2, trained without labels) describes each image patch. A small decoder that we designed and trained from random weights turns those descriptions, plus fine edges from the photo, into masks. We compare it with a classical method and with a U-Net trained entirely from scratch.

**Results on 675 test photos that were never used for training or tuning:**

{{test_table}}

IoU is overlap divided by union, from 0 to 1. Higher is better.

**Run it:** choose *Runtime → Run all*. A GPU runtime is faster, but a CPU runtime also works. The first run downloads one 88 MB file.

**Constraints and disclosure**

| Item | Used for |
|---|---|
| DINOv2 ViT-S/14 with registers (Meta, Apache-2.0) | Frozen general features. Self-supervised, *not* a segmentation model, and not fine-tuned |
| ADE20K SceneParsing dataset (MIT CSAIL; images are for non-commercial research and education) | Training labels, tuning and test. Indoor scenes only |
| PyTorch, NumPy, OpenCV, scikit-image, Matplotlib | Libraries |
| Claude Code (Anthropic) | AI assistant used to write code, run experiments and draft this text |

No pre-trained or fine-tuned segmentation model, segmentation API or cloud service is used.
